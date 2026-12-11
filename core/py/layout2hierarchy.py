"""PDF Page Layout Detection and Artifact Extraction Pipeline.

Contract
--------
Purpose:
    Render selected physical pages of an input PDF document to PNG images,
    detect major visual layout regions (``table``, ``figure``,
    ``section_header``, and ``text_block``) via a multimodal LLM backend
    (Google Gemini or local Qwen/OpenAI-compatible endpoint), crop each detected
    region into a standalone PNG artifact, and persist per-page structured JSON.

CLI Interface:
    --pdf <path>       Required path to an existing, readable PDF file.
    --output <dir>     Required destination root directory (created if absent).
    --range <p> [<q>]  Optional 1-based inclusive physical page bounds
                       (``START`` through final page, or ``START END``).

Output Directory Layout:
    <output>/
      <script_name>.log               Execution log (overwritten when ``--range``
                                      is omitted; appended when ``--range`` is
                                      specified).
      Pages/
        <pdf_stem>_page_<NNNN>/
          <pdf_stem>_page_<NNNN>.pdf             Single-page PDF extract.
          <pdf_stem>_page_<NNNN>.png             Rendered page image (144 DPI).
          <pdf_stem>_page_<NNNN>_layout_llm.json Raw validated LLM JSON output.
          artifacts/
            tables/
            figures/
            section_headers/
            text_blocks/

Invariants & Side Effects:
    - Each processed page directory ``<output>/Pages/<pdf_stem>_page_<NNNN>`` is
      wiped and recreated before writing artifacts; unrelated sibling page
      directories are preserved.
    - Bounding boxes returned by the LLM must follow normalized
      ``[top, left, bottom, right]`` coordinates in the ``0..1000`` range;
      entries with invalid types or degenerate dimensions are skipped with a
      warning.
    - When ``LLM_PROVIDER == "gemini"``, a 5-second delay is enforced between
      consecutive page requests (excluding the final page) to respect free-tier
      rate limits.
    - The opened source ``pymupdf.Document`` handle is guaranteed to be closed
      on both normal completion and error paths.

Exit Codes:
    0  All requested pages were processed and exported successfully.
    1  Input validation, PDF rendering, LLM communication, JSON parsing, or
       filesystem I/O failed.
"""

import re
import shutil
import time
import json
from pathlib import Path
import argparse
from typing import Any
import sys
import pymupdf
import pymupdf as fitz
import asyncio
import base64
import math
import logging
logger = logging.getLogger(__name__)
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types
import httpx
from openai import OpenAI
from google import genai
from google.genai import types
from google.genai import errors as genai_errors   # <-- nuovo


"""
Globals
"""
RENDER_DPI = 200  #144


QWEN_MODEL_NAME = "qwen/qwen3.5-9b" 
QWEN_BASE_URL = "http://localhost:1234/v1"


GEMINI_API_KEY = ""
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite" 
RETRY_DELAY_SECONDS = 4  # Delay between retries for Gemini UNAVAILABLE/busy responses.
NEXT_PAGE_DELAY_SECONDS = 3  # Delay between consecutive page requests to Gemini to respect free-tier rate limits.
MAX_CONNECTION_ATTEMPTS = 15 # Maximum number of connection attempts for Gemini requests.
# 144 DPI provides a useful balance between legibility and image size.
RENDER_DPI = 300  #144


NVIDIA_API_KEY = ""
NVIDIA_MODEL_NAME = "nvidia/nemotron-3.5-super-vl-120b-a12b"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


LLM_PROVIDER = "qwen"  
LLM_PROVIDER = "nemotron"
LLM_PROVIDER = "gemini"


OBJECT_TYPES = [
    "section_header",
    "text_block",
    "table",
    "figure",
    "table_caption",
    "figure_caption",
    "table_note",
    "figure_note",
    "page_footnote",
]

PAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "printed_page": {
            "type": ["string", "null"]
        },
        "objects": {
            "type": "array",
            "items": {
                "$ref": "#/$defs/object"
            }
        }
    },
    "required": [
        "printed_page",
        "objects"
    ],

    "$defs": {

        "caption_object": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string"
                },
                "type": {
                    "type": "string",
                    "enum": [
                        "table_caption",
                        "figure_caption"
                    ]
                },
                "text": {
                    "type": ["string", "null"]
                }
            },
            "required": [
                "id",
                "type"
            ]
        },

        "object": {
            "type": "object",
            "properties": {

                "id": {
                    "type": "string"
                },

                "type": {
                    "type": "string",
                    "enum": OBJECT_TYPES
                },

                "level": {
                    "type": ["integer", "null"],
                    "minimum": 1
                },

                "text": {
                    "type": ["string", "null"]
                },

                "url": {
                    "type": ["string", "null"]
                },

                "caption": {
                    "$ref": "#/$defs/caption_object"
                },

                "children": {
                    "type": "array",
                    "items": {
                        "$ref": "#/$defs/object"
                    }
                }
            },

            "required": [
                "id",
                "type"
            ]
        }
    }
}


PROMPT = """
Analyze the full page image together with all provided artifact images.

Each artifact already represents a valid document object and already has a correct type.

Do NOT detect new objects.
Do NOT create new objects.
Do NOT remove objects.
Do NOT split objects.
Do NOT merge objects.
Do NOT change object types.
Do NOT rename object ids.
Do NOT invent missing content.

Your task is ONLY to organize the provided objects into the correct hierarchical structure and populate the JSON schema.

Use the full page image to understand visual relationships between objects.
Use the artifact images to understand the content of each object when needed.

Hierarchy rules:

- section_header may contain any subordinate objects that belong to that section.
- text_block may contain page_footnote child objects.
- table may contain:
    - one table_caption
    - zero or more table_note objects
- figure may contain:
    - one figure_caption
    - zero or more figure_note objects
- table_caption and table_note must belong to the table they describe.
- figure_caption and figure_note must belong to the figure they describe.
- Captions and notes must be attached to the nearest table or figure that they clearly reference.
- Objects that do not belong to another object must remain at the page root level.
- Every provided object must appear exactly once in the output.
- An object cannot have more than one parent.
- Never duplicate an object.
- Never omit an object.

Section hierarchy rules:

- Infer the hierarchical level of each section_header visible on the current page.
- Use numbering patterns, typography, indentation, visual prominence and document structure clues visible on the page.
- level 1 represents the highest section level visible on the current page.
- Larger or more prominent section titles typically have a lower level number.
- Subsections must have a higher level number than their parent section.
- The inferred levels must be internally consistent within the page.
- Do not assume information from pages that are not provided.
- If the level cannot be determined reliably, use null.
- level is meaningful only for section_header objects.
- For all other object types, omit level or set it to null.

Section assignment rules:

- A section_header is the parent of the content that logically belongs to that section.
- Content continues to belong to a section until another section_header starts a new section at the same or higher hierarchy level.
- A section_header at a deeper level belongs to the nearest preceding section_header with a lower level.
- Objects visually located between two consecutive section headers usually belong to the first header unless a more specific subsection is present.
- Use only the information visible on the provided page.

Text extraction rules:

- If the text of an object can be clearly read, populate the "text" field.
- If the text cannot be reliably determined, use null.
- Preserve the original wording exactly.
- Do not summarize.
- Do not rewrite.
- Do not correct spelling.
- Do not translate.

URL rules:

- Preserve the provided url values exactly.
- Do not modify paths.
- Do not invent paths.

Output requirements:

- Return valid JSON only.
- Do not return Markdown.
- Do not return explanations.
- Do not return comments.
- Do not return any text before or after the JSON.

Return an object matching this schema:

{
  "printed_page": "string|null",
  "objects": [
    {
      "id": "string",
      "type": "section_header | text_block | table | figure | table_caption | figure_caption | table_note | figure_note | page_footnote",
      "level": "integer|null",
      "text": "string|null",
      "url": "string|null",
      "caption": {
        "id": "string",
        "type": "table_caption | figure_caption",
        "text": "string|null"
      },
      "children": [ ... ]
    }
  ]
}

Validation checklist before generating the final JSON:

- Every provided object appears exactly once.
- No object appears more than once.
- No object has more than one parent.
- Every caption is attached to its correct table or figure.
- Every note is attached to its correct table or figure.
- Every page_footnote is attached to the most appropriate text_block when applicable.
- Every section_header has a consistent hierarchy level when determinable.
- Parent-child section relationships are consistent with inferred levels.
- Output conforms to the schema.
- Output is valid JSON.
"""

