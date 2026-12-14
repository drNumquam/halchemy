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
GEMINI_MODEL_NAME = "gemma-4-26b-a4b-it" #"gemini-3.5-flash-lite" 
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

LAYOUT_SCHEMA = {
    "type": "object",
    "properties": {
        "printed_page": {"type": ["string", "null"]},
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": OBJECT_TYPES},
                    "bbox": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["type", "bbox"],
            },
        },
    },
    "required": ["printed_page", "objects"],
}



PROMPT = """
You are analyzing one page of a PDF document, provided as an image.
Return the layout as JSON following the provided schema and nothing else:

{"printed_page": <string or null>, "objects": [{"type": "<type>", "bbox": [top, left, bottom, right]}]}

printed_page
- The page number printed in the top or bottom margin of the page, copied exactly as shown (e.g. "12", "iv", "12/26", "B3-230").
- null if no page number is visible. Read it: never infer it and never count pages.
- Do not confuse it with section numbers, dates, version numbers or document codes.

objects
- List every visible object of the types below, in reading order (top to bottom, left to right).
- If the page contains none, return "objects": [].
- Do not invent objects that are not visible.

bbox
- Format: normalized 0-1000 coordinates, 0 = top/left edge of the page, 1000 = bottom/right edge. Order: [top, left, bottom, right], with top < bottom and left < right.
- Completeness first: the box must contain every part of the object, with nothing clipped on any side. For text, put the top edge just above the ascenders of the first line (including superscripts such as "(1)" or footnote markers), the bottom edge just below the descenders of the last line, the left edge just before the first glyph (including bullets), and the right edge at or beyond the right end of the longest line in the whole block, not just the first line, including final punctuation and closing parentheses. For figures, define the box from the outermost ink that belongs to the figure on each of the four sides, not from its main shape: text labels, legends, annotations and callouts placed outside the main drawing are part of the figure. Locate the extreme point on each side first, then place the edge just beyond it.
- Then tightness: edges lie on the object's own boundaries, never on adjacent content, with a margin of at most 1-3 units.
- No overlap: boxes of different objects must not overlap, unless one is fully contained in the other. If two objects are so close that completeness would make them overlap, place the shared edge in the middle of the gap.
- Before answering, check that no two sibling boxes overlap and that every visible block of body text is covered by exactly one object.

Types

Main content
- section_header: a heading that starts with a section number or identifier (e.g. "3.11.2", "1.14.3", "Chapter 3", "Part A", "A.1"), merged with its title in a single object, or the main title of the whole document. It is located in the body of the page, never in the top or bottom margin strip. Decisive test: if the line has no section number or identifier, it is NOT a section_header, however prominent it looks. A bold, enlarged or isolated line without a number (a label, a field name, an entry name, a short title such as "Overview") belongs to the surrounding text_block. A standalone Note or Warning box is always a text_block, never a section_header.
- text_block: a contiguous run of body text: paragraphs, bulleted or numbered lists, standalone note or warning boxes in the main text flow, including their decorative icons. Merge into a single text_block everything that is consecutive body text at the same indentation level, including an introductory sentence and the list that follows it, and consecutive paragraphs separated only by normal spacing. Start a new text_block only when a section_header, table, figure, caption or note interrupts the text, or at a column break. A short unnumbered bold label (e.g. "TIM3", "TIM14") is part of the text_block of the paragraph that follows it, not a separate object and never left uncovered: the top edge of that text_block must start at the label, not at the first line of the paragraph. Every such label must be inside a box. Every visible line of body text must belong to exactly one text_block: never leave body text uncovered.
- table: the table body only (rows and columns, including its header row). It excludes its caption and its notes.
- figure: a diagram, flowchart, schematic, chart, graph, illustration, mechanical drawing or image. It excludes its caption and its notes. It includes all embedded labels, annotations, legends, callouts, arrows, connectors and embedded text that are part of the figure.

Captions
- table_caption: the complete caption of a table, directly above or below it (e.g. "Table 58. SPI characteristics(1)").
- figure_caption: the complete caption of a figure, directly above or below it (e.g. "Figure 12. Block diagram").
- A caption may span multiple consecutive lines.
- Return a single caption object covering all caption lines.
- Do not include table borders or the figure in the caption bounding box.

Notes
Notes are small-print lines, usually in a smaller font than the body text, often numbered ("1.", "2.", "(1)") or starting with "Note:" or "*".
- table_note: notes that belong to a table, placed directly below it (they explain the markers such as (1), (2) in the table cells or in its caption). Return one table_note per contiguous group of notes of the same table.
- figure_note: explanatory notes referring to an actual figure, placed directly below or beside it. A decorative icon does not count as a figure. Return one figure_note per contiguous group of notes of the same figure.
- page_footnote: notes at the bottom of the page, above the footer strip, that refer to markers in the body text and are not attached to any table or figure. Return one page_footnote per contiguous group.
- First distinguish standalone note or warning boxes (text_block) from notes attached to tables or figures. For attached notes, use table_note if they belong to a table, figure_note if they belong to a figure, otherwise page_footnote for footnotes at the bottom of the page.
- Small-print text directly under a table or figure is never a text_block.

Never return
- Running headers and footers: any text inside the top or bottom margin strip of the page (roughly the top 8% and bottom 8%): chapter or document title, page number, company name, logo, date, link, version. Decide by position, not by content: you only see one page, so do not wait to see repetition. When uncertain, classify text near the boundary as running header/footer rather than section_header.
- Entries of listing pages (table of contents, list of figures, list of tables, index), i.e. lines with dot leaders, page numbers or index references. On such pages return only the page title as section_header if it appears in the main body area of the page, below the top margin strip.
- A region that contains other returned regions. Return the smaller regions only.
- The same region twice: every region has exactly one type.

Apart from printed_page, do not transcribe any text.
"""



PROMPT = """
You are analyzing one page of a PDF document, provided as an image.
Return the layout as JSON following the provided schema and nothing else:

{"printed_page": <string or null>, "objects": [{"type": "<type>", "bbox": [top, left, bottom, right]}]}

printed_page
- The page number printed in the top or bottom margin of the page, copied exactly as shown (e.g. "12", "iv", "12/26", "B3-230").
- null if no page number is visible. Read it: never infer it and never count pages.
- Do not confuse it with section numbers, dates, version numbers or document codes.

objects
- List every visible object of the types below, in reading order (top to bottom, left to right).
- If the page contains none, return "objects": [].
- Do not invent objects that are not visible.

bbox
- Format: normalized 0-1000 coordinates, 0 = top/left edge of the page, 1000 = bottom/right edge. Order: [top, left, bottom, right], with top < bottom and left < right.
- Completeness first: the box must contain every part of the object, with nothing clipped on any side. For text, put the top edge just above the ascenders of the first line (including superscripts such as "(1)" or footnote markers), the bottom edge just below the descenders of the last line, the left edge just before the first glyph (including bullets), and the right edge at or beyond the right end of the longest line in the whole block, not just the first line, including final punctuation and closing parentheses. For figures, define the box from the outermost ink that belongs to the figure on each of the four sides, not from its main shape: text labels, legends, annotations and callouts placed outside the main drawing are part of the figure. Locate the extreme point on each side first, then place the edge just beyond it.
- When a block has a column of labels on the left side (a label/value layout), the left edge must include the whole label column. Never cut a label.
- The right edge of a text_block is the right end of its longest line, taken over the whole block including the last line, plus a margin of 3-5 units. Never place an edge on a letter.
- Then tightness: edges lie on the object's own boundaries, never on adjacent content, with a margin of at most 1-3 units.
- No overlap: boxes of different objects must not overlap, unless one is fully contained in the other. If two objects are so close that completeness would make them overlap, place the shared edge in the middle of the gap.
- Before answering, check that no two sibling boxes overlap, that no text_block box contains or crosses a table or figure box, and that every visible block of body text is covered by exactly one object.

Types

Main content
- section_header: a heading that starts with a section number or identifier (e.g. "3.11.2", "1.14.3", "Chapter 3", "Part A", "A.1"), merged with its title in a single object, or the main title of the whole document. It is located in the body of the page, never in the top or bottom margin strip. Decisive test: if the line has no section number or identifier, it is NOT a section_header, however prominent it looks. A bold, enlarged or isolated line without a number (a label, a field name, an entry name, a short title such as "Overview") belongs to the surrounding text_block.
- text_block: a contiguous run of body text: paragraphs, bulleted or numbered lists, note or warning boxes in the main text flow. Merge into a single text_block everything that is consecutive body text at the same indentation level, including an introductory sentence and the list that follows it, and consecutive paragraphs separated only by normal spacing. Start a new text_block only when a section_header, table, figure, caption or note interrupts the text, or at a column break. A short unnumbered bold label (e.g. "TIM3", "TIM14") is part of the text_block of the paragraph that follows it, not a separate object and never left uncovered: the top edge of that text_block must start at the label, not at the first line of the paragraph. Every such label must be inside a box. Every visible line of body text must belong to exactly one text_block: never leave body text uncovered.
- A text_block is one rectangle and must never contain a table or a figure. If a table or figure interrupts a run of text, return separate text_blocks: one ending just above it and one starting just below it. Never draw a single text_block around a group that includes a table or figure.
- Text placed beside a table or figure (to its left or right) belongs to a separate text_block, not to the table or figure.
- table: the table body only (rows and columns, including its header row). It excludes its caption and its notes. It includes the row labels or column labels that sit directly against its grid on the same row or column (labels aligned with the rows or columns of the grid). Short labels placed next to its cells, outside the grid, are part of the table too, not separate objects.
- figure: a diagram, flowchart, schematic, chart, graph, illustration, mechanical drawing or image. It excludes its caption and its notes. It includes all embedded labels, annotations, legends, callouts, arrows, connectors and embedded text that are part of the figure. A figure must be a real diagram, chart, schematic, image or drawing: a box or frame containing only a word or short phrase, placed beside a table or aligned with its cells, is a label of that table, not a figure.

Captions
- table_caption: the complete caption of a table, directly above or below it (e.g. "Table 58. SPI characteristics(1)").
- figure_caption: the complete caption of a figure, directly above or below it (e.g. "Figure 12. Block diagram").
- A caption may span multiple consecutive lines.
- Return a single caption object covering all caption lines.
- Do not include table borders or the figure in the caption bounding box.

Notes
Notes are small-print lines, usually in a smaller font than the body text, often numbered ("1.", "2.", "(1)") or starting with "Note:" or "*".
- table_note: notes that belong to a table, placed directly below it (they explain the markers such as (1), (2) in the table cells or in its caption). Return one table_note per contiguous group of notes of the same table.
- figure_note: notes that belong to a figure, placed directly below or beside it. Return one figure_note per contiguous group of notes of the same figure.
- page_footnote: notes at the bottom of the page, above the footer strip, that refer to markers in the body text and are not attached to any table or figure. Return one page_footnote per contiguous group.
- To choose between table_note, figure_note and page_footnote: look at what is immediately above the small-print lines. If it is a table, use table_note. If it is a figure, use figure_note. Otherwise use page_footnote.
- Small-print text directly under a table or figure is never a text_block.

Never return
- Running headers and footers: any text inside the top or bottom margin strip of the page (roughly the top 8% and bottom 8%): chapter or document title, page number, company name, logo, date, link, version. Decide by position, not by content: you only see one page, so do not wait to see repetition. When uncertain, classify text near the boundary as running header/footer rather than section_header.
- Entries of listing pages (table of contents, list of figures, list of tables, index), i.e. lines with dot leaders, page numbers or index references. On such pages return only the page title as section_header if it appears in the main body area of the page, below the top margin strip.
- A region that contains other returned regions. Return the smaller regions only.
- The same region twice: every region has exactly one type.

Apart from printed_page, do not transcribe any text.
"""



def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for rendering PDF pages to PNG and exporting JSON artifacts.

    Defines required input/output paths and an optional 1-based inclusive page
    range before delegating argument parsing and help/error handling to
    ``argparse.ArgumentParser``.

    Returns:
        An ``argparse.Namespace`` containing the parsed CLI options:
            - ``pdf`` (str): Path to the input PDF file.
            - ``output`` (str): Destination directory for rendered PNGs, JSON,
              and exported artifacts.
            - ``range`` (list[int] | None): Optional 1-based inclusive page
              bounds (``[start]`` or ``[start, end]``), or ``None`` to process
              all pages.

    Raises:
        SystemExit: Raised by ``argparse`` when ``--help`` / ``-h`` is passed,
            required flags are missing, or argument types/values are invalid.
    """
    parser = argparse.ArgumentParser(
        description="Render PDF pages to PNG and export their artifacts as JSON."
    )
    parser.add_argument("--pdf", required=True, help="Full path of the input PDF file.")
    parser.add_argument(
        "--output",
        required=True,
        help="Destination folder where the resulting JSON, PNG, and artifacts will be saved.",
    )
    parser.add_argument(
        "--range",
        nargs="+",
        type=int,
        metavar="PAGE",
        default=None,
        help=(
            "Physical page range (1-based, inclusive): use --range START END, "
            "or --range START to process from START through the final page."
        ),
    )
    return parser.parse_args()


#SECTION_NAME_PATTERN = re.compile(
#    r"^(?:appendix(?=\s|$|:|\)|\]|–|—|-)"
#    r"|[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*(?=\s|$|:|\)|\]|–|—|-))",
#    re.IGNORECASE,
#)

#def strip_whitespaces_at_beginning(text: str) -> str:
#    return text.lstrip()

#def is_valid_section_name(text: Any) -> bool:
#    if not isinstance(text, str):
#        return False
#    return SECTION_NAME_PATTERN.match(strip_whitespaces_at_beginning(text)) is not None



def open_pdf_document(pdf_path: Path) -> tuple[pymupdf.Document, int]:
    """Open a PDF file with PyMuPDF and return the document handle and page count.

    Note:
        The caller owns the returned ``pymupdf.Document`` instance and is
        responsible for closing it (for example via a ``with`` block or
        ``doc.close()``) once page rendering completes.

    Args:
        pdf_path: Path to the target PDF file on disk.

    Returns:
        A tuple ``(doc, page_count)`` where ``doc`` is the open
        ``pymupdf.Document`` instance and ``page_count`` is the total number of
        physical pages (1-based count, equal to ``len(doc)``).

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        pymupdf.FileDataError: If the file is not a valid or supported PDF.
        OSError: If opening the file fails due to I/O or permission errors.
    """
    # Open the PDF document; caller manages closing the returned handle.
    doc = pymupdf.open(pdf_path)
    # len(doc) matches the total count of physical pages in 1-based numbering.
    return doc, len(doc)


def extract_page_png_bytes(
    doc: pymupdf.Document, 
    page_number_1based: int
    ) -> bytes:
    """Render a single physical PDF page to in-memory PNG bytes.

    Uses a 1-based page index and an already open ``pymupdf.Document`` handle so
    callers control document lifecycle and avoid repeated file I/O when
    processing multiple pages.

    Args:
        doc: Open PyMuPDF document instance containing the target page.
        page_number_1based: Target physical page number using 1-based indexing
            (must be within ``1`` and ``len(doc)`` inclusive).

    Returns:
        Raw PNG-encoded ``bytes`` representing the rendered page.

    Raises:
        IndexError: If ``page_number_1based`` falls outside the valid page
            range of ``doc``.
        RuntimeError: If PyMuPDF fails to render the page pixmap or encode PNG.
    """
    # Convert 1-based caller index to PyMuPDF's 0-based page sequence.    
    page = doc[page_number_1based - 1]
    return page.get_pixmap(dpi=RENDER_DPI).tobytes("png")


def save_png_bytes(
    out_path: Path, 
    png_bytes: bytes
    ) -> Path:
    """Persist PNG byte data to disk under a freshly recreated parent directory.

    Warning:
        If ``out_path.parent`` already exists, the entire directory tree and all
        existing files within it are permanently removed before recreation. Do
        not invoke this inside a per-page loop targeting a shared output folder,
        or pass critical/project/working directories as ``out_path.parent``.

    Args:
        out_path: Target file path for the PNG image. Its parent directory will
            be cleared and recreated if present.
        png_bytes: Raw PNG-encoded image bytes to write to ``out_path``.

    Returns:
        The resolved ``out_path`` pointing to the written PNG file.

    Raises:
        OSError: If directory removal, creation, or file writing fails (e.g.,
            permission errors, invalid path, or locked files).
    """
    parent_dir = out_path.parent
    if parent_dir.exists():
        shutil.rmtree(parent_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)
    return out_path


def save_pdf_page(
    pdf_doc: fitz.Document,
    page_number_1based: int,
    output_dir: Path,
    pdf_stem: str,
) -> Path:
    """Extract and save a single physical PDF page into its dedicated output folder.

    Creates a per-page subdirectory under ``<output_dir>/Pages/`` named
    ``<pdf_stem>_page_<NNNN>`` and writes a standalone single-page PDF file
    inside it.

    Args:
        pdf_doc: Open PyMuPDF document handle containing the target page.
        page_number_1based: 1-based physical page number to extract (must lie
            within ``1`` and ``len(pdf_doc)`` inclusive).
        output_dir: Root output directory for generated artifacts.
        pdf_stem: Base filename stem (without extension) of the source PDF.

    Returns:
        The resolved ``Path`` to the saved single-page PDF file.

    Raises:
        IndexError: If ``page_number_1based`` is outside ``1..len(pdf_doc)``.
        RuntimeError: If PyMuPDF fails while inserting or saving the page.
        OSError: If creating the output directory or writing the PDF file fails.
    """
    # PyMuPDF uses 0-based page indices internally.
    zero_based_index = page_number_1based - 1
    page_folder_name = f"{pdf_stem}_page_{page_number_1based:04d}"
    page_path = (output_dir / "Pages" / page_folder_name).resolve()

    if page_path == Path(page_path.anchor):
        raise ValueError(f"Refusing to delete root directory: {page_path}")

    if page_path.exists():
        shutil.rmtree(page_path)

    page_path.mkdir(parents=True, exist_ok=True)

    out_pdf_path = page_path / f"{page_folder_name}.pdf"

    with fitz.open() as single_page_doc:
        single_page_doc.insert_pdf(
            pdf_doc,
            from_page=zero_based_index,
            to_page=zero_based_index,
        )
        single_page_doc.save(out_pdf_path)

    return out_pdf_path


def validate_inputs(
    pdf_raw: str,
    output_raw: str,
    range_values: list[int] | None,
) -> tuple[Path, Path, pymupdf.Document, tuple[int, int] | None, int]:
    """Validate CLI inputs, open the source PDF, and ensure the output folder exists.

    Resolves the input PDF and output directory paths, opens the PDF document to
    determine its total page count, validates any optional 1-based inclusive
    page range (``[start]`` or ``[start, end]``), and creates the output
    directory tree. If validation or directory creation fails after opening the
    PDF, the document handle is closed before re-raising the exception.

    Args:
        pdf_raw: Raw input PDF path string (supports ``~`` user expansion).
        output_raw: Raw output directory path string (supports ``~`` expansion).
        range_values: Optional list of one or two 1-based physical page numbers
            representing ``[start]`` (open-ended up to ``total_pages``) or
            ``[start, end]`` inclusive, or ``None`` to process all pages.

    Returns:
        A 5-tuple ``(pdf_path, output_path, pdf_doc, validated_range, total_pages)``
        where:
            - ``pdf_path`` (Path): Resolved path to the input PDF file.
            - ``output_path`` (Path): Resolved path to the created output directory.
            - ``pdf_doc`` (pymupdf.Document): Open document handle owned by the
              caller, which must be closed when no longer needed.
            - ``validated_range`` (tuple[int, int] | None): Normalized inclusive
              ``(start_page, end_page)`` tuple, or ``None`` if no range was
              specified.
            - ``total_pages`` (int): Total number of physical pages in the PDF.

    Raises:
        FileNotFoundError: If ``pdf_raw`` does not exist.
        pymupdf.FileDataError: If the target file is not a valid or supported PDF.
        ValueError: If ``range_values`` has an invalid length or out-of-bounds
            or inverted page numbers.
        OSError: If opening the PDF or creating ``output_path`` fails due to I/O
            or permission errors.
    """
    pdf_path = Path(pdf_raw).expanduser().resolve()
    pdf_doc, total_pages = open_pdf_document(pdf_path)

    try:
        validated_range: tuple[int, int] | None = None
        if range_values is not None:
            if len(range_values) not in (1, 2):
                raise ValueError("--range requires one or two integers: start [end] (e.g. --range 2 6).")
            start_page = range_values[0]
            end_page = range_values[1] if len(range_values) == 2 else total_pages
            if start_page < 1:
                raise ValueError(f"The start page (min={start_page}) must be greater than or equal to 1.")
            if start_page > total_pages:
                raise ValueError(
                    f"The start page (min={start_page}) exceeds the total number of pages in the PDF ({total_pages})."
                )
            if start_page > end_page:
                raise ValueError(f"Invalid range: min ({start_page}) cannot be greater than max ({end_page}).")
            if end_page > total_pages:
                raise ValueError(
                    f"The end page (max={end_page}) exceeds the total number of pages in the PDF ({total_pages})."
                )
            validated_range = (start_page, end_page)

        output_path = Path(output_raw).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pdf_doc.close()
        raise

    return pdf_path, output_path, pdf_doc, validated_range, total_pages


def init_llm_client() -> tuple[Any, str]:
    """Initialize the LLM client for the configured provider and return it with the model name.

    Reads the module-level ``LLM_PROVIDER`` setting, instantiates the
    corresponding SDK client, and returns both the client instance and the
    configured model identifier for subsequent page-layout requests.

    Returns:
        A tuple ``(llm_client, model_name)`` where ``llm_client`` is an
        ``openai.OpenAI`` or ``google.genai.Client`` instance and ``model_name``
        is the configured model identifier string.

    Raises:
        ValueError: If ``LLM_PROVIDER`` is not a supported provider name.
    """
    if LLM_PROVIDER == "qwen":
        llm_client = OpenAI(
            base_url=QWEN_BASE_URL,
            api_key="lm-studio",
            timeout=600.0,
            http_client=httpx.Client(trust_env=False, timeout=600.0),
        )
        return llm_client, QWEN_MODEL_NAME

    if LLM_PROVIDER == "gemini":
        llm_client = genai.Client(
            api_key=GEMINI_API_KEY
        )
        return llm_client, GEMINI_MODEL_NAME

    if LLM_PROVIDER == "nemotron":
        llm_client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=NVIDIA_API_KEY
        )
        return llm_client, NVIDIA_MODEL_NAME

    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")


def call_gemini_llm(
    client: genai.Client,
    image_path: Path,
    model_name: str,
) -> str:
    """Send a rendered page PNG to a Gemini vision model for layout detection.

    Reads ``image_path`` as raw PNG bytes and requests structured JSON output
    using ``PROMPT`` at zero temperature. If Gemini stops with a ``RECITATION``
    finish reason, automatically retries once with a stricter JSON-only
    instruction.

    Args:
        client: Initialized ``google.genai.Client`` instance.
        image_path: Path to the rendered PNG image of the PDF page.
        model_name: Identifier of the Gemini model to invoke (e.g.,
            ``"gemini-3.5-flash-lite"``).

    Returns:
        The stripped JSON response string returned by the Gemini model.

    Raises:
        RuntimeError: If ``client`` is ``None`` or Gemini returns empty text.
        FileNotFoundError: If ``image_path`` does not exist.
        OSError: If reading ``image_path`` from disk fails.
        google.genai.errors.APIError: If the Gemini API request fails.
    """
    if client is None:
        raise RuntimeError(
            "The Gemini client is not configured."
        )

    image_bytes = image_path.read_bytes()

    response = client.models.generate_content(
        model=model_name,
        contents=[
            PROMPT,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png",
            ),
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=LAYOUT_SCHEMA,
        ),
    )

    # Check for RECITATION:
    # Retry with a stricter JSON-only prompt when Gemini blocks the response with RECITATION to avoid document reproduction and obtain structured output.
    if (
        response.candidates
        and response.candidates[0].finish_reason
        and "RECITATION"
            in str(response.candidates[0].finish_reason)
    ):

        logger.warning(
            "Gemini RECITATION detected. Retrying with stricter prompt."
        )

        response = client.models.generate_content(
            model=model_name,
            contents=[
                PROMPT
                + "\n\nReturn JSON only. No markdown. No prose.",
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png",
                ),
            ],
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=LAYOUT_SCHEMA,
            ),
        )

    if response.text is None:
        logger.error("Gemini response: %s", response)
        raise RuntimeError("Gemini returned empty text")

    return response.text.strip()


def call_nemotron_llm(
    client: genai.Client,
    image_path: Path,
    model_name: str,
) -> str:
    """Send a rendered page PNG to a Nemotron vision model for layout detection.

    Reads ``image_path`` as raw PNG bytes and requests structured JSON output
    using ``PROMPT`` at zero temperature. If Nemotron stops with a ``RECITATION``
    finish reason, automatically retries once with a stricter JSON-only
    instruction.

    Args:
        client: Initialized ``google.genai.Client`` instance.
        image_path: Path to the rendered PNG image of the PDF page.
        model_name: Identifier of the Nemotron model to invoke

    Returns:
        The stripped JSON response string returned by the Nemotron model.

    Raises:
        RuntimeError: If ``client`` is ``None`` or Nemotron returns empty text.
        FileNotFoundError: If ``image_path`` does not exist.
        OSError: If reading ``image_path`` from disk fails.
        google.genai.errors.APIError: If the Nemotron API request fails.
    """
    if client is None:
        raise RuntimeError(
            "The Nemotron client is not configured."
        )

    import base64

    image_b64 = base64.b64encode(
        image_path.read_bytes()
    ).decode("utf-8")

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        },
                    },
                ],
            }
        ],
        temperature=0.0,
    )

    if response.choices[0].message.content is None:
        logger.error("Nemotron response: %s", response)
        raise RuntimeError("Nemotron returned empty text")

    return response.choices[0].message.content.strip()


def call_qwen_llm(
        client: OpenAI,
        image_path: Path, 
        model_name: str) -> str:
    """Send a rendered page PNG to a Qwen vision-language endpoint for layout detection.

    Encodes the image at ``image_path`` as a base64 data URL and submits a chat
    completion request through ``client`` with ``PROMPT`` as the system
    instruction and thinking output disabled. Any residual ``<think>...</think>``
    tags or Markdown JSON code fences are stripped before returning the raw JSON
    string.

    Args:
        client: Initialized OpenAI-compatible ``OpenAI`` client instance.
        image_path: Path to the rendered PNG image of the PDF page.
        model_name: Identifier of the Qwen model deployed on the target server
            (e.g., ``"qwen/qwen3.5-9b"``).

    Returns:
        The cleaned JSON response string returned by the model.

    Raises:
        RuntimeError: If ``client`` is ``None``.
        FileNotFoundError: If ``image_path`` does not exist.
        OSError: If reading ``image_path`` from disk fails.
        openai.OpenAIError: If the API request to the Qwen server fails or
            times out.
    """
    if client is None:
        raise RuntimeError("The Qwen client is not configured.")
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this PDF page image. /no_think"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
                ],
            },
        ],
        temperature=0.1,
        max_tokens=16384,
        response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "pdf_page_layout",
                        "schema": LAYOUT_SCHEMA,
                        "strict": True,
                    },
                },
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=False,
    )
    first_choice, *_ = response.choices
    raw_content = first_choice.message.content or ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    # Rimuove eventuali blocchi markdown ```json ... ```
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


async def call_llm(
        client: Any,
        image_path: Path, 
        model_name: str) -> str:
    """Asynchronously dispatch a page-layout detection request to the active LLM provider.

    Routes the request to ``call_qwen_llm`` or ``call_gemini_llm`` according to
    the module-level ``LLM_PROVIDER`` setting, running the synchronous SDK call
    in a background worker thread via ``asyncio.to_thread``.

    Args:
        client: Initialized LLM client instance matching ``LLM_PROVIDER``.
        image_path: Path to the rendered PNG image of the PDF page.
        model_name: Model identifier string to pass to the provider backend.

    Returns:
        The raw JSON string returned by the underlying provider call.

    Raises:
        ValueError: If ``LLM_PROVIDER`` is not a supported provider name.
        RuntimeError: If ``client`` is ``None`` or the provider returns empty output.
        OSError: If reading ``image_path`` fails.
    """
    if LLM_PROVIDER == "qwen":
        return await asyncio.to_thread(
            call_qwen_llm, 
            client,
            image_path, 
            model_name
        )
    if LLM_PROVIDER == "gemini":
        for attempt in range(1, MAX_CONNECTION_ATTEMPTS + 1):
            try:
                return await asyncio.to_thread(
                    call_gemini_llm,
                    client,
                    image_path,
                    model_name,
                )
            except genai_errors.APIError as exc:
                msg = str(exc).upper()
                busy = (
                    getattr(exc, "code", None) in (429, 500, 503, 504)
                    or "UNAVAILABLE" in msg
                    or "OVERLOADED" in msg
                )
                if not busy or attempt == MAX_CONNECTION_ATTEMPTS:
                    raise
                logger.warning(
                    "Gemini UNAVAILABLE/busy (%s). Attempt %d/%d, retrying in %d secs...",
                    getattr(exc, "code", "?"),
                    attempt,
                    MAX_CONNECTION_ATTEMPTS,
                    RETRY_DELAY_SECONDS
                )
                await asyncio.sleep(RETRY_DELAY_SECONDS)
    if LLM_PROVIDER == "nemotron":
        for attempt in range(1, MAX_CONNECTION_ATTEMPTS + 1):
            try:
                return await asyncio.to_thread(
                    call_nemotron_llm,
                    client,
                    image_path,
                    model_name,
                )
            except genai_errors.APIError as exc:
                msg = str(exc).upper()
                busy = (
                    getattr(exc, "code", None) in (429, 500, 503, 504)
                    or "UNAVAILABLE" in msg
                    or "OVERLOADED" in msg
                )
                if not busy or attempt == MAX_CONNECTION_ATTEMPTS:
                    raise
                logger.warning(
                    "Nemotron UNAVAILABLE/busy (%s). Attempt %d/%d, retrying in %d secs...",
                    getattr(exc, "code", "?"),
                    attempt,
                    MAX_CONNECTION_ATTEMPTS,
                    RETRY_DELAY_SECONDS
                )
                await asyncio.sleep(RETRY_DELAY_SECONDS)

    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")


def save_layout_artifacts(
    page_png: Path,
    layout_json: dict,
) -> Path:
    """Crop and save PNG image artifacts and a debug overlay PNG for layout objects.

    Reads normalized bounding boxes in ``[top, left, bottom, right]`` format
    (range ``0..1000``) from ``layout_json["objects"]``, converts them to pixel
    coordinates on ``page_png``, saves each valid crop under
    ``<page_dir>/artifacts/<category>/``, and writes a copy of the page image
    with bounding boxes and labels drawn at ``<page_dir>/<stem>_debug.png``.
    Objects with unsupported types or degenerate bounding boxes are skipped with
    a warning.

    Args:
        page_png: Path to the rendered full-page PNG image.
        layout_json: Parsed LLM layout dictionary containing an ``"objects"``
            list of dicts with ``"type"`` and ``"bbox"`` keys.

    Returns:
        Path to the saved ``<stem>_debug.png`` image.

    Raises:
        FileNotFoundError: If ``page_png`` does not exist.
        OSError: If creating artifact subdirectories or saving PNG files fails.
    """
    image = Image.open(page_png).convert("RGB")
    img_w, img_h = image.size

    debug_image = image.copy()
    draw = ImageDraw.Draw(debug_image)
    font = ImageFont.load_default()

    type_colors = {
        "section_header": "#E63946",
        "text_block": "#2A9D8F",
        "table": "#1D3557",
        "figure": "#F4A261",
        "table_caption": "#457B9D",
        "figure_caption": "#E9C46A",
        "table_note": "#6D597A",
        "figure_note": "#B56576",
        "page_footnote": "#8D99AE",
    }

    page_dir = page_png.parent
    artifacts_dir = page_dir / "artifacts"

    object_to_folder = {
        "table": "tables", "figure": "figures",
        "section_header": "section_headers", "text_block": "text_blocks",
        "table_caption": "table_captions", "figure_caption": "figure_captions",
        "table_note": "table_notes", "figure_note": "figure_notes",
        "page_footnote": "page_footnotes",
    }

    for folder in object_to_folder.values():
        (artifacts_dir / folder).mkdir(
            parents=True,
            exist_ok=True,
        )

    counters = {obj_type: 0 for obj_type in object_to_folder}

    for obj in layout_json.get("objects", []):

        obj_type = obj.get("type")

        if obj_type not in object_to_folder:
            logger.warning("Unknown object type skipped: %s", obj_type)
            continue

        bbox = obj.get("bbox")

        if not bbox or len(bbox) != 4:
            logger.warning("Invalid bbox: %s", bbox)
            continue

        top, left, bottom, right = bbox

        px_left = max(0, int(left * img_w / 1000))
        px_top = max(0, int(top * img_h / 1000))
        px_right = min(img_w, int(right * img_w / 1000))
        px_bottom = min(img_h, int(bottom * img_h / 1000))

        if px_right <= px_left:
            logger.warning("Invalid bbox width: %s", bbox)
            continue

        if px_bottom <= px_top:
            logger.warning("Invalid bbox height: %s", bbox)
            continue

        crop = image.crop((px_left, px_top, px_right, px_bottom))

        counters[obj_type] += 1

        filename = (
            f"{page_png.stem}_"
            f"{obj_type}_"
            f"{counters[obj_type]:03d}.png"
        )

        output_path = (
            artifacts_dir
            / object_to_folder[obj_type]
            / filename
        )

        crop.save(output_path)

        color = type_colors.get(obj_type, "#FF0000")
        draw.rectangle(
            [(px_left, px_top), (px_right, px_bottom)],
            outline=color,
            width=3,
        )
        obj_id = obj.get("id", f"{counters[obj_type]:03d}")
        label = f"{obj_id}: {obj_type}"
        text_bbox = draw.textbbox((px_left, px_top), label, font=font)
        label_y = max(0, px_top - (text_bbox[3] - text_bbox[1]) - 4)
        bg_box = draw.textbbox((px_left, label_y), label, font=font)
        draw.rectangle(
            [bg_box[0] - 2, bg_box[1] - 1, bg_box[2] + 2, bg_box[3] + 1],
            fill=color,
        )
        draw.text((px_left, label_y), label, fill="white", font=font)

        # Add "url" (relative to the page JSON folder) right after "type"
        url = output_path.relative_to(page_dir).as_posix()
        items = [(k, v) for k, v in obj.items() if k != "url"]
        obj.clear()
        for k, v in items:
            obj[k] = v
            if k == "type":
                obj["url"] = url

        logger.info(
            "OBJECT %-15s %-22s saved as %s",
            obj_type,
            bbox,
            output_path.name,
        )

    debug_png_path = page_dir / f"{page_png.stem}_debug.png"
    debug_image.save(debug_png_path)
    logger.info("Saved debug PNG to %s", debug_png_path)
    return debug_png_path


def main() -> int:
    """Run the CLI pipeline to render PDF pages, detect layout objects, and export artifacts.

    Parses command-line arguments, validates input paths and optional page ranges,
    configures console and file logging, initializes the configured LLM client,
    and processes each selected physical page sequentially via ``asyncio.run``:
    extracts a single-page PDF and PNG render, queries the LLM for layout
    bounding boxes, crops detected layout objects into image artifacts, and
    writes per-page JSON results.

    Returns:
        Exit status code: ``0`` if conversion completes without unhandled errors,
        or ``1`` if an exception occurs during validation, rendering, LLM calls,
        or artifact export.

    Raises:
        SystemExit: Raised by ``parse_args`` when ``--help`` / ``-h`` is passed
            or CLI arguments fail parsing.
    """
    args = parse_args()
    log_file: Path | None = None
    pdf_doc = None

    try:
        pdf_path, output_path, pdf_doc, pages_range, total_pages = validate_inputs(
            pdf_raw=args.pdf,
            output_raw=args.output,
            range_values=args.range,
        )

        script_stem = Path(__file__).stem
        log_file = output_path / f"{script_stem}.log"
        log_mode = "w" if pages_range is None else "a"
        logging.basicConfig(
            level=logging.WARNING,
            format="%(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_file, mode=log_mode, encoding="utf-8"),
            ],
            force=True,
        )
        logger.setLevel(logging.INFO)

        range_label = (
            f"{pages_range[0]} - {pages_range[1]}" if pages_range is not None else "all"
        )
        logger.info("")
        logger.info("PDF file: %s", pdf_path)
        logger.info("Pages: %d", total_pages)
        logger.info("Range: %s", range_label)

        client, model_name = init_llm_client()
        logger.info("LLM provider: %s (%s)", LLM_PROVIDER, model_name)

        pages_dir = output_path / "Pages"
        pages_dir.mkdir(parents=True, exist_ok=True)

        start_page, end_page = pages_range or (1, total_pages)

        async def process_pages() -> None:
            for page_index in range(start_page, end_page + 1):
                logger.info("")
                logger.info("Processing physical page %d/%d...", page_index, total_pages)

                # Save the single-page PDF and PNG render for the current page. Call this function always before save_png_bytes()
                pdf_page_path = save_pdf_page(
                    pdf_doc=pdf_doc,
                    page_number_1based=page_index,
                    output_dir=output_path,
                    pdf_stem=pdf_path.stem,
                )
                page_dir = pdf_page_path.parent
                image_path = page_dir / f"{pdf_page_path.stem}.png"

                png_bytes = extract_page_png_bytes(pdf_doc, page_index)
                save_png_bytes(image_path, png_bytes)
                logger.info("Rendered page PNG to %s", image_path)

                llm_response = await call_llm(client, image_path, model_name)
                llm_json_path = page_dir / f"{pdf_page_path.stem}_layout_llm.json"

                try:
                    parsed_response = json.loads(llm_response)
                except json.JSONDecodeError as exc:
                    logger.error(
                        "Raw LLM response for page %d:\n%s",
                        page_index,
                        llm_response,
                    )
                    raise ValueError(
                        f"LLM returned invalid JSON for physical page {page_index}: {exc}"
                    ) from exc

                parsed_response["objects"] = [
                    {"id": f"OBJ_{i:04d}", **{k: v for k, v in obj.items() if k != "id"}}
                    for i, obj in enumerate(parsed_response.get("objects", []), start=1)
                    if isinstance(obj, dict)
                ]

                save_layout_artifacts(image_path, parsed_response)

                printed = parsed_response.pop("printed_page", None)
                printed = (str(printed).strip() or None) if printed is not None else None
                rest = {k: v for k, v in parsed_response.items() if k != "type"}
                page_json = {
                    "type": "page",
                    "physical_page": page_index,
                    "printed_page": printed,
                    **rest,
                }

                llm_json_path.write_text(
                    json.dumps(page_json, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info("Saved page JSON to %s", llm_json_path)

                if LLM_PROVIDER == "gemini" and page_index < end_page:
                    logger.info("Waiting %d secs before next request to LLM...", NEXT_PAGE_DELAY_SECONDS)
                    await asyncio.sleep(NEXT_PAGE_DELAY_SECONDS)

        asyncio.run(process_pages())


    except Exception as exc:
        logger.error("Error during conversion with LLM: %s", exc)
        if log_file is not None:
            logger.info("See %s.", log_file)
        return 1
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    logger.info("")
    logger.info("Conversion completed SUCCESSFULLY.")
    logger.info("See %s.", log_file)
    logger.info("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
