"""PDF Page Hierarchy Reconstruction Pipeline.

Contract
--------
Purpose:
    Consume the output of ``pdf2objects.py``. For every page folder under
    ``<output>/Pages/``, send to a multimodal Google Gemini model the rendered
    page PNG together with ALL the artifact PNGs cropped from that page, and ask
    the model to organise the already-detected objects into a hierarchical JSON
    (sections > text blocks / tables / figures > captions / notes / footnotes).
    The model response is validated and normalised against the objects that
    were actually provided, then persisted next to the page.

CLI Interface:
    --output <dir>     Required root directory previously used with
                       ``pdf2objects.py`` (it must contain a ``Pages`` folder).
    --range <p> [<q>]  Optional 1-based inclusive PHYSICAL page bounds
                       (``START`` through last page, or ``START END``).
                       Pages are matched on the ``physical_page`` field stored
                       in each ``*_layout_llm.json``.

Input Layout (produced by pdf2objects.py):
    <output>/Pages/<pdf_stem>_page_<NNNN>/
        <pdf_stem>_page_<NNNN>.png              Full page image.
        <pdf_stem>_page_<NNNN>_layout_llm.json  Flat object list (id, type, url, bbox).
        <pdf_stem>_page_<NNNN>_debug.png        Ignored (debug overlay only).
        artifacts/<category>/<...>.png          One PNG per object (url is relative
                                                to the page folder).

Output Layout:
    <output>/layout2hierarchy.log               Execution log (overwritten when
                                                ``--range`` is omitted, appended
                                                otherwise).
    <output>/Pages/<pdf_stem>_page_<NNNN>/
        <pdf_stem>_page_<NNNN>_layout_llm_hierarchy.json   Hierarchical page JSON
                                                    (same name as the layout JSON + ``_hierarchy``).

Invariants & Side Effects:
    - Only the ``*_layout_llm_hierarchy.json`` file is written; no input file is modified.
    - ``id``, ``type`` and ``url`` of every object are always taken from the
      ``*_layout_llm.json`` (ground truth), never from the model.
    - Every provided object appears exactly once in the output tree. If the model
      omits, duplicates or invents objects, the request is retried up to
      ``MAX_VALIDATION_ATTEMPTS`` times; if issues persist, the tree is repaired
      (duplicates/unknown ids dropped, missing objects appended at root level) and
      a warning is logged.
    - Every ``section_header`` carries an integer ``level`` >= 1 estimated by the
      model (1 = highest level on the page); a nested header must have a level
      greater than its parent's. ``level`` is absent for all other object types.
    - A 3-second delay (``NEXT_PAGE_DELAY_SECONDS``) is enforced between
      consecutive Gemini requests to respect free-tier rate limits.

Exit Codes:
    0  All requested pages were processed successfully.
    1  Input validation, LLM communication, JSON parsing or filesystem I/O failed.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)


"""
Globals
"""
# Prefer the environment variable; never commit a real key in the source code.
GEMINI_API_KEY = ""
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"
RETRY_DELAY_SECONDS = 4  # Delay between retries for Gemini UNAVAILABLE/busy responses.
NEXT_PAGE_DELAY_SECONDS = 3  # Delay between consecutive page requests (free-tier rate limits).
MAX_CONNECTION_ATTEMPTS = 15  # Maximum attempts for transient Gemini errors (429/5xx).
MAX_VALIDATION_ATTEMPTS = 3  # Maximum LLM attempts when the returned tree is inconsistent.

LAYOUT_JSON_SUFFIX = "_layout_llm.json"
HIERARCHY_JSON_SUFFIX = "_hierarchy.json"  # appended to the layout JSON stem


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

# Types that must be attached to a specific kind of parent.
REQUIRED_PARENT = {
    "table_caption": "table",
    "table_note": "table",
    "figure_caption": "figure",
    "figure_note": "figure",
}

# Which child types each parent type may contain (section_header: anything).
ALLOWED_CHILDREN = {
    "section_header": set(OBJECT_TYPES),
    "text_block": {"page_footnote"},
    "table": {"table_caption", "table_note"},
    "figure": {"figure_caption", "figure_note"},
}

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
                "url": {
                    "type": ["string", "null"]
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
- Every section_header MUST have an integer "level" >= 1. If the level is uncertain, give your best estimate: never use null for a section_header.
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
      "level": "integer >= 1 for section_header, null for every other type",
      "text": "string|null",
      "url": "string|null",
      "caption": {
        "id": "string",
        "type": "table_caption | figure_caption",
        "url": "string|null",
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
- Every section_header has an integer level >= 1.
- Parent-child section relationships are consistent with inferred levels.
- Output conforms to the schema.
- Output is valid JSON.
"""

# Appended after PROMPT to describe how the inputs are laid out in the request.
INPUT_DESCRIPTION = """
Input description:

- First comes the FULL PAGE IMAGE.
- Then comes the OBJECT LIST: a JSON array with the id, type and url of every provided object, in reading order.
- Then come the ARTIFACT IMAGES, one per object, each one preceded by a line with its id, type and url.
- A table_caption or figure_caption must be placed in the "caption" field of its table or figure (not in "children").
- table_note, figure_note and page_footnote objects must be placed in "children" of their parent.
- Copy id, type and url of every object exactly as provided in the OBJECT LIST.
"""


@dataclass
class PageJob:
    """Everything needed to process one page folder."""

    page_dir: Path
    stem: str
    page_png: Path
    layout_path: Path
    layout: dict[str, Any]

    @property
    def physical_page(self) -> int | None:
        value = self.layout.get("physical_page")
        return value if isinstance(value, int) else None

    @property
    def hierarchy_path(self) -> Path:
        return self.layout_path.with_name(self.layout_path.stem + HIERARCHY_JSON_SUFFIX)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments.

    Returns:
        Namespace with ``output`` (str) and ``range`` (list[int] | None).
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build the hierarchical JSON of each page generated by pdf2objects.py "
            "by sending the page image and all its artifacts to Gemini."
        )
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Root folder used with pdf2objects.py (must contain the 'Pages' folder).",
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


def validate_inputs(
    output_raw: str,
    range_values: list[int] | None,
) -> tuple[Path, tuple[int, int] | None]:
    """Validate the output folder and the optional page range.

    Returns:
        ``(output_path, (start, end) | None)``. ``end`` is ``None``-free: an open
        range is returned as ``(start, sys.maxsize)``.

    Raises:
        FileNotFoundError: If the ``Pages`` folder does not exist.
        ValueError: If the range is malformed.
    """
    output_path = Path(output_raw).expanduser().resolve()
    if not (output_path / "Pages").is_dir():
        raise FileNotFoundError(
            f"'Pages' folder not found in {output_path}. Run pdf2objects.py first."
        )

    validated_range: tuple[int, int] | None = None
    if range_values is not None:
        if len(range_values) not in (1, 2):
            raise ValueError("--range requires one or two integers: start [end] (e.g. --range 2 6).")
        start_page = range_values[0]
        end_page = range_values[1] if len(range_values) == 2 else sys.maxsize
        if start_page < 1:
            raise ValueError(f"The start page ({start_page}) must be greater than or equal to 1.")
        if start_page > end_page:
            raise ValueError(f"Invalid range: start ({start_page}) cannot be greater than end ({end_page}).")
        validated_range = (start_page, end_page)

    return output_path, validated_range


def discover_pages(
    output_path: Path,
    pages_range: tuple[int, int] | None,
) -> list[PageJob]:
    """Find the page folders generated by pdf2objects.py, sorted by physical page.

    A folder is considered only if it contains a ``*_layout_llm.json`` and the
    matching ``<stem>.png``. The ``*_debug.png`` overlay is never used.
    """
    jobs: list[PageJob] = []
    for page_dir in sorted((output_path / "Pages").iterdir()):
        if not page_dir.is_dir():
            continue
        layout_files = sorted(page_dir.glob(f"*{LAYOUT_JSON_SUFFIX}"))
        if not layout_files:
            logger.warning("Skipping %s: no *%s found.", page_dir.name, LAYOUT_JSON_SUFFIX)
            continue

        layout_path = layout_files[0]
        stem = layout_path.name[: -len(LAYOUT_JSON_SUFFIX)]
        page_png = page_dir / f"{stem}.png"
        if not page_png.is_file():
            logger.warning("Skipping %s: page image %s not found.", page_dir.name, page_png.name)
            continue

        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        job = PageJob(page_dir, stem, page_png, layout_path, layout)

        if pages_range is not None:
            page = job.physical_page
            if page is None or not (pages_range[0] <= page <= pages_range[1]):
                continue
        jobs.append(job)

    jobs.sort(key=lambda j: (j.physical_page if j.physical_page is not None else sys.maxsize, j.stem))
    return jobs


def collect_page_objects(job: PageJob) -> list[dict[str, str]]:
    """Return the objects of the page that have an existing artifact image.

    Objects without ``url`` (skipped by pdf2objects.py because of an invalid
    bbox) or whose PNG is missing on disk cannot be sent and are excluded.
    """
    objects: list[dict[str, str]] = []
    for obj in job.layout.get("objects", []):
        if not isinstance(obj, dict):
            continue
        obj_id, obj_type, url = obj.get("id"), obj.get("type"), obj.get("url")
        if not (obj_id and obj_type in OBJECT_TYPES and url):
            logger.warning("%s: object %s excluded (no artifact url).", job.stem, obj_id)
            continue
        if not (job.page_dir / url).is_file():
            logger.warning("%s: object %s excluded (file not found: %s).", job.stem, obj_id, url)
            continue
        objects.append({"id": obj_id, "type": obj_type, "url": url})
    return objects


def build_contents(job: PageJob, objects: list[dict[str, str]]) -> list[Any]:
    """Build the multimodal request: prompt, page image, object list, artifact images."""
    manifest = json.dumps(objects, ensure_ascii=False, indent=2)
    contents: list[Any] = [
        PROMPT + INPUT_DESCRIPTION,
        "FULL PAGE IMAGE:",
        types.Part.from_bytes(data=job.page_png.read_bytes(), mime_type="image/png"),
        "OBJECT LIST (reading order):\n" + manifest,
        "ARTIFACT IMAGES:",
    ]
    for obj in objects:
        contents.append(f"ARTIFACT id={obj['id']} type={obj['type']} url={obj['url']}")
        contents.append(
            types.Part.from_bytes(
                data=(job.page_dir / obj["url"]).read_bytes(),
                mime_type="image/png",
            )
        )
    return contents


def init_llm_client() -> tuple[genai.Client, str]:
    """Create the Gemini client.

    Raises:
        ValueError: If no API key is configured.
    """
    if not GEMINI_API_KEY:
        raise ValueError(
            "Gemini API key missing: set the GEMINI_API_KEY environment variable "
            "(or the GEMINI_API_KEY global)."
        )
    return genai.Client(api_key=GEMINI_API_KEY), GEMINI_MODEL_NAME


def call_gemini_llm(
    client: genai.Client,
    contents: list[Any],
    model_name: str,
) -> str:
    """Send the multimodal request to Gemini and return the JSON text.

    Retries once with a stricter JSON-only instruction when Gemini stops with a
    ``RECITATION`` finish reason.

    Raises:
        RuntimeError: If Gemini returns empty text.
        google.genai.errors.APIError: If the API request fails.
    """
    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_json_schema=PAGE_SCHEMA,
    )
    response = client.models.generate_content(model=model_name, contents=contents, config=config)

    if (
        response.candidates
        and response.candidates[0].finish_reason
        and "RECITATION" in str(response.candidates[0].finish_reason)
    ):
        logger.warning("Gemini RECITATION detected. Retrying with stricter prompt.")
        stricter = [contents[0] + "\n\nReturn JSON only. No markdown. No prose.", *contents[1:]]
        response = client.models.generate_content(model=model_name, contents=stricter, config=config)

    if response.text is None:
        logger.error("Gemini response: %s", response)
        raise RuntimeError("Gemini returned empty text")
    return response.text.strip()


async def call_llm(
    client: genai.Client,
    contents: list[Any],
    model_name: str,
) -> str:
    """Run ``call_gemini_llm`` in a worker thread, retrying on busy/transient errors."""
    for attempt in range(1, MAX_CONNECTION_ATTEMPTS + 1):
        try:
            return await asyncio.to_thread(call_gemini_llm, client, contents, model_name)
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
                RETRY_DELAY_SECONDS,
            )
            await asyncio.sleep(RETRY_DELAY_SECONDS)
    raise RuntimeError("Gemini request failed")  # pragma: no cover


def _text_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _level_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _caption_dict(src: dict[str, str], text: Any) -> dict[str, Any]:
    return {"id": src["id"], "type": src["type"], "url": src["url"], "text": _text_or_none(text)}


def _normalize_nodes(
    nodes: Any,
    known: dict[str, dict[str, str]],
    seen: set[str],
    issues: list[str],
    parent_type: str | None,
    parent_level: int | None = None,
) -> list[dict[str, Any]]:
    """Normalise a list of model nodes against the ground-truth objects.

    Unknown or duplicated nodes are dropped (their valid children are promoted to
    the current level so no object is lost); id/type/url are overwritten with the
    ground truth; ``level`` is kept only for section headers; a caption placed in
    ``children`` is moved to the ``caption`` field.
    """
    result: list[dict[str, Any]] = []
    if not isinstance(nodes, list):
        return result

    for node in nodes:
        if not isinstance(node, dict):
            issues.append(f"non-object node: {node!r}")
            continue

        node_id = node.get("id")
        raw_children = node.get("children")

        if node_id not in known:
            issues.append(f"unknown id {node_id!r}")
            result.extend(_normalize_nodes(raw_children, known, seen, issues, parent_type, parent_level))
            continue
        if node_id in seen:
            issues.append(f"duplicate id {node_id}")
            result.extend(_normalize_nodes(raw_children, known, seen, issues, parent_type, parent_level))
            continue

        seen.add(node_id)
        src = known[node_id]
        obj_type = src["type"]
        out: dict[str, Any] = {"id": node_id, "type": obj_type, "url": src["url"]}
        if obj_type == "section_header":
            level = _level_or_none(node.get("level"))
            if level is None:
                level = (parent_level + 1) if parent_level else 1
                issues.append(f"section_header {node_id} has no valid level (fallback {level})")
            out["level"] = level
        out["text"] = _text_or_none(node.get("text"))

        # Caption field (tables and figures only).
        if obj_type in ("table", "figure"):
            cap_type = f"{obj_type}_caption"
            cap = node.get("caption")
            if isinstance(cap, dict) and cap.get("id") is not None:
                cap_id = cap["id"]
                if cap_id in known and cap_id not in seen and known[cap_id]["type"] == cap_type:
                    seen.add(cap_id)
                    out["caption"] = _caption_dict(known[cap_id], cap.get("text"))
                else:
                    issues.append(f"invalid caption {cap_id!r} for {node_id}")

        kids = _normalize_nodes(raw_children, known, seen, issues, obj_type, out.get("level"))

        # A caption returned among the children goes to the "caption" field.
        if obj_type in ("table", "figure") and "caption" not in out:
            cap_type = f"{obj_type}_caption"
            for kid in kids:
                if kid["type"] == cap_type:
                    kids.remove(kid)
                    out["caption"] = _caption_dict(kid, kid.get("text"))
                    break

        allowed = ALLOWED_CHILDREN.get(obj_type, set())
        for kid in kids:
            if (
                obj_type == "section_header"
                and kid["type"] == "section_header"
                and kid["level"] <= out["level"]
            ):
                issues.append(
                    f"{kid['id']} (level {kid['level']}) must have a level greater than its parent {node_id} (level {out['level']})"
                )
            required = REQUIRED_PARENT.get(kid["type"])
            if kid["type"] not in allowed or (required is not None and required != obj_type):
                issues.append(f"{kid['id']} ({kid['type']}) cannot be a child of {node_id} ({obj_type})")

        if kids:
            out["children"] = kids
        result.append(out)

    return result


def normalize_hierarchy(
    raw_objects: Any,
    known: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate and repair the model's tree.

    Args:
        raw_objects: The ``objects`` array returned by the model.
        known: Ground-truth objects keyed by id (``id``, ``type``, ``url``).

    Returns:
        ``(tree, issues)``. ``tree`` always contains every known object exactly
        once (missing ones are appended at root level); ``issues`` lists every
        inconsistency found in the model output (empty if it was fully valid).
    """
    issues: list[str] = []
    seen: set[str] = set()
    tree = _normalize_nodes(raw_objects, known, seen, issues, None)

    for node in tree:
        if node["type"] in REQUIRED_PARENT:
            issues.append(f"{node['id']} ({node['type']}) is at root level without a parent")

    for obj_id, src in known.items():  # dict preserves reading order
        if obj_id not in seen:
            issues.append(f"missing id {obj_id}")
            node = {"id": obj_id, "type": src["type"], "url": src["url"]}
            if src["type"] == "section_header":
                node["level"] = 1
            node["text"] = None
            tree.append(node)

    return tree, issues


async def process_page(
    client: genai.Client,
    model_name: str,
    job: PageJob,
) -> tuple[dict[str, Any], bool]:
    """Build the hierarchical JSON for one page.

    Returns:
        ``(page_json, llm_called)``.

    Raises:
        ValueError: If the model never returns parseable JSON.
    """
    printed_page = job.layout.get("printed_page")
    objects = collect_page_objects(job)

    def make_page_json(tree: list[dict[str, Any]], model_printed: Any = None) -> dict[str, Any]:
        printed = printed_page if printed_page else _text_or_none(model_printed)
        return {
            "type": "page",
            "physical_page": job.physical_page,
            "printed_page": printed,
            "objects": tree,
        }

    if not objects:
        logger.info("%s: no objects, LLM not called.", job.stem)
        return make_page_json([]), False

    known = {o["id"]: o for o in objects}
    contents = build_contents(job, objects)
    logger.info("%s: sending page image + %d artifact(s) to Gemini...", job.stem, len(objects))

    tree: list[dict[str, Any]] = []
    model_printed: Any = None
    last_error: str | None = None

    for attempt in range(1, MAX_VALIDATION_ATTEMPTS + 1):
        response_text = await call_llm(client, contents, model_name)

        try:
            parsed = json.loads(response_text)
            if not isinstance(parsed, dict):
                raise ValueError("top-level JSON is not an object")
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = str(exc)
            logger.error("%s: raw LLM response:\n%s", job.stem, response_text)
            logger.warning("%s: invalid JSON (attempt %d/%d): %s", job.stem, attempt, MAX_VALIDATION_ATTEMPTS, exc)
            continue

        last_error = None
        model_printed = parsed.get("printed_page")
        tree, issues = normalize_hierarchy(parsed.get("objects"), known)
        if not issues:
            break
        logger.warning(
            "%s: inconsistent hierarchy (attempt %d/%d): %s",
            job.stem, attempt, MAX_VALIDATION_ATTEMPTS, "; ".join(issues),
        )

    if last_error is not None and not tree:
        raise ValueError(f"LLM returned invalid JSON for {job.stem}: {last_error}")

    return make_page_json(tree, model_printed), True


def main() -> int:
    """Run the CLI pipeline.

    Returns:
        ``0`` on success, ``1`` on any unhandled error.
    """
    args = parse_args()
    log_file: Path | None = None

    try:
        output_path, pages_range = validate_inputs(args.output, args.range)

        log_file = output_path / f"{Path(__file__).stem}.log"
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

        jobs = discover_pages(output_path, pages_range)
        if not jobs:
            raise FileNotFoundError("No page folder to process (check --output and --range).")

        range_label = f"{pages_range[0]} - {pages_range[1]}" if pages_range else "all"
        logger.info("")
        logger.info("Output folder: %s", output_path)
        logger.info("Pages found: %d", len(jobs))
        logger.info("Range: %s", range_label)

        client, model_name = init_llm_client()
        logger.info("LLM provider: gemini (%s)", model_name)

        async def process_pages() -> None:
            for index, job in enumerate(jobs):
                logger.info("")
                logger.info("Processing physical page %s (%s)...", job.physical_page, job.stem)

                page_json, llm_called = await process_page(client, model_name, job)

                job.hierarchy_path.write_text(
                    json.dumps(page_json, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info("Saved hierarchy JSON to %s", job.hierarchy_path)

                if llm_called and index < len(jobs) - 1:
                    logger.info("Waiting %d secs before next request to LLM...", NEXT_PAGE_DELAY_SECONDS)
                    await asyncio.sleep(NEXT_PAGE_DELAY_SECONDS)

        asyncio.run(process_pages())

    except Exception as exc:
        logger.error("Error during hierarchy reconstruction: %s", exc)
        if log_file is not None:
            logger.info("See %s.", log_file)
        return 1

    logger.info("")
    logger.info("Hierarchy reconstruction completed SUCCESSFULLY.")
    logger.info("See %s.", log_file)
    logger.info("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
