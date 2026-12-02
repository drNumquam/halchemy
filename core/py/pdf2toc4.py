import re
import time
import json
from pathlib import Path
import argparse
from typing import Any
import sys
import pymupdf as fitz
import asyncio
import base64
import math
import logging
logger = logging.getLogger(__name__)

from google import genai
from google.genai import types

'''
Section headers
'''
SECTION_NAME_PATTERN = re.compile(
    r"^(?:appendix(?=\s|$|:|\)|\]|–|—|-)"
    r"|[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*(?=\s|$|:|\)|\]|–|—|-))",
    re.IGNORECASE,
)


def strip_whitespaces_at_beginning(text: str) -> str:
    return text.lstrip()


def is_valid_section_name(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    return SECTION_NAME_PATTERN.match(strip_whitespaces_at_beginning(text)) is not None


'''
PyMuPDF
'''
def get_pdf_page_count(pdf_path: Path) -> int:
    try:
        with fitz.open(pdf_path) as pdf_doc:
            page_count = pdf_doc.page_count
            if page_count <= 0:
                raise ValueError("The PDF does not contain any valid pages.")
            return page_count
    except Exception as exc:
        raise ValueError(f"Unable to read the PDF '{pdf_path}': {exc}") from exc


def split_pdf_pages(
    pdf_path: Path,
    output_dir: Path,
    page_range: tuple[int, int],
) -> list[tuple[int, Path]]:
    """Split the selected physical pages into one-page PDFs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[tuple[int, Path]] = []
    start_page, end_page = page_range
    with fitz.open(pdf_path) as src_doc:
        for physical_page in range(start_page, end_page + 1):
            page_num = physical_page - 1
            page_name = f"{pdf_path.stem}_page_{physical_page:04d}"
            page_dir = output_dir / page_name
            page_dir.mkdir(parents=True, exist_ok=True)
            output_file = page_dir / f"{page_name}.pdf"
            with fitz.open() as dst_doc:
                dst_doc.insert_pdf(src_doc, from_page=page_num, to_page=page_num)
                dst_doc.save(output_file)
            generated_files.append((physical_page, output_file))
    return generated_files


def render_page_image(pdf_path: Path) -> Path:
    """Render a single-page PDF as a medium-resolution PNG for LLM input."""
    image_path = pdf_path.with_suffix(".png")
    with fitz.open(pdf_path) as pdf_doc:
        # 144 DPI provides a useful balance between legibility and image size.
        pdf_doc[0].get_pixmap(dpi=144).save(image_path)
    return image_path


def _valid_bbox(
    bbox: Any,
) -> tuple[int, int, int, int] | None:

    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None

    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        for v in bbox
    ):
        return None

    if not all(math.isfinite(v) for v in bbox):
        return None

    a, b, c, d = (int(round(v)) for v in bbox)

    if LLM_PROVIDER == "gemini":
        top, left, bottom, right = a, b, c, d
    else:
        left, top, right, bottom = a, b, c, d

    if right <= left or bottom <= top:
        return None

    return left, top, right, bottom


def _bbox_to_pdf_rect(
    bbox: tuple[int, int, int, int],
    pdf_w: float,
    pdf_h: float,
) -> fitz.Rect:

    left, top, right, bottom = bbox

    return fitz.Rect(
        left * pdf_w / 1000.0,
        top * pdf_h / 1000.0,
        right * pdf_w / 1000.0,
        bottom * pdf_h / 1000.0,
    )


def save_bbox_artifacts(
    page_structure: Any,
    page_image: Path,
    page_pdf: Path,
    page_stem: str,
) -> None:
    """Crop LLM-detected images/tables using general PDF geometry and neighbor boundaries."""
    if not isinstance(page_structure, dict):
        return
    body = page_structure.get("body")
    if not isinstance(body, list):
        return

    from PIL import Image

    page_dir = page_image.parent
    image_dir = page_dir / "artifacts" / "images"
    table_dir = page_dir / "artifacts" / "tables"

    with fitz.open(page_pdf) as pdf_doc:
        pdf_page = pdf_doc[0]
        pdf_w, pdf_h = pdf_page.rect.width, pdf_page.rect.height

        # 1. Pre-calcola i rettangoli PDF di tutti gli elementi del body per usarli come barriere reciproche
        item_rects: list[fitz.Rect | None] = []
        for item in body:
            if isinstance(item, dict):
                b = _valid_bbox(item.get("bbox"))
                item_rects.append(_bbox_to_pdf_rect(b, pdf_w, pdf_h) if b is not None else None)
            else:
                item_rects.append(None)

        # 2. Raccoglie la geometria reale della pagina PDF (testo, vettori, immagini raster)
        text_rects = [fitz.Rect(b[:4]) for b in pdf_page.get_text("blocks") if b[6] == 0]
        drawing_rects = [
            d["rect"] for d in pdf_page.get_drawings()
            if d.get("rect") and d["rect"].width > 1 and d["rect"].height > 1
        ]
        raster_rects = [
            fitz.Rect(info["bbox"]) for info in pdf_page.get_image_info()
            if info.get("bbox")
        ]

        with Image.open(page_image) as source_image:
            source_image = source_image.convert("RGB")
            img_w, img_h = source_image.size
            counters = {"image": 0, "table": 0}

            for idx, item in enumerate(body):
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type not in counters:
                    continue
                pdf_rect = item_rects[idx]
                if pdf_rect is None:
                    logger.warning("Skipping %s with invalid bbox on %s", item_type, page_stem)
                    continue

                # Rettangoli degli altri elementi della pagina da non invadere
                other_rects = [
                    r for j, r in enumerate(item_rects)
                    if j != idx and r is not None
                ]

                # Se è un'immagine raster incorporata nel PDF, usa direttamente il suo bbox esatto
                if item_type == "image" and raster_rects:
                    overlapping_rasters = [
                        r for r in raster_rects
                        if (r & pdf_rect).get_area() > 0.3 * min(r.get_area(), pdf_rect.get_area())
                    ]
                    if overlapping_rasters:
                        snapped = fitz.Rect(overlapping_rasters[0])
                        for r in overlapping_rasters[1:]:
                            snapped |= r
                        pdf_rect = snapped
                else:
                    # Per tabelle e diagrammi vettoriali: espande simmetricamente ma si ferma prima degli altri blocchi
                    search_rect = fitz.Rect(
                        max(0, pdf_rect.x0 - 12),
                        max(0, pdf_rect.y0 - 12),
                        min(pdf_w, pdf_rect.x1 + 12),
                        min(pdf_h, pdf_rect.y1 + 12),
                    )
                    for other in other_rects:
                        # Se un altro blocco è strettamente sopra o sotto, limita search_rect per non toccarlo
                        if other.y1 <= pdf_rect.y0 + 2 and other.x0 < pdf_rect.x1 and other.x1 > pdf_rect.x0:
                            search_rect.y0 = max(search_rect.y0, other.y1 + 2)
                        if other.y0 >= pdf_rect.y1 - 2 and other.x0 < pdf_rect.x1 and other.x1 > pdf_rect.x0:
                            search_rect.y1 = min(search_rect.y1, other.y0 - 2)

                    candidates = drawing_rects + [
                        tr for tr in text_rects
                        if not any((tr & other).get_area() > 0.5 * tr.get_area() for other in other_rects)
                    ]
                    matched = [r for r in candidates if r.intersects(search_rect)]
                    if matched:
                        snapped = fitz.Rect(matched[0])
                        for r in matched[1:]:
                            snapped |= r
                        pdf_rect = fitz.Rect(
                            min(pdf_rect.x0, snapped.x0),
                            max(search_rect.y0, snapped.y0),
                            max(pdf_rect.x1, snapped.x1),
                            min(search_rect.y1, snapped.y1),
                        )

                pad = 4.0
                px_left = max(0, int(round((pdf_rect.x0 - pad) * img_w / pdf_w)))
                px_top = max(0, int(round((pdf_rect.y0 - pad) * img_h / pdf_h)))
                px_right = min(img_w, int(round((pdf_rect.x1 + pad) * img_w / pdf_w)))
                px_bottom = min(img_h, int(round((pdf_rect.y1 + pad) * img_h / pdf_h)))

                if px_right <= px_left or px_bottom <= px_top:
                    logger.warning("Skipping %s with bbox outside page on %s", item_type, page_stem)
                    continue

                counters[item_type] += 1
                artifact_dir = image_dir if item_type == "image" else table_dir
                artifact_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{page_stem}_{item_type}_{counters[item_type]:03d}.png"
                artifact_path = artifact_dir / filename
                source_image.crop((px_left, px_top, px_right, px_bottom)).save(artifact_path, format="PNG")
                item["url"] = artifact_path.relative_to(page_dir).as_posix()
                logger.info("Saved %s crop to %s", item_type, artifact_path)




'''
Command line args
'''
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render PDF pages to PNG and export their structure as JSON."
    )
    parser.add_argument("--pdf", required=True, help="Full path of the input PDF file.")
    parser.add_argument(
        "--output", required=True,
        help="Destination folder where the resulting JSON, TOC, and artifacts will be saved.",
    )
    parser.add_argument(
        "--range", nargs="+", type=int, metavar="PAGE", default=None,
        help=(
            "Physical page range (1-based, inclusive): use --range START END, "
            "or --range START to process from START through the final page."
        ),
    )
    return parser.parse_args()


def validate_inputs(
    pdf_raw: str,
    output_raw: str,
    range_values: list[int] | None,
) -> tuple[Path, Path, tuple[int, int] | None, int]:
    pdf_path = Path(pdf_raw).expanduser().resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"The PDF file does not exist: {pdf_path}")
    if not pdf_path.is_file():
        raise ValueError(f"The --pdf path does not point to a file: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"The specified file does not have a .pdf extension: {pdf_path}")

    total_pages = get_pdf_page_count(pdf_path)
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
        if end_page < 1:
            raise ValueError(f"The end page (max={end_page}) must be greater than or equal to 1.")
        if start_page > end_page:
            raise ValueError(f"Invalid range: min ({start_page}) cannot be greater than max ({end_page}).")
        if end_page > total_pages:
            raise ValueError(
                f"The end page (max={end_page}) exceeds the total number of pages in the PDF ({total_pages})."
            )
        validated_range = (start_page, end_page)

    output_dir = Path(output_raw).expanduser().resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"The --output path already exists but is not a folder: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return pdf_path, output_dir, validated_range, total_pages


'''
LLM
'''
LLM_PROVIDER = "qwen"  # "qwen", "copilot" oppure "inkling"
QWEN_BASE_URL = "http://localhost:1234/v1"
QWEN_MODEL_NAME = "qwen/qwen3.5-9b"
COPILOT_MODEL_NAME = "auto"
INKLING_MODEL_NAME = "inkling-2-mini"

LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "AQ.Ab8RN6Ih8-1hKmtT_lU7UVGIGWFBfj8W00aoxrZXnbCwiDM3cQ"
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite" # "gemini-3.5-flash-lite"


PROMPT = """
Analyze the provided PDF page image and return ONLY a valid JSON object matching exactly the provided schema.

The goal is to reconstruct the semantic page structure.

Expected JSON schema:
{
    "type": "page",
    "physical_page": 0,
    "printed_page": "",
    "body": [
        {
            "type": "section_header",
            "id": 0,
            "title": "",
            "level": 0,
            "bbox": [0, 0, 0, 0],
            "footnotes": [
                {
                    "type": "footnote",
                    "text": ""
                }
            ]
        },
        {
            "type": "text",
            "text": "",
            "bbox": [0, 0, 0, 0],
            "footnotes": [
                {
                    "type": "footnote",
                    "text": ""
                }
            ]
        },
        {
            "type": "image",
            "url": "",
            "bbox": [0, 0, 0, 0],
            "caption": {
                "type": "caption",
                "text": "",
                "footnotes": [
                    {
                        "type": "footnote",
                        "text": ""
                    }
                ]
            },
            "footnotes": [
                {
                    "type": "footnote",
                    "text": ""
                }
            ]
        },
        {
            "type": "table",
            "url": "",
            "bbox": [0, 0, 0, 0],
            "caption": {
                "type": "caption",
                "text": "",
                "footnotes": [
                    {
                        "type": "footnote",
                        "text": ""
                    }
                ]
            },
            "footnotes": [
                {
                    "type": "footnote",
                    "text": ""
                }
            ]
        }
    ]
}

Populate:
- printed_page
- all bbox fields
- section_header.title
- image.caption.text
- table.caption.text
- all footnote text
- section_header.level
    for section header level infer hierarchy from:
    - document numbering
    - font size
    - font weight
    - indentation
    - spacing
    - visual document structure

If hierarchy is unclear, use the most likely level.

Do NOT populate:
- physical_page
- url
- section_header id (leave id at 0, and keep physical_page and url as in schema).

Create:
- one section_header for every visible heading or subheading
- one text object for every visible text block
- one image object for every visible figure
- one table object for every visible table


For section_header objects:
- fill title
- fill bbox
- fill footnotes
- Do NOT classify entries inside listing sections such as "Table of Contents", "List of Tables", "List of Figures", or "Glossary" (e.g., lines with leader dots "......" followed by page numbers, or term-definition pairs) as section_header; classify only the main heading of those sections (e.g., "List of Figures") as section_header, and treat their entries as text or table objects.

Special cases:

Table of Contents pages
- NEVER create section_header objects for TOC entries.
- The only allowed section_header is "Table of Contents" itself.
- All listed entries must be classified as text.
- Do not infer hierarchy from TOC entries.

Running headers and footers
- Do not create section_header objects from repeated page headers.
- If the same title appears on consecutive pages at the top margin, treat it as a running header unless a new section actually starts on that page.

For text objects:
- fill text.text
- fill bbox
- fill footnotes

Extract the complete text contained in the text block.
Preserve paragraph text, bullet lists, numbered lists, references, and inline notes.
Preserve reading order exactly as shown.
Do not summarize, rewrite, normalize, or correct the text.
Keep the original spelling, punctuation, capitalization, symbols, and meaningful line breaks.
Merge consecutive paragraphs that belong to the same semantic text block.

For image objects:
- fill bbox
- associate the correct caption, footnotes, and caption footnotes separately

For table objects:
- fill bbox
- associate the correct caption, footnotes, and caption footnotes separately

Associate each caption and footnote with the correct parent object.
Footnotes belonging to captions must be stored in caption.footnotes.
Footnotes belonging to figures/tables must be stored in image.footnotes or table.footnotes.
Footnotes belonging to text or headings must be stored in the corresponding object.

Extract text exactly as displayed for section titles, text blocks, captions, and footnotes.
For text objects, text.text must contain the full text of the corresponding text block.
Preserve bullets, numbering, special characters, references, units, register names, code snippets, URLs, table references, and figure references.
Do not omit repetitive text.

A text object represents a semantic text block. Create a new text object when a section header, image, or table is encountered, there is a major layout change, or the text clearly belongs to a different semantic block.
The text contained in a text object must correspond only to the area covered by its bbox.

A bbox must be [left, top, right, bottom] using normalized coordinates from 0 to 1000 relative to the entire page image (where 0 is top/left and 1000 is bottom/right).
Ensure the bbox completely encloses all columns, borders, and rows of tables and figures without clipping any text on the right or bottom edges.
For figures and tables, bbox must cover only the figure/table itself and must not include the caption area.
printed_page is the human-visible page number printed on the page. Return the full string for the page numbering printed on the page.
Ignore page headers and footers except for printed_page.
Use empty arrays when no footnotes exist. Use empty strings only when text is unreadable.
Return valid JSON only.
"""


def init_llm_client() -> str:
    global client
    if LLM_PROVIDER == "qwen":
        import httpx
        from openai import OpenAI

        client = OpenAI(
            base_url=QWEN_BASE_URL,
            api_key="lm-studio",
            timeout=600.0,
            http_client=httpx.Client(trust_env=False, timeout=600.0),
        )
        return QWEN_MODEL_NAME
    if LLM_PROVIDER == "copilot":
        return COPILOT_MODEL_NAME
    if LLM_PROVIDER == "inkling":
        return INKLING_MODEL_NAME
    if LLM_PROVIDER == "gemini":
        client = genai.Client(
            api_key=GEMINI_API_KEY
        )
        return GEMINI_MODEL_NAME

    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")


client = None

def call_gemini_llm(
    image_path: Path,
    model_name: str,
) -> str:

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
            ),
        )

    if response.text is None:
        logger.error("Gemini response: %s", response)
        raise RuntimeError("Gemini returned empty text")

    # Sleep 5 seconds between requests to stay below the Gemini Flash Lite free-tier limit of 15 requests per minute and avoid HTTP 429 rate-limit errors.
    logger.info("Waiting 5 secs before to address next request to LLM...")
    time.sleep(5)
    return response.text.strip()


def call_qwen_llm(image_path: Path, model_name: str) -> str:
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
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=False,
    )
    first_choice, *_ = response.choices
    raw_content = first_choice.message.content or ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    # Rimuove eventuali blocchi markdown ```json ... ```
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


async def call_llm(image_path: Path, model_name: str, copilot_session=None) -> str:
    if LLM_PROVIDER == "qwen":
        return await asyncio.to_thread(call_qwen_llm, image_path, model_name)
    if LLM_PROVIDER == "gemini":
        return await asyncio.to_thread(
            call_gemini_llm,
            image_path,
            model_name,
        )
    if copilot_session is None:
        raise RuntimeError("The GitHub Copilot session has not been initialized.")
    response = await copilot_session.send_and_wait(
        "Analyze this PDF page image.\n\n" + PROMPT,
        attachments=[{"type": "file", "path": str(image_path.resolve())}],
    )
    if response is None or not response.data.content:
        raise RuntimeError("GitHub Copilot returned no content.")
    return re.sub(r"<think>.*?</think>", "", response.data.content, flags=re.DOTALL).strip()

'''
TOC
'''
def update_pages_and_write_toc(
    page_pdfs: list[tuple[int, Path]],
    output_dir: Path,
    pdf_stem: str,
) -> list[str]:
    """
    Assign physical_page (1-based) and incremental section IDs ([SEC_XXXX]) across page JSONs,
    and write a single <pdf_stem>.toc file in output_dir.
    """
    section_counter = 0
    all_toc_lines: list[str] = []

    for physical_page, page_pdf in page_pdfs:
        llm_json_path = page_pdf.with_name(f"{page_pdf.stem}_llm.json")
        if not llm_json_path.exists():
            continue

        page_data = json.loads(llm_json_path.read_text(encoding="utf-8"))
        if not isinstance(page_data, dict):
            continue

        page_data["physical_page"] = physical_page
        body = page_data.get("body")

        if isinstance(body, list):
            for item in body:
                if not isinstance(item, dict) or item.get("type") != "section_header":
                    continue
                section_counter += 1
                section_id = f"[SEC_{section_counter:04d}]"
                item["id"] = section_id

                title = item.get("title", "")
                if not isinstance(title, str):
                    title = str(title)

                clean_title = " ".join(title.splitlines()).replace("\t", " ").strip()

                raw_level = item.get("level", 1)
                level = raw_level if isinstance(raw_level, int) and not isinstance(raw_level, bool) else 1
                indent = "\t" * max(0, level - 1)

                toc_line = f"{section_id}\t({physical_page:04d})\t{indent}{clean_title}"
                all_toc_lines.append(toc_line)


        llm_json_path.write_text(
            json.dumps(page_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    toc_path = output_dir / f"{pdf_stem}.toc"
    toc_content = "\n".join(all_toc_lines) + ("\n" if all_toc_lines else "")
    toc_path.write_text(toc_content, encoding="utf-8")
    logger.info("Saved global TOC (%d entries) to %s", len(all_toc_lines), toc_path)

    return all_toc_lines



'''
Main
'''
def main() -> int:
    args = parse_args()
    log_file = None
    try:
        pdf_path, output_dir, page_range, total_pages = validate_inputs(
            pdf_raw=args.pdf,
            output_raw=args.output,
            range_values=args.range,
        )
        script_stem = Path(__file__).stem
        log_file = output_dir / f"{script_stem}.log"
        logging.basicConfig(
            level=logging.WARNING,
            format="%(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            ],
        )
        logger.setLevel(logging.INFO)

        logger.info("")
        logger.info("PDF file: %s", pdf_path)
        logger.info("Pages: %d", total_pages)
        logger.info("Range: %d - %d" % page_range if page_range is not None else "Range: all")

        model_name = init_llm_client()
        logger.info("LLM provider: %s (%s)", LLM_PROVIDER, model_name)
        pages_dir = output_dir / "Pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        selected_range = page_range or (1, total_pages)
        logger.info("Splitting selected PDF pages...")
        page_pdfs = split_pdf_pages(pdf_path, pages_dir, selected_range)
        logger.info("Generated %d one-page PDFs", len(page_pdfs))

        async def process_pages(copilot_session=None) -> None:
            for page_index, (physical_page, page_pdf) in enumerate(page_pdfs, start=1):
                logger.info("")
                logger.info("Processing physical page %d (%d/%d)...", physical_page, page_index, len(page_pdfs))
                image_path = render_page_image(page_pdf)
                logger.info("Rendered page PNG to %s", image_path)
                llm_response = await call_llm(image_path, model_name, copilot_session)
                llm_json_path = page_pdf.with_name(f"{page_pdf.stem}_llm.json")
                try:
                    parsed_response = json.loads(llm_response)

                    for item in parsed_response.get("body", []):
                        if item.get("type") in ("image", "table"):
                            logger.info(
                                "RAW %s bbox: %s",
                                item["type"],
                                item.get("bbox"),
                            )
                            
                except json.JSONDecodeError as exc:
                    logger.error("Raw LLM response for page %d:\n%s", physical_page, llm_response)
                    raise ValueError(f"LLM returned invalid JSON for physical page {physical_page}: {exc}") from exc

                save_bbox_artifacts(parsed_response, image_path, page_pdf, page_pdf.stem)

                llm_json_path.write_text(
                    json.dumps(parsed_response, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info("Saved page JSON to %s", llm_json_path)

        if LLM_PROVIDER == "qwen":
            asyncio.run(process_pages())
            toc_lines = update_pages_and_write_toc(page_pdfs, output_dir, pdf_path.stem)
            logger.info("Generated %d total TOC entries", len(toc_lines))
        elif LLM_PROVIDER == "gemini":
            asyncio.run(process_pages())
            toc_lines = update_pages_and_write_toc(page_pdfs, output_dir, pdf_path.stem)
            logger.info("Generated %d total TOC entries", len(toc_lines))
        else:
            from copilot import CopilotClient

            async def process_with_copilot() -> None:
                async with CopilotClient() as copilot_client:
                    async with await copilot_client.create_session(model=model_name) as session:
                        await process_pages(session)

            asyncio.run(process_with_copilot())
            toc_lines = update_pages_and_write_toc(page_pdfs, output_dir, pdf_path.stem)
            logger.info("Generated %d total TOC entries", len(toc_lines))

    except (FileNotFoundError, ValueError) as exc:
        logger.info("")
        logger.error("Validation error: %s", exc)
        if log_file is not None:
            logger.info("See %s.", log_file)
        logger.info("")
        return 1
    except Exception as exc:
        logger.info("")
        logger.error("Error during conversion with LLM: %s", exc)
        if log_file is not None:
            logger.info("See %s.", log_file)
        logger.info("")
        return 2

    logger.info("")
    logger.info("Conversion completed SUCCESSFULLY.")
    logger.info("See %s.", log_file)
    logger.info("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
