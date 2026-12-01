import re
import json
from pathlib import Path
import argparse
from typing import Any
import sys
import logging
import asyncio
import base64
import math

logger = logging.getLogger(__name__)

# Docling-related imports are intentionally disabled; PDF rendering uses PyMuPDF.
# from docling.datamodel.base_models import InputFormat
# from docling.datamodel.pipeline_options import HeadingHierarchyOptions, PdfPipelineOptions
# from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
# from docling.document_converter import DocumentConverter, PdfFormatOption
# from docling_core.types.doc import ImageRefMode, DoclingDocument

import pymupdf as fitz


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


def _valid_bbox(bbox: Any) -> tuple[int, int, int, int] | None:
    """Validate an LLM bbox expressed as [left, top, right, bottom]."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox):
        return None
    if not all(math.isfinite(v) for v in bbox):
        return None
    left, top, right, bottom = (int(round(v)) for v in bbox)
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def save_bbox_artifacts(
    page_structure: Any,
    page_image: Path,
    output_dir: Path,
    page_stem: str,
) -> None:
    """Crop LLM-detected images/tables from the rendered page and set their URLs."""
    if not isinstance(page_structure, dict):
        return
    body = page_structure.get("body")
    if not isinstance(body, list):
        return

    from PIL import Image

    image_dir = output_dir / "artifacts" / "images"
    table_dir = output_dir / "artifacts" / "tables"
    with Image.open(page_image) as source_image:
        source_image = source_image.convert("RGB")
        counters = {"image": 0, "table": 0}
        for item in body:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type not in counters:
                continue
            bbox = _valid_bbox(item.get("bbox"))
            if bbox is None:
                logger.warning("Skipping %s with invalid bbox on %s", item_type, page_stem)
                continue

            left, top, right, bottom = bbox
            left = max(0, min(left, source_image.width))
            right = max(0, min(right, source_image.width))
            top = max(0, min(top, source_image.height))
            bottom = max(0, min(bottom, source_image.height))
            if right <= left or bottom <= top:
                logger.warning("Skipping %s with bbox outside page on %s", item_type, page_stem)
                continue

            counters[item_type] += 1
            artifact_dir = image_dir if item_type == "image" else table_dir
            artifact_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{page_stem}_{item_type}_{counters[item_type]:03d}.png"
            artifact_path = artifact_dir / filename
            source_image.crop((left, top, right, bottom)).save(artifact_path, format="PNG")
            # Keep URLs stable and relative to the --output directory.
            item["url"] = artifact_path.relative_to(output_dir).as_posix()
            logger.info("Saved %s crop to %s", item_type, artifact_path)


'''
Docling conversion (disabled)
'''
# def create_docling_converter(...):
#     ...
#
# def pdf_to_docling_document(...):
#     ...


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

A bbox must be [left, top, right, bottom]. Coordinates refer to the entire page image.
For figures and tables, bbox must cover only the figure/table itself and must not include the caption area.
printed_page is the human-visible page number printed on the page. Return the full string for the page numbering printed on the page.
Ignore page headers and footers except for printed_page.
Use empty arrays when no footnotes exist. Use empty strings only when text is unreadable.
Return valid JSON only.
"""


def init_llm_client() -> str:
    if LLM_PROVIDER == "qwen":
        import httpx
        from openai import OpenAI
        global client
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
    raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")


client = None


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
                    {"type": "text", "text": "Analyze this PDF page image."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}},
                ],
            },
        ],
        temperature=0.1,
        max_tokens=8192,
        stream=False,
    )
    first_choice, *_ = response.choices
    return re.sub(r"<think>.*?</think>", "", first_choice.message.content or "", flags=re.DOTALL).strip()


async def call_llm(image_path: Path, model_name: str, copilot_session=None) -> str:
    if LLM_PROVIDER == "qwen":
        return await asyncio.to_thread(call_qwen_llm, image_path, model_name)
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
def update_pages_and_write_toc(page_pdfs: list[tuple[int, Path]]) -> list[str]:
    """
    Assign physical_page (1-based) and incremental section IDs ([SEC_XXXX]) across page JSONs,
    and write a per-page <pdf_stem>.toc file in each page directory.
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
        page_toc_lines: list[str] = []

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
                # Evita a capo o tabulazioni accidentali che romperebbero il TSV
                clean_title = " ".join(title.splitlines()).replace("\t", " ").strip()

                toc_line = f"{section_id}\t({physical_page:04d})\t{clean_title}"
                page_toc_lines.append(toc_line)

        llm_json_path.write_text(
            json.dumps(page_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        toc_path = page_pdf.with_suffix(".toc")
        toc_content = "\n".join(page_toc_lines) + ("\n" if page_toc_lines else "")
        toc_path.write_text(toc_content, encoding="utf-8")
        logger.info("Saved TOC (%d entries) to %s", len(page_toc_lines), toc_path)

        all_toc_lines.extend(page_toc_lines)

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
                except json.JSONDecodeError as exc:
                    raise ValueError(f"LLM returned invalid JSON for physical page {physical_page}: {exc}") from exc

                save_bbox_artifacts(parsed_response, image_path, output_dir, page_pdf.stem)
                llm_json_path.write_text(
                    json.dumps(parsed_response, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info("Saved LLM page structure to %s", llm_json_path)

        if LLM_PROVIDER == "qwen":
            asyncio.run(process_pages())
            toc_lines = update_pages_and_write_toc(page_pdfs)
            logger.info("Generated %d total TOC entries", len(toc_lines))
        else:
            from copilot import CopilotClient

            async def process_with_copilot() -> None:
                async with CopilotClient() as copilot_client:
                    async with await copilot_client.create_session(model=model_name) as session:
                        await process_pages(session)

            asyncio.run(process_with_copilot())
            toc_lines = update_pages_and_write_toc(page_pdfs)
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
