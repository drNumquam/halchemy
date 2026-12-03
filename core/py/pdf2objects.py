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
from PIL import Image
from google import genai
from google.genai import types
import httpx
from openai import OpenAI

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
#def get_pdf_page_count(pdf_path: Path) -> int:
#    try:
#        with fitz.open(pdf_path) as pdf_doc:
#            page_count = pdf_doc.page_count
#            if page_count <= 0:
#                raise ValueError("The PDF does not contain any valid pages.")
#            return page_count
#    except Exception as exc:
#        raise ValueError(f"Unable to read the PDF '{pdf_path}': {exc}") from exc
#
#
#def split_pdf_pages(
#    pdf_path: Path,
#    output_dir: Path,
#    page_range: tuple[int, int],
#) -> list[tuple[int, Path]]:
#    """Split the selected physical pages into one-page PDFs."""
#    output_dir.mkdir(parents=True, exist_ok=True)
#    generated_files: list[tuple[int, Path]] = []
#    start_page, end_page = page_range
#    with fitz.open(pdf_path) as src_doc:
#        for physical_page in range(start_page, end_page + 1):
#            page_num = physical_page - 1
#            page_name = f"{pdf_path.stem}_page_{physical_page:04d}"
#            page_dir = output_dir / page_name
#            page_dir.mkdir(parents=True, exist_ok=True)
#            output_file = page_dir / f"{page_name}.pdf"
#            with fitz.open() as dst_doc:
#                dst_doc.insert_pdf(src_doc, from_page=page_num, to_page=page_num)
#                dst_doc.save(output_file)
#            generated_files.append((physical_page, output_file))
#    return generated_files
#
#from pathlib import Path
#import pymupdf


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
    page_number_1based: int, 
    dpi: int = 150
    ) -> bytes:
    """Render a single physical PDF page to in-memory PNG bytes.

    Uses a 1-based page index and an already open ``pymupdf.Document`` handle so
    callers control document lifecycle and avoid repeated file I/O when
    processing multiple pages.

    Args:
        doc: Open PyMuPDF document instance containing the target page.
        page_number_1based: Target physical page number using 1-based indexing
            (must be within ``1`` and ``len(doc)`` inclusive).
        dpi: Rasterization resolution in dots per inch. Higher values increase
            visual detail and memory/payload size.

    Returns:
        Raw PNG-encoded ``bytes`` representing the rendered page.

    Raises:
        IndexError: If ``page_number_1based`` falls outside the valid page
            range of ``doc``.
        RuntimeError: If PyMuPDF fails to render the page pixmap or encode PNG.
    """
    # Convert 1-based caller index to PyMuPDF's 0-based page sequence.    
    page = doc[page_number_1based - 1]
    return page.get_pixmap(dpi=dpi).tobytes("png")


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
    """Crop LLM-detected images/tables using normalized bboxes, fixed padding, and neighbor bounds."""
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

        item_rects: list[fitz.Rect | None] = []
        for item in body:
            if isinstance(item, dict):
                b = _valid_bbox(item.get("bbox"))
                item_rects.append(_bbox_to_pdf_rect(b, pdf_w, pdf_h) if b is not None else None)
            else:
                item_rects.append(None)

        with Image.open(page_image) as source_image:
            source_image = source_image.convert("RGB")
            img_w, img_h = source_image.size
            counters = {"image": 0, "table": 0}
            pad = 4.0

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

                other_rects = [
                    r for j, r in enumerate(item_rects)
                    if j != idx and r is not None
                ]

                crop_rect = fitz.Rect(
                    max(0.0, pdf_rect.x0 - pad),
                    max(0.0, pdf_rect.y0 - pad),
                    min(pdf_w, pdf_rect.x1 + pad),
                    min(pdf_h, pdf_rect.y1 + pad),
                )

                for other in other_rects:
                    if other.y1 <= pdf_rect.y0 + 2 and other.x0 < pdf_rect.x1 and other.x1 > pdf_rect.x0:
                        crop_rect.y0 = max(crop_rect.y0, other.y1 + 2)
                    if other.y0 >= pdf_rect.y1 - 2 and other.x0 < pdf_rect.x1 and other.x1 > pdf_rect.x0:
                        crop_rect.y1 = min(crop_rect.y1, other.y0 - 2)

                px_left = max(0, int(round(crop_rect.x0 * img_w / pdf_w)))
                px_top = max(0, int(round(crop_rect.y0 * img_h / pdf_h)))
                px_right = min(img_w, int(round(crop_rect.x1 * img_w / pdf_w)))
                px_bottom = min(img_h, int(round(crop_rect.y1 * img_h / pdf_h)))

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
) -> tuple[Path, Path, pymupdf.Document, tuple[int, int] | None, int]:

    pdf_path = Path(pdf_raw).expanduser().resolve()
    pdf_doc, total_pages = open_pdf_document(pdf_path)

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
    output_dir.mkdir(parents=True, exist_ok=True)

    return pdf_path, output_dir, pdf_doc, validated_range, total_pages


'''
LLM
'''
LLM_PROVIDER = "qwen"  # "qwen", "copilot" oppure "inkling"
QWEN_BASE_URL = "http://localhost:1234/v1"
QWEN_MODEL_NAME = "qwen/qwen3.5-9b"
COPILOT_MODEL_NAME = "auto"
INKLING_MODEL_NAME = "inkling-2-mini"

LLM_PROVIDER = "gemini"
GEMINI_API_KEY = ""
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite" # "gemini-3.5-flash-lite"


PROMPT = """
Analyze the page image and detect only the major layout objects.

Schema:

{
  "type": "page_layout",
  "objects": [
    {
      "id": "OBJ_0001",
      "type": "",
      "bbox": [0,0,0,0]
    }
  ]
}

Allowed types:

- table
- figure
- section_header
- text_block

Bounding boxes:

[top,left,bottom,right]

Coordinates are normalized in the range 0-1000.
A Bounding box must be a flat array of exactly four integers.
Correct:
"bbox": [100,200,300,400]
Wrong:
"bbox": [[100,200,300,400]]

Definitions:

section_header
- A document title, chapter title, section title or subsection title.
- Usually larger, bolder or visually separated from body text.
- A section_header is NEVER a text_block.
- A section_header must never contain dot leaders, page numbers, or index references: in this case save as text_block.

text_block
- One or more complete paragraphs of body text.
- Must contain sentences.
- Must NOT contain:
  - section headers
  - table captions
  - figure captions
  - page headers
  - page footers

table
- A structured table with rows and columns.
- Include only the table body.
- Exclude captions.

figure
- Any diagram, flowchart, schematic, chart, graph, illustration or image.
- Include only the figure itself.
- Exclude captions.

Rules:

- Detect all visible tables.
- Detect all visible figures.
- Detect all visible section headers.
- Detect all visible text blocks.

- Do NOT perform OCR.
- Do NOT extract text.
- Do NOT extract captions.
- Do NOT infer hierarchy.
- Do NOT create footnotes.
- Do NOT create page numbers.

A listing page is a page whose primary purpose is to list entries rather than present document content.
Examples:
- Table of Contents
- List of Figures
- List of Tables
- Index pages
On listing pages:
- listing entries are NOT section_header objects
- listing entries are NOT text_block objects
- listing entries must not be returned
- listing entries contain dot leaders, page numbers, or index references
Only the page title may be returned as a section_header.

Mutual exclusion:

- An object can belong to only ONE type.
- The same visual region must never be returned twice.
- A section_header must never also appear as a text_block.
- A caption must never be returned as a text_block.
- A caption must never be returned as a figure.
- A caption must never be returned as a table.

Validation:

For every bbox verify:

- top < bottom
- left < right

The bbox must tightly enclose the object.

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


async def call_llm(image_path: Path, model_name: str) -> str:
    if LLM_PROVIDER == "qwen":
        return await asyncio.to_thread(call_qwen_llm, image_path, model_name)
    if LLM_PROVIDER == "gemini":
        return await asyncio.to_thread(
            call_gemini_llm,
            image_path,
            model_name,
        )
    # if copilot_session is None:
    #     raise RuntimeError("The GitHub Copilot session has not been initialized.")
    # response = await copilot_session.send_and_wait(
    #     "Analyze this PDF page image.\n\n" + PROMPT,
    #     attachments=[{"type": "file", "path": str(image_path.resolve())}],
    # )
    # if response is None or not response.data.content:
    #     raise RuntimeError("GitHub Copilot returned no content.")
    # return re.sub(r"<think>.*?</think>", "", response.data.content, flags=re.DOTALL).strip()


def save_layout_artifacts(
    page_png: Path,
    layout_json: dict,
) -> None:
    """
    Create cropped PNG artifacts for all objects detected in layout.json.

    Layout bbox format:
        [top, left, bottom, right]
        normalized 0..1000

    Output structure:

    artifacts/
        tables/
        figures/
        section_headers/
        text_blocks/

    """

    image = Image.open(page_png)
    img_w, img_h = image.size

    page_dir = page_png.parent
    artifacts_dir = page_dir / "artifacts"

    object_to_folder = {
        "table": "tables",
        "figure": "figures",
        "section_header": "section_headers",
        "text_block": "text_blocks",
    }

    for folder in object_to_folder.values():
        (artifacts_dir / folder).mkdir(
            parents=True,
            exist_ok=True,
        )

    counters = {
        "table": 0,
        "figure": 0,
        "section_header": 0,
        "text_block": 0,
    }

    for obj in layout_json.get("objects", []):

        obj_type = obj.get("type")

        if obj_type not in object_to_folder:
            continue

        bbox = obj.get("bbox")

        if not bbox or len(bbox) != 4:
            logger.warning("Invalid bbox: %s", bbox)
            continue

        top, left, bottom, right = bbox

        px_left = max(
            0,
            int(left * img_w / 1000),
        )

        px_top = max(
            0,
            int(top * img_h / 1000),
        )

        px_right = min(
            img_w,
            int(right * img_w / 1000),
        )

        px_bottom = min(
            img_h,
            int(bottom * img_h / 1000),
        )

        if px_right <= px_left:
            logger.warning(
                "Invalid bbox width: %s",
                bbox,
            )
            continue

        if px_bottom <= px_top:
            logger.warning(
                "Invalid bbox height: %s",
                bbox,
            )
            continue

        crop = image.crop(
            (
                px_left,
                px_top,
                px_right,
                px_bottom,
            )
        )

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

        logger.info(
            "Saved %s bbox=%s",
            output_path.name,
            bbox,
        )



'''
Main
'''
def main() -> int:
    args = parse_args()
    log_file = None
    try:
        pdf_path, output_dir, pdf_doc, page_range, total_pages = validate_inputs(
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
        #logger.info("Splitting selected PDF pages...")
        #page_pdfs = split_pdf_pages(pdf_path, pages_dir, selected_range)
        #logger.info("Generated %d one-page PDFs", len(page_pdfs))

        async def process_pages() -> None:
            for page_index in selected_range:
                png_bytes = extract_page_png_bytes(pdf_doc, page_index)
                logger.info("")
                logger.info("Processing physical page %d/%d...", page_index, total_pages)
                
                image_path = pdf_path.with_suffix(".png") #render_page_image(page_pdf)
                save_png_bytes(image_path, png_bytes)
                logger.info("Rendered page PNG to %s", image_path)
                
                llm_response = await call_llm(image_path, model_name)
                llm_json_path = page_pdf.with_name(f"{page_pdf.stem}_llm.json")
                try:
                    parsed_response = json.loads(llm_response)

                    for obj in parsed_response.get("objects", []):
                        logger.info(
                            "OBJECT %-15s %s",
                            obj.get("type"),
                            obj.get("bbox")
                        )

                    save_layout_artifacts(
                        image_path,
                        parsed_response,
                    )

                            
                except json.JSONDecodeError as exc:
                    logger.error("Raw LLM response for page %d:\n%s", physical_page, llm_response)
                    raise ValueError(f"LLM returned invalid JSON for physical page {physical_page}: {exc}") from exc

                #save_bbox_artifacts(parsed_response, image_path, page_pdf, page_pdf.stem)

                llm_json_path.write_text(
                    json.dumps(parsed_response, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info("Saved page JSON to %s", llm_json_path)

        asyncio.run(process_pages())

    except Exception as exc:
        logger.info("")
        logger.error("Error during conversion with LLM: %s", exc)
        if log_file is not None:
            logger.info("See %s.", log_file)
        logger.info("")
        return 1

    logger.info("")
    logger.info("Conversion completed SUCCESSFULLY.")
    logger.info("See %s.", log_file)
    logger.info("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
