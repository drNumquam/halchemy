import re
import json
from pathlib import Path
import argparse
from typing import Any
import sys
import logging
import asyncio
import base64
logger = logging.getLogger(__name__)

# Docling related imports.
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import HeadingHierarchyOptions, PdfPipelineOptions
from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import (
    ContentLayer,
    DoclingDocument,
    DocItemLabel,
    ImageRefMode,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

# PyMuPDF related imports.
import pymupdf as fitz



'''
Section headers
'''
# Matches section identifiers at the beginning of a heading
# (e.g. "1", "1.2.3", "A.1", "SEC-01", or "Appendix").
SECTION_NAME_PATTERN = re.compile(
    r"^(?:"
    r"appendix(?=\s|$|:|\)|\]|–|—|-)"
    r"|[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*(?=\s|$|:|\)|\]|–|—|-)"
    r")",
    re.IGNORECASE,
)

# Strip whitespaces at the beginning of the input string.
def strip_whitespaces_at_beginning(text: str) -> str:
    return text.lstrip()

# Returns True if the formatted input is a string starting with a valid section identifier.
def is_valid_section_name(text: Any) -> bool:
    if not isinstance(text, str):
        return False

    # Strip whitespaces at the beginning.
    text = strip_whitespaces_at_beginning(text)

    return SECTION_NAME_PATTERN.match(text) is not None



'''
PyMuPDF
'''
# Return the total number of pages of the PDF using PyMuPDF.
def get_pdf_page_count(pdf_path: Path) -> int:
    try:
        with fitz.open(pdf_path) as pdf_doc:
            page_count = pdf_doc.page_count

            if page_count <= 0:
                raise ValueError("The PDF does not contain any valid pages.")

            return page_count

    except Exception as exc:
        raise ValueError(f"Unable to read the PDF '{pdf_path}': {exc}") from exc

def split_pdf_pages(pdf_path: Path, output_dir: Path) -> list[Path]:
    """
    Split a PDF into one-page PDFs and return the generated files.
    Each page is stored in its own folder.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_files: list[Path] = []

    with fitz.open(pdf_path) as src_doc:
        for page_num in range(src_doc.page_count):
            page_name = f"{pdf_path.stem}_page_{page_num + 1:04d}"

            page_dir = output_dir / page_name
            page_dir.mkdir(parents=True, exist_ok=True)

            output_file = page_dir / f"{page_name}.pdf"

            with fitz.open() as dst_doc:
                dst_doc.insert_pdf(
                    src_doc,
                    from_page=page_num,
                    to_page=page_num,
                )
                dst_doc.save(output_file)

            generated_files.append(output_file)

    return generated_files


def render_page_image(pdf_path: Path) -> Path:
    """Render the single-page PDF as a PNG for multimodal LLM input."""
    image_path = pdf_path.with_suffix(".png")
    with fitz.open(pdf_path) as pdf_doc:
        pdf_doc[0].get_pixmap(dpi=144).save(image_path)
    return image_path



'''
Docling
'''
def create_docling_converter(
    no_ocr: bool = False,
    parallel_threads: int = 1,
) -> DocumentConverter:

    pipeline_options = PdfPipelineOptions(
        generate_picture_images=True,
        generate_page_images=True,
        images_scale=1.0, # scale 1.0 ~ 72 DPI, scale 2.0 ~ 144 DPI
        do_ocr=not no_ocr,
        #do_table_structure=True,
    )

    pipeline_options.accelerator_options = AcceleratorOptions(
        num_threads=parallel_threads,
        device=AcceleratorDevice.AUTO,
    )

    pipeline_options.heading_hierarchy_options = HeadingHierarchyOptions(
        enabled=True,
        use_bookmarks=True,
        use_numbering=True,
        use_style=True,
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options
            )
        },
        show_progress=True,
    )

# Converts PDF (or given page range) to Docling document.
def pdf_to_docling_document(
    pdf_path: Path,
    converter: DocumentConverter,
    page_range: tuple[int, int] | None = None,
) -> DoclingDocument:

    if page_range is not None:
        conv_result = converter.convert(source=str(pdf_path), page_range=page_range)
    else:
        conv_result = converter.convert(source=str(pdf_path))

    return conv_result.document



'''
Command line args
'''
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a PDF (or a range of pages) to a complete JSON and TOC using Docling."
    )
    parser.add_argument(
        "--pdf",
        required=True,
        help="Full path of the input PDF file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Destination folder where the resulting JSON and TOC files will be saved.",
    )
    parser.add_argument(
        "--range",
        nargs=2,
        type=int,
        metavar=("MIN", "MAX"),
        default=None,
        help="Start and end page (1-based, inclusive), e.g. --range 2 6. If omitted, the whole PDF is processed.",
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        default=False,
        help="Disable OCR if the input PDF is entirely native (not scanned).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of parallel working threads to speed up Docling: default 1, up to 4.",
    )
    return parser.parse_args()

# Validate --pdf, --output, --range (1-based, inclusive) and --threads.
def validate_inputs(
    pdf_raw: str,
    output_raw: str,
    range_values: list[int] | None,
    threads_value: int) -> tuple[Path, Path, tuple[int, int] | None, int, int]:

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
        if len(range_values) != 2:
            raise ValueError("--range requires exactly two integers: min max (e.g. --range 1 5).")

        start_page, end_page = range_values

        if start_page < 1:
            raise ValueError(
                f"The start page (min={start_page}) must be greater than or equal to 1."
            )
        if end_page < 1:
            raise ValueError(
                f"The end page (max={end_page}) must be greater than or equal to 1."
            )
        if start_page > end_page:
            raise ValueError(
                f"Invalid range: min ({start_page}) cannot be greater than max ({end_page})."
            )
        if end_page > total_pages:
            raise ValueError(
                f"The end page (max={end_page}) exceeds the total number of pages in the PDF ({total_pages})."
            )

        validated_range = (start_page, end_page)

    output_dir = Path(output_raw).expanduser().resolve()
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"The --output path already exists but is not a folder: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if threads_value < 1 or threads_value > 4:
        raise ValueError(
            f"Invalid threads number: default is 1, maximum value is 4."
        )

    return pdf_path, output_dir, validated_range, threads_value, total_pages



'''
LLM
'''

# Configurazione allineata a toc2ranks.py. Per Inkling, il client Copilot
# usa il nome modello indicato qui sotto.
LLM_PROVIDER = "qwen"  # "qwen", "copilot" oppure "inkling"
QWEN_BASE_URL = "http://localhost:1234/v1"
QWEN_MODEL_NAME = "qwen/qwen3.5-9b"
COPILOT_MODEL_NAME = "auto"
INKLING_MODEL_NAME = "inkling-2-mini"

'''
{
    "type": "page",
    "physical_page": 0,
    "printed_page": "",
    "body": [
        {
            "type": "section_header",
            "title": "",
            "level": 0,
            "bbox": [0,0,0,0],
            "footnotes": [
                {
                    "type":"footnote",
                    "text":""
                }
            ]
        },
        {
            "type": "text",
            "text": "",
            "bbox": [0,0,0,0],
            "footnotes": [
                {
                    "type":"footnote",
                    "text":""
                }
            ]
        },
        {
            "type": "image",
            "url": "",
            "bbox": [0,0,0,0],
            "caption": {
                "type":"caption",
                "text": "",
                "footnotes": [
                    {
                        "type":"footnote",
                        "text":""
                    }
                ]
            },
            "footnotes": [
                {
                    "type":"footnote",
                    "text":""
                }
            ]
        },
        {
            "type": "table",
            "url": "",
            "bbox": [0,0,0,0],
            "caption": {
                "type":"caption",
                "text": "",
                "footnotes": [
                    {
                        "type":"footnote",
                        "text":""
                    }
                ]
            },
            "footnotes": [
                {
                    "type":"footnote",
                    "text":""
                }
            ]
        }
    ]
}
'''

PROMPT = """
Analyze the provided PDF page image and return ONLY a valid JSON object matching exactly the provided schema.

The goal is to reconstruct the semantic page structure.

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

Preserve:
- paragraph text
- bullet lists
- numbered lists
- references
- inline notes

Preserve reading order exactly as shown.

Do not summarize, rewrite, normalize, or correct the text.

Keep the original spelling, punctuation, capitalization, symbols, and line breaks where meaningful.

Merge consecutive paragraphs that belong to the same semantic text block.

For image objects:
- fill bbox
- associate the correct caption
- associate the correct footnotes
- associate caption footnotes separately

For table objects:
- fill bbox
- associate the correct caption
- associate the correct footnotes
- associate caption footnotes separately

Preserve the exact reading order of the page.

Associate each caption and footnote with the correct parent object.

Footnotes belonging to captions must be stored in caption.footnotes.
Footnotes belonging to figures/tables must be stored in image.footnotes or table.footnotes.
Footnotes belonging to text or headings must be stored in the corresponding object.

Extract text exactly as displayed for:
- section titles
- text blocks
- captions
- footnotes

Do not summarize any text.

Transcribe paragraph content exactly as displayed.

For text objects:
- text.text must contain the full text of the corresponding text block.

Preserve:
- bullets
- numbering
- special characters
- references
- units
- register names
- code snippets
- URLs
- table references
- figure references

Do not omit text because it appears repetitive.

Text block segmentation rules:

A text object represents a semantic text block.

Create a new text object when:
- a section header is encountered
- an image is encountered
- a table is encountered
- there is a major layout change
- the text clearly belongs to a different topic

Keep together:
- consecutive paragraphs
- bullet lists
- explanatory text following a bullet list
- notes that belong to the same discussion

The text contained in a text object must correspond only to the area covered by its bbox.

A bbox must be:
[left, top, right, bottom]

Coordinates refer to the entire page image.

For figures and tables:
- bbox must cover only the figure/table itself
- do NOT include the caption area in the figure/table bbox

printed_page is the human-visible page number printed on the page.

Return the full string for the page numbering printed on the page.

Ignore page headers and footers except for printed_page.

Use empty arrays when no footnotes exist.

Use empty strings only when text is unreadable.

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
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_data}"},
                    },
                ],
            },
        ],
        temperature=0.1,
        max_tokens=8192,
        stream=False,
    )
    first_choice, *_ = response.choices
    return re.sub(
        r"<think>.*?</think>",
        "",
        first_choice.message.content or "",
        flags=re.DOTALL,
    ).strip()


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
    return re.sub(
        r"<think>.*?</think>",
        "",
        response.data.content,
        flags=re.DOTALL,
    ).strip()


'''
Main
'''
def main() -> int:
    args = parse_args()
    log_file = None
    try:
        pdf_path, output_dir, page_range, threads, total_pages = validate_inputs(
            pdf_raw=args.pdf,
            output_raw=args.output,
            range_values=args.range,
            threads_value=args.threads
        )
        
        script_stem = Path(__file__).stem
        log_file = output_dir / f"{script_stem}.log"

        logging.basicConfig(
            level=logging.WARNING,
            #format="%(asctime)s %(levelname)s %(name)s - %(message)s",
            format="%(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            ],
        )
        logger.setLevel(logging.INFO)
        logging.getLogger("docling").setLevel(logging.WARNING)

        logger.info("")
        logger.info(f"PDF file: {pdf_path}")
        logger.info(f"Pages: {total_pages}")
        logger.info(f"Range: {page_range[0]} - {page_range[1]}" if page_range is not None else "Range: all")
        logger.info("OCR: disabled" if args.no_ocr else "OCR: enabled")
        logger.info(f"Working threads: {args.threads}")
        logger.info("")

        model_name = init_llm_client()
        logger.info(f"LLM provider: {LLM_PROVIDER} ({model_name})")

        pages_dir = output_dir / "Pages"
        pages_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Splitting PDF...")
        page_pdfs = split_pdf_pages(pdf_path, pages_dir)
        logger.info(f"Generated {len(page_pdfs)} page PDFs")

        logger.info("Initializing Docling...")

        converter = create_docling_converter(
            no_ocr=args.no_ocr,
            parallel_threads=threads,
        )

        async def process_pages(copilot_session=None) -> None:
            for page_index, page_pdf in enumerate(page_pdfs, start=1):
                logger.info("")
                logger.info("Processing page %d/%d...", page_index, len(page_pdfs))

                doc = pdf_to_docling_document(
                    page_pdf,
                    converter,
                )
                json_path = page_pdf.with_suffix(".json")
                doc.save_as_json(
                    json_path,
                    image_mode=ImageRefMode.REFERENCED,
                )

                image_path = render_page_image(page_pdf)
                llm_response = await call_llm(image_path, model_name, copilot_session)
                llm_json_path = page_pdf.with_name(f"{page_pdf.stem}_llm.json")
                try:
                    parsed_response = json.loads(llm_response)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"LLM returned invalid JSON for page {page_index}: {exc}"
                    ) from exc
                llm_json_path.write_text(
                    json.dumps(parsed_response, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                logger.info("Saved LLM page structure to %s", llm_json_path)

        if LLM_PROVIDER == "qwen":
            asyncio.run(process_pages())
        else:
            from copilot import CopilotClient

            async def process_with_copilot() -> None:
                async with CopilotClient() as copilot_client:
                    async with await copilot_client.create_session(model=model_name) as session:
                        await process_pages(session)

            asyncio.run(process_with_copilot())

    except (FileNotFoundError, ValueError) as exc:
        logger.info("")
        logger.error("Validation error: %s", exc)
        if log_file is not None:
            logger.info(f"See {log_file}.")
        logger.info("")
        return 1

    except Exception as exc:
        logger.info("")
        logger.error("Error during conversion with Docling or LLM: %s", exc)
        if log_file is not None:
            logger.info(f"See {log_file}.")
        logger.info("")
        return 2

    logger.info("")
    logger.info("Conversion completed SUCCESSFULLY.")
    logger.info(f"See {log_file}.")
    logger.info("")

    return 0



