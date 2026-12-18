"""Build one document hierarchy from pdf2objects page layout JSON files.

Usage: python layout2hierarchy.py --output ROOT [--range START [END]]
Output: ROOT/<pdf_stem>_hierarchy.json (one document per PDF stem).
Only section_header levels are inferred by Gemini. All other objects retain
input order and original id/type/url; no OCR or multipage merging is performed.
"""
import argparse
import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors, types

logger = logging.getLogger(__name__)
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"
GEMINI_API_KEY =""
RETRY_DELAY_SECONDS = 4
NEXT_REQUEST_DELAY_SECONDS = 3
MAX_CONNECTION_ATTEMPTS = 15
MAX_VALIDATION_ATTEMPTS = 3
LAYOUT_JSON_SUFFIX = "_layout_llm.json"
LEVEL_SCHEMA = {
    "type": "object",
    "properties": {"level": {"type": "integer", "minimum": 1}},
    "required": ["level"],
    "additionalProperties": False,
}
LEVEL_PROMPT = """Infer ONLY the absolute document hierarchy level of the TARGET section_header.
Level 1 is the highest document section level; children have larger levels.
Use the target crop, its position in the full page, numbering when present,
typography, indentation, and the ordered OPEN SECTION STACK with previously
assigned levels. Unnumbered headings are valid; do not assume every title is
numbered. A new peer may close earlier sections; levels need not increase.
The stack represents ancestors/open sections, not the entire document.
Do not transcribe text, create objects or modify identifiers.
Return only JSON: {"level": positive_integer}.
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Root containing Pages/")
    parser.add_argument("--range", nargs="+", type=int, metavar="PAGE")
    return parser.parse_args()


def discover_pages(root: Path, page_range: tuple[int, int] | None):
    pages_dir = root / "Pages"
    if not pages_dir.is_dir():
        raise FileNotFoundError(f"Missing Pages directory: {pages_dir}")
    jobs = []
    for path in pages_dir.glob(f"*/*{LAYOUT_JSON_SUFFIX}"):
        layout = json.loads(path.read_text(encoding="utf-8"))
        physical = layout.get("physical_page")
        if type(physical) is not int or physical < 1:
            raise ValueError(f"Invalid physical_page in {path}")
        if page_range and not (page_range[0] <= physical <= page_range[1]):
            continue
        stem = path.name[:-len(LAYOUT_JSON_SUFFIX)]
        match = re.fullmatch(r"(.+)_page_\d+", stem)
        if not match:
            raise ValueError(f"Unexpected page filename: {path.name}")
        jobs.append((match.group(1), physical, path, path.parent / (stem + ".png"), layout))
    jobs.sort(key=lambda j: (j[0], j[1], str(j[2])))
    seen = set()
    for doc, physical, path, _, _ in jobs:
        if (doc, physical) in seen:
            raise ValueError(f"Duplicate physical page {physical} for {doc}: {path}")
        seen.add((doc, physical))
    return jobs


def make_request(page_png: Path, header_png: Path, target: dict, stack: list[dict]):
    if not page_png.is_file():
        raise FileNotFoundError(f"Missing page image: {page_png}")
    if not header_png.is_file():
        raise FileNotFoundError(f"Missing header artifact: {header_png}")
    context = [{k: h.get(k) for k in ("id", "level", "physical_page", "printed_page", "bbox")}
               for h in stack]
    target_context = {k: target.get(k) for k in ("id", "bbox", "physical_page", "printed_page")}
    return [
        LEVEL_PROMPT,
        "OPEN SECTION STACK (oldest first):\n" + json.dumps(context, ensure_ascii=False),
        "TARGET:\n" + json.dumps(target_context, ensure_ascii=False),
        "FULL PAGE IMAGE:",
        types.Part.from_bytes(data=page_png.read_bytes(), mime_type="image/png"),
        "TARGET SECTION HEADER CROP:",
        types.Part.from_bytes(data=header_png.read_bytes(), mime_type="image/png"),
    ]


def request_level_sync(client, contents):
    response = client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=LEVEL_SCHEMA,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned empty text")
    result = json.loads(response.text)
    level = result.get("level") if isinstance(result, dict) else None
    if type(level) is not int or level < 1:
        raise ValueError(f"Invalid level response: {response.text[:300]}")
    return level


async def infer_level(client, contents):
    for validation_attempt in range(1, MAX_VALIDATION_ATTEMPTS + 1):
        for attempt in range(1, MAX_CONNECTION_ATTEMPTS + 1):
            try:
                return await asyncio.to_thread(request_level_sync, client, contents)
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                transient = code in (429, 500, 503, 504) or any(
                    term in str(exc).upper() for term in ("UNAVAILABLE", "OVERLOADED")
                )
                if not transient or attempt == MAX_CONNECTION_ATTEMPTS:
                    raise
                logger.warning("Gemini transient error (%s), retry %s/%s", code, attempt, MAX_CONNECTION_ATTEMPTS)
                await asyncio.sleep(RETRY_DELAY_SECONDS)
            except (ValueError, json.JSONDecodeError) as exc:
                if validation_attempt == MAX_VALIDATION_ATTEMPTS:
                    raise
                logger.warning("Invalid level response (%s/%s): %s", validation_attempt, MAX_VALIDATION_ATTEMPTS, exc)
                break
    raise RuntimeError("Could not infer level")


def attach_header(node: dict, roots: list, stack: list):
    level = node["level"]
    while stack and stack[-1]["level"] >= level:
        stack.pop()
    if stack:
        stack[-1]["node"]["children"].append(node)
    else:
        roots.append(node)
    stack.append({"id": node["id"], "level": level,
                  "physical_page": node["physical_page"],
                  "printed_page": node["printed_page"],
                  "bbox": node.get("bbox"), "node": node})


async def build_document(client, doc: str, jobs: list):
    roots: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    object_ids = set()
    last_request = False
    for _, physical, path, page_png, layout in jobs:
        logger.info("Processing %s physical page %s", doc, physical)
        printed = layout.get("printed_page")
        if printed is not None and not isinstance(printed, str):
            raise ValueError(f"Invalid printed_page in {path}")
        objects = layout.get("objects")
        if not isinstance(objects, list):
            raise ValueError(f"Invalid objects list in {path}")
        for obj in objects:
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), str) or not isinstance(obj.get("type"), str):
                raise ValueError(f"Invalid object in {path}: {obj!r}")
            if obj["id"] in object_ids:
                raise ValueError(f"Duplicate object ID across pages: {obj['id']}")
            object_ids.add(obj["id"])
            # Keep the original artifact URL and its page-folder context; never extract text.
            node = {k: v for k, v in obj.items() if k not in ("children", "caption", "level")}
            node["physical_page"] = physical
            node["printed_page"] = printed
            node["page_folder"] = path.parent.name
            if obj["type"] == "section_header":
                url = obj.get("url")
                if not isinstance(url, str) or not url:
                    raise ValueError(f"Header {obj['id']} has no artifact URL in {path}")
                # Do not send node references / nested children to the LLM.
                target = {k: node.get(k) for k in ("id", "bbox", "physical_page", "printed_page")}
                contents = make_request(page_png, path.parent / url, target, stack)
                if last_request:
                    await asyncio.sleep(NEXT_REQUEST_DELAY_SECONDS)
                level = await infer_level(client, contents)
                last_request = True
                node["level"] = level
                node["children"] = []
                attach_header(node, roots, stack)
                logger.info("  %s -> level %s", obj["id"], level)
            elif stack:
                stack[-1]["node"]["children"].append(node)
            else:
                roots.append(node)
    return {"type": "document", "document": doc, "objects": roots}


def main():
    args = parse_args()
    try:
        root = Path(args.output).expanduser().resolve()
        page_range = None
        if args.range is not None:
            if len(args.range) not in (1, 2) or args.range[0] < 1:
                raise ValueError("--range requires START [END], with START >= 1")
            page_range = (args.range[0], args.range[1] if len(args.range) == 2 else sys.maxsize)
            if page_range[1] < page_range[0]:
                raise ValueError("END must be >= START")
        logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(root / "layout2hierarchy.log", mode="w", encoding="utf-8")
        ])
        jobs = discover_pages(root, page_range)
        if not jobs:
            raise FileNotFoundError("No matching page layout JSON files")
        key = GEMINI_API_KEY
        client = genai.Client(api_key=key) if key else None
        async def run():
            for doc in sorted({job[0] for job in jobs}):
                doc_jobs = [job for job in jobs if job[0] == doc]
                result = await build_document(client, doc, doc_jobs)
                dest = root / f"{doc}_hierarchy.json"
                temp = dest.with_suffix(".json.tmp")
                temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                temp.replace(dest)
                logger.info("Saved %s", dest)
        asyncio.run(run())
        return 0
    except Exception as exc:
        logger.error("Hierarchy reconstruction failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
