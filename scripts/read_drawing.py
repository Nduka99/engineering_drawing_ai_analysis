"""Read one drawing (a PDF) into a draft checklist.

    uv run python scripts/read_drawing.py drawing.pdf --mode selectable --out review.json

Selectable mode, the default, reads PDF text locally without OCR and records its page coverage.
Status describes extraction, and a person reviews the draft against the drawing before using it.
OCR mode also reads text drawn as outlines or scanned, as the checklist JSON; it needs the model
files listed in models.json. Set LLAMA_SERVER to the local llama-server executable and supply its
trusted SHA-256 with --server-sha256; models and the OCR character configuration are verified
before startup. Citation topics come from a specification index when one is given with --index.
"""

import argparse
import json
import sys
from pathlib import Path

from drawing_reader import (
    characters,
    checklist,
    drawn_page,
    drawn_text,
    limits,
    llm,
    models,
    reader,
)

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE = ROOT / "src/drawing_reader/export-catalogue.json"
LOG = ROOT / "data/logs/glm-ocr-read.log"
PORT = 8095


def write(value: checklist.Checklist | reader.Report, path: Path | None) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    if path is None:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        sys.stdout.write(text)
    else:
        path.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read a drawing into its checklist (JSON).")
    parser.add_argument("drawing", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("selectable", "ocr"), default="selectable")
    parser.add_argument("--index", type=Path, help="a specification index (JSON), optional")
    parser.add_argument("--server-sha256", help="trusted SHA-256 of the executable for OCR")
    args = parser.parse_args()
    if args.mode == "ocr" and not args.server_sha256:
        print("OCR needs --server-sha256 for the local executable.", file=sys.stderr)
        return 1
    if args.out is not None:
        try:
            same = args.out.resolve() == args.drawing.resolve() or (
                args.out.exists() and args.drawing.exists() and args.out.samefile(args.drawing)
            )
        except OSError:
            print("Could not check the input and output file locations.", file=sys.stderr)
            return 1
        if same:
            print("Choose an output file separate from the drawing.", file=sys.stderr)
            return 1
    try:
        if not args.drawing.is_file():
            raise limits.Refused("the drawing is not a readable file")
        with args.drawing.open("rb") as source:
            data = limits.read_input(source)
    except (limits.Refused, OSError) as error:
        reason = (
            str(error) if isinstance(error, limits.Refused) else "the drawing could not be opened"
        )
        if args.mode == "selectable":
            write(reader.refused(reason), args.out)
        else:
            print(f"refused: {reason}", file=sys.stderr)
        return 1
    index = json.loads(args.index.read_text(encoding="utf-8")) if args.index else {}
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    if args.mode == "selectable":
        result = reader.read_selectable(data, index, catalogue)
        write(result, args.out)
        return int(result["status"] == "refused")
    try:
        pages = characters.read(data)
        models.check_ocr_assets()
        with models.served("glm-ocr", PORT, LOG, program_sha256=args.server_sha256) as url:

            def ask(png: bytes) -> str | None:
                return llm.image_text(url, png)

            drawn = drawn_page.read(data, pages, ask, drawn_text.STEERING_BIAS)
        found = reader.ocr_checklist(data, pages, drawn, index, catalogue)
    except limits.Refused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    write(found, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
