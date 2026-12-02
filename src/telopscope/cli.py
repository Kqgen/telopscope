# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import sys

from .api import analyze
from .messages import text as msg


def _region(raw: str) -> tuple[int, int, int, int]:
    parts = [int(float(v)) for v in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(msg("region_arg"))
    return parts[0], parts[1], parts[2], parts[3]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="telopscope", description="Estimate caption styles and export JSON / CSS / SVG.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("analyze", help="analyze one image")
    run.add_argument("image")
    run.add_argument("--region", type=_region, help="x0,y0,x1,y1 around the caption (with a small margin)")
    run.add_argument("--text", help="caption text; enables typeface matching")
    run.add_argument("--font-dir", action="append", dest="font_dirs", help="font folder to match against (repeatable)")
    run.add_argument("--font-cache", help="path of the font index cache (.npz)")
    run.add_argument("--out", help="write JSON here (default: stdout)")
    run.add_argument("--css", help="write CSS here")
    run.add_argument("--svg", help="write SVG here")
    run.add_argument("--quiet", action="store_true", help="do not print progress")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    progress = None if args.quiet else (lambda pct, detail: print(f"[{pct:3d}%] {detail}", file=sys.stderr))
    result = analyze(args.image, region=args.region, text=args.text, font_dirs=args.font_dirs,
                     font_cache=args.font_cache, progress=progress)
    data = result.to_json(args.out)
    if args.out is None:
        sys.stdout.write(data)
    if args.css:
        result.to_css(args.css)
    if args.svg:
        result.to_svg(args.svg, text=args.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
