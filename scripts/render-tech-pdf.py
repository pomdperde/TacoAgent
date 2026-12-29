#!/usr/bin/env python3
"""Render a Markdown document to PDF with headless Chrome.

The technical docs are maintained as Markdown; the tracked PDF is a build
artifact of this script, so regenerating it must not depend on a remembered
command line or a hand-picked browser path.

Usage:
    python scripts/render-tech-pdf.py
    python scripts/render-tech-pdf.py --source docs/WORKFLOWS.md
    python scripts/render-tech-pdf.py --output build/docs.pdf --keep-html

Requires the optional ``docs`` extra (``pip install -e ".[docs]"``) for the
Markdown parser and any Chromium-based browser (Chrome or Edge).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable

try:
    import markdown
except ImportError:  # pragma: no cover - dependency hint only
    sys.exit('Missing dependency: install the docs extra → pip install -e ".[docs]"')

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "docs" / "TECH_STACK_AND_PROBLEMS.md"
DEFAULT_TITLE = "TacoAgent 技术文档"

CSS = """
@page { size: A4; margin: 16mm 14mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Segoe UI", sans-serif;
  font-size: 10.5pt; line-height: 1.7; color: #1f2328; margin: 0;
}
h1 { font-size: 21pt; margin: 0 0 18px; padding-bottom: 8px; border-bottom: 2px solid #d0d7de; }
h2 { font-size: 15.5pt; margin: 26px 0 10px; padding-bottom: 5px; border-bottom: 1px solid #e5e7eb;
     page-break-after: avoid; }
h3 { font-size: 12.5pt; margin: 18px 0 8px; page-break-after: avoid; }
h4 { font-size: 11pt; margin: 14px 0 6px; page-break-after: avoid; }
p { margin: 7px 0; }
ul, ol { margin: 7px 0 7px 22px; padding: 0; }
li { margin: 3px 0; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 8.8pt; line-height: 1.5; }
th, td { border: 1px solid #d0d7de; padding: 4px 6px; vertical-align: top; text-align: left; }
th { background: #f6f8fa; font-weight: 600; }
tr { page-break-inside: avoid; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
       background: #f6f8fa; padding: 1px 3px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #e5e7eb; border-radius: 4px;
      padding: 8px 10px; margin: 9px 0; page-break-inside: avoid;
      white-space: pre-wrap; word-break: break-word; }
pre code { background: none; padding: 0; font-size: 8.6pt; line-height: 1.5; }
blockquote { margin: 8px 0; padding: 2px 12px; border-left: 3px solid #d0d7de; color: #57606a; }
hr { border: none; border-top: 1px solid #e5e7eb; margin: 18px 0; }
a { color: #0969da; text-decoration: none; }
strong { font-weight: 600; }
"""

BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "msedge",
)


def find_browser(explicit: str | None) -> str:
    """Locate a Chromium-based browser: flag > TACO_CHROME > known paths."""
    for candidate in (explicit, os.environ.get("TACO_CHROME")):
        if candidate:
            resolved = shutil.which(candidate) or (
                candidate if pathlib.Path(candidate).is_file() else None
            )
            if not resolved:
                sys.exit(f"Browser not found: {candidate}")
            return resolved
    for candidate in BROWSER_CANDIDATES:
        resolved = shutil.which(candidate) or (
            candidate if pathlib.Path(candidate).is_file() else None
        )
        if resolved:
            return resolved
    sys.exit(
        "No Chromium-based browser found. Install Chrome/Edge or set TACO_CHROME."
    )


def document_title(text: str) -> str:
    """Use the first level-1 heading as the PDF title."""
    match = re.search(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    return match.group(1).strip() if match else DEFAULT_TITLE


def render_html(text: str, title: str) -> str:
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "toc", "attr_list"],
        output_format="html5",
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n"
        f"<body>\n{body}\n</body>\n</html>\n"
    )


def print_to_pdf(browser: str, page: pathlib.Path, output: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory(prefix="taco-render-") as profile:
        # A throwaway profile keeps the print independent of the user's running
        # browser session (and avoids touching the real profile directory).
        result = subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-first-run",
                "--no-pdf-header-footer",
                "--virtual-time-budget=10000",
                f"--user-data-dir={profile}",
                f"--print-to-pdf={output}",
                page.as_uri(),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
    if result.returncode != 0 or not output.exists():
        sys.stderr.write(f"browser exited with {result.returncode}\n")
        sys.stderr.write((result.stdout or "")[-1500:] + "\n")
        sys.stderr.write((result.stderr or "")[-1500:] + "\n")
        sys.exit("PDF rendering failed")


def page_count(pdf: pathlib.Path) -> int:
    data = pdf.read_bytes()
    return len(re.findall(rb"/Type\s*/Page[^s]", data))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a Markdown document to PDF via headless Chrome.",
    )
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        default=DEFAULT_SOURCE,
        help=f"Markdown file to render (default: {DEFAULT_SOURCE.relative_to(REPO_ROOT)})",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="PDF path (default: the source path with a .pdf suffix)",
    )
    parser.add_argument(
        "--title",
        help="PDF title (default: the first level-1 heading)",
    )
    parser.add_argument(
        "--browser",
        help="Chromium-based browser executable (default: TACO_CHROME or auto-detect)",
    )
    parser.add_argument(
        "--keep-html",
        type=pathlib.Path,
        metavar="PATH",
        help="Also write the intermediate HTML for debugging",
    )
    return parser


def resolve_paths(source: pathlib.Path, output: pathlib.Path | None) -> tuple[pathlib.Path, pathlib.Path]:
    source = source if source.is_absolute() else (pathlib.Path.cwd() / source)
    source = source.resolve()
    if not source.is_file():
        sys.exit(f"Markdown source not found: {source}")
    target = output if output is not None else source.with_suffix(".pdf")
    target = target if target.is_absolute() else (pathlib.Path.cwd() / target)
    target = target.resolve()
    if not target.parent.is_dir():
        sys.exit(f"Output directory does not exist: {target.parent}")
    return source, target


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source, target = resolve_paths(args.source, args.output)
    browser = find_browser(args.browser)
    text = source.read_text(encoding="utf-8")
    html = render_html(text, args.title or document_title(text))
    with tempfile.TemporaryDirectory() as directory:
        page = pathlib.Path(directory) / "document.html"
        page.write_text(html, encoding="utf-8")
        if args.keep_html:
            args.keep_html.write_text(html, encoding="utf-8")
        print_to_pdf(browser, page, target)
    print(f"wrote {target} ({target.stat().st_size} bytes, {page_count(target)} pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
