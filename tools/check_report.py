"""Check a Markdown report: footnotes are defined and used, image paths point to real files.

Usage: uv run python tools/check_report.py REPORT.md
"""

import re
import sys
from pathlib import Path

FOOTNOTE_DEFINITION = re.compile(r"^\[\^([^\]]+)\]:", re.MULTILINE)
FOOTNOTE_REFERENCE = re.compile(r"\[\^([^\]]+)\](?!:)")
MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_IMAGE = re.compile(r"<img\s[^>]*src=\"([^\"]+)\"")
REMOTE = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def image_problems(text, base):
    """Messages for local image paths in `text` that do not exist relative to `base`."""
    paths = sorted(
        {match.start(): match.group(1) for pattern in (MARKDOWN_IMAGE, HTML_IMAGE)
         for match in pattern.finditer(text)}.items()
    )
    return [
        f"image {target} does not exist"
        for _, target in paths
        if not REMOTE.match(target) and not (base / target).exists()
    ]


def check_report(path):
    """Problems found in the report at `path`, one message each; empty when the report passes."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    defined = dict.fromkeys(FOOTNOTE_DEFINITION.findall(text))
    referenced = dict.fromkeys(FOOTNOTE_REFERENCE.findall(text))
    return [
        f"footnote [^{name}] is referenced but not defined"
        for name in referenced
        if name not in defined
    ] + [
        f"footnote [^{name}] is defined but never referenced"
        for name in defined
        if name not in referenced
    ] + image_problems(text, path.parent)


def main(argv=None):
    """Print each problem of each report given on the command line.

    Returns the exit code: 0 when every report passes, 1 on any problem, 2 when no report is given.
    """
    names = sys.argv[1:] if argv is None else argv
    if not names:
        print("usage: check_report.py REPORT.md [REPORT.md ...]", file=sys.stderr)
        return 2
    failed = False
    for name in names:
        problems = check_report(name)
        failed = failed or bool(problems)
        for line in problems or ["OK"]:
            print(f"{name}: {line}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
