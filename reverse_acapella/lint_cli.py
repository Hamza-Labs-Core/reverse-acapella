"""`python -m reverse_acapella.lint_cli "line" ...` or `-f lines.txt` (one voice line per line)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from reverse_acapella.arabic_lint import lint_lines


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="reverse-acapella-lint", description="Lint fully-marked Arabic voice lines.")
    p.add_argument("lines", nargs="*", help="Voice lines to check")
    p.add_argument("-f", "--file", help="Text file with one voice line per line")
    a = p.parse_args(argv)
    lines = list(a.lines)
    if a.file:
        lines += Path(a.file).read_text(encoding="utf-8").splitlines()
    results = lint_lines(lines)
    bad = 0
    for r in results:
        bad += not r.ok
        print(("ok   " if r.ok else "FAIL ") + r.line + "".join(f"\n     - {x}" for x in r.problems))
    print(f"\n{bad} of {len(results)} lines fail")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
