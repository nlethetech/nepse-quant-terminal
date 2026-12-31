"""Ask NEPSE-Q from the shell, or see how well it reads the practice file.

python -m backend.nepse_q "How is NABIL doing?"
python -m backend.nepse_q "How is NABIL doing?" "and NTC?"
python -m backend.nepse_q --read "How is NABIL doing?"
python -m backend.nepse_q --check
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from backend.nepse_q import answer, in_lines, words
from backend.nepse_q.read import Ground, read_all

PRACTICE = Path(__file__).with_name("questions.txt")
#: the practice file is always read as on this day, so that "last month" means the same every time
PRACTICE_DAY, PRACTICE_LAST = dt.date(2026, 4, 15), dt.date(2026, 4, 13)
SYMBOLS = Path(__file__).resolve().parents[2] / "all_symbols.txt"


def ground() -> Ground:
    listed = SYMBOLS.read_text().split() if SYMBOLS.exists() else []
    return Ground(PRACTICE_DAY, PRACTICE_LAST, frozenset({"NEPSE", *listed, *words.COMPANIES}))


def practice(path: Path = PRACTICE) -> list[tuple[str, str]]:
    """The lines "question | expected reading". Lines that begin with # are remarks."""
    lines = (x.strip() for x in path.read_text(encoding="utf-8").splitlines())
    pairs = (x.rsplit("|", 1) for x in lines if x and not x.startswith("#"))
    return [(q.strip(), expected.strip()) for q, expected in pairs]


def reading_of(line: str, g: Ground) -> str:
    """The reading of a line; " > " parts the questions of one talk, and the last one counts."""
    *before, asked = (x.strip() for x in line.split(" > "))
    return str(read_all(asked, g, before))


def check(path: Path = PRACTICE) -> tuple[int, int, list[tuple[str, str, str]]]:
    """(right, all, the wrong ones as (question, expected, read))."""
    g, pairs = ground(), practice(path)
    wrong = [(q, expected, got) for q, expected in pairs if (got := reading_of(q, g)) != expected]
    return len(pairs) - len(wrong), len(pairs), wrong


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m backend.nepse_q", description="Ask NEPSE-Q a question. It uses fixed rules and no AI model."
    )
    parser.add_argument(
        "question", nargs="*", help="the question; with several, the last one is answered and the others came before it"
    )
    parser.add_argument("--read", action="store_true", help="show how the question is read, not the answer")
    parser.add_argument(
        "--check",
        nargs="?",
        const=str(PRACTICE),
        metavar="FILE",
        help="score the practice file and show the wrong ones",
    )
    args = parser.parse_args(argv)
    if args.check:
        right, total, wrong = check(Path(args.check))
        for q, expected, got in wrong:
            print(f"{q}\n    expected  {expected}\n    read      {got}")
        print(f"{right} of {total} read as expected")
        return 1 if wrong else 0
    if not args.question:
        parser.print_help()
        return 2
    *before, asked = args.question
    print(read_all(asked, ground(), before) if args.read else in_lines(answer(asked, before)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
