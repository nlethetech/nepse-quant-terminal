"""NEPSE-Q: answers typed questions about NEPSE from the records, by fixed rules and without an AI model.

    from backend.nepse_q import answer
    answer("How is NABIL doing?").text

A question goes through four files: words.py and days.py know the words, read.py makes a small typed
reading of the question, records.py finds the figures, and answers.py writes the answer. The guide is
docs/NEPSE_Q.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from backend.nepse_q.answers import ANSWERS, Answer
from backend.nepse_q.read import Reading, read_all
from backend.nepse_q.records import NoRecord, Records, day

__all__ = ["Answer", "Reading", "Records", "answer", "in_lines"]

REFRESH = "python scripts/ingestion/deterministic_daily_ingestion.py"
_NO_FIGURES = frozenset({"hello", "thanks", "meaning", "unsure", "forecast", "no_record", "my_trades"})


def answer(question: str, before: Sequence[str] = (), records: Records | None = None) -> Answer:
    """Answer one question. ``before`` holds the questions that came before it, oldest first."""
    try:
        rec = records or Records()
    except NoRecord as exc:
        return Answer(str(exc))
    try:
        reading = read_all(question, rec.ground, before)
        try:
            said = ANSWERS[reading.kind](reading, rec)
        except NoRecord as exc:
            said = Answer(str(exc))
        if rec.old and not rec.from_web and reading.kind not in _NO_FIGURES:
            said = replace(
                said,
                text=f"{said.text}\nThe newest prices on this computer are of {day(rec.days[-1])}. To refresh them, run: {REFRESH}",
            )
        return said
    finally:
        if records is None:
            rec.close()


def in_lines(said: Answer) -> str:
    """An answer as plain text, for a terminal."""
    wide = max((len(name) for name, _ in said.rows), default=0)
    out = [said.text, *(f"  {name:<{wide}}  {value}" for name, value in said.rows)]
    if said.say:
        out.append("You can ask: " + " ".join(said.say))
    return "\n".join(out)
