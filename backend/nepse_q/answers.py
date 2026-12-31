"""A reading -> the answer. One function for each kind of question, all of them in the table ANSWERS.

To add a kind: write a function here that takes the reading and the records, give it a name with
``@kind("...")``, and let read.py make a reading of that kind.

What every answer keeps to: it names its day or its quarter, a figure that is missing is said and
never guessed, and there is no advice and no forecast in it.
"""

from __future__ import annotations

import datetime as dt
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from backend.nepse_q.read import OF_MARKET, Reading, in_words
from backend.nepse_q.records import (
    FIGURES,
    Close,
    NoRecord,
    Placed,
    Records,
    Report,
    day,
    grouped,
    number,
    percent,
    rupees,
)

SHOWN = 5  # how many of a list are shown when the person names no number
MOST = 20


@dataclass(frozen=True)
class Answer:
    text: str
    rows: tuple[tuple[str, str], ...] = ()  # (a name, its figures), below the text
    say: tuple[str, ...] = ()  # questions to ask next


Maker = Callable[[Reading, Records], Answer]
ANSWERS: dict[str, Maker] = {}


def kind(name: str) -> Callable[[Maker], Maker]:
    def put(f: Maker) -> Maker:
        ANSWERS[name] = f
        return f

    return put


# ── small helpers ────────────────────────────────────────────────────────────
def _lines(*those: str) -> str:
    return "\n".join(x for x in those if x)


def _and(those: Sequence[str]) -> str:
    return those[0] if len(those) == 1 else f"{', '.join(those[:-1])} and {those[-1]}"


def _level(symbol: str, v: float) -> str:
    return grouped(v, 2) if symbol == "NEPSE" else f"Rs {number(v)}"


def _went(v: float, decimals: int = 1) -> str:
    text = f"{abs(v):.{decimals}f}"
    return "unchanged" if float(text) == 0 else f"{'up' if v > 0 else 'down'} {text}%"


def _a(name: str) -> str:
    return f"{'an' if name in ('ROE', 'EPS') else 'a'} {name}"


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def _whose(sector: str) -> str:
    return in_words(sector) if sector else "companies"


def _year_of(line: Sequence[Close]) -> list[Close]:
    """The closes of the last twelve months of a line."""
    since = (dt.date.fromisoformat(line[-1].day) - dt.timedelta(days=365)).isoformat()
    return [x for x in line if x.day >= since]


def _line(rec: Records, symbol: str) -> list[Close]:
    if not (line := rec.history(symbol)):
        raise NoRecord(f"There is no price of {symbol} on record.")
    return line


def _long(placed: Placed) -> bool:
    return (dt.date.fromisoformat(placed.end) - dt.date.fromisoformat(placed.first)).days > 80


ADJUSTED = "Older prices here are adjusted for bonus shares. Cash dividends are not counted."


# ── price and move ───────────────────────────────────────────────────────────
def _day_line(rec: Records, symbol: str, r: Reading) -> str:
    """ "NABIL closed at Rs 489 on 13 April 2026, down 1.2% from Rs 495 on 9 April 2026." """
    if r.span is None and symbol != "NEPSE" and (now := rec.newest(symbol)) and now.get("ltp"):
        rec.from_web = True
        change = (
            f", {_went(float(now['change_pct']), 2)} from the close before" if now.get("change_pct") is not None else ""
        )
        return f"{symbol} was last at {_level(symbol, float(now['ltp']))} on {day(now['day'])}{change}."
    line = {x.day: x.close for x in _line(rec, symbol)}
    if len(line) == 1:
        ((d, c),) = line.items()
        return f"{symbol} closed at {_level(symbol, c)} on {day(d)}, its only close on record."
    placed = rec.place(r.span, list(line), symbol)
    was, now = line[placed.first], line[placed.end]
    return _lines(
        f"{symbol} closed at {_level(symbol, now)} on {day(placed.end)}, {_went((now / was - 1) * 100, 2)} from {_level(symbol, was)} on {day(placed.first)}.",
        placed.note,
    )


@kind("price")
def price(r: Reading, rec: Records) -> Answer:
    s = r.companies[0]
    return Answer(
        _lines(*(_day_line(rec, x, r) for x in r.companies)),
        say=(f"How did {s} do over 3 months?", f"What is the P/E of {s}?"),
    )


def _move(rec: Records, symbol: str, r: Reading) -> tuple[Placed, float, float]:
    """(its days, the close before, the close after)."""
    line = {x.day: x.close for x in _line(rec, symbol)}
    placed = rec.place(r.span, list(line), symbol)
    return placed, line[placed.first], line[placed.end]


@kind("move")
def move(r: Reading, rec: Records) -> Answer:
    if r.sector:
        return _sector_move(r, rec)
    out, note = [], ""
    for s in r.companies:
        placed, was, now = _move(rec, s, r)
        if placed.one:
            out.append(_day_line(rec, s, r))
            continue
        out.append(
            f"{s} went from {_level(s, was)} on {day(placed.first)} to {_level(s, now)} on {day(placed.end)}, {_went((now / was - 1) * 100)}."
        )
        note = ADJUSTED if _long(placed) and s != "NEPSE" else note
    s = r.companies[0]
    return Answer(
        _lines(*out, note),
        say=(f"Compare {s} and NEPSE over 1 month", f"What was the highest price of {s}?")
        if s != "NEPSE"
        else OF_MARKET[1:],
    )


def _average(rec: Records, sector: str, placed: Placed) -> tuple[float, dict[str, float]]:
    moves = rec.moves(placed, rec.members(sector))
    if not moves:
        raise NoRecord(f"There are no prices of {_whose(sector)} on record for those days.")
    return statistics.fmean(moves.values()), moves


def _sector_move(r: Reading, rec: Records) -> Answer:
    placed = rec.place(r.span)
    mean, moves = _average(rec, r.sector, placed)
    up, down = sum(v > 0 for v in moves.values()), sum(v < 0 for v in moves.values())
    best, worst = max(moves, key=lambda s: moves[s]), min(moves, key=lambda s: moves[s])
    return Answer(
        _lines(
            f"{_upper(in_words(r.sector))} were {_went(mean, 2)} on average from {day(placed.first)} to {day(placed.end)}.",
            placed.note,
            f"Of {len(moves)}, {up} rose and {down} fell. This is the plain average of their moves, not the official index of the sector.",
        ),
        ((f"Best: {best}", percent(moves[best])), (f"Worst: {worst}", percent(moves[worst]))),
        (f"Which {in_words(r.sector)} rose most this month?", f"Which {in_words(r.sector)} have the lowest P/E?"),
    )


@kind("market")
def market(r: Reading, rec: Records) -> Answer:
    """NEPSE on one day, with how many companies rose and fell."""
    text = _day_line(rec, "NEPSE", r)
    placed = _move(rec, "NEPSE", r)[0]
    moves = rec.moves(placed, rec.members())
    if not moves:
        return Answer(text, say=OF_MARKET[1:])
    up, down = sum(v > 0 for v in moves.values()), sum(v < 0 for v in moves.values())
    order = sorted(moves, key=lambda s: moves[s])
    return Answer(
        _lines(text, f"{up} companies rose, {down} fell and {len(moves) - up - down} did not move."),
        (
            ("Rose most", ", ".join(f"{s} {percent(moves[s])}" for s in order[::-1][:3])),
            ("Fell most", ", ".join(f"{s} {percent(moves[s])}" for s in order[:3])),
        ),
        ("How did NEPSE do over 3 months?", "Which sectors rose most this month?"),
    )


@kind("sectors")
def sectors(r: Reading, rec: Records) -> Answer:
    placed = rec.place(r.span)
    every = {
        s: _average(rec, s, placed)[0]
        for s in sorted(set(rec.sectors.values()) - {"Mutual Fund", "Others"})
        if rec.moves(placed, rec.members(s))
    }
    order = sorted(every, key=lambda s: every[s], reverse=r.way != "low")
    first = order[0]
    return Answer(
        _lines(
            f"{_upper(in_words(first))} did {'worst' if r.way == 'low' else 'best'}: {_went(every[first], 2)} on average from {day(placed.first)} to {day(placed.end)}.",
            placed.note,
            "These are plain averages of the companies, not the official indices of the sectors.",
        ),
        tuple((s, percent(every[s], 2)) for s in order[: r.count or len(order)]),
        (f"Which {in_words(first)} {'fell' if r.way == 'low' else 'rose'} most this month?",),
    )


@kind("high_low")
def high_low(r: Reading, rec: Records) -> Answer:
    out = []
    for s in r.companies:
        line, note = _line(rec, s), ""
        if r.span:
            a, b = r.span.first.isoformat(), r.span.last.isoformat()
            those = [x for x in line if a <= x.day <= b]
            if not those:
                raise NoRecord(
                    f"No price of {s} is on record from {day(a)} to {day(b)}. Its prices here run from {day(line[0].day)} to {day(line[-1].day)}."
                )
            if line[0].day > a and (dt.date.fromisoformat(line[0].day) - r.span.first).days > 7:
                note = f"Its prices here begin on {day(line[0].day)}."
            when = f"from {day(a)} to {day(b)}" if not r.span.one else f"on {day(a)}"
        else:
            those = line if r.figure == "ever" else _year_of(line)
            when = (
                f"since {day(line[0].day)}, where the prices here begin,"
                if r.figure == "ever"
                else f"in the year to {day(line[-1].day)}"
            )
        hi, lo, end = max(those, key=lambda x: x.high), min(those, key=lambda x: x.low), those[-1]
        if r.way != "low":
            out.append(f"The highest price of {s} {when} was {_level(s, hi.high)}, on {day(hi.day)}.")
        if r.way != "high":
            out.append(f"The lowest price of {s} {when} was {_level(s, lo.low)}, on {day(lo.day)}.")
        if len(those) > 1:
            out.append(f"It closed at {_level(s, end.close)} on {day(end.day)}.")
        out.append(note)
        if s != "NEPSE" and len(those) > 60:
            out.append("Older prices here are adjusted for bonus shares.")
    return Answer(_lines(*out), say=(f"How is {r.companies[0]} doing?",))


# ── holding companies against each other ─────────────────────────────────────
@kind("compare")
def compare(r: Reading, rec: Records) -> Answer:
    those = r.companies[:6]
    if r.figure in ("pe", "pb", "roe", "eps", "book_value", "market_cap", "dividend_yield", "volume", "turnover"):
        return _compare_figure(r, rec, those)
    if r.figure == "profit":
        return profit(replace(r, companies=those), rec)
    if r.figure:
        raise NoRecord("I can compare moves, profits and figures such as P/E, not that.")
    span = r.span
    ends = [(_move(rec, s, r)[0] if span else None) for s in those]
    common = sorted(set.intersection(*({x.day for x in _line(rec, s)} for s in those)))
    if len(common) < 2:
        raise NoRecord(f"{_and(those)} have no days in common on record.")
    if span:
        placed = rec.place(span, common, _and(those))
    else:  # no days were named: one month and one year
        placed = rec.place(None, common)
        placed = Placed(
            max(
                (d for d in common if d <= (dt.date.fromisoformat(common[-1]) - dt.timedelta(days=30)).isoformat()),
                default=common[0],
            ),
            common[-1],
            False,
        )
    moves = {
        s: (
            next(x.close for x in _line(rec, s) if x.day == placed.end)
            / next(x.close for x in _line(rec, s) if x.day == placed.first)
            - 1
        )
        * 100
        for s in those
    }
    if r.sector:
        moves[_upper(in_words(r.sector))] = _average(rec, r.sector, placed)[0]
    order = sorted(moves, key=lambda s: moves[s], reverse=True)
    a, b = order[0], order[-1]
    same = percent(moves[a]) == percent(moves[b])
    text = f"From {day(placed.first)} to {day(placed.end)} " + (
        f"{_and(order)} moved the same: {percent(moves[a])}."
        if same
        else f"{a} did better than {_and(order[1:])}: {percent(moves[a])} against {_and([percent(moves[x]) for x in order[1:]])}."
    )
    rows = []
    for s in those:
        if s == "NEPSE":
            continue
        shown = [
            f"{FIGURES[k].name} {FIGURES[k].show(x[0])}"
            for k in ("pe", "pb", "roe")
            if (x := rec.figure(k, s)) and (x[0] > 0 or not FIGURES[k].above_zero)
        ]
        rows.append((s, ", ".join([f"last close {_level(s, _line(rec, s)[-1].close)}", *shown])))
    dates = sorted({x[1] for s in those if s != "NEPSE" for k in ("pe", "roe") if (x := rec.figure(k, s))})
    note = next((p.note for p in ends if p and p.note), "")
    return Answer(
        _lines(
            text,
            note,
            f"The figures below are of {day(dates[-1])}." if dates else "",
            ADJUSTED if _long(placed) else "",
        ),
        tuple(rows),
        (*([] if span else [f"Compare {_and(those)} over 1 year"]), f"How is {those[0]} doing?"),
    )


def _compare_figure(r: Reading, rec: Records, those: Sequence[str]) -> Answer:
    f, found, out = FIGURES[r.figure], {}, []
    if r.figure in ("volume", "turnover") and r.span:
        placed = rec.place(r.span)
        got = rec.traded(placed, r.figure == "turnover")
        found = {s: (got[s], placed.end) for s in those if s in got}
    else:
        found = {s: x for s in those if s != "NEPSE" and (x := rec.figure(r.figure, s))}
    out += [_missing(rec, r.figure, s) for s in those if s not in found]
    if not found:
        return Answer(_lines(*out))
    if f.above_zero:
        out += [
            f"The {f.name} of {s} is not above zero: it made no profit, so it cannot be compared."
            for s, x in found.items()
            if x[0] <= 0
        ]
    order = sorted(found, key=lambda s: found[s][0], reverse=True)
    good = [s for s in order if not f.above_zero or found[s][0] > 0]
    head = (
        f"The {f.name} of {good[0]} is the highest and that of {good[-1]} the lowest."
        if len(good) > 1 and f.show(found[good[0]][0]) != f.show(found[good[-1]][0])
        else ""
    )
    if (
        r.sector
        and len(
            mid := [x[0] for x in rec.figures(r.figure, rec.members(r.sector)).values() if x[0] > 0 or not f.above_zero]
        )
        > 2
    ):
        out.append(f"The middle one of {len(mid)} {in_words(r.sector)} is at {f.show(statistics.median(mid))}.")
    return Answer(
        _lines(head, *out),
        tuple((s, f"{f.show(found[s][0])}, of {day(found[s][1])}") for s in order),
        (f"How is {those[0]} doing?",),
    )


# ── lists in an order ────────────────────────────────────────────────────────
def _limit(r: Reading) -> str:
    return f"of {r.limit}" if r.limit.startswith("at ") else r.limit


def _within(limit: str, v: float) -> bool:
    if not limit:
        return True
    side, x = limit.rsplit(" ", 1)
    return {"under": v < float(x), "at most": v <= float(x), "at least": v >= float(x), "over": v > float(x)}[side]


@kind("rank")
def rank(r: Reading, rec: Records) -> Answer:
    if r.figure == "move":
        return _rank_moves(r, rec)
    f, members, notes = FIGURES[r.figure], rec.members(r.sector), []
    when = ""
    if r.figure == "profit":
        year, quarter, values = rec.profits(members)
        when = f"in {_months(quarter)} of {year}"
    elif r.figure in ("volume", "turnover"):
        placed = rec.place(r.span)
        got = rec.traded(placed, r.figure == "turnover")
        values = {s: got[s] for s in members if s in got}
        when = f"on {day(placed.end)}" if placed.one else f"after {day(placed.first)}, up to {day(placed.end)}"
        notes += [
            placed.note,
            "This turnover is the volume times the close, so it is close and not exact."
            if r.figure == "turnover"
            else "",
        ]
    else:
        found = rec.figures(r.figure, members)
        values = {s: v for s, (v, _) in found.items()}
        when = f"on {day(max(d for _, d in found.values()))}" if found else ""
        if r.figure == "dividend_yield":
            notes.append(
                f"This covers only the {len(values)} with a cash dividend of the last eighteen months on record here, each measured against the last close."
            )
    had = len(values)
    if f.above_zero and (bad := sum(v <= 0 for v in values.values())):
        values = {s: v for s, v in values.items() if v > 0}
        notes.append(
            f"{bad} with {_a(f.name)} of zero or less {'is' if bad == 1 else 'are'} left out: they made no profit."
        )
    if r.figure != "dividend_yield" and (none := len(members) - had):
        notes.append(f"{none} of {len(members)} {'has' if none == 1 else 'have'} no such figure on record.")
    if not values:
        raise NoRecord(f"There is no {f.name} of {_whose(r.sector)} on record.")
    order = sorted((s for s in values if _within(r.limit, values[s])), key=lambda s: values[s], reverse=r.way != "low")
    if r.figure == "profit" and r.limit == "under 0":
        shown = order[: r.count or MOST]
        return Answer(
            _lines(
                f"{len(order)} of {len(values)} {_whose(r.sector)} made a loss {when}.", *notes, _more(order, shown, r)
            ),
            tuple((s, f.show(values[s])) for s in shown),
            (f"How is {shown[0]} doing?",) if shown else (),
        )
    if not order:
        return Answer(
            _lines(f"None of the {len(values)} {_whose(r.sector)} has {_a(f.name)} {_limit(r)} {when}.", *notes)
        )
    shown = order[: min(r.count or (MOST if r.limit else SHOWN), MOST)]
    head = (
        f"{len(order)} of {len(values)} {_whose(r.sector)} {'has' if len(order) == 1 else 'have'} {_a(f.name)} {_limit(r)} {when}."
        if r.limit
        else f"{shown[0]} has the {'lowest' if r.way == 'low' else 'highest'} {f.name} of {len(values)} {_whose(r.sector)} {when}: {f.show(values[shown[0]])}."
    )
    if r.figure in ("pe", "pb"):
        notes.append("A low or a high figure alone does not say that a share is cheap or dear.")
    return Answer(
        _lines(head, *notes, _more(order, shown, r)),
        tuple((s, f.show(values[s])) for s in shown),
        (f"How is {shown[0]} doing?", *([f"Compare {shown[0]} and {shown[1]}"] if len(shown) > 1 else [])),
    )


def _more(order: Sequence[str], shown: Sequence[str], r: Reading) -> str:
    """A limit asks for all that fit it, so say when only some are shown."""
    return f"The first {len(shown)} are shown." if r.limit and len(order) > len(shown) else ""


def _rank_moves(r: Reading, rec: Records) -> Answer:
    down = r.way == "low"
    today = r.span is None or r.span.one and r.span.first in (rec.ground.now, rec.today)
    if today and not r.sector and not r.limit and (web := _web_movers(r, rec)):
        return web
    placed = rec.place(r.span)
    moves = rec.moves(placed, rec.members(r.sector))
    if not moves:
        raise NoRecord(f"There are no prices of {_whose(r.sector)} on record for those days.")
    fits = [s for s, v in moves.items() if (v < 0 if down else v > 0) and _within(r.limit, abs(v))]
    order = sorted(fits, key=lambda s: moves[s], reverse=not down)
    verb, when = "fell" if down else "rose", f"from {day(placed.first)} to {day(placed.end)}"
    if not order:
        return Answer(
            _lines(
                f"None of {len(moves)} {_whose(r.sector)} {verb}{f' {r.limit}%' if r.limit else ''} {when}.",
                placed.note,
            )
        )
    shown = order[: min(r.count or (MOST if r.limit else SHOWN), MOST)]
    head = (
        f"{len(order)} of {len(moves)} {_whose(r.sector)} {verb} {r.limit}% {when}."
        if r.limit
        else f"{shown[0]} {verb} most of {len(moves)} {_whose(r.sector)} {when}: {percent(moves[shown[0]])}."
    )
    return Answer(
        _lines(head, placed.note, ADJUSTED if _long(placed) else "", _more(order, shown, r)),
        tuple((s, percent(moves[s])) for s in shown),
        (f"How is {shown[0]} doing?",),
    )


def _web_movers(r: Reading, rec: Records) -> Answer | None:
    """The movers of the day from nepsequant.com, when its day is newer than the records here."""
    found = rec.movers(min(r.count or SHOWN, 10))
    rows = [x for x in found.get("losers" if r.way == "low" else "gainers") or [] if x.get("change_pct") is not None]
    if not rows:
        return None
    rec.from_web = True
    first, verb = rows[0], "fell" if r.way == "low" else "rose"
    return Answer(
        f"{first['symbol']} {verb} most on {day(found['session'])}: {percent(float(first['change_pct']))}.",
        tuple((str(x["symbol"]), percent(float(x["change_pct"]))) for x in rows),
        (f"How is {first['symbol']} doing?",),
    )


# ── a figure ─────────────────────────────────────────────────────────────────
def _missing(rec: Records, what: str, symbol: str) -> str:
    if symbol == "NEPSE":
        return f"NEPSE is an index, so it has no {FIGURES[what].name} of its own here."
    if what == "dividend_yield":
        return f"There is no cash dividend of {symbol} from the last eighteen months on record here, so its yield is not known."
    return f"There is no {FIGURES[what].name} of {symbol} on record here."


@kind("figure")
def figure(r: Reading, rec: Records) -> Answer:
    f = FIGURES[r.figure]
    if r.sector:
        return _figure_of_sector(r, rec)
    out = []
    for s in r.companies:
        if r.figure in ("volume", "turnover"):
            out.append(_traded(rec, s, r))
            continue
        x = rec.figure(r.figure, s)
        if x is None:
            out.append(_missing(rec, r.figure, s))
        elif f.above_zero and x[0] <= 0:
            out.append(
                f"{s} has no meaningful {f.name}: the record of {day(x[1])} gives {f.show(x[0])}, which means it made no profit."
            )
        else:
            out.append(f"The {f.name} of {s} was {f.show(x[0])} on {day(x[1])}.")
            sector = rec.sectors.get(s, "")
            mid = (
                [v for v, _ in rec.figures(r.figure, rec.members(sector)).values() if v > 0 or not f.above_zero]
                if sector and r.figure in ("pe", "pb", "roe")
                else []
            )
            if len(mid) >= 5:
                out.append(f"The middle one of {len(mid)} {in_words(sector)} is at {f.show(statistics.median(mid))}.")
    if r.figure == "dividend_yield":
        out.append(
            "That is the last yearly cash dividend, a percent of the face value of Rs 100, against the last close."
        )
    s = r.companies[0]
    return Answer(
        _lines(*out), say=(f"How is {s} doing?", f"What dividend did {s} pay?") if s != "NEPSE" else OF_MARKET
    )


def _traded(rec: Records, s: str, r: Reading) -> str:
    line = _line(rec, s)
    placed = rec.place(r.span, [x.day for x in line], s)
    those = [x for x in line if placed.first < x.day <= placed.end]
    when = f"on {day(placed.end)}" if placed.one else f"after {day(placed.first)}, up to {day(placed.end)}"
    if s == "NEPSE":
        placed = rec.place(r.span)
        total = sum(rec.traded(placed, r.figure == "turnover").values())
        what = f"{rupees(total)} was traded" if r.figure == "turnover" else f"{grouped(total)} shares were traded"
        return _lines(
            f"{what} on NEPSE {when}.",
            placed.note,
            "It is the volume times the close of every share, so it is close and not exact."
            if r.figure == "turnover"
            else "",
        )
    if r.figure == "volume":
        return _lines(f"{grouped(sum(x.volume for x in those))} shares of {s} were traded {when}.", placed.note)
    return _lines(
        f"About {rupees(sum(x.volume * x.close for x in those))} of {s} was traded {when}.",
        placed.note,
        "It is the volume times the close, so it is close and not exact.",
    )


def _figure_of_sector(r: Reading, rec: Records) -> Answer:
    if r.figure in ("volume", "turnover", "profit", "market_cap"):
        return _sum_of_sector(r, rec)
    f, members = FIGURES[r.figure], rec.members(r.sector)
    found = {s: x for s, x in rec.figures(r.figure, members).items() if x[0] > 0 or not f.above_zero}
    if not found:
        raise NoRecord(f"There is no {f.name} of {_whose(r.sector)} on record.")
    order = sorted(found, key=lambda s: found[s][0])
    out = f"The middle one of {len(found)} {_whose(r.sector)} has {_a(f.name)} of {f.show(statistics.median(v for v, _ in found.values()))} on {day(max(d for _, d in found.values()))}."
    left = len(members) - len(found)
    return Answer(
        _lines(
            out,
            f"{left} of {len(members)} {'has' if left == 1 else 'have'} no {f.name} that can be used." if left else "",
        ),
        (
            ("Highest", ", ".join(f"{s} {f.show(found[s][0])}" for s in order[::-1][:3])),
            ("Lowest", ", ".join(f"{s} {f.show(found[s][0])}" for s in order[:3])),
        ),
        (f"Which {in_words(r.sector)} rose most this month?",),
    )


def _sum_of_sector(r: Reading, rec: Records) -> Answer:
    f, members, note = FIGURES[r.figure], rec.members(r.sector), ""
    if r.figure == "profit":
        year, quarter, values = rec.profits(members)
        when = f"in {_months(quarter)} of {year}"
    elif r.figure == "market_cap":
        found = rec.figures(r.figure, members)
        values, when = (
            {s: v for s, (v, _) in found.items()},
            f"on {day(max(d for _, d in found.values()))}" if found else "",
        )
    else:
        placed = rec.place(r.span)
        got = rec.traded(placed, r.figure == "turnover")
        values, note = {s: got[s] for s in members if s in got}, placed.note
        when = f"on {day(placed.end)}" if placed.one else f"after {day(placed.first)}, up to {day(placed.end)}"
    if not values:
        raise NoRecord(f"There is no {f.name} of {_whose(r.sector)} on record.")
    order = sorted(values, key=lambda s: values[s], reverse=True)
    return Answer(
        _lines(
            f"The {f.name} of {len(values)} {_whose(r.sector)} together was {f.show(sum(values.values()))} {when}.",
            note,
            f"{len(members) - len(values)} of {len(members)} have no such figure on record."
            if len(values) < len(members)
            else "",
            "This turnover is the volume times the close, so it is close and not exact."
            if r.figure == "turnover"
            else "",
        ),
        tuple((s, f.show(values[s])) for s in order[:SHOWN]),
        (f"How is {order[0]} doing?",),
    )


# ── dividends and profit ─────────────────────────────────────────────────────
def _paid(x: dict) -> str:
    parts = [f"{number(float(x[k]))}% {name}" for k, name in (("cash", "cash"), ("bonus", "bonus shares")) if x[k]]
    if not parts and x["cash"] is None and x["bonus"] is None:
        return "no percent on record"
    return " and ".join(parts) or "no cash and no bonus shares"


@kind("dividend")
def dividend(r: Reading, rec: Records) -> Answer:
    out, rows = [], []
    for s in r.companies:
        if s == "NEPSE":
            raise NoRecord("NEPSE is an index: it pays no dividend. Name a company.")
        those = rec.dividends(s)
        if those and r.report:
            those = [y for y in those if y["year"] == r.report]
            if not those:
                out.append(f"No dividend of {s} for {r.report} is on record here.")
                continue
        if those and r.span:
            a, b = r.span.first.isoformat(), r.span.last.isoformat()
            those = [y for y in those if a <= y["day"] <= b]
            if not those:
                out.append(f"No book close of {s} is on record from {day(a)} to {day(b)}.")
                continue
        if not those:
            out.append(
                f"There is no dividend of {s} on record here. Only {rec.dividend_count} companies have one, so this does not mean that it paid none."
            )
            continue
        x = those[0]
        close = (
            f"Its book close was on {day(x['day'])}."
            if x["day"] and x["day"] <= rec.today.isoformat()
            else f"Its book close is on {day(x['day'])}."
            if x["day"]
            else "The day of its book close is not on record."
        )
        if r.figure == "bonus":
            given = next((y for y in those if y["bonus"]), None)
            out.append(
                f"The last bonus shares of {s} on record are {number(float(given['bonus']))}%, for {given['year']}."
                if given
                else f"No bonus shares of {s} are on record here."
            )
            if given is not x:
                out.append(f"For {x['year']} the record shows {_paid(x)}.")
        elif r.figure == "book_close":
            known = next((y for y in those if y["day"]), None)
            out.append(
                f"The last book close of {s} on record {'was' if known['day'] <= rec.today.isoformat() else 'is'} on {day(known['day'])}, for {known['year']}: {_paid(known)}."
                if known
                else f"No book close of {s} is on record here."
            )
        elif r.figure == "rights":
            given = next((y for y in those if y["rights"]), None)
            out.append(
                f"The last right shares of {s} on record are of {given['year']}: {given['rights']}, as the record gives it."
                if given
                else f"No right shares of {s} are on record here."
            )
        else:
            out += [f"For {x['year']} the record of {s} shows {_paid(x)}.", close]
        rows += [
            (
                f"{s} {y['year']}" if len(r.companies) > 1 else y["year"],
                _paid(y) + (f", book close {day(y['day'])}" if y["day"] else ""),
            )
            for y in those[: 4 if len(r.companies) == 1 else 2]
        ]
        if x["cash"] and r.figure == "":
            out.append(
                f"A cash dividend is a percent of the face value: of Rs 100 it is {rupees(float(x['cash']))} a share, before tax."
            )
    s = r.companies[0]
    return Answer(
        _lines(*out, "A dividend announced after the records here were last refreshed is not in this." if rows else ""),
        tuple(rows),
        (f"What is the dividend yield of {s}?", f"How much profit did {s} make?"),
    )


def _months(quarter: int) -> str:
    return {1: "the first 3 months", 2: "the first 6 months", 3: "the first 9 months", 4: "the full year"}.get(
        quarter, "part"
    )


def _said(x: Report) -> str:
    if x.profit is None:
        return "a profit that does not fit its EPS, so it is left out" if x.odd else "no profit on record"
    return f"{'loss' if x.profit < 0 else 'profit'} {rupees(abs(x.profit))}"


@kind("profit")
def profit(r: Reading, rec: Records) -> Answer:
    out, rows = [], []
    for s in r.companies:
        if s == "NEPSE":
            raise NoRecord("NEPSE is an index: it makes no profit. Name a company.")
        every = rec.reports(s)
        q = int(r.report[1]) if r.report.startswith("Q") else 0
        year = r.report[-7:] if "/" in r.report else ""
        those = [x for x in every if (not q or x.quarter == q) and (not year or x.year == year)]
        if not those:
            newest = f" The newest here is Q{every[0].quarter} {every[0].year}." if every else ""
            out.append(f"There is no {r.report + ' ' if r.report else 'quarterly '}report of {s} on record.{newest}")
            continue
        x = those[0]
        if x.profit is None:
            out.append(
                f"The Q{x.quarter} {x.year} report of {s} is on record {'with a profit that does not fit its EPS, so I leave it out' if x.odd else 'without a profit'}."
            )
        else:
            out.append(
                f"{s} made a {'loss' if x.profit < 0 else 'profit'} of {rupees(abs(x.profit))} in {_months(x.quarter)} of {x.year} (Q{x.quarter} report)."
            )
            before = next((y for y in every if y.quarter == x.quarter and int(y.year[:4]) == int(x.year[:4]) - 1), None)
            if before and before.profit is not None and before.profit > 0:
                out.append(
                    f"In the same months of {before.year} it was {rupees(before.profit)}, so it is {_went((x.profit / before.profit - 1) * 100)}."
                )
            else:
                out.append("The same months of the year before are not on record, so I cannot say if it grew.")
        if x.eps is not None:
            out.append(f"EPS: {rupees(x.eps)}{', at the pace of a full year' if x.quarter < 4 else ''}.")
        rows += [
            (
                f"{s + ' ' if len(r.companies) > 1 else ''}Q{y.quarter} {y.year}",
                _said(y) + (f", EPS {rupees(y.eps)}" if y.eps is not None else ""),
            )
            for y in those[: 4 if len(r.companies) == 1 else 1]
        ]
    note = "Profits are counted from the start of the fiscal year." if rows else ""
    s = r.companies[0]
    return Answer(
        _lines(*out, note),
        tuple(rows) if len(rows) > 1 else (),
        (f"What is the P/E of {s}?", f"What dividend did {s} pay?"),
    )


# ── a company as a whole ─────────────────────────────────────────────────────
@kind("how")
def how(r: Reading, rec: Records) -> Answer:
    if len(r.companies) > 1:
        return compare(replace(r, kind="compare"), rec)
    s = r.companies[0]
    if s == "NEPSE":
        return market(r, rec)
    line, rows = _line(rec, s), []
    last = line[-1]
    for name, days_back in (("1 month", 30), ("1 year", 365)):
        since = (dt.date.fromisoformat(last.day) - dt.timedelta(days=days_back)).isoformat()
        if was := next((x for x in reversed(line) if x.day <= since), None):
            rows.append((name, f"{percent((last.close / was.close - 1) * 100)} since {day(was.day)}"))
    year = _year_of(line)
    rows.append(("Year's range", f"{_level(s, min(x.low for x in year))} to {_level(s, max(x.high for x in year))}"))
    sector = rec.sectors.get(s, "")
    for key in ("pe", "roe"):
        f, x = FIGURES[key], rec.figure(key, s)
        if x is None:
            rows.append((f.name, "not on record"))
            continue
        mid = (
            [v for v, _ in rec.figures(key, rec.members(sector)).values() if v > 0 or not f.above_zero]
            if sector
            else []
        )
        beside = f", the middle of {in_words(sector)} is {f.show(statistics.median(mid))}" if len(mid) >= 5 else ""
        rows.append(
            (
                f.name,
                ("not meaningful, it made no profit" if f.above_zero and x[0] <= 0 else f.show(x[0]))
                + f" on {day(x[1])}{beside}",
            )
        )
    if got := rec.reports(s):
        rows.append(("Last report", f"{_said(got[0])} in {_months(got[0].quarter)} of {got[0].year}"))
    if paid := rec.dividends(s):
        rows.append(("Last dividend", f"{_paid(paid[0])} for {paid[0]['year']}"))
    note = "The 1 year move is adjusted for bonus shares and leaves cash dividends out."
    return Answer(
        _lines(
            _day_line(rec, s, r),
            f"It is one of the {in_words(sector)}." if sector else "",
            note if len(rows) > 1 and rows[1][0] == "1 year" else "",
        ),
        tuple(rows),
        (f"How did {s} do over 3 months?", f"Compare {s} and NEPSE", f"How much profit did {s} make?"),
    )


# ── unusual volume ───────────────────────────────────────────────────────────
UNUSUAL, BEFORE, WORTH = 3.0, 20, 2_500_000.0  # three times the average of 20 days, and more than Rs 25 lakh traded


@kind("unusual")
def unusual(r: Reading, rec: Records) -> Answer:
    if r.companies:
        return Answer(
            _lines(*(_against_its_own(rec, s, r) for s in r.companies)),
            say=(f"How is {r.companies[0]} doing?", "Any unusual volume today?"),
        )
    placed = rec.place(r.span)
    if not placed.one:
        raise NoRecord("I look for unusual volume on one day, not over a period.")
    at = rec.days.index(placed.end)
    if at < BEFORE:
        raise NoRecord("There are too few days on record to say what volume is usual.")
    long_ago = Placed(rec.days[max(0, at - BEFORE - 1)], placed.first, False)
    now, was, worth = rec.traded(placed), rec.traded(long_ago), rec.traded(placed, True)
    times = {
        s: now[s] / (was[s] / BEFORE)
        for s in rec.members(r.sector)
        if now.get(s) and was.get(s) and worth.get(s, 0) >= WORTH
    }
    order = sorted((s for s, x in times.items() if x >= UNUSUAL), key=lambda s: times[s], reverse=True)
    rule = f"Unusual here means at least {UNUSUAL:.0f} times the average of the {BEFORE} trading days before, and more than Rs 25,00,000 traded."
    if not order:
        return Answer(_lines(f"No unusual volume among {_whose(r.sector)} on {day(placed.end)}.", placed.note, rule))
    moves = rec.moves(placed, order)
    head = f"{len(order)} of the {_whose(r.sector)} had unusual volume on {day(placed.end)}."
    return Answer(
        _lines(head, placed.note, rule, "It says that many shares changed hands, not why."),
        tuple(
            (s, f"{times[s]:.1f} times its usual volume{', price ' + percent(moves[s]) if s in moves else ''}")
            for s in order[: min(r.count or SHOWN, MOST)]
        ),
        (f"How is {order[0]} doing?",),
    )


def _against_its_own(rec: Records, s: str, r: Reading) -> str:
    line = _line(rec, s)
    placed = rec.place(r.span, [x.day for x in line], s)
    if not placed.one:
        raise NoRecord("I look for unusual volume on one day, not over a period.")
    before = [x.volume for x in line if x.day < placed.end][-BEFORE:]
    if len(before) < BEFORE or not sum(before):
        return f"There are too few days of {s} on record to say what volume is usual."
    now = next(x.volume for x in line if x.day == placed.end)
    times = now / (sum(before) / BEFORE)
    return _lines(
        f"{grouped(now)} shares of {s} were traded on {day(placed.end)}, {times:.1f} times its average of the {BEFORE} trading days before.",
        placed.note,
        f"I call it unusual from {UNUSUAL:.0f} times on, so this is {'unusual' if times >= UNUSUAL else 'not unusual'}.",
    )


# ── the person's own paper book ──────────────────────────────────────────────
@kind("my_shares")
def my_shares(r: Reading, rec: Records) -> Answer:
    held = [h for h in rec.mine.get("holdings") or [] if h.get("symbol") and h.get("qty")]
    if r.companies:
        out = [_one_held(rec, s, next((h for h in held if h["symbol"] == s), None)) for s in r.companies]
        return Answer(_lines(*out), say=("How are my shares doing?", f"How is {r.companies[0]} doing?"))
    if not held:
        return Answer("You hold no shares in this paper book.", say=OF_MARKET)
    rows, worth, paid, left = [], 0.0, 0.0, []
    for h in held:
        last = _last(rec, h)
        if last is None or not h.get("avg_cost"):
            left.append(str(h["symbol"]))
            continue
        worth, paid = worth + last[0] * h["qty"], paid + h["avg_cost"] * h["qty"]
        rows.append(((last[0] / h["avg_cost"] - 1) * 100, h, last))
    if r.way:
        rows.sort(key=lambda x: x[0], reverse=r.way == "high")
    else:
        rows.sort(key=lambda x: x[2][0] * x[1]["qty"], reverse=True)
    if not rows:
        return Answer(
            f"You hold {_and(left)}, but the price or the cost of {'it' if len(left) == 1 else 'them'} is not on record."
        )
    first, dates = rows[0], sorted({x[2][1] for x in rows if x[2][1]})
    when = f" at the prices of {day(dates[-1])}" if dates else " at the prices of the terminal now"
    head = (
        f"{first[1]['symbol']} {'did worst' if r.way == 'low' else 'did best'} of your {len(rows)}: {percent(first[0])} against what you paid{when}."
        if r.way
        else f"Your {len(rows)} paper {'share is' if len(rows) == 1 else 'shares are'} worth {rupees(worth)}{when}. You paid {rupees(paid)}, so that is {percent((worth / paid - 1) * 100)}."
    )
    note = f"Left out, because a price or a cost is missing: {_and(left)}." if left else ""
    return Answer(
        _lines(head, note, "Fees and taxes of a sale are not taken out."),
        tuple(
            (
                str(h["symbol"]),
                f"{grouped(h['qty'])} shares, cost Rs {number(h['avg_cost'])}, last Rs {number(last[0])}, {percent(p)}",
            )
            for p, h, last in rows[:MOST]
        ),
        ("Which of my shares did worst?", f"How is {first[1]['symbol']} doing?"),
    )


def _last(rec: Records, h: dict) -> tuple[float, str] | None:
    """The price of a held share and its day; "" when the terminal gives the price without a day."""
    if h.get("last"):
        return float(h["last"]), ""
    line = rec.history(str(h["symbol"]))
    return (line[-1].close, line[-1].day) if line else None


def _one_held(rec: Records, s: str, h: dict | None) -> str:
    if h is None:
        return f"You do not hold {s} in this paper book."
    last, cost = _last(rec, h), h.get("avg_cost")
    if not last or not cost:
        return (
            f"You hold {grouped(h['qty'])} paper shares of {s}. The {'price' if not last else 'cost'} is not on record."
        )
    when = f" on {day(last[1])}" if last[1] else " now"
    return f"You hold {grouped(h['qty'])} paper shares of {s} at an average cost of Rs {number(cost)}. The price is Rs {number(last[0])}{when}, {percent((last[0] / cost - 1) * 100)} against your cost."


@kind("my_watchlist")
def my_watchlist(r: Reading, rec: Records) -> Answer:
    those = [str(w.get("symbol") if isinstance(w, dict) else w) for w in rec.mine.get("watchlist") or []]
    if not those:
        return Answer("Your watchlist is empty. Add a company with W in the terminal.", say=OF_MARKET)
    rows, dates = [], set()
    for s in those[:MOST]:
        line = rec.history(s)
        if len(line) < 2:
            rows.append((s, "no price on record"))
            continue
        dates.add(line[-1].day)
        rows.append(
            (
                s,
                f"Rs {number(line[-1].close)}, {percent((line[-1].close / line[-2].close - 1) * 100)} on {day(line[-1].day)}",
            )
        )
    return Answer(
        f"You follow {len(those)} {'company' if len(those) == 1 else 'companies'}. Each is shown with its last close.",
        tuple(rows),
        (f"How is {those[0]} doing?",),
    )


@kind("my_trades")
def my_trades(r: Reading, rec: Records) -> Answer:
    every = [
        t
        for t in rec.mine.get("trades") or []
        if (not r.companies or t.get("symbol") in r.companies) and r.way in ("", str(t.get("action")).lower())
    ]
    what = {"buy": "purchase", "sell": "sale"}.get(r.way, "trade")
    whose = f" of {_and(r.companies)}" if r.companies else ""
    if not every:
        return Answer(f"There are no paper {what}s{whose} on record.", say=("How are my shares doing?",))

    def told(t: dict) -> str:
        price = f" at Rs {number(float(t['price']))}" if t.get("price") else ""
        gain = f", {percent(float(t['pnl_pct']))}" if t.get("pnl_pct") is not None else ""
        return f"{'bought' if str(t.get('action')).upper() == 'BUY' else 'sold' if str(t.get('action')).upper() == 'SELL' else str(t.get('action')).lower()} {grouped(float(t.get('qty') or 0))} {t['symbol']}{price}{gain}"

    return Answer(
        f"Your last paper {what}{whose} on record: {told(every[0])} on {day(every[0]['date'])}.",
        tuple((day(t["date"]), told(t)) for t in every[:SHOWN]) if len(every) > 1 else (),
        ("How are my shares doing?",),
    )


# ── what is not answered, and why ────────────────────────────────────────────
@kind("advice")
def advice(r: Reading, rec: Records) -> Answer:
    """No pick and no yes: the figures a person can judge by."""
    no = "I do not say what to buy, sell or hold."
    if r.companies:
        told = how(Reading("how", r.companies), rec)
        return Answer(_lines(f"{no} Here is what is on record.", told.text), told.rows, told.say)
    k = in_words(r.sector) if r.sector else "companies"
    return Answer(
        f"{no} I can put {k} in order by a figure, and you judge.",
        say=(f"Which {k} have the lowest P/E?", f"Which {k} have the highest ROE?", f"Which {k} rose most this month?"),
    )


@kind("forecast")
def forecast(r: Reading, rec: Records) -> Answer:
    s = r.companies[0] if r.companies else "NEPSE"
    return Answer(
        "Nobody can know what comes next, and I do not guess. I can tell what is on record.",
        say=(f"How did {s} do over 3 months?", f"What was the highest price of {s}?"),
    )


@kind("no_record")
def no_record(r: Reading, rec: Records) -> Answer:
    s = r.companies[0] if r.companies else ""
    say = (f"How is {s} doing?", f"What is the P/E of {s}?", f"What dividend did {s} pay?") if s else OF_MARKET
    return Answer(
        f"I have no record of {r.why}. An AI model may help with that: run ./nqt-connect ai setup to add one.", say=say
    )


@kind("meaning")
def meaning(r: Reading, rec: Records) -> Answer:
    return Answer(r.why, say=OF_MARKET[2:])


@kind("hello")
def hello(r: Reading, rec: Records) -> Answer:
    return Answer(
        "I am NEPSE-Q. I answer questions about NEPSE from the records on this computer: prices, moves, P/E and other figures, dividends, profits and your paper shares. I use fixed rules and no AI model.",
        say=OF_MARKET,
    )


@kind("thanks")
def thanks(r: Reading, rec: Records) -> Answer:
    return Answer("Ask the next one whenever you like.", say=OF_MARKET)


@kind("unsure")
def unsure(r: Reading, rec: Records) -> Answer:
    return Answer(r.why, say=r.options)
