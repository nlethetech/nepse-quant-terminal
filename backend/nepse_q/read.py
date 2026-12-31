"""A typed question -> a small typed reading. No record is opened here and no model is asked.

    read("Which banks have the lowest P/E?", ground)
    -> Reading(kind="rank", sector="Commercial Banks", figure="pe", way="low")

``pieces`` takes the question apart: every pattern of words.py that fits takes its words out of the
text, and what is left over at the end was not understood. ``_whole`` makes a reading of the pieces.
``_changed`` reads a question that goes on from the one before it ("and NTC?", "last month?").

The one rule here: when a word that matters is left over, or two things are asked at once, the
reading is "unsure" and says why. A neighbouring question is never answered in its place.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from backend.nepse_q import days, words
from backend.nepse_q.days import Span
from backend.nepse_q.words import word

OLD_AFTER_DAYS = 7  # prices older than this are called old, and "last week" is counted from them


@dataclass(frozen=True)
class Ground:
    """What a question is read against."""

    today: dt.date
    last: dt.date  # the newest day with prices
    names: frozenset[str]  # every symbol on record

    @property
    def now(self) -> dt.date:
        return self.last if (self.today - self.last).days > OLD_AFTER_DAYS else self.today


@dataclass(frozen=True)
class Reading:
    """What is asked. ``kind`` is a key of answers.ANSWERS."""

    kind: str
    companies: tuple[str, ...] = ()  # symbols; "NEPSE" is the index
    sector: str = ""
    figure: str = ""  # a key of records.FIGURES, "move", or a part of a dividend
    way: str = ""  # "high" or "low": which end of a list; "buy" or "sell": which of your trades
    span: Span | None = None
    count: int = 0
    limit: str = ""  # "under 15", "over 5", "at least 10", "at most 10"
    report: str = ""  # "Q2", "2081/82", "Q2 2081/82"
    why: str = ""  # why it could not be read, or what the word means
    options: tuple[str, ...] = ()  # questions that can be answered

    def __str__(self) -> str:
        """The form of questions.txt: "rank sector=Commercial Banks figure=pe way=low"."""
        shown = (
            ("companies", ",".join(self.companies)),
            ("sector", self.sector),
            ("figure", self.figure),
            ("way", self.way),
            ("span", self.span),
            ("count", self.count),
            ("limit", self.limit),
            ("report", self.report),
        )
        return " ".join([self.kind, *(f"{k}={v}" for k, v in shown if v)])


@dataclass
class Pieces:
    asked: str
    text: str = ""  # in English, before anything was taken out of it
    companies: tuple[str, ...] = ()
    nepse: bool = False
    sector: str = ""
    sectors: bool = False  # the word "sector" itself: "which sectors rose"
    figures: tuple[str, ...] = ()
    topics: frozenset[str] = frozenset()
    not_held: str = ""
    span: Span | None = None
    count: int = 0
    limit: str = ""
    report: str = ""
    twice: str = ""  # a number, a year or a quarter that was named more than once, each time another one
    high: bool = False
    low: bool = False
    mine: str = ""  # "shares", "watchlist" or "trades"
    points: bool = False
    which: bool = False
    only: str = ""  # "average", "history", "total": words that fit a few kinds of question only
    unknown: tuple[str, ...] = ()
    near: tuple[str, ...] = ()
    things: tuple[str, ...] = field(default=())  # what is asked for by name; more than one is too many

    @property
    def subject(self) -> bool:
        return bool(self.companies or self.nepse or self.sector or self.mine)


# ── taking a question apart ──────────────────────────────────────────────────
_LIMIT = re.compile(
    r"\b(?P<op>under|below|less than|lower than|at most|over|above|more than|higher than|greater than|at least) (?:rs\.? ?)?(?P<v>\d[\d,]*(?:\.\d+)?)(?: ?(?:%|per ?cent\b|percent\b|times\b))?",
    re.I,
)
_UNDER = re.compile(r"under|below|less|lower|at most")
_COUNT_WORDS = {"three": 3, "five": 5, "ten": 10}
_COUNT = re.compile(
    r"\btop (?P<a>\d{1,2}|three|five|ten)\b|\b(?P<b>\d{1,2}|three|five|ten) (?=(?:best|worst|top|biggest|largest|highest|lowest|cheapest|most|least|companies|stocks|shares|banks|gainers|losers|hydro|micro|hotels?|life|non)\b)",
    re.I,
)
_QUARTER = re.compile(r"\bq(?P<n>[1-4])\b|\b(?P<w>first|second|third|fourth|1st|2nd|3rd|4th) quarter\b", re.I)
_YEAR = re.compile(
    r"(?:\b(?:fy|fiscal year|financial year) ?)?(?<![\d/-])(?:20|0)?(?P<a>[789]\d) ?[/-] ?(?:20|0)?(?P<b>[789]\d)(?![\d/-])",
    re.I,
)
_ORDER = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
_TELL_ME = re.compile(
    r"\b(tell|show|give|let) (?:me|us)\b|\bi (?:want|would like|need) (?:to )?(?:know|see)?\b|\bmy (?:question|friend)\b",
    re.I,
)
_SECTOR_WORD = word(r"sectors?|industr(?:y|ies)")
_ONLY = word(r"averages?|mean|median|typical|history|total")
_WHICH_DAY = re.compile(r"\b(?:which|what|best|worst) (?:days?|weeks?|months?|years?)\b", re.I)
_LIST = re.compile(r"\blist\b", re.I)
_WHICH_OF_THEM = re.compile(r"\bwhich (?:one|of (?:them|these|those))\b", re.I)
_HOW_MANY = re.compile(r"\bhow many\b", re.I)
_WHEN = re.compile(r"\bwhen\b", re.I)
_ONES = r"(?:compan\w+|stocks?|shares?|scrips?|banks?|hydro\w*|microfinances?|insurers?|insurance|hotels?|funds?|manufactur\w+)"
_WHICH_ONES = re.compile(
    rf"\b(?:which|list|top)\b.*\b{_ONES}\b|\b(?:what|show) (?:\w+ ){{0,2}}(?<!of ){_ONES}\b|\b(?:gainers?|losers?|winners?)\b|\b(?:companies|stocks) (?:that|with|which)\b",
    re.I,
)


def pieces(asked: str, g: Ground, corrected: bool = False) -> Pieces:
    p = Pieces(asked)
    named, t = words.companies_in(words.plain(asked), g.names)
    p.companies = tuple(s for s in named if s != "NEPSE")
    p.nepse = "NEPSE" in named

    def take(pattern: re.Pattern[str]) -> re.Match[str] | None:
        """The first place the pattern fits. All its places are blanked out."""
        nonlocal t
        m = pattern.search(t)
        if m and pattern in (_YEAR, _QUARTER, _LIMIT, _COUNT):
            named = dict.fromkeys(" ".join(x[0].lower().split()) for x in pattern.finditer(t))
            if len(named) > 1:  # only the first is kept, so the question must not be answered
                p.twice = p.twice or " and ".join(named)
        if m:
            t = pattern.sub(lambda x: " " * len(x[0]), t)
        return m

    if m := take(_YEAR):
        p.report = f"20{m['a']}/{m['b']}" if (int(m["b"]) - int(m["a"])) % 100 == 1 else ""
    if m := take(_QUARTER):
        p.report = " ".join(filter(None, (f"Q{m['n'] or _ORDER[m['w'].lower()]}", p.report)))
    p.span, t = days.find(t, g.today, g.now, g.last)
    t = words.english(re.sub(r"(?<!\w)'s\b", "  ", t))
    p.text = t
    p.points = bool(take(words.POINTS))
    t = _TELL_ME.sub(" show ", t)
    if m := take(_LIMIT):
        op = m["op"].lower()
        side = op if op.startswith("at ") else "under" if _UNDER.match(op) else "over"
        p.limit = f"{side} {m['v'].replace(',', '')}"
    if m := take(_COUNT):
        n = (m["a"] or m["b"]).lower()
        p.count = _COUNT_WORDS.get(n) or int(n)
    p.which = bool(_WHICH_ONES.search(t))
    p.sectors = bool(_SECTOR_WORD.search(t))
    of_high_low = dict(words.TOPICS)["high_low"]
    ends = of_high_low.sub(" ", t) if p.companies or p.nepse else t
    p.high, p.low = bool(words.HIGH.search(ends)), bool(words.LOW.search(ends))
    p.not_held = next((name for pattern, name in words.NOT_HELD if take(pattern)), "")
    mine, hold = bool(words.MINE.search(t)), words.HOLD.search(t)
    if words.WATCHLIST.search(t) and (mine or "watch" in t.lower()):
        p.mine = "watchlist"
    elif mine and words.TRADES.search(t):
        p.mine = "trades"
    elif mine or hold and re.match(r"portfolio|holding|paper", hold[0], re.I):
        p.mine = "shares"
    if p.mine:
        for pattern in (words.WATCHLIST, words.TRADES, words.HOLD, words.MINE):
            take(pattern)
    p.figures = tuple(name for pattern, name in words.FIGURES if take(pattern))
    p.sector = next((name for pattern, name in words.SECTORS if take(pattern)), "")
    p.nepse = bool(take(words.MARKET)) or p.nepse
    if p.companies or p.nepse:  # "the highest price of NABIL"; in a list "highest price" is an order
        order = words.TOPICS
    else:
        order = [x for x in words.TOPICS if x[0] != "high_low"]
    p.topics = frozenset(name for name, pattern in order if take(pattern))
    take(words.HIGH), take(words.LOW)
    if m := take(_ONLY):
        p.only = m[0].lower()
    p.unknown = tuple(
        w
        for w in re.findall(r"[\w\u0900-\u097f/%&'-]*[\w\u0900-\u097f%]+", t)
        if w.lower().removesuffix("'s") not in words.FILLER
    )
    if p.unknown and not corrected and (better := words.spelled_right(p.unknown)):
        fixed = words.plain(asked)
        for wrong, right in better.items():
            fixed = re.sub(rf"(?<!\w){re.escape(wrong)}(?!\w)", right, fixed)
        return replace(pieces(fixed, g, corrected=True), asked=asked)
    if p.unknown:
        p.near = tuple(words.near_companies(p.unknown, g.names - {"NEPSE"}))
    p.things = _things(p)
    return p


def _things(p: Pieces) -> tuple[str, ...]:
    """What is asked for by its name, in the words of the person: ("P/E", "dividends")."""
    t, out = p.topics, list(p.figures)
    if t & {"dividend", "bonus", "book_close", "rights"}:
        out.append("dividend")
    if t & {"profit", "loss"} and "eps" not in out and not p.mine:
        out.append("profit")
    if "unusual" in t:
        out = [x for x in out if x not in ("volume", "turnover")] + ["unusual"]
    if "high_low" in t:
        out.append("high_low")
    if "price" in t and not t & {"high_low", "rose", "fell", "moved", "compare"} and not p.mine:
        out.append("price")
    return tuple(out)


# ── questions to press when one was not understood ───────────────────────────
OF_COMPANY = ("How is {s} doing?", "What is the P/E of {s}?", "What dividend did {s} pay?")
OF_SECTOR = ("How did {s} do over 1 month?", "Which {s} have the lowest P/E?", "Which {s} rose most this month?")
OF_MARKET = ("How did NEPSE do today?", "Which companies rose most today?", "Which banks have the lowest P/E?")
THING = {
    "pe": "P/E",
    "pb": "P/B",
    "eps": "EPS",
    "roe": "ROE",
    "book_value": "book value",
    "market_cap": "market value",
    "dividend_yield": "dividend yield",
    "high_low": "highest and lowest price",
    "unusual": "unusual volume",
    "dividend": "dividends",
    "move": "price move",
}
_ASK = {
    "dividend": "What dividend did {s} pay?",
    "profit": "How much profit did {s} make?",
    "high_low": "What was the highest price of {s}?",
    "unusual": "Is the volume of {s} unusual?",
    "price": "What is the price of {s}?",
}


def in_words(sector: str) -> str:
    """Commercial Banks -> commercial banks; Hydropower -> hydropower companies."""
    s = sector.lower().replace(" & ", " and ")
    return (
        s
        if s.endswith("banks")
        else "mutual funds"
        if s == "mutual fund"
        else "hotels and tourism companies"
        if s.startswith("hotels")
        else "other companies"
        if s == "others"
        else f"{s} companies"
    )


def options(p: Pieces, before: Reading | None = None) -> tuple[str, ...]:
    """Up to three questions near to one that was not understood."""
    those = p.companies or tuple(s for s in (before.companies if before and not p.subject else ()) if s != "NEPSE")
    if those:
        named = [_ASK.get(x, f"What is the {THING.get(x, x)} of {{s}}?") for x in p.things]
        return tuple(dict.fromkeys(q.format(s=those[0]) for q in (*named, *OF_COMPANY)))[:3]
    if p.sector:
        return tuple(q.format(s=in_words(p.sector)) for q in OF_SECTOR)
    return ("How are my shares doing?", *OF_MARKET[:2]) if p.mine else OF_MARKET


def _unsure(p: Pieces, why: str, before: Reading | None = None, those: Sequence[str] = ()) -> Reading:
    return Reading("unsure", why=why, options=tuple(those) or options(p, before))


# ── what is asked ────────────────────────────────────────────────────────────
def _whole(p: Pieces, g: Ground) -> Reading:
    """The reading of a question by its own words."""
    asked, t = words.WAS_GOOD.sub("~", p.asked), p.topics
    book_close = "dividend" in p.things and _WHEN.search(asked)  # "when will NTC close its books?" is on record
    to_come = not book_close and bool(words.FUTURE.search(asked) or re.search(r"\bwill\b", asked, re.I))
    if to_come:
        return Reading("forecast", p.companies[:1] or (("NEPSE",) if p.nepse else ()))
    if words.ADVICE.search(asked) and not (
        p.span and not re.search(r"\b(?:buy|sell|hold|invest|kin\w*|bech\w*)\b", asked, re.I)
    ):
        return Reading("advice", p.companies, p.sector)
    if p.not_held:
        return Reading("no_record", p.companies[:1], p.sector, why=p.not_held)
    if any(w.lower().startswith("insur") for w in p.unknown):
        return _unsure(
            p,
            "Life insurance or non-life insurance? They are two sectors.",
            those=[f"Which {k} insurance companies have the lowest P/E?" for k in ("life", "non-life")],
        )
    if p.unknown and p.sector and any(pattern.search(" ".join(p.unknown)) for pattern, _ in words.SECTORS):
        return _unsure(p, "I can read one sector at a time.")
    if p.unknown:
        if p.near and not p.companies:
            return _unsure(
                p,
                f'I do not know "{p.unknown[0]}". Did you mean one of these?',
                those=[f"How is {s} doing?" for s in p.near],
            )
        return _unsure(p, f'I did not understand "{" ".join(p.unknown[:4])}", so I do not want to guess.')
    if len(p.things) > 1:
        return _unsure(p, f"That asks for {_and([THING.get(x, x) for x in p.things])} at once. Ask for one at a time.")
    if p.mine:
        return _of_mine(p)
    if p.points and not p.subject:
        return _unsure(p, "I do not know which company you mean. Name it.")
    those = (*p.companies, *(("NEPSE",) if p.nepse and (p.companies or not p.sector and not p.which) else ()))
    r = _of_companies(p, those) if those else _of_many(p, g)
    if r.kind == "unsure":
        return r
    if _WHEN.search(p.text) and r.kind not in ("dividend", "high_low", "profit", "unusual"):
        return _unsure(
            p,
            "I cannot look for the day on which something happened, except a book close, a report, or the highest and lowest price.",
        )
    if _WHICH_DAY.search(p.text):
        return _unsure(
            p,
            "I cannot look for the day or the month on which something happened, except the highest and lowest price.",
        )
    if _LIST.search(p.text) and r.kind in ("move", "how", "market"):
        return _unsure(p, "I can list companies in the order of a figure or of their moves. Say which.")
    if _HOW_MANY.search(p.text) and r.kind != "market" and r.figure != "volume" and not r.limit:
        return _unsure(p, "I cannot count that.")
    if p.report and r.kind != "profit" and not (r.kind == "dividend" and "Q" not in p.report):
        return _unsure(
            p,
            "I only know quarters and fiscal years for the profit of a company.",
            those=[f"How much profit did {s} make in {p.report}?" for s in p.companies[:1]],
        )
    if p.twice:
        return _unsure(p, f"That names {p.twice} at once. Ask for one at a time.")
    if p.limit and r.kind != "rank" or p.count and r.kind not in ("rank", "sectors", "unusual"):
        return _unsure(p, "I did not understand the number in that question.")
    fits = {"history": r.kind in ("dividend", "profit"), "total": r.kind in ("figure", "profit", "rank")}
    if p.only and not fits.get(p.only, r.kind == "figure" and bool(r.sector)):
        return _unsure(p, f'I did not understand "{p.only}" in that question.')
    if "quarter" in t and r.kind != "profit":
        return _unsure(
            p,
            'I did not understand "quarter": I read it only for the profit of a company. For prices, ask over 3 months.',
        )
    if p.span and r.span is None:
        return _unsure(p, f"I have that figure only as it stands now, not for {_when(p.span)}.")
    return r


def _when(span: Span) -> str:
    # not %-d: Windows does not know it
    first, last = (f"{d.day} {d:%B %Y}" for d in (span.first, span.last))
    return first if span.one else f"{first} to {last}"


def _and(those: Sequence[str]) -> str:
    return those[0] if len(those) == 1 else f"{', '.join(those[:-1])} and {those[-1]}"


def _of_mine(p: Pieces) -> Reading:
    """The person's own paper shares, watchlist and trades."""
    if p.mine == "trades":
        bought, sold = bool(words.BOUGHT.search(p.text)), bool(words.SOLD.search(p.text))
        return (
            Reading("my_trades", p.companies, way="" if bought == sold else "buy" if bought else "sell")
            if not p.things and not p.span
            else _unsure(p, "I can only show your latest paper trades.", those=["What did I buy last?"])
        )
    if p.things or p.sector or p.limit or p.report:
        return _unsure(
            p,
            f"I cannot work out {THING.get(p.things[0], p.things[0]) if p.things else 'that'} for your own shares. Ask it of one company.",
        )
    if p.span:
        return _unsure(
            p,
            "I know what your paper shares are worth now and what you paid, not what they earned over a period.",
            those=["How are my shares doing?"],
        )
    if p.mine == "watchlist":
        return Reading("my_watchlist")
    lost, won = "fell" in p.topics or p.low, "rose" in p.topics or "profit" in p.topics or p.high
    way = "" if p.companies or not (p.high or p.low) else "low" if lost else "high" if won else ""
    return Reading("my_shares", p.companies, way=way)


def _of_companies(p: Pieces, those: tuple[str, ...]) -> Reading:
    """One company, several, or NEPSE."""
    t, thing, only_index = p.topics, (p.things or ("",))[0], those == ("NEPSE",)
    if only_index and thing not in ("", "price", "high_low", "volume", "turnover", "unusual"):
        return _of_many(p, None)
    if only_index and (p.which or p.limit or p.sectors and (t & {"rose", "fell"} or p.high or p.low)):
        return _of_many(p, None)
    if thing == "dividend":
        part = next((x for x in ("bonus", "book_close", "rights") if x in t and "dividend" not in t), "")
        return Reading("dividend", those, figure=part, span=p.span, report=p.report)
    if thing == "profit" or thing == "eps" and (p.report or "quarter" in t):
        return Reading("profit", those, report=p.report)
    if thing == "high_low":
        ever = bool(re.search(r"\ball[- ]time\b|\bever\b|\brecord\b", p.text, re.I))
        ends = dict(words.TOPICS)["high_low"].findall(p.text)
        up, down = (
            any(re.search(r"high|max|peak|top|record", x, re.I) for x in ends),
            any(re.search(r"low|min", x, re.I) for x in ends),
        )
        return Reading(
            "high_low",
            those,
            figure="ever" if ever and not p.span else "",
            way="" if up == down else "high" if up else "low",
            span=p.span,
        )
    if thing == "unusual":
        return Reading("unusual", () if only_index else those, span=p.span)
    if "compare" in t or len(those) > 1 and thing != "price":
        if p.sector and len(those) == 1 or len(those) > 1:
            return Reading("compare", those, p.sector, "" if thing in ("", "price") else thing, span=p.span)
        return _unsure(
            p,
            f"Compare {those[0]} with what? Name two companies.",
            those=[f"Compare {those[0]} and NEPSE", f"How is {those[0]} doing?"],
        )
    if p.sector and not only_index:
        return _unsure(p, "That names a company and a sector. Ask about one of them, or compare the two.")
    if thing in ("volume", "turnover"):
        return Reading("figure", those, figure=thing, span=p.span)
    if thing and thing != "price":
        return Reading("figure", those, figure=thing)
    if only_index and (p.span is None or p.span.one):
        return Reading("market", span=p.span)
    if "price" in t and p.span and p.span.one or thing == "price" and p.span is None:
        return Reading("price", those, span=p.span)
    if p.span or t & {"rose", "fell"} or "moved" in t and not re.search(r"\b(?:did|do|been)\b", p.text, re.I):
        return Reading("move", those, span=p.span)
    if (p.high or p.low) and not t & {"how", "moved"}:
        return _unsure(p, "I did not understand what is to be the highest or lowest.")
    return Reading("how", those)


def _of_many(p: Pieces, g: Ground | None) -> Reading:
    """A sector, or all companies: in an order, together, or one figure of each."""
    t, thing = p.topics, (p.things or ("",))[0]
    rose, fell = "rose" in t, "fell" in t
    if rose and fell and not _HOW_MANY.search(p.text):
        return _unsure(
            p,
            "That asks for the rises and the falls at once. Ask for one at a time.",
            those=[f"Which companies {w} most today?" for w in ("rose", "fell")],
        )
    order = "low" if p.low else "high"
    sector = p.sector
    if thing == "unusual":
        return Reading("unusual", sector=sector, count=p.count, span=p.span)
    if t & {"bonus", "book_close", "rights"}:
        return _unsure(
            p, "I can look up bonus shares and book closes for one company at a time.", those=["NABIL bonus"]
        )
    if thing == "dividend":
        return (
            Reading("rank", sector=sector, figure="dividend_yield", way=order, count=p.count, limit=p.limit)
            if p.high or p.low
            else _unsure(
                p,
                "Name one company to see its dividends.",
                those=["What dividend did NABIL pay?", "Which banks have the highest dividend yield?"],
            )
        )
    if "loss" in t:
        return Reading("rank", sector=sector, figure="profit", way="low", count=p.count, limit="under 0")
    if thing:
        span = p.span if thing in ("volume", "turnover") else None
        listed = p.high or p.low or p.limit or p.count or p.which or not sector and thing not in ("volume", "turnover")
        if not listed and not sector:
            return Reading("figure", ("NEPSE",), figure=thing, span=span)  # "total turnover today"
        if not listed:
            return Reading("figure", sector=sector, figure=thing, span=span)
        if p.high and p.low and thing != "pe":  # "expensive" is both a figure and an end
            return _unsure(p, "I did not understand which end of the list you mean: the highest or the lowest.")
        asks_low = p.low or thing == "pe" and bool(re.search(r"\bcheap|\bundervalued", p.text, re.I))
        way = "low" if asks_low or _UNDER.match(p.limit) and not p.high else "high"
        return Reading("rank", sector=sector, figure=thing, way=way, count=p.count, limit=p.limit, span=span)
    if p.sectors and not sector:
        return Reading("sectors", way="low" if fell or p.low else "high", span=p.span, count=p.count)
    if _HOW_MANY.search(p.text) and (rose or fell) and not sector:
        return Reading("market", span=p.span)
    if (
        p.which
        and (rose or fell)
        or p.limit
        and (rose or fell)
        or (p.high or p.low or p.count)
        and (rose or fell or p.span or t & {"how", "moved"})
    ):
        if rose and p.low or fell and p.low and not p.high and re.search(r"\b(?:least|less|smallest)\b", p.text, re.I):
            return _unsure(
                p,
                "I can list those that rose or fell most, not least.",
                those=[f"Which companies {w} most today?" for w in ("rose", "fell")],
            )
        return Reading(
            "rank",
            sector=sector,
            figure="move",
            way="low" if fell or p.low else "high",
            count=p.count,
            limit=p.limit,
            span=p.span,
        )
    if (p.high or p.low) and (sector or p.which):
        return Reading("advice", sector=sector)
    if sector and not p.limit:
        return Reading("move", sector=sector, span=p.span)
    if (p.nepse or rose or fell) and not p.which and not p.limit:
        return Reading(
            "market" if p.span is None or p.span.one else "move",
            ("NEPSE",) if p.span and not p.span.one else (),
            span=p.span,
        )
    return _unsure(p, "I am not sure what you mean.")


# ── going on from the question before ────────────────────────────────────────
_MANY = ("rank", "sectors", "market", "unusual")


def _changed(p: Pieces, old: Reading) -> Reading | None:
    """The question before with the one thing that this one names in its place: "and NTC?"."""
    named = [bool(p.companies or p.nepse), bool(p.sector), bool(p.span), bool(p.report), bool(p.count)]
    if p.things or p.mine or p.limit or sum(named) > 1:
        return None
    turned = "low" if "fell" in p.topics or p.low else "high" if "rose" in p.topics or p.high else ""
    if p.companies or p.nepse:
        those = (*p.companies, *(("NEPSE",) if p.nepse else ()))
        if old.kind == "compare":
            return replace(old, companies=tuple(dict.fromkeys((*old.companies, *those))))
        if (
            old.kind in ("price", "move", "high_low", "how", "dividend", "profit", "my_shares")
            or old.kind == "figure"
            and old.companies
        ):
            return replace(old, companies=those, sector="", way=old.way if old.kind == "high_low" else "")
        if old.kind == "figure":
            return Reading("figure", those, figure=old.figure)
        return Reading("how", those)
    if p.sector:
        if old.kind in ("rank", "unusual") or old.kind in ("move", "figure"):
            return replace(old, sector=p.sector, companies=())
        return Reading("move", sector=p.sector, span=old.span)
    if p.span:
        if (
            old.kind in ("move", "high_low", "compare", "sectors", "unusual", "price", "market")
            or old.kind in ("rank", "figure")
            and old.figure in ("move", "volume", "turnover")
        ):
            if old.kind == "market" and not p.span.one:
                return Reading("move", ("NEPSE",), span=p.span)
            if old.kind == "price" and not p.span.one:
                return Reading("move", old.companies, span=p.span)
            return replace(old, span=p.span, figure="" if old.figure == "ever" else old.figure)
        if old.kind == "how":
            return Reading("move", old.companies, span=p.span)
        if old.kind in ("rank", "figure"):
            return _unsure(p, f"I have that figure only as it stands now, not for {_when(p.span)}.", old)
        return None
    if p.report:
        return replace(old, report=p.report) if old.kind == "profit" else None
    if old.kind == "dividend" and _WHEN.search(p.text):
        return replace(old, figure="book_close")
    if p.count or turned:
        if old.kind in ("rank", "sectors", "unusual", "my_shares", "high_low"):
            return replace(old, count=p.count or old.count, way=turned or old.way)
    return None


def _word_asked(asked: str) -> str:
    """What a word of the market means, when that is the whole question."""
    if m := words.ASKS_MEANING.match(asked):
        w = (m["a"] or m["b"] or m["c"] or "").strip()
        return next((said for pattern, said in words.MEANINGS.items() if re.fullmatch(rf"(?:{pattern})", w, re.I)), "")
    return ""


def read(asked: str, g: Ground, before: Reading | None = None) -> Reading:
    """One question, after the one before it."""
    asked = words.plain(asked)
    if words.HELLO.fullmatch(asked):
        return Reading("hello")
    if words.THANKS.fullmatch(asked):
        return Reading("thanks")
    if said := _word_asked(asked):
        return Reading("meaning", why=said)
    p = pieces(asked, g)
    not_ours = bool(p.not_held or words.FUTURE.search(asked) or words.ADVICE.search(words.WAS_GOOD.sub("~", asked)))
    if before is None or p.unknown or not_ours:
        if (
            before
            and before.companies
            and not p.companies
            and (p.points or not p.subject)
            and (not_ours or not p.unknown)
        ):
            p.companies = before.companies[:1]  # "should I buy it?"
        return _whole(p, g)
    if _WHICH_OF_THEM.search(asked) and not p.subject:
        p.companies, p.sector = before.companies, before.sector  # "which one is cheaper?"
        return _whole(p, g)
    if p.points and not p.companies and before.companies:
        if p.nepse or "compare" in p.topics or not p.subject:
            p.companies = before.companies
        return _whole(p, g)
    if p.points and p.companies and "compare" in p.topics and before.companies:
        p.companies = tuple(dict.fromkeys((*before.companies, *p.companies)))  # "compare it with NTC"
        return _whole(p, g)
    n, joined = len(asked.split()), bool(words.GOES_ON.search(asked))
    if (joined or n <= 4) and not p.things and (changed := _changed(p, before)):
        return changed
    if (joined or n <= 5) and p.things and not p.subject and not p.which and not p.high and not p.low:
        p.companies, p.sector = before.companies, before.sector  # "and the dividend?"
        if p.companies == ("NEPSE",):
            p.companies, p.nepse = (), True
    return _whole(p, g)


def read_all(asked: str, g: Ground, before: Sequence[str] = ()) -> Reading:
    """The last question, with the ones before it read again in their order."""
    was: Reading | None = None
    for q in before:
        r = read(q, g, was)
        was = (
            r
            if r.kind not in ("unsure", "hello", "thanks", "meaning", "no_record", "advice", "forecast")
            else was
            if r.kind != "advice" or not r.companies
            else Reading("how", r.companies)
        )
    return read(asked, g, was)
