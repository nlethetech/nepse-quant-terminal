"""The days a question names: "yesterday", "hijo", "last month", "since Friday", "Kartik 2082", "3 March".

``find`` gives the first and the last day of the calendar that were meant, and the question without
those words. A named day is measured from the close before it, a week or a month from the last close
before it began, and "since Friday" from the close of that Friday (``Span.own``). Which closes those
are is found in records.py.

The Nepali calendar has other month lengths every year, by no rule: ``LENGTHS`` is the table of the
published calendar. A year outside it is not guessed.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    first: dt.date
    last: dt.date
    own: bool = False  # measured from the close of the first day itself: "since Monday", "over 3 months"

    @property
    def one(self) -> bool:
        return self.first == self.last

    def __str__(self) -> str:
        return str(self.first) if self.one else f"since {self.first}" if self.own else f"{self.first}..{self.last}"


# ── the Nepali calendar ──────────────────────────────────────────────────────
LENGTHS: dict[int, tuple[int, ...]] = {
    y: tuple(int(x) for x in v.split())
    for y, v in {
        2070: "31 31 31 32 31 31 29 30 30 29 30 30",
        2071: "31 31 32 31 31 31 30 29 30 29 30 30",
        2072: "31 32 31 32 31 30 30 29 30 29 30 30",
        2073: "31 32 31 32 31 30 30 30 29 29 30 31",
        2074: "31 31 31 32 31 31 30 29 30 29 30 30",
        2075: "31 31 32 31 31 31 30 29 30 29 30 30",
        2076: "31 32 31 32 31 30 30 30 29 29 30 30",
        2077: "31 32 31 32 31 30 30 30 29 30 29 31",
        2078: "31 31 31 32 31 31 30 29 30 29 30 30",
        2079: "31 31 32 31 31 31 30 29 30 29 30 30",
        2080: "31 32 31 32 31 30 30 30 29 29 30 30",
        2081: "31 32 31 32 31 30 30 30 29 30 29 31",
        2082: "31 31 32 31 31 31 30 29 30 29 30 30",
        2083: "31 31 32 31 31 31 30 29 30 29 30 30",
        2084: "31 31 32 31 31 30 30 30 29 30 30 30",
    }.items()
}
_NEW_YEAR_2070 = dt.date(2013, 4, 14)
#: how each month is written, in Roman letters and in Nepali script
_NEPALI = (
    r"bai?sh?a?kh?|baisakh|वैशाख|बैशाख|बैसाख",
    r"jesth?a?|jeth|jyeshtha|जेठ|जेष्ठ|ज्येष्ठ",
    r"ash?adh?a?|aashadh|असार|आषाढ|अषाढ",
    r"sh?rawan|saun|sawan|साउन|श्रावण|सावन",
    r"bhadra?u?|bhadau|भदौ|भाद्र",
    r"asoj|ash?win|aswin|असोज|आश्विन",
    r"kart?h?ik|kattik|कार्तिक|कात्तिक",
    r"mangsh?ir|mansir|मंसिर|मङ्सिर",
    r"poush|paush|pus|पुस|पुष|पौष",
    r"magh|माघ",
    r"falgun|fagun|phagun|phalgun|फागुन|फाल्गुन",
    r"chaitra|chait|चैत्र|चैत",
)
_ENGLISH = (
    "jan(?:uary)?|जनवरी",
    "feb(?:ruary)?|फेब्रुअरी",
    "mar(?:ch)?|मार्च",
    "apr(?:il)?|अप्रिल",
    "may|मे",
    "june?|जुन",
    "july?|जुलाई",
    "aug(?:ust)?|अगस्ट",
    "sep(?:t(?:ember)?)?|सेप्टेम्बर",
    "oct(?:ober)?|अक्टोबर",
    "nov(?:ember)?|नोभेम्बर",
    "dec(?:ember)?|डिसेम्बर",
)


def first_of(year: int, month: int) -> dt.date | None:
    """The first day of a Nepali month, or None outside the table. Month 13 is the new year."""
    if year not in LENGTHS or not 1 <= month <= 13:
        return None
    return _NEW_YEAR_2070 + dt.timedelta(
        days=sum(sum(v) for y, v in LENGTHS.items() if y < year) + sum(LENGTHS[year][: month - 1])
    )


def nepali_date(d: dt.date) -> tuple[int, int, int] | None:
    """The Nepali (year, month, day) of a date."""
    for y in LENGTHS:
        for m in range(1, 13):
            a, b = first_of(y, m), first_of(y, m + 1)
            if a and b and a <= d < b:
                return y, m, (d - a).days + 1
    return None


# ── patterns ─────────────────────────────────────────────────────────────────
_L, _R = r"(?<![\w\u0900-\u097f])", r"(?![a-z\u0900-\u097f])"
_MA = r"(?: ?(?:ko )?(?:mahina|maina|महिना)?(?:ma|मा|को|ko|bhari|भर)?)"


def _months(those: tuple[str, ...], key: str) -> str:
    return "(?:" + "|".join(f"(?P<{key}{i}>{w})" for i, w in enumerate(those, 1)) + ")"


def _which(m: re.Match[str], key: str) -> int:
    return next((i for i in range(1, 13) if m[f"{key}{i}"]), 0)


_ISO = re.compile(r"(?<!\d)(?P<y>20\d\d)[-/.](?P<m>\d\d?)[-/.](?P<d>\d\d?)(?!\d)")
_D = r"(?P<d>3[0-2]|[12]?\d)(?:st|nd|rd|th)?(?: ?(?:gate|गते))?"
_DATE = [
    (key, re.compile(p, re.I))
    for key, those, y in (("e", _ENGLISH, r"20[0-4]\d"), ("n", _NEPALI, r"20[78]\d"))
    for p in (
        rf"(?<![\d.,/-]){_D} (?:of )?{_months(those, key)}{_R}(?:,? ?(?P<y>{y})(?!\d))?",
        rf"{_L}(?:(?P<z>{y}) )?{_months(those, key)} ?{_D}(?![\d%]|[.,/-]\d| ?%| ?per ?cent)(?:,? (?P<y>{y})(?!\d))?",
    )
]
_MONTH = [
    (
        key,
        re.compile(
            rf"{_L}(?:(?P<w>in|during|over|for|since|of|from) )?(?:the month of )?(?:(?P<z>{y})(?: ?(?:ko|को|sal|साल))? )?{_months(those, key)}(?=(?:ma|ko)?{_R}|मा|को)(?:,? (?P<y>{y})(?!\d))?(?P<ma>{_MA})(?P<on> ?(?:dekhi|yata|देखि|यता))?",
            re.I,
        ),
    )
    for key, those, y in (("n", _NEPALI, r"20[78]\d"), ("e", _ENGLISH, r"20[0-4]\d"))
]
_YEAR = re.compile(
    r"\b(?:in|during|over|since) (?:the year )?(?P<a>20\d\d)(?![\d/-])|(?<![\d.,/-])(?P<b>20\d\d) ?(?:sa+l )?(?:ma\b|मा(?!\w))",
    re.I,
)
_FISCAL = re.compile(r"\b(?P<w>this|last|yo|gata) (?:fiscal|financial) year\b|यो आर्थिक वर्ष", re.I)
_LAST_ONE = re.compile(
    r"\b(?:last|latest|previous|most recent) (?:trading |market |business )(?:day|session)\b|\blast session\b|(?:अन्तिम|पछिल्लो) (?:कारोबार ?(?:को)?) ?दिन",
    re.I,
)
_WORD = tuple(
    (n, re.compile(w, re.I))
    for n, w in (
        (2, r"\bday before yesterday\b|\basti\b(?! ?ko)|अस्ति"),
        (1, r"\byesterday\b|\bhijo\b|हिजो"),
        (0, r"\b(?:today'?s?|to-?day|aa?ja|right now)\b|आजको|आज"),
    )
)
_NUMBER = {
    "a": 1,
    "an": 1,
    "one": 1,
    "ek": 1,
    "two": 2,
    "dui": 2,
    "three": 3,
    "tin": 3,
    "teen": 3,
    "four": 4,
    "char": 4,
    "five": 5,
    "panch": 5,
    "six": 6,
    "nine": 9,
    "ten": 10,
    "twelve": 12,
    "एक": 1,
    "दुई": 2,
    "तीन": 3,
    "चार": 4,
    "पाँच": 5,
    "छ": 6,
}
_N = rf"(?P<n>\d{{1,3}}|{'|'.join(_NUMBER)})"
_UNIT = r"(?P<u>days?|din|दिन|weeks?|hapta|हप्ता|months?|mahina|maina|महिना|years?|barsa|वर्ष)"
_AGO = re.compile(rf"{_L}{_N}[ -]?{_UNIT} ?(?:ago|back|aghi|agadi|pahila|अघि|अगाडि|पहिले){_R}", re.I)
_LENGTH = re.compile(
    rf"(?:\b(?:last|past|previous|over|in|for|within|since|during|pachhillo|pachillo)\s+(?:the\s+)?(?:last\s+|past\s+)?|पछिल्लो )?{_L}{_N}[ -]?(?P<t>trading |market )?{_UNIT}(?:ko|ma|को|मा| (?:ma|ko|dekhi|yata))?{_R}(?! (?:low|high|average|moving|ago))",
    re.I,
)
_BARE = re.compile(
    r"\b(?:over|in|for) (?:the )?(?:last |past )?(?P<u>week|month|year)\b|\b(?:the )?past (?P<v>week|month|year)\b",
    re.I,
)
_THIS, _GONE = r"\b(?:this|yo|yas|yei) ", r"\b(?:last|previous|gata|gako|gayeko|aghillo|asti ?ko) "
_W, _M, _Y = r"(?:week|hapta|hafta)'?s?", r"(?:month|mahina|maina)'?s?", r"(?:calendar )?(?:year|barsa)'?s?"
_SPAN = tuple(
    (k, back, re.compile(w, re.I))
    for k, back, w in (
        ("week", 1, rf"{_GONE}{_W}\b|(?:गत|गएको|अघिल्लो) हप्ता"),
        ("month", 1, rf"{_GONE}{_M}\b|(?:गत|गएको|अघिल्लो) महिना"),
        ("year", 1, rf"{_GONE}{_Y}\b|(?:गत|अघिल्लो) वर्ष"),
        ("week", 0, rf"{_THIS}{_W}\b|यो हप्ता"),
        ("month", 0, rf"{_THIS}{_M}\b|यो महिना"),
        ("year", 0, rf"{_THIS}{_Y}\b|\bytd\b|\byear to date\b|यो वर्ष"),
    )
)
_B = r"[bvw]aa?r"
_WEEKDAY = re.compile(
    "|".join(
        f"(?P<d{i}>{w})"
        for i, w in enumerate(
            (
                rf"\bmonday\b|\bsom ?{_B}\b|सोम[बव]ार",
                rf"\btuesday\b|\bmangal ?{_B}\b|म(?:ं|ङ्)गल[बव]ार",
                rf"\bwednesday\b|\bbudh?a? ?{_B}\b|बुध[बव]ार",
                rf"\bthursday\b|\bbih[ie]+ ?{_B}\b|बिही[बव]ार",
                rf"\bfriday\b|\bsh?ukra ?{_B}\b|शुक्र[बव]ार",
                rf"\bsaturday\b|\bsh?ani ?{_B}\b|शनि[बव]ार",
                rf"\bsunday\b|\baa?ita ?{_B}\b|आइत[बव]ार",
            )
        )
    ),
    re.I,
)
_FROM = re.compile(r"\b(?:since|from|after)(?: last| the)? $", re.I)
_ONWARD = re.compile(r"^ ?(?:dekhi|yata|onwards?)\b|^ ?(?:देखि|यता)", re.I)
#: a day up to which something is asked, or one still to come, is not read as that day
_AHEAD = re.compile(r"\b(?:before|by|until|till|next|coming|aune|arko)(?: the)? $|(?:आउने|अर्को) $", re.I)


def back(day: dt.date, n: int, unit: str) -> dt.date:
    u = unit.lower()
    if u.startswith(("day", "din", "दिन")):
        return day - dt.timedelta(days=n)
    if u.startswith(("w", "h", "हप्ता")):
        return day - dt.timedelta(days=7 * n)
    y, m = divmod(day.year * 12 + day.month - 1 - n * (12 if u.startswith(("y", "b", "वर्ष")) else 1), 12)
    return dt.date(y, m + 1, min(day.day, 28))


def _start(kind: str, d: dt.date) -> dt.date:
    return (
        d - dt.timedelta(days=(d.weekday() + 1) % 7)
        if kind == "week"
        else d.replace(day=1)
        if kind == "month"
        else d.replace(month=1, day=1)
    )


def _date(year: int, month: int, day: int, nepali: bool) -> dt.date | None:
    try:
        if not nepali:
            return dt.date(year, month, day)
        a = first_of(year, month)
        return a + dt.timedelta(days=day - 1) if a and 1 <= day <= LENGTHS[year][month - 1] else None
    except ValueError:  # 31 June
        return None


def _dates(t: str, today: dt.date) -> list[tuple[dt.date, int, int]]:
    """Every full date in the text that is not still to come. One without a year is the last such day."""
    out: list[tuple[dt.date, int, int]] = []

    def add(d: dt.date | None, m: re.Match[str]) -> None:
        if (
            d
            and d <= today
            and not _AHEAD.search(t[: m.start()])
            and not any(a < m.end() and m.start() < b for _, a, b in out)
        ):
            out.append((d, m.start(), m.end()))

    for m in _ISO.finditer(t):
        add(_date(int(m["y"]), int(m["m"]), int(m["d"]), int(m["y"]) >= 2070), m)
    for key, pattern in _DATE:
        for m in pattern.finditer(t):
            month, day, g = _which(m, key), int(m["d"]), m.groupdict()
            year = int(g.get("y") or g.get("z") or 0)
            if not year:
                here = nepali_date(today) if key == "n" else (today.year, today.month, today.day)
                if here is None:
                    continue
                year = here[0] if (month, day) <= here[1:] else here[0] - 1
            add(_date(year, month, day, key == "n"), m)
    return sorted(out, key=lambda x: x[1])


def _month(t: str, today: dt.date) -> tuple[Span, int, int] | None:
    """A whole month: "in March", "Kartik ma", "January 2026"; "since March" runs to today."""
    for key, pattern in _MONTH:
        for m in pattern.finditer(t):
            if (
                not (m["w"] or m["ma"].strip() or m["y"] or m["z"] or m["on"])
                or re.match(r" ?\d", t[m.end() :])
                or _AHEAD.search(t[: m.start()])
            ):
                continue
            month, year = _which(m, key), int(m["y"] or m["z"] or 0)
            here = nepali_date(today) if key == "n" else (today.year, today.month, 1)
            if here is None:
                continue
            year = year or (here[0] if month <= here[1] else here[0] - 1)
            a = first_of(year, month) if key == "n" else dt.date(year, month, 1)
            b = (
                first_of(year, month + 1)
                if key == "n"
                else (dt.date(year, month, 1) + dt.timedelta(days=31)).replace(day=1)
            )
            if a and b and a <= today:
                on = bool(m["on"]) or (m["w"] or "").lower() in ("since", "from")
                return Span(a, today if on else min(today, b - dt.timedelta(days=1))), m.start(), m.end()
    return None


def find(t: str, today: dt.date, now: dt.date, last: dt.date) -> tuple[Span | None, str]:
    """(the days that are named, the text without them). ``today`` places dates and month names;
    ``now`` is where "last week" and "3 months" are counted from: the last day on record when the
    prices on this computer are old; ``last`` is the last day with prices."""

    def got(span: Span, *places: tuple[int, int]) -> tuple[Span, str]:
        out = t
        for a, b in places:
            out = out[:a] + " " * (b - a) + out[b:]
        return span, out

    if m := _LAST_ONE.search(t):
        return got(Span(last, last), m.span())
    if m := _AGO.search(t):
        d = back(now, _NUMBER.get(m["n"].lower()) or int(m["n"]), m["u"])
        return got(Span(d, d), m.span())
    if m := _LENGTH.search(t):
        n = _NUMBER.get(m["n"].lower()) or int(m["n"])
        if n:
            first = now - dt.timedelta(days=n * 7 // 5) if m["t"] else back(now, n, m["u"])
            return got(Span(first, now, True), m.span())
    dates = _dates(t, today)
    if len(dates) == 2 and dates[0][0] < dates[1][0]:
        return got(Span(dates[0][0], dates[1][0]), dates[0][1:], dates[1][1:])
    if not dates:
        for m in _WEEKDAY.finditer(t):
            if not _AHEAD.search(t[: m.start()]):
                n = (now.weekday() - next(i for i in range(7) if m[f"d{i}"])) % 7
                dates.append(
                    (
                        now - dt.timedelta(days=n or (7 if re.search(r"\blast $", t[: m.start()], re.I) else 0)),
                        *m.span(),
                    )
                )
    if dates:
        d, a, b = dates[0]
        return got(
            Span(d, now if now > d else today, True) if _FROM.search(t[:a]) or _ONWARD.search(t[b:]) else Span(d, d),
            (a, b),
        )
    if (m := _FISCAL.search(t)) and (here := nepali_date(now)):
        y = here[0] - (here[1] < 4) - ((m["w"] or "").lower() in ("last", "gata"))
        a, b = first_of(y, 4), first_of(y + 1, 4)
        if a and b:
            return got(Span(a, min(now, b - dt.timedelta(days=1))), m.span())
    for kind, gone, w in _SPAN:
        if m := w.search(t):
            start = _start(kind, now)
            return got(
                Span(_start(kind, start - dt.timedelta(days=1)), start - dt.timedelta(days=1))
                if gone
                else Span(start, now),
                m.span(),
            )
    if m := _BARE.search(t):
        return got(Span(back(now, 1, m["u"] or m["v"]), now, True), m.span())
    if x := _month(t, today):
        return got(x[0], x[1:])
    if m := _YEAR.search(t):
        y = int(m["a"] or m["b"])
        a, b = (first_of(y, 1), first_of(y, 13)) if y >= 2070 else (dt.date(y, 1, 1), dt.date(y + 1, 1, 1))
        if a and b and a <= today:
            return got(
                Span(a, today if m[0].lower().startswith("since") else min(today, b - dt.timedelta(days=1))), m.span()
            )
    for n, w in _WORD:
        if m := w.search(t):
            d = now - dt.timedelta(days=n)
            return got(
                Span(d, now, True)
                if n and (_FROM.search(t[: m.start()]) or _ONWARD.search(t[m.end() :]))
                else Span(d, d),
                m.span(),
            )
    return None, t
