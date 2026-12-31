"""Every figure of an answer comes out of this file, and only this file opens a record.

Read only. The records are the terminal's own market database; when the terminal is linked to
nepsequant.com, the newest price and figures of a company come from there, through the same client
that the other analysts use (backend/agents/agent_tools.py). The person's paper shares, watchlist and
trades come from backend/agents/user_context.py.

What to know about the data:
- Prices are adjusted for bonus shares, cash dividends are not taken out.
- A day on which nearly every price and volume is the same as the day before had no trading: the
  prices were only carried forward. Such days are left out (``Records.days``).
- Profits count from the start of the fiscal year: a Q2 report is of six months. A few reports are in
  thousands of rupees, and are recognised by their EPS (``_in_rupees``).
- A missing figure is None. A figure of 0 is a figure.
"""

from __future__ import annotations

import datetime as dt
import functools
import re
import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from backend.nepse_q.days import Span
from backend.nepse_q.read import OLD_AFTER_DAYS, Ground

CLOSE_ENOUGH = 14  # a company without a close on the day itself: the last one, at most so many days before
FACE_VALUE = 100.0  # a cash dividend is a percent of it


class NoRecord(Exception):
    """There is nothing on record that answers; the message says what is missing."""


@dataclass(frozen=True)
class Close:
    day: str
    close: float
    high: float
    low: float
    volume: float


@dataclass(frozen=True)
class Placed:
    """The two closes between which something is measured."""

    first: str
    end: str
    one: bool
    note: str = ""  # said when the day that was named had no trading


@dataclass(frozen=True)
class Report:
    year: str  # "2081/82"
    quarter: int
    profit: float | None  # rupees, from the start of the fiscal year
    eps: float | None  # at a year's pace
    odd: bool = False  # a profit is on record, but it does not fit the EPS and is not used


# ── how figures are written ──────────────────────────────────────────────────
def day(iso: str) -> str:
    d = dt.date.fromisoformat(str(iso)[:10])
    return f"{d.day} {d:%B %Y}"


def grouped(v: float, decimals: int = 0) -> str:
    """1,23,456 as it is written in Nepal."""
    text = f"{abs(v):.{decimals}f}"
    whole, _, part = text.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        whole = ",".join(re.findall(r"\d{1,2}", head[::-1]))[::-1] + "," + tail
    return ("-" if v < 0 and float(text) else "") + whole + (f".{part}" if part else "")


def number(v: float) -> str:
    """Two decimals, or none when there are none: 530, 529.50."""
    return grouped(v, 0 if abs(v - round(v)) < 0.005 else 2)


def rupees(v: float) -> str:
    """Rs 529.50, Rs 1,23,456, Rs 39.8 crore."""
    if abs(v) >= 1e7:
        return f"{'-' if v < 0 else ''}Rs {grouped(abs(v) / 1e7, 1 if abs(v) < 1e10 else 0)} crore"
    return f"{'-' if v < 0 else ''}Rs {number(abs(v))}"


def percent(v: float, decimals: int = 1) -> str:
    """With its sign: +2.5%, -0.4%, 0.0%."""
    text = f"{v:.{decimals}f}"
    return f"{'+' if float(text) > 0 else ''}{'0.' + '0' * decimals if float(text) == 0 else text}%"


def _plain_percent(v: float) -> str:
    return f"{v:.1f}%"


@dataclass(frozen=True)
class Figure:
    """One figure of a company: its name, how it is written, and the column of ``fundamentals``."""

    name: str
    show: Callable[[float], str]
    column: str = ""  # "" when Records.figures works it out
    linked: str = ""  # its name in the website's snapshot
    above_zero: bool = False  # a P/E of 0 or less says nothing


#: to add a figure: a line here, and its words in words.FIGURES
FIGURES: dict[str, Figure] = {
    "pe": Figure("P/E", lambda v: grouped(v, 1), "pe_ratio", "pe", True),
    "pb": Figure("P/B", lambda v: grouped(v, 2), "pb_ratio", "pb", True),
    "roe": Figure("ROE", _plain_percent, "roe", "roe"),
    "eps": Figure("EPS", rupees, "eps"),
    "book_value": Figure("book value of a share", rupees, "book_value_per_share"),
    "market_cap": Figure("market value", rupees, "market_cap", "", True),
    "dividend_yield": Figure("dividend yield", _plain_percent, "", "dividend_yield_pct"),
    "price": Figure("price", rupees),
    "volume": Figure("volume", lambda v: f"{grouped(v)} shares"),
    "turnover": Figure("turnover", rupees),
    "profit": Figure("profit", rupees),
}


def _in_rupees(profit: float | None, eps: float | None, quarter: int, shares: float | None) -> float | None:
    """A report in thousands gives a thousandth of the shares that the company has. When the EPS and
    the shares fit neither rupees nor thousands, the figure is not used."""
    if profit is None or not eps or not shares or not quarter:
        return profit
    times = abs(profit * 4 / quarter / eps) / shares
    return profit if 0.04 < times < 25 else profit * 1000 if 0.04 < times * 1000 < 25 else None


def _year(raw: str) -> str:
    """082-083 -> 2082/83."""
    m = re.match(r"\s*(?:20|0)?(\d\d)\s*[-/]\s*(?:20|0)?(\d\d)", str(raw or ""))
    return f"20{m[1]}/{m[2]}" if m else str(raw or "")


# ── the records ──────────────────────────────────────────────────────────────
class Records:
    """The records as they are for one question. ``client`` and ``context`` are given in tests."""

    def __init__(
        self,
        path: Any = None,
        today: dt.date | None = None,
        client: Any = None,
        context: Callable[[], dict] | None = None,
    ) -> None:
        if path is None:
            from backend.quant_pro.database import get_db_path

            path = get_db_path()
        if today is None:
            from backend.quant_pro.nepse_calendar import current_nepal_datetime

            today = current_nepal_datetime().date()
        self.today, self._client, self._context = today, client, context
        try:
            self.conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
            rows = self.conn.execute(
                "SELECT date, AVG(same), COUNT(*) FROM (SELECT date, close = LAG(close) OVER w AND volume = LAG(volume) OVER w AS same FROM stock_prices "
                "WHERE close > 0 AND symbol NOT LIKE 'SECTOR::%' WINDOW w AS (PARTITION BY symbol ORDER BY date)) GROUP BY date ORDER BY date"
            ).fetchall()
        except sqlite3.Error as exc:
            raise NoRecord("There is no market database on this computer yet. Run: python setup_data.py") from exc
        self.carried = tuple(str(d) for d, same, _ in rows if same is not None and same > 0.6)
        self.days = [str(d)[:10] for d, _, _ in rows if str(d) not in self.carried]
        if not self.days:
            raise NoRecord("The market database on this computer holds no prices yet. Run: python setup_data.py")
        self.from_web = False  # did this answer get a price from nepsequant.com that is newer than those here?

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Records:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _all(self, sql: str, *args: Any) -> list[tuple]:
        try:
            return self.conn.execute(sql, args).fetchall()
        except sqlite3.OperationalError:  # a table that this database does not have: nothing is on record
            return []

    @functools.cached_property
    def names(self) -> frozenset[str]:
        return frozenset(
            str(s) for (s,) in self._all("SELECT DISTINCT symbol FROM stock_prices WHERE symbol NOT LIKE 'SECTOR::%'")
        ) | {"NEPSE"}

    @functools.cached_property
    def ground(self) -> Ground:
        return Ground(self.today, dt.date.fromisoformat(self.days[-1]), self.names)

    @property
    def old(self) -> bool:
        """Are the newest prices on this computer more than a week old?"""
        return (self.today - self.ground.last).days > OLD_AFTER_DAYS

    # ── sectors ──────────────────────────────────────────────────────────────
    @functools.cached_property
    def sectors(self) -> dict[str, str]:
        """symbol -> sector, for every listed company. Debentures and promoter shares have none."""
        from backend.quant_pro.sectors import SECTOR_LOOKUP

        said = {
            "commercial bank": "Commercial Banks",
            "development bank": "Development Banks",
            "hydro power": "Hydropower",
            "hotel & tourism": "Hotels & Tourism",
            "hotels and tourism": "Hotels & Tourism",
            "manufacturing and processing": "Manufacturing & Processing",
            "tradings": "Trading",
        }
        out = {
            str(s): said.get(str(x).lower(), str(x))
            for s, x in self._all("SELECT symbol, sector FROM fundamentals WHERE sector IS NOT NULL ORDER BY date")
        }
        return {**out, **{s: x for s, x in SECTOR_LOOKUP.items() if s in self.names}}

    def members(self, sector: str = "") -> list[str]:
        """The companies of a sector, or all of them without the mutual funds."""
        return sorted(s for s, x in self.sectors.items() if (x == sector if sector else x != "Mutual Fund"))

    # ── nepsequant.com, when linked ──────────────────────────────────────────
    @functools.cached_property
    def web(self) -> Any:
        if self._client is None:
            from backend.agents.agent_tools import research_client

            self._client = research_client()
        return self._client if getattr(self._client, "linked", False) else None

    def _ask_web(self, what: str, *args: Any) -> dict:
        """What the website says, or {} when it is not linked or gives no answer."""
        from backend.agents.agent_tools import ToolError

        if not self.web:
            return {}
        try:
            return dict(getattr(self.web, what)(*args) or {})
        except (ToolError, TypeError, ValueError):
            return {}

    @functools.lru_cache(maxsize=64)  # noqa: B019 - a Records lives for one question
    def newest(self, symbol: str) -> dict:
        """The website's row of a company with its "day", or {}."""
        data = self._ask_web("snapshot", [symbol])
        row = next((dict(r) for r in data.get("rows") or [] if str(r.get("symbol")) == symbol), {})
        when = str(data.get("session") or data.get("as_of") or "")[:10]
        if not row or not re.fullmatch(r"\d{4}-\d\d-\d\d", when) or when < self.days[-1]:
            return {}
        return {**row, "day": when}

    def movers(self, limit: int) -> dict:
        """The website's gainers and losers of a day newer than the records here, or {}."""
        data = self._ask_web("movers", limit)
        when = str(data.get("session") or "")[:10]
        return data if re.fullmatch(r"\d{4}-\d\d-\d\d", when) and when > self.days[-1] else {}

    # ── prices ───────────────────────────────────────────────────────────────
    @functools.lru_cache(maxsize=64)  # noqa: B019
    def history(self, symbol: str) -> list[Close]:
        """Every close of a company or of NEPSE, oldest first."""
        rows = {
            str(d)[:10]: (c, h, lo, v)
            for d, c, h, lo, v in self._all(
                "SELECT date, close, high, low, volume FROM stock_prices WHERE symbol = ? AND close > 0", symbol
            )
            if str(d) not in self.carried
        }
        if symbol == "NEPSE":
            for d, c, h, lo, v in self._all(
                "SELECT date, close, high, low, volume FROM benchmark_index_history WHERE benchmark = 'NEPSE' AND close > 0"
            ):
                rows.setdefault(str(d)[:10], (c, h, lo, v)) if str(d) not in self.carried else None
        else:
            self._add_newer(symbol, rows)
        return [
            Close(d, float(c), float(h or c), float(lo or c), float(v or 0))
            for d, (c, h, lo, v) in sorted(rows.items())
        ]

    def _add_newer(self, symbol: str, rows: dict[str, tuple]) -> None:
        """The closes that the website has and this computer does not. When the two differ on a day that
        both have (a bonus came between), the website's own line stands alone."""
        data = self._ask_web("history", symbol, 120)
        columns = [str(c) for c in data.get("columns") or []]
        if "date" not in columns or "close" not in columns:
            return
        there = {
            str(r["date"])[:10]: (r["close"], r.get("high"), r.get("low"), r.get("volume"))
            for r in (dict(zip(columns, x)) for x in data.get("rows") or [])
            if r.get("close")
        }
        both = [d for d in there if d in rows]
        if both and abs(float(there[max(both)][0]) / float(rows[max(both)][0]) - 1) > 0.02:
            rows.clear()
        if fresh := {d: x for d, x in there.items() if d not in rows and d > max(rows, default="")}:
            rows.update(fresh)
            self.from_web = True

    def place(self, span: Span | None, on: Sequence[str] | None = None, whose: str = "") -> Placed:
        """The closes between which a span is measured. ``on``: the days with a close, oldest first."""
        on = on if on is not None else self.days
        if len(on) < 2:
            raise NoRecord(f"There are too few prices{' of ' + whose if whose else ''} on record.")
        if span is None:
            return Placed(on[-2], on[-1], True)
        a, b = span.first.isoformat(), span.last.isoformat()
        end = next((d for d in reversed(on) if d <= b), "")
        named = day(a) if span.one else f"{day(a)} to {day(b)}"
        if a > on[-1] and a != self.today.isoformat() and (span.first - dt.date.fromisoformat(on[-1])).days > 4:
            raise NoRecord(
                f"The prices{' of ' + whose if whose else ''} here end on {day(on[-1])}, so nothing is on record for {named}."
            )
        if not end or b < on[0]:
            raise NoRecord(
                f"The prices{' of ' + whose if whose else ''} here begin on {day(on[0])}, so nothing is on record for {named}."
            )
        if span.one:
            first = next((d for d in reversed(on) if d < end), "")
            if not first:
                raise NoRecord(
                    f"The prices{' of ' + whose if whose else ''} here begin on {day(on[0])}, so there is no close before it to measure from."
                )
            return Placed(
                first,
                end,
                True,
                ""
                if end == a
                else f"There is no close{' of ' + whose if whose else ''} on record for {day(a)}, so this is of {day(end)}, the last one before it.",
            )
        if end < a:
            raise NoRecord(f"No close{' of ' + whose if whose else ''} is on record from {day(a)} to {day(b)}.")
        first = next((d for d in reversed(on) if d < a or span.own and d == a), "")
        if not first:
            raise NoRecord(
                f"The prices{' of ' + whose if whose else ''} here begin on {day(on[0])}, so {named} cannot be measured whole."
            )
        if first == end:
            raise NoRecord(f"No close{' of ' + whose if whose else ''} is on record after {day(first)} in those days.")
        return Placed(first, end, False)

    def at(self, symbol: str, iso: str) -> Close | None:
        """The close of that day, or the last one shortly before it."""
        found = next((x for x in reversed(self.history(symbol)) if x.day <= iso), None)
        return (
            found
            if found and (dt.date.fromisoformat(iso) - dt.date.fromisoformat(found.day)).days <= CLOSE_ENOUGH
            else None
        )

    def closes(self, iso: str) -> dict[str, float]:
        """The close of every symbol on that day, or its last one shortly before it."""
        since = (dt.date.fromisoformat(iso) - dt.timedelta(days=CLOSE_ENOUGH)).isoformat()
        return {
            str(s): float(c)
            for s, c, _ in self._all(
                "SELECT symbol, close, MAX(date) FROM stock_prices WHERE date BETWEEN ? AND ? AND close > 0 GROUP BY symbol",
                since,
                iso,
            )
        }

    def moves(self, placed: Placed, those: Iterable[str]) -> dict[str, float]:
        """How far the price of each went, in percent. One without both closes is left out."""
        a, b = self.closes(placed.first), self.closes(placed.end)
        return {s: (b[s] / a[s] - 1) * 100 for s in those if s in a and s in b}

    def traded(self, placed: Placed, turnover: bool = False) -> dict[str, float]:
        """The shares of each that changed hands after the first close, up to the end; or their worth
        at the close of each day, which is near to the turnover and not the same."""
        out = f"AND date NOT IN ({','.join('?' * len(self.carried))})" if self.carried else ""
        return {
            str(s): float(v)
            for s, v in self._all(
                f"SELECT symbol, SUM(volume{' * close' if turnover else ''}) FROM stock_prices WHERE date > ? AND date <= ? AND volume IS NOT NULL {out} GROUP BY symbol HAVING symbol NOT LIKE 'NEPSE%' AND symbol NOT LIKE 'SECTOR::%'",
                placed.first,
                placed.end,
                *self.carried,
            )
        }

    # ── figures ──────────────────────────────────────────────────────────────
    @functools.cached_property
    def _fundamentals(self) -> dict[str, dict[str, Any]]:
        columns = [str(r[1]) for r in self._all("PRAGMA table_info(fundamentals)")]
        return {
            str(r[columns.index("symbol")]): dict(zip(columns, r))
            for r in self._all("SELECT * FROM fundamentals ORDER BY date")
        }

    def figures(self, what: str, those: Iterable[str]) -> dict[str, tuple[float, str]]:
        """symbol -> (the figure, its day). A company without it on record is left out."""
        those, column = list(those), FIGURES[what].column
        if column:
            rows = ((s, self._fundamentals.get(s) or {}) for s in those)
            # the source writes a ROE of 0 where it has none: for companies with a loss, or without an EPS
            return {
                s: (float(r[column]), str(r["date"])[:10])
                for s, r in rows
                if r.get(column) is not None and not (what == "roe" and r[column] == 0 and r.get("eps") != 0)
            }
        if what == "price":
            now = self.closes(self.days[-1])
            return {s: (now[s], self.days[-1]) for s in those if s in now}
        if what in ("volume", "turnover"):
            placed = self.place(None)
            traded = self.traded(placed, what == "turnover")
            return {s: (traded[s], placed.end) for s in those if s in traded}
        if what == "dividend_yield":
            now, out = self.closes(self.days[-1]), {}
            for s in those:
                paid = self._last_cash.get(s)
                if s in now and paid is not None:
                    out[s] = (paid * FACE_VALUE / now[s], self.days[-1])
            return out
        raise KeyError(what)

    def figure(self, what: str, symbol: str) -> tuple[float, str] | None:
        """One figure of one company: from nepsequant.com when linked, else from this computer."""
        if (key := FIGURES[what].linked) and (row := self.newest(symbol)) and row.get(key) is not None:
            self.from_web = True
            return float(row[key]), str(row["day"])
        return self.figures(what, [symbol]).get(symbol)

    # ── dividends and reports ────────────────────────────────────────────────
    def dividends(self, symbol: str) -> list[dict[str, Any]]:
        """Newest first: year, day of the book close ("" when not on record), cash and bonus percent, rights."""
        rows = [
            {
                "year": _year(y),
                "day": str(d or "")[:10],
                "cash": c,
                "bonus": b,
                "rights": "" if r in (None, "", "0") else str(r),
            }
            for y, d, c, b, r in self._all(
                "SELECT fiscal_year, bookclose_date, cash_dividend_pct, bonus_share_pct, right_share_ratio FROM corporate_actions WHERE symbol = ? ORDER BY fiscal_year DESC, bookclose_date DESC",
                symbol,
            )
        ]
        there = self._ask_web("company", symbol).get("corporate_actions") or []
        had = {r["year"] for r in rows}
        new = [
            {
                "year": y,
                "day": str(x.get("bookclose_date") or x.get("book_close") or "")[:10],
                "cash": x.get("cash_dividend_pct"),
                "bonus": x.get("bonus_pct"),
                "rights": str(x.get("rights") or ""),
            }
            for x in there
            if (y := _year(x.get("fiscal_year"))) not in had
        ]
        return sorted([*new, *rows], key=lambda r: (r["year"], r["day"]), reverse=True)

    @functools.cached_property
    def _last_cash(self) -> dict[str, float]:
        """symbol -> the newest cash dividend in percent, of a book close in the last eighteen months."""
        since = (self.ground.last - dt.timedelta(days=548)).isoformat()
        rows = self._all(
            "SELECT symbol, cash_dividend_pct FROM corporate_actions WHERE bookclose_date >= ? AND cash_dividend_pct IS NOT NULL ORDER BY bookclose_date",
            since,
        )
        return {str(s): float(c) for s, c in rows}

    @functools.cached_property
    def dividend_count(self) -> int:
        return len({s for (s,) in self._all("SELECT DISTINCT symbol FROM corporate_actions")} & set(self.sectors))

    def reports(self, symbol: str) -> list[Report]:
        """The quarterly reports of a company, newest first."""
        return self._reports(symbol).get(symbol, [])

    def _reports(self, symbol: str = "") -> dict[str, list[Report]]:
        now = self.closes(self.days[-1])
        out: dict[str, list[Report]] = {}
        for s, y, q, profit, eps in self._all(
            f"SELECT symbol, fiscal_year, quarter, net_profit, eps FROM quarterly_earnings {'WHERE symbol = ?' if symbol else ''} ORDER BY fiscal_year DESC, quarter DESC",
            *([symbol] if symbol else []),
        ):
            f = self._fundamentals.get(str(s)) or {}
            shares = f.get("shares_outstanding") or (
                f["market_cap"] / now[s] if f.get("market_cap") and now.get(s) else None
            )
            value = _in_rupees(profit, eps, int(q or 0), shares)
            out.setdefault(str(s), []).append(
                Report(
                    _year(y),
                    int(q or 0),
                    None if value is None else float(value),
                    None if eps is None else float(eps),
                    value is None and profit is not None,
                )
            )
        return out

    def profits(self, those: Iterable[str]) -> tuple[str, int, dict[str, float]]:
        """(fiscal year, quarter, the profit of each up to that quarter): of the newest quarter that
        at least half of them have reported."""
        every = self._reports()
        by: dict[tuple[str, int], dict[str, float]] = {}
        for s in those:
            for r in every.get(s, []):
                if r.profit is not None:
                    by.setdefault((r.year, r.quarter), {})[s] = r.profit
        if not by:
            raise NoRecord("There is no profit on record for those companies.")
        most = max(len(x) for x in by.values())
        year, quarter = max(k for k, x in by.items() if len(x) * 2 >= most)
        return year, quarter, by[year, quarter]

    # ── the person's own paper book ──────────────────────────────────────────
    @functools.cached_property
    def mine(self) -> dict:
        """{"holdings", "trades", "watchlist", "account"} of the paper book in use."""
        if self._context is None:
            from backend.agents.user_context import get_context

            self._context = get_context
        try:
            return dict(self._context() or {})
        except Exception:  # no book yet: nothing is owned
            return {}
