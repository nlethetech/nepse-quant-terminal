"""NEPSE-Q on a small made-up market: every kind of answer, what it must refuse, and talks."""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
from pathlib import Path

import pytest

from backend.nepse_q import answer, in_lines
from backend.nepse_q.__main__ import PRACTICE, check, main
from backend.nepse_q.answers import ANSWERS
from backend.nepse_q.records import Records, grouped, percent, rupees

UNSEEN = Path(__file__).with_name("nepse_q_unseen.txt")
LAST = dt.date(2026, 4, 13)
TODAY = dt.date(2026, 4, 14)
#: symbol -> (first price, change a day). NABIL rises, EBL falls, UPPER rises faster.
LINES = {"NABIL": (400.0, 1.0), "EBL": (600.0, -1.0), "UPPER": (150.0, 0.5), "CHCL": (500.0, 0.0), "NEPSE": (2500.0, 2.0)}


class NotLinked:
    linked = False


def trading_days(n: int) -> list[dt.date]:
    """The last ``n`` days up to LAST, without Fridays and Saturdays."""
    out, d = [], LAST
    while len(out) < n:
        if d.weekday() not in (4, 5):
            out.append(d)
        d -= dt.timedelta(days=1)
    return out[::-1]


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    path = tmp_path_factory.mktemp("nepse_q") / "market.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE stock_prices (symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    db.execute("CREATE TABLE corporate_actions (symbol TEXT, fiscal_year TEXT, bookclose_date TEXT, cash_dividend_pct REAL, bonus_share_pct REAL, right_share_ratio TEXT)")
    db.execute("CREATE TABLE quarterly_earnings (symbol TEXT, fiscal_year TEXT, quarter INTEGER, eps REAL, net_profit REAL, revenue REAL, book_value REAL)")
    db.execute("CREATE TABLE fundamentals (symbol TEXT, date TEXT, market_cap REAL, shares_outstanding REAL, pe_ratio REAL, pb_ratio REAL, eps REAL, book_value_per_share REAL, roe REAL, sector TEXT)")
    days = trading_days(300)
    for s, (first, step) in LINES.items():
        for i, d in enumerate(days):
            c = first + step * i
            volume = 50_000.0 if s == "UPPER" and d == LAST else 5_000.0 + i % 7
            db.execute("INSERT INTO stock_prices VALUES (?,?,?,?,?,?,?)", (s, d.isoformat(), c, c + 2, c - 2, c, volume))
    # the day after LAST only carries the prices forward: nobody traded
    for s, d, c, v in db.execute("SELECT symbol, date, close, volume FROM stock_prices WHERE date = ?", (LAST.isoformat(),)).fetchall():
        db.execute("INSERT INTO stock_prices VALUES (?,?,?,?,?,?,?)", (s, TODAY.isoformat(), c, c, c, c, v))
    db.executemany("INSERT INTO corporate_actions VALUES (?,?,?,?,?,?)", [
        ("NABIL", "081-082", "2025-12-31", 12.5, 0.0, None), ("NABIL", "080-081", "2024-11-25", 10.0, 5.0, None), ("CHCL", "081-082", None, 0.0, 0.0, "1:0.5")])
    db.executemany("INSERT INTO quarterly_earnings VALUES (?,?,?,?,?,?,?)", [
        ("NABIL", "082-083", 2, 40.0, 2_000_000.0, None, None),  # in thousands: 10 crore shares, EPS 40
        ("NABIL", "081-082", 2, 32.0, 1_600_000_000.0, None, None), ("EBL", "082-083", 2, 20.0, 777.0, None, None),  # fits neither
        ("CHCL", "082-083", 2, -4.0, -80_000_000.0, None, None), ("UPPER", "082-083", 1, None, None, None, None)])
    db.executemany("INSERT INTO fundamentals VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("NABIL", "2026-04-05", 7e10, 1e8, 17.5, 2.0, 40.0, 350.0, 11.4, "Commercial Bank"), ("EBL", "2026-04-05", 3e10, 1e8, 15.0, 1.5, 20.0, 200.0, 10.0, "Commercial Banks"),
        ("UPPER", "2026-04-05", 3e10, 1e8, 60.0, 3.0, 5.0, 100.0, 5.0, "Hydro Power"), ("CHCL", "2026-04-05", 4e10, 4e7, 0.0, 2.5, -4.0, 200.0, 0.0, "Hydropower")])
    db.commit()
    db.close()
    return path


BOOK = {
    "holdings": [{"symbol": "NABIL", "qty": 100, "avg_cost": 500.0}, {"symbol": "EBL", "qty": 10, "avg_cost": 602.0}],
    "watchlist": [{"symbol": "UPPER", "source": "terminal"}],
    "trades": [{"date": "2026-04-01", "action": "BUY", "symbol": "NABIL", "qty": 100, "price": 500.0, "pnl_pct": None}],
}


@pytest.fixture
def ask(database):
    opened = []

    def _ask(question: str, *before: str, today: dt.date = TODAY, book: dict | None = None, client: object = None):
        rec = Records(database, today, client or NotLinked(), lambda: BOOK if book is None else book)
        opened.append(rec)
        return answer(question, before, rec)

    yield _ask
    for rec in opened:
        rec.close()


@pytest.mark.parametrize(("question", "parts"), [
    ("What is the price of NABIL?", ["Rs 699 on 13 April 2026", "up 0.14%", "Rs 698 on 12 April 2026"]),
    ("NABIL ko bhau kati cha?", ["Rs 699 on 13 April 2026"]),
    ("नबिलको भाउ कति छ?", ["Rs 699 on 13 April 2026"]),
    ("price of NABIL on 7 April", ["Rs 695 on 7 April 2026"]),
    ("How much did NABIL rise last month?", ["31 March 2026", "up"]),
    ("How did NABIL do over 6 months?", ["adjusted for bonus shares", "Cash dividends are not counted"]),
    ("How did banks do today?", ["Commercial banks were", "13 April 2026", "Of 2, 1 rose and 1 fell", "not the official index"]),
    ("How did NEPSE do today?", ["3,098.00 on 13 April 2026", "2 companies rose, 1 fell and 1 did not move"]),
    ("Highest price of EBL this year", ["The highest price of EBL", "1 January 2026"]),
    ("52 week low of NABIL", ["The lowest price of NABIL in the year to 13 April 2026"]),
    ("Compare NABIL and EBL over 3 months", ["NABIL did better than EBL", "13 April 2026"]),
    ("Which is cheaper, NABIL or EBL?", ["The P/E of NABIL is the highest and that of EBL the lowest"]),
    ("Which banks have the lowest P/E?", ["EBL has the lowest P/E of 2 commercial banks on 5 April 2026: 15.0"]),
    ("Which companies rose most today?", ["UPPER rose most of 4 companies"]),
    ("Which sectors did best this month?", ["Hydropower companies did best"]),
    ("Biggest company", ["NABIL has the highest market value of 4 companies", "Rs 7,000 crore"]),
    ("Which companies have the highest P/E?", ["1 with a P/E of zero or less is left out"]),
    ("What is the P/E of NABIL?", ["The P/E of NABIL was 17.5 on 5 April 2026"]),
    ("What is the P/E of CHCL?", ["no meaningful P/E"]),
    ("P/E of banks", ["The middle one of 2 commercial banks has a P/E of 16.2"]),
    ("Dividend yield of NABIL", ["was 1.8% on 13 April 2026", "face value of Rs 100"]),
    ("NABIL volume today", ["shares of NABIL were traded on 13 April 2026"]),
    ("What dividend did NABIL pay?", ["For 2081/82 the record of NABIL shows 12.50% cash", "31 December 2025"]),
    ("NABIL dividend 2080/81", ["10% cash and 5% bonus shares"]),
    ("NABIL bonus", ["are 5%, for 2080/81"]),
    ("When is the book close of NABIL?", ["was on 31 December 2025"]),
    ("How much profit did NABIL make?", ["profit of Rs 200.0 crore in the first 6 months of 2082/83", "it was Rs 160.0 crore, so it is up 25.0%"]),
    ("CHCL profit", ["made a loss of Rs 8.0 crore"]),
    ("How is NABIL doing?", ["NABIL closed at Rs 699", "one of the commercial banks"]),
    ("Any unusual volume today?", ["1 of the companies had unusual volume on 13 April 2026", "not why"]),
    ("Is the volume of NABIL unusual?", ["not unusual"]),
    ("How are my shares doing?", ["Your 2 paper shares are worth Rs 72,910"]),
    ("Which of my shares did worst?", ["EBL did worst of your 2"]),
    ("Do I own UPPER?", ["You do not hold UPPER"]),
    ("What did I buy last?", ["bought 100 NABIL at Rs 500 on 1 April 2026"]),
    ("What did I sell last?", ["There are no paper sales on record"]),
    ("How is my watchlist doing?", ["You follow 1 company"]),
    ("What is P/E?", ["price of a share divided by"]),
])
def test_each_kind_answers_from_the_records(ask, question, parts):
    said = in_lines(ask(question))
    for part in parts:
        assert part in said, said


def test_every_kind_in_the_practice_file_has_an_answer_and_back():
    kinds = {line.rsplit("|", 1)[1].split()[0] for line in PRACTICE.read_text(encoding="utf-8").splitlines() if "|" in line and not line.startswith("#")}
    assert kinds - {"hello", "thanks"} == set(ANSWERS) - {"hello", "thanks"}


# ── what may never happen ────────────────────────────────────────────────────
@pytest.mark.parametrize(("question", "part"), [
    ("Best stock to buy?", "I do not say what to buy, sell or hold."), ("Should I sell NABIL?", "I do not say what to buy, sell or hold."), ("NABIL kinne ki nakinne?", "I do not say what to buy, sell or hold."),
    ("Will NABIL go up tomorrow?", "Nobody can know what comes next"), ("bholi bajar kasto huncha", "Nobody can know what comes next"),
    ("Why did NABIL fall?", "I have no record of the reasons"), ("NABIL news", "I have no record of news"),
    ("NABIL price without dividends", 'did not understand "without"'), ("all banks except NABIL", 'did not understand "except"'), ("P/E of NABIL last year", "only as it stands now"),
    ("NABIL profit and dividend", "one at a time"), ("Which day did NABIL rise most?", "cannot look for the day"), ("Price of TESLA", 'did not understand "TESLA"'),
])
def test_it_refuses_and_offers_questions(ask, question, part):
    said = ask(question)
    assert part in said.text
    assert 1 <= len(said.say) <= 3
    assert all("unsure" not in str(x) for x in said.say)


def test_what_it_offers_can_be_answered(ask):
    for question in ("Best stock to buy?", "Will NABIL go up?", "NABIL xyz", "banks xyz", "xyz", "NABIL news", "How are my shares doing?"):
        for offered in ask(question).say:
            assert "did not understand" not in ask(offered).text and "not sure" not in ask(offered).text, offered


def test_a_misspelt_company_is_offered_and_never_taken(ask):
    said = ask("How is NABLI doing?")
    assert "I do not know" in said.text and "How is NABIL doing?" in said.say and "699" not in said.text


def test_a_missing_figure_is_said_and_zero_is_a_figure(ask):
    assert "There is no dividend of UPPER on record" in ask("What dividend did UPPER pay?").text
    assert "no cash and no bonus shares" in ask("What dividend did CHCL pay?").text
    assert "without a profit" in ask("UPPER profit").text
    assert "does not fit its EPS" in ask("EBL profit").text
    assert "There is no ROE of CHCL" in ask("ROE of CHCL").text  # the source writes 0 for a company with a loss


def test_a_day_without_trading_is_not_answered_as_a_day(ask):
    said = ask("How did NABIL do today?").text
    assert "no close of NABIL on record for 14 April 2026" in said and "13 April 2026" in said
    assert "prices of NABIL here begin on" in ask("price of NABIL on 3 March 2020").text


def test_old_prices_are_said_once_with_the_way_to_refresh(ask):
    late = dt.date(2026, 6, 1)
    said = ask("How did NABIL do last week?", today=late).text
    assert said.count("python scripts/ingestion/deterministic_daily_ingestion.py") == 1 and "13 April 2026" in said
    assert "ingestion" not in ask("How did NABIL do last week?").text
    assert "ingestion" not in ask("What is P/E?", today=late).text


def test_no_database_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setenv("NEPSE_DB_FILE", str(tmp_path / "none.db"))
    assert "python setup_data.py" in answer("How is NABIL doing?").text


@pytest.mark.parametrize("question", ["How is NABIL doing?", "Which banks rose most this month?", "How did NEPSE do today?", "Should I buy NABIL?", "NABIL dividend", "NABIL ra EBL ko tulana", "How are my shares doing?"])
def test_answers_are_written_plainly(ask, question):
    said = in_lines(ask(question))
    assert not re.search("[·—→]", said)
    assert re.search(r"\d{1,2} [A-Z][a-z]+ 20\d\d|20\d\d/\d\d", said), "an answer names its day or quarter"


# ── talks ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(("before", "question", "part"), [
    (["How is NABIL doing?"], "and EBL?", "EBL closed at"), (["How is NABIL doing?"], "last month?", "NABIL went from"), (["What is the P/E of NABIL?"], "and the dividend?", "the record of NABIL"),
    (["Which banks rose most today?"], "and hydropower?", "hydropower companies"), (["Which banks have the lowest P/E?"], "and the highest?", "has the highest P/E"),
    (["How is NABIL doing?"], "should I buy it?", "NABIL closed at"), (["How is NABIL doing?", "What is P/E?"], "its ROE?", "The ROE of NABIL"), ([], "and the dividend?", "Name one company"),
])
def test_a_question_goes_on_from_the_one_before(ask, before, question, part):
    assert part in in_lines(ask(question, *before))


# ── a linked terminal ────────────────────────────────────────────────────────
class Linked:
    linked = True

    def snapshot(self, symbols):
        return {"session": "2026-05-04", "rows": [{"symbol": "NABIL", "ltp": 720.0, "change_pct": 1.5, "pe": 18.0}]}

    def history(self, symbol, sessions):
        return {"columns": ["date", "close"], "rows": [["2026-04-13", 699.0], ["2026-05-03", 710.0], ["2026-05-04", 720.0]]} if symbol == "NABIL" else {}

    def movers(self, limit):
        return {"session": "2026-05-04", "gainers": [{"symbol": "UPPER", "change_pct": 9.9}], "losers": []}

    def company(self, symbol):
        return {"corporate_actions": [{"fiscal_year": "2082/83", "cash_dividend_pct": 15.0}]}


def test_a_linked_terminal_answers_with_the_newer_prices(ask):
    day = dt.date(2026, 5, 5)
    said = ask("What is the price of NABIL?", today=day, client=Linked()).text
    assert "Rs 720 on 4 May 2026" in said and "ingestion" not in said
    assert "18.0 on 4 May 2026" in ask("P/E of NABIL", today=day, client=Linked()).text
    assert "UPPER rose most on 4 May 2026: +9.9%" in ask("Which companies rose most today?", today=day, client=Linked()).text
    assert "15% cash" in ask("NABIL dividend", today=day, client=Linked()).text
    assert "ingestion" in ask("How is EBL doing?", today=day, client=Linked()).text  # nothing newer came for EBL


def test_a_website_that_does_not_answer_leaves_the_records_here(ask):
    from backend.agents.agent_tools import ToolError

    class Down:
        linked = True

        def __getattr__(self, name):
            def fail(*_):
                raise ToolError("down")

            return fail

    assert "Rs 699 on 13 April 2026" in ask("What is the price of NABIL?", client=Down()).text


# ── how figures are written, and the scores ──────────────────────────────────
def test_figures_are_written_the_nepali_way():
    assert [grouped(x) for x in (999, 1000, 123456, 12345678)] == ["999", "1,000", "1,23,456", "1,23,45,678"]
    assert rupees(398_000_000) == "Rs 39.8 crore" and rupees(-529.5) == "-Rs 529.50"
    assert [percent(x) for x in (2.51, -0.42, 0.01, -0.01)] == ["+2.5%", "-0.4%", "0.0%", "0.0%"]


def test_the_practice_file_is_read_as_written():
    right, total, wrong = check()
    assert total >= 150 and not wrong, wrong


def test_the_unseen_questions_are_never_answered_as_another_question():
    """These were not tuned on. A miss must be a refusal, never an answer to something else."""
    right, total, wrong = check(UNSEEN)
    assert total >= 40 and right >= 29
    assert all(got == "unsure" for _, _, got in wrong), wrong


def test_the_command_line(capsys):
    assert main(["--check"]) == 0
    assert "read as expected" in capsys.readouterr().out
    assert main(["--read", "How is NABIL doing?", "and NTC?"]) == 0
    assert capsys.readouterr().out.strip() == "how companies=NTC"


def test_a_purchase_is_not_shown_for_a_sale(ask):
    trades = [
        {"date": "2026-04-09", "action": "SELL", "symbol": "EBL", "qty": 20, "price": 700.0, "pnl_pct": 4.0},
        {"date": "2026-04-01", "action": "BUY", "symbol": "NABIL", "qty": 100, "price": 500.0, "pnl_pct": None},
    ]
    book = {**BOOK, "trades": trades}
    assert "purchase on record: bought 100 NABIL" in ask("What did I buy last?", book=book).text
    assert "sale on record: sold 20 EBL" in ask("What did I sell last?", book=book).text
    assert "trade on record: sold 20 EBL" in ask("What was my last trade?", book=book).text


def test_two_limits_are_not_answered_as_one(ask):
    said = ask("Which banks have P/E over 10 and under 16?")
    assert "over 10 and under 16" in said.text and not said.rows
