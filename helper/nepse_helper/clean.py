"""What may be sent, and nothing else.

The four tables in SENT are everything the helper can send. Each row is built
by one of the four ..._row functions below, and each cell must be a company
symbol, a date, a number, BUY or SELL, or one of the fixed words in KINDS.
A name, a BOID, a client number or a phone number has no place to go.
"""

import csv
import io
import re
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation

SENT = {
    "meroshare_history.csv": ("Scrip", "Transaction Date", "Credit Quantity", "Debit Quantity",
                              "Balance After Transaction", "History Description"),
    "meroshare_average_cost.csv": ("Scrip Name", "WACC Calculated Quantity", "WACC Rate",
                                   "Total Cost of Capital", "Last Modification Date"),
    "meroshare_shares.csv": ("Scrip", "Current Balance"),
    "tms_trades.csv": ("Symbol", "Trade Date", "Buy/Sell", "Trade Qty", "Price(NPR)"),
}

# MeroShare's description of a line can hold account and settlement numbers.
# It is never sent. The first pattern that fits gives the fixed word sent instead.
KINDS = (
    (r"UN-?PLEDGE|PLEDGE (RELEASE|CLOSE)|RELEASE OF PLEDGE", "UNPLEDGE"),
    (r"INVOK|INVOCATION", "TRANSFER"),
    (r"PLEDGE", "PLEDGE"),
    (r"UN-?FREEZE|DEFREEZE", "UNFREEZE"),
    (r"FREEZE|FROZEN", "FREEZE"),
    (r"\bON[- ]?CR\b|\bON-?MARKET\b.*\bCR", "ON-CR"),  # bought in the market
    (r"\bON[- ]?DR\b|\bON-?MARKET\b.*\bDR", "ON-DR"),  # sold in the market
    (r"\bMERG|AMALGAMATION|ACQUISITION|\bSWAP\b", "MERGER"),
    (r"BONUS|CA-BON", "BONUS"),
    (r"\bRIGHT|\bCA-RIG|\bRTS\b", "RIGHT"),
    (r"FURTHER PUBLIC OFFERING|\bFPO\b", "FPO"),
    (r"PUBLIC OFFERING|\bIPO\b|PUBLIC ISSUE", "IPO"),
    (r"AUCTION", "AUCTION"),
    (r"REMAT", "REMAT"),
    (r"DEMAT", "DEMAT"),
    (r"REDEMPTION|REDEEM|MATURITY", "REDEMPTION"),
    (r"TRANSFER|TRANSMISSION|\bOF-[CD]R|OFF[- ]MARKET|GIFT|INHERIT", "TRANSFER"),
    (r"", "OTHER"),
)


class Unreadable(Exception):
    """This row cannot be read. The person is told, and the row is not sent."""


def _symbol(value):
    text = str(value or "").strip().upper()
    if not re.fullmatch(r"(?=.*[A-Z])[A-Z0-9]{1,15}", text):
        raise Unreadable("no company symbol")
    return text


def _number(value, need=False):
    """'1,234.50' becomes '1234.5'. Empty and '-' are 0."""
    text = str("" if value is None else value).replace(",", "").strip()
    try:
        number = round(Decimal("0" if text in ("", "-") else text), 4)
        if not 0 <= number < 10**11 or (need and number == 0):
            raise InvalidOperation
    except InvalidOperation:
        raise Unreadable("a number is missing or not readable") from None
    text = format(number, "f")
    return (text.rstrip("0").rstrip(".") if "." in text else text) or "0"


NEPALI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _date(value, month_first=False):
    text = str(value or "").strip().translate(NEPALI_DIGITS)
    try:
        if re.fullmatch(r"[0-9-]{10}T.*Z", text):  # world time; Nepal is 5:45 ahead
            day = (datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S") + timedelta(hours=5, minutes=45)).date()
        elif re.fullmatch(r"[0-9]{5}(\.[0-9]+)?", text):  # how Excel stores a date
            day = date(1899, 12, 30) + timedelta(days=int(float(text)))
        else:
            one, two, three = map(int, re.match(r"([0-9]+)[-/.]([0-9]+)[-/.]([0-9]+)(?![0-9])", text).groups())
            if one > 31:
                day = date(one, two, three)
            else:
                day = date(three, one, two) if month_first else date(three, two, one)
        if not date(1990, 1, 1) <= day <= date.today() + timedelta(days=1):
            raise ValueError
    except (AttributeError, ValueError, OverflowError):
        raise Unreadable("no readable date") from None
    return day.isoformat()


def history_row(symbol, day, credit, debit, balance, description, month_first=False):
    words = " ".join(str(description or "").upper().split())
    kind = next(kind for pattern, kind in KINDS if re.search(pattern, words))
    credit, debit = _number(credit), _number(debit)
    if credit == debit == "0":
        raise Unreadable("no shares in or out")
    return _symbol(symbol), _date(day, month_first), credit, debit, _number(balance), kind


def cost_row(symbol, shares, rate, total, changed, month_first=False):
    changed = _date(changed, month_first) if str(changed or "").strip() else ""
    return _symbol(symbol), _number(shares), _number(rate, need=True), _number(total), changed


def shares_row(symbol, shares):
    return _symbol(symbol), _number(shares)


SIDES = {"B": "BUY", "BUY": "BUY", "BOUGHT": "BUY", "PURCHASE": "BUY", "1": "BUY",
         "S": "SELL", "SELL": "SELL", "SOLD": "SELL", "SALE": "SELL", "2": "SELL"}
COMPLETED = {"COMPLETED", "COMPLETE", "EXECUTED", "TRADED", "SETTLED", "FILLED", "SUCCESS"}


def day_in_number(trade_id):
    """TMS often leaves the date empty, but an exchange trade number begins
    with its date. The number is used for that and is not sent."""
    if not re.fullmatch(r"[0-9]{12,20}", trade_id):
        return ""
    try:
        return _date("%s-%s-%s" % (trade_id[:4], trade_id[4:6], trade_id[6:8]))
    except Unreadable:
        return ""


def trade_row(symbol, day, side, shares, price, trade_id="", status=None, month_first=False):
    """status is None if the list has no such column."""
    if status is not None and status.strip().upper() not in COMPLETED:
        raise Unreadable("not a completed trade (its state is '%s')" % (status.strip()[:30] or "empty"))
    day = _date(day, month_first) if str(day or "").strip() else day_in_number(trade_id) or _date("")
    side = SIDES.get(str(side or "").strip().upper())
    if not side:
        raise Unreadable("neither buy nor sell")
    return _symbol(symbol), day, side, _number(shares, need=True), _number(price, need=True)


def newest_first(rows):
    """Newest day first. Inside one day the order of the source is kept, turned if it was oldest first."""
    if rows and rows[0][1] < rows[-1][1]:
        rows = rows[::-1]
    return sorted(rows, key=lambda row: row[1], reverse=True)


def as_csv(name, rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(SENT[name])
    writer.writerows(rows)
    return out.getvalue()
