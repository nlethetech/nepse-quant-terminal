"""Reads the files a person downloaded: the TMS trade book, and MeroShare's
transaction history, average cost (WACC) report and My Shares.

It looks only at spreadsheet files directly in the folder the person chose,
and knows a file by its column titles, not by its name."""

import csv
import io
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from . import Stop, clean

LARGEST_FILE = 10_000_000

# table: {field: possible column titles}. The first title found is used.
COLUMNS = {
    "tms_trades.csv": {
        "symbol": ("symbol", "securitysymbol", "scrip", "stocksymbol", "scripname"), "day": ("tradedate", "transactiondate", "date"),
        "side": ("buysell", "buyorsell", "side", "transactiontype"),
        "shares": ("tradeqty", "tradequantity", "tradedquantity", "quantity", "qty"),
        "price": ("pricenpr", "tradeprice", "price", "rate"), "trade_id": ("exchangetradeid", "tradeid", "tradeno"),
        "status": ("status", "tradestatus", "orderstatus")},
    "meroshare_history.csv": {
        "symbol": ("scrip", "scripname", "symbol"), "day": ("transactiondate",), "credit": ("creditquantity",),
        "debit": ("debitquantity",), "balance": ("balanceaftertransaction",), "description": ("historydescription",)},
    "meroshare_average_cost.csv": {
        "symbol": ("scripname", "scrip"), "shares": ("wacccalculatedquantity",), "rate": ("waccrate",),
        "total": ("totalcostofcapital",), "changed": ("lastmodificationdate",)},
    "meroshare_shares.csv": {"symbol": ("scrip", "scripname"), "shares": ("currentbalance",)},
}
CAN_BE_MISSING = {"day", "trade_id", "changed", "status"}
ORDER = {"orderno", "ordernumber", "orderid", "orderdate"}
OWNER = ("client", "clientcode", "demat", "boid")  # read only to notice files of two different people
BUILD = {"tms_trades.csv": clean.trade_row, "meroshare_history.csv": clean.history_row,
         "meroshare_average_cost.csv": clean.cost_row, "meroshare_shares.csv": clean.shares_row}


# ---- a file into rows of cells ----

class _HtmlTable(HTMLParser):
    """Some brokers' "Excel" files are really a web page with a table."""

    def __init__(self):
        super().__init__()
        self.rows, self.in_cell = [], False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th") and self.rows:
            self.rows[-1].append("")
            self.in_cell = True

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.in_cell = False

    def handle_data(self, data):
        if self.in_cell:
            self.rows[-1][-1] += data


def _excel(raw):
    """The first sheet of an .xlsx file, which is a zip of XML files."""
    book = zipfile.ZipFile(io.BytesIO(raw))
    if sum(part.file_size for part in book.infolist()) > 10 * LARGEST_FILE:
        raise ValueError
    names = book.namelist()

    def text_of(element):
        return "".join(t.text or "" for t in element.iter() if t.tag.endswith("}t"))

    shared = []
    if "xl/sharedStrings.xml" in names:
        shared = [text_of(s) for s in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
    sheet = min((n for n in names if re.fullmatch(r"xl/worksheets/sheet[0-9]+\.xml", n)), key=lambda n: (len(n), n))
    rows = []
    for row in ElementTree.fromstring(book.read(sheet)).iter():
        if not row.tag.endswith("}row"):
            continue
        cells = {}
        for cell in row:
            letters = re.match("[A-Z]*", cell.get("r", "")).group()
            place = len(cells)
            if letters:
                place = 0
                for letter in letters:
                    place = place * 26 + ord(letter) - 64
                place -= 1
            value = next((v.text or "" for v in cell if v.tag.endswith("}v")), "")
            if cell.get("t") == "s":
                value = shared[int(value)]
            elif cell.get("t") == "inlineStr":
                value = text_of(cell)
            if place < 1000:
                cells[place] = value
        rows.append([cells.get(i, "") for i in range(max(cells, default=-1) + 1)])
    return rows


def read_cells(raw):
    if raw.startswith(b"PK"):
        try:
            return _excel(raw)
        except (zipfile.BadZipFile, ElementTree.ParseError, KeyError, IndexError, ValueError, RuntimeError):
            raise clean.Unreadable("this Excel file cannot be read. Open it, save it as CSV, and try again") from None
    if raw.startswith(b"\xd0\xcf\x11\xe0"):
        raise clean.Unreadable("this is an old kind of Excel file. Open it, save it as CSV, and try again")
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", errors="replace")
    if "<table" in text[:5000].lower():
        page = _HtmlTable()
        page.feed(text)
        return page.rows
    first = text[:5000]
    return list(csv.reader(io.StringIO(text), delimiter=max(",;\t", key=first.count)))


# ---- rows of cells into clean rows ----

def _title(cell):
    return re.sub("[^a-z0-9]", "", str(cell).lower())


def _recognise(cells):
    """(table, number of the title row, {field: column}, owner column), or None."""
    for number, row in enumerate(cells[:20]):
        titles = [_title(c) for c in row]
        for table, fields in COLUMNS.items():
            found = {f: next((titles.index(t) for t in names if t in titles), None) for f, names in fields.items()}
            if all(place is not None or f in CAN_BE_MISSING for f, place in found.items()):
                owner = next((titles.index(t) for t in OWNER if t in titles), None)
                return table, number, found, owner
    return None


def read_table(cells, name):
    """(table, [(identity, clean row)], owners, problems), or None if it is some other file.

    The identity is how the same line in two files is noticed. It is not sent."""
    known = _recognise(cells)
    if not known:
        return None
    table, start, places, owner_place = known
    if table == "tms_trades.csv" and places["trade_id"] is None and ORDER & {_title(c) for c in cells[start]}:
        raise clean.Unreadable("this is a list of orders, not of trades")
    body = [(n, row) for n, row in enumerate(cells[start + 1:], start + 2) if any(str(c).strip() for c in row)]

    def cell(row, place):
        return str(row[place]).strip() if place is not None and place < len(row) else ""

    # 03/14/2026 can only be month first, so then the whole column is read that way
    day_place = places.get("day", places.get("changed"))
    dates = [re.match(r"([0-9]{1,2})[-/.]([0-9]{1,2})[-/.]", cell(row, day_place)) for _, row in body]
    month_first = any(int(d[2]) > 12 for d in dates if d)

    rows, owners, problems = [], set(), []
    for number, row in body:
        values = {f: cell(row, place) for f, place in places.items() if f != "status" or place is not None}
        if any(_title(c).startswith(("total", "grandtotal")) for c in row[:3]) and not values["symbol"]:
            continue
        if table != "meroshare_shares.csv":
            values["month_first"] = month_first
        try:
            clean_row = BUILD[table](**values)
        except clean.Unreadable as why:
            problems.append("%s, line %d: left out, %s" % (name, number, why))
            continue
        other_day = clean.day_in_number(values.get("trade_id") or "")
        if table == "tms_trades.csv" and other_day and other_day != clean_row[1]:
            problems.append("%s, line %d: used with the date %s, but its trade number says %s"
                            % (name, number, clean_row[1], other_day))
        rows.append((values.get("trade_id") or clean_row, clean_row))
        if cell(row, owner_place):
            owners.add(cell(row, owner_place))
    return table, rows, owners, problems


def read_folder(folder, chosen=None):
    """({table: rows}, names of the files used, problems).

    Files may overlap. A line that is in two files counts once; two equal lines
    inside one file are two real lines and both count.
    chosen: these files instead of all in the folder."""
    try:
        paths = [p for p in (Path(folder).iterdir() if chosen is None else map(Path, chosen)) if p.suffix.lower() in (".csv", ".xlsx", ".xls") and p.is_file()]
        paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        raise Stop("The helper cannot open that folder or those files.") from None
    lines, newest, used, problems = {}, {}, [], []
    owners = {"TMS": set(), "MeroShare": set()}
    for path in paths:
        try:
            if path.stat().st_size > LARGEST_FILE:
                raise clean.Unreadable("the file is too large")
            found = read_table(read_cells(path.read_bytes()), path.name)
        except (clean.Unreadable, OSError, csv.Error) as why:
            problems.append("%s: left out, %s" % (path.name, why if isinstance(why, clean.Unreadable) else "cannot be opened"))
            continue
        if not found:
            continue
        table, rows, who, unread = found
        used.append(path.name)
        problems += unread
        owners["TMS" if table == "tms_trades.csv" else "MeroShare"] |= who
        if table in ("meroshare_average_cost.csv", "meroshare_shares.csv"):
            newest.setdefault(table, [row for _, row in rows])  # a picture of today: only the newest file counts
            continue
        if len(rows) > 1 and rows[0][1][1] < rows[-1][1][1]:
            rows.reverse()  # newest first, as MeroShare lists them
        count = Counter(identity for identity, _ in rows)
        kept = lines.setdefault(table, {})
        for identity, row in rows:
            times = 1 if isinstance(identity, str) else count[identity]
            kept[identity] = (row, max(times, kept.get(identity, (row, 0))[1]))
    for site, who in owners.items():
        if len(who) > 1:
            raise Stop("These %s files belong to different accounts. Put one person's files "
                       "in a folder of their own." % site)
    tables = {table: [row for row, times in kept.values() for _ in range(times)] for table, kept in lines.items()}
    return {**{table: clean.newest_first(rows) for table, rows in tables.items()}, **newest}, used, problems
