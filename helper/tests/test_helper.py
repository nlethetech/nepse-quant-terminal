"""Reading, showing, sending and forgetting, against made-up sites."""

import ctypes
import http.client
import io
import json
import os
import pathlib
import ssl
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

from nepse_helper import Stop, clean, gate, helper, system_mac, system_windows
from tests import STORE
from tests import pretend_sites as sites

TITLES = ["CLIENT", "CLIENT NAME", "SYMBOL", "EXCHANGE TRADE ID", "TRADE DATE", "BUY/SELL", "TRADE QTY", "PRICE(NPR)"]


def trade_line(number, side="Buy", shares="100", client="800123"):
    return [client, sites.NAME, "NABIL", number, "", side, shares, "300"]


def as_csv(*rows):
    return "\n".join(",".join(r) for r in rows).encode()


def as_excel(*rows):
    """An .xlsx as TMS makes it: shared strings, and empty cells left out."""
    words = sorted({c for r in rows for c in r})
    cells = "".join("<row>%s</row>" % "".join('<c r="%s%d" t="s"><v>%d</v></c>' % (chr(65 + i), n, words.index(c))
                                               for i, c in enumerate(r) if c) for n, r in enumerate(rows, 1))
    space = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as book:
        book.writestr("xl/sharedStrings.xml", "<sst %s>%s</sst>" % (space, "".join("<si><t>%s</t></si>" % w for w in words)))
        book.writestr("xl/worksheets/sheet1.xml", "<worksheet %s><sheetData>%s</sheetData></worksheet>" % (space, cells))
    return out.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        self.site = sites.Site()
        self.addCleanup(self.site.server_close)
        self.addCleanup(self.site.shutdown)
        self.addCleanup(setattr, gate, "_connect", gate._connect)
        gate._connect = sites.connect_to(self.site)
        STORE.kept.clear()
        self.helper = helper.Helper()
        self.folder = pathlib.Path(tempfile.mkdtemp())

    def read(self, keep=False):
        self.helper.read_meroshare(sites.DP, sites.USER, sites.PASSWORD, keep)

    def put(self, name, content, age=0):
        (self.folder / name).write_bytes(content)
        os.utime(self.folder / name, (1e9 - age, 1e9 - age))

    def written(self):
        return "\n".join(p.read_text(encoding="utf-8") for p in helper.FOLDER.rglob("*") if p.is_file())

    def nothing_private(self, text):
        for word in sites.PRIVATE + (sites.KEY,):
            self.assertNotIn(word, text)


class MeroShare(Case):
    def test_reads_and_keeps_only_what_may_be_sent(self):
        self.read()
        self.assertEqual(self.helper.tables(), {
            "meroshare_history.csv": [("NABIL", "2024-03-02", "0", "40", "75", "ON-DR"), ("NABIL", "2024-02-01", "15", "0", "115", "BONUS"),
                                      ("NABIL", "2024-01-05", "100", "0", "100", "ON-CR"), ("CREST", "2023-05-05", "10", "0", "10", "IPO")],
            "meroshare_average_cost.csv": [("NABIL", "115", "262.1739", "30150", "2024-02-02")]})
        self.nothing_private(self.helper.show())
        self.nothing_private(self.written())
        self.assertIn("NABIL                  75\n", self.helper.show())

    def test_more_than_one_page(self):
        self.addCleanup(setattr, helper.meroshare, "PAGE", 500)
        helper.meroshare.PAGE = 3
        self.read()
        self.assertEqual(len(self.helper.tables()["meroshare_history.csv"]), 4)

    def test_a_missing_or_renamed_field_stops_with_its_name(self):
        for place, field, new in ((sites.HISTORY, "creditQty", "creditQuantity"), (sites.HISTORY, "historyDesc", "description"),
                                  (sites.HISTORY, "balAfterTrans", "balance"), (sites.WACC, "averageBuyRate", "rate")):
            for line in place:
                line[new] = line.pop(field)
            try:
                with self.assertRaisesRegex(Stop, "no field '%s'" % field):
                    self.read()
            finally:
                for line in place:
                    line[field] = line.pop(new)
            self.assertEqual(self.helper.tables(), {})
        self.site.change = {"/api/meroShareView/myTransaction/": (200, {}, {"transactionView": sites.HISTORY})}
        with self.assertRaisesRegex(Stop, "no field 'totalItems'"):
            self.read()

    def test_a_part_of_the_history_is_not_taken_for_all(self):
        self.site.change = {"/api/meroShareView/myTransaction/": (200, {}, {"transactionView": sites.HISTORY, "totalItems": 9})}
        with self.assertRaisesRegex(Stop, "only 4 of your 9"):
            self.read()
        self.assertEqual(self.helper.tables(), {})

    def test_a_certificate_problem_says_what_to_do(self):
        folder = tempfile.mkdtemp()
        site = sites.Site(sites.certificate(folder))
        self.addCleanup(site.server_close)
        self.addCleanup(site.shutdown)
        gate._connect = lambda host: http.client.HTTPSConnection("127.0.0.1", site.server_port, timeout=5,
                                                                 context=ssl.create_default_context())
        with self.assertRaisesRegex(Stop, "date and time are right.*Install Certificates"):
            self.read()
        self.assertEqual(site.seen, [])

    def test_a_refused_login_is_tried_once_and_not_kept(self):
        STORE.kept["MeroShare login"] = b"[]"
        with self.assertRaises(Stop) as stop:
            self.helper.read_meroshare(sites.DP, sites.USER, "wrong-Secret", True)
        self.assertEqual(len(self.site.posts("/api/meroShare/auth/")), 1)
        self.assertNotIn("Secret", str(stop.exception) + self.written())
        self.assertEqual(STORE.kept, {})

    def test_every_no_to_the_login_drops_the_saved_one(self):
        for status, body, dropped in ((400, {}, True), (401, {}, True), (403, {}, True), (404, {}, True), (422, {}, True), (423, {}, True),
                                      (200, {"message": "Invalid password"}, True), (429, {}, False), (500, {}, False),
                                      (200, b"<html>maintenance", False)):
            self.site.seen.clear()
            STORE.kept["MeroShare login"] = b"[]"
            self.site.change = {"/api/meroShare/auth/": (status, {}, body)}
            with self.assertRaises(Stop):
                self.read()
            self.assertEqual("MeroShare login" not in STORE.kept, dropped, (status, body))
            self.assertEqual(len(self.site.posts("/api/meroShare/auth/")), 1)

    def test_two_files_in_one_moment(self):
        """The clock of Windows can say the same time twice."""
        with mock.patch.object(helper, "datetime") as clock:
            clock.now.return_value.strftime.return_value = "now"
            made = [helper.write_new("records", text) for text in "ab"]
        self.assertEqual([(p.name, p.read_text(encoding="utf-8")) for p in made], [("now.txt", "a"), ("now (2).txt", "b")])

    def test_the_list_of_tms_addresses(self):
        def read(*details):
            details[5].append("POST /tmsapi/v2/auth/authenticate")
            details[6].append("GET /login")
            details[8].extend(facts)
            raise Stop("TMS did something else.", 403)

        facts = []
        with mock.patch.object(helper.tms_window, "read", read), self.assertRaises(Stop) as stop:
            self.helper.read_tms("19", sites.TMS_USER, sites.TMS_PASSWORD, False)
        self.assertEqual(stop.exception.status, 403)
        place = pathlib.Path(str(stop.exception).split(" in: ")[1])
        self.assertEqual(place.parent, helper.FOLDER / "records")
        text = place.read_text(encoding="utf-8")
        self.assertRegex(text, r"LET THROUGH\nGET /login\n\nBLOCKED, NOT SENT\nPOST /tmsapi/v2/auth/authenticate\n$")
        facts.append("Answer 400. Its fields: message.")
        with mock.patch.object(helper.tms_window, "read", read), self.assertRaises(Stop) as stop:
            self.helper.read_tms("19", sites.TMS_USER, sites.TMS_PASSWORD, False)
        shown = str(stop.exception).split(" in: ")[1].split("\n")  # the file, and the same under Details
        self.assertEqual(shown[1:], ["Answer 400."])
        self.assertIn("WITHOUT ANY VALUE\n" + facts[0], pathlib.Path(shown[0]).read_text(encoding="utf-8"))

    def test_stops_on_refusal_redirect_changed_page_and_no_token(self):
        for answer in ((403, {}, {}), (302, {"Location": "/other"}, {}), (200, {}, b"<html>Request Rejected"), (200, {}, {}), (500, {}, {})):
            self.site.seen.clear()
            self.site.change = {"/api/meroShare/auth/": answer}
            with self.assertRaises(Stop):
                self.read()
            self.assertEqual([s[1] for s in self.site.seen], ["/api/meroShare/capital/", "/api/meroShare/auth/"])
        self.site.change = {"/api/myPurchase/waccReport/": (200, {}, {"new": 1})}
        with self.assertRaises(Stop):
            self.read()
        self.assertEqual(self.helper.tables(), {})

    def test_login_is_kept_only_if_ticked_and_only_in_the_store(self):
        self.read()
        self.assertEqual(STORE.kept, {})
        self.read(keep=True)
        self.assertEqual(json.loads(STORE.kept["MeroShare login"]), [sites.DP, sites.USER, sites.PASSWORD])
        self.nothing_private(self.written())

    def test_it_says_what_it_is(self):
        self.read()
        self.assertEqual({s[2]["User-Agent"] for s in self.site.seen}, {"nepse-readonly-helper/0.1"})


class Sending(Case):
    def setUp(self):
        super().setUp()
        self.read()
        STORE.kept["NEPSE Quant key"] = json.dumps({"key": sites.KEY, "account": "t***@example.com"}).encode()
        self.site.seen.clear()

    def test_test_mode_cannot_send(self):
        shown = self.helper.show()
        for act in (lambda: self.helper.send(shown),):
            with self.assertRaises(gate.NotAllowed):
                act()
        self.assertEqual(self.site.seen, [])
        path = self.helper.save_test_result(shown)
        if sys.platform != "win32":  # on Windows see tests/test_windows.py
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual({p.stat().st_mode & 0o777 for p in (helper.FOLDER, path.parent)}, {0o700})
        self.assertEqual(path.read_text(encoding="utf-8"), shown)
        self.helper.switch_sending(True)
        helper.Helper()
        self.assertFalse(gate.sending_is_on)

    def test_sends_exactly_what_was_shown(self):
        self.helper.switch_sending(True)
        shown = self.helper.show()
        self.assertEqual(self.helper.account(), "t***@example.com")
        self.helper.send(shown)
        sent = self.site.posts(helper.PREVIEW)[0]
        self.assertEqual(list(sent), ["files"])
        for file in sent["files"]:
            self.assertEqual(set(file), {"name", "text"})
            self.assertIn(file["text"], shown)
            self.assertIn(file["text"], self.helper.record.read_text(encoding="utf-8"))
            self.assertEqual(file["text"].splitlines()[0], ",".join(clean.SENT[file["name"]]))
        self.assertEqual(self.site.posts(helper.CONFIRM), [{"import_token": "ticket-1", "mode": "append"}])
        self.nothing_private(json.dumps(sent))
        self.nothing_private(self.written())
        self.assertEqual({s[1] for s in self.site.seen}, {helper.PREVIEW, helper.CONFIRM})

    def test_disconnected_on_the_website(self):
        self.helper.switch_sending(True)
        self.site.change = {helper.PREVIEW: (401, {}, {})}
        with self.assertRaisesRegex(Stop, "no longer connected"):
            self.helper.send(self.helper.show())
        self.assertEqual((STORE.kept, gate.sending_is_on, self.helper.account()), ({}, False, None))

    def test_does_not_send_something_else_than_shown(self):
        self.helper.switch_sending(True)
        shown = self.helper.show()
        self.helper.direct["meroshare_average_cost.csv"] = []
        for text in (shown, ""):
            with self.assertRaises(Stop):
                self.helper.send(text)
        self.assertEqual(self.site.seen, [])

    def test_says_so_when_the_server_side_is_not_built(self):
        self.helper.switch_sending(True)
        self.site.change = {helper.PREVIEW: (404, {}, {})}
        with self.assertRaisesRegex(Stop, "cannot take this yet"):
            self.helper.send(self.helper.show())
        self.assertIn("did not finish", self.helper.record.read_text(encoding="utf-8"))
        self.assertEqual(self.site.posts(helper.CONFIRM), [])


class Files(Case):
    def test_trades_from_excel_csv_and_web_page(self):
        rows = [TITLES, trade_line("2024010505000001"), trade_line("2024022905000009", "Sell", "40")]
        html = "<html><table>%s</table></html>" % "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % c for c in r) for r in rows)
        want = [("NABIL", "2024-02-29", "SELL", "40", "300"), ("NABIL", "2024-01-05", "BUY", "100", "300")]
        for name, content in (("a.xlsx", as_excel(*rows)), ("a.csv", as_csv(*rows)), ("a.xls", html.encode()), ("a.csv", as_csv(*rows).decode().encode("utf-16"))):
            self.folder = pathlib.Path(tempfile.mkdtemp())
            self.put(name, content)
            self.assertEqual(self.helper.read_files(self.folder), [name])
            self.assertEqual(self.helper.tables(), {"tms_trades.csv": want}, name)
            self.nothing_private(self.helper.show())

    def test_overlapping_files_count_once(self):
        self.put("one.csv", as_csv(TITLES, trade_line("2024010505000001"), trade_line("2024010605000002")))
        self.put("two.csv", as_csv(TITLES, trade_line("2024010605000002"), trade_line("2024010705000003")))
        self.helper.read_files(self.folder)
        self.assertEqual([r[1] for r in self.helper.tables()["tms_trades.csv"]], ["2024-01-07", "2024-01-06", "2024-01-05"])
        titles, line = [t for t in TITLES if t != "EXCHANGE TRADE ID"], ["800123", "x", "NABIL", "2024-01-05", "Buy", "10", "300"]
        self.put("one.csv", as_csv(titles, line, line))
        self.put("two.csv", as_csv(titles, line))
        self.helper.read_files(self.folder)
        self.assertEqual(len(self.helper.tables()["tms_trades.csv"]), 2)

    def test_two_people_in_one_folder(self):
        self.put("one.csv", as_csv(TITLES, trade_line("2024010505000001")))
        self.put("two.csv", as_csv(TITLES, trade_line("2024010505000002", client="900")))
        with self.assertRaisesRegex(Stop, "different accounts"):
            self.helper.read_files(self.folder)

    def test_unreadable_lines_and_files_are_named(self):
        self.put("trades.csv", as_csv(TITLES, trade_line("2024010505000001"), trade_line("", "Buy"), trade_line("2024010505000003", "?")))
        self.put("old.xls", b"\xd0\xcf\x11\xe0")
        self.put("bad.xlsx", b"PK nothing")
        self.put("other.csv", b"a,b\n1,2\n")
        self.assertEqual(self.helper.read_files(self.folder), ["trades.csv"])
        shown = self.helper.show()
        for text in ("trades.csv, line 3: left out, no readable date", "trades.csv, line 4: left out, neither buy nor sell",
                     "old.xls: left out, this is an old", "bad.xlsx: left out, this Excel"):
            self.assertIn(text, shown)
        self.assertNotIn("other.csv", shown)

    def test_meroshare_files_and_newest_picture(self):
        self.put("h.csv", as_csv(["S.N", "Scrip", "Transaction Date", "Credit Quantity", "Debit Quantity", "Balance After Transaction", "History Description"],
                                 ["1", "NABIL", "2024-01-05", "100", "-", "100", "ON-CR TD:1 " + sites.BOID]))
        self.put("s1.csv", as_csv(["S.N", "Scrip", "Current Balance", "Value"], ["1", "NABIL", "75", "9"], ["Total", "", "", "9"]), age=9)
        self.put("s2.csv", as_csv(["S.N", "Scrip", "Current Balance", "Value"], ["1", "NABIL", "80", "9"]))
        self.helper.read_files(self.folder)
        self.assertEqual(self.helper.tables()["meroshare_shares.csv"], [("NABIL", "80")])
        self.nothing_private(self.helper.show())
        self.read()  # read directly: it replaces the downloaded MeroShare files
        self.assertNotIn("meroshare_shares.csv", self.helper.tables())
        self.assertEqual(len(self.helper.tables()["meroshare_history.csv"]), 4)


    def test_the_date_column_wins_and_a_conflict_is_shown(self):
        line = trade_line("2024010505000001")
        line[4] = "2024-05-06"
        self.put("t.csv", as_csv(TITLES, line))
        self.helper.read_files(self.folder)
        self.assertEqual(self.helper.tables()["tms_trades.csv"], [("NABIL", "2024-05-06", "BUY", "100", "300")])
        self.assertIn("t.csv, line 2: used with the date 2024-05-06, but its trade number says 2024-01-05", self.helper.show())

    def test_only_completed_trades_count(self):
        states = ("Completed", "EXECUTED", "Pending", "Cancelled", "Rejected", "Something", "")
        self.put("t.csv", as_csv([*TITLES, "STATUS"], *[trade_line("202401050500000%d" % i) + [s] for i, s in enumerate(states)]))
        self.helper.read_files(self.folder)
        self.assertEqual(len(self.helper.tables()["tms_trades.csv"]), 2)
        for state in ("Pending", "Cancelled", "Rejected", "Something", "empty"):
            self.assertIn("left out, not a completed trade (its state is '%s')" % state, self.helper.show())

    def test_a_list_of_orders_is_not_a_list_of_trades(self):
        self.put("o.csv", b"Order No,Symbol,Buy/Sell,Qty,Price,Status,Order Date\n1,NABIL,Buy,100,300,COMPLETED,2024-01-05\n")
        self.assertEqual(self.helper.read_files(self.folder), [])
        self.assertIn("a list of orders, not of trades", self.helper.show())

    def test_side_must_be_a_known_word(self):
        self.put("t.csv", as_csv(TITLES, *[trade_line("202401050500000%d" % i, s) for i, s in enumerate(("B", "Sale", "Short", "Both", "Pending"))]))
        self.helper.read_files(self.folder)
        self.assertEqual([r[2] for r in self.helper.tables()["tms_trades.csv"]], ["BUY", "SELL"])


class Clean(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(clean._date("2024-01-14T18:15:00.000Z"), "2024-01-15")
        self.assertEqual(clean._date("45306"), "2024-01-15")
        self.assertEqual(clean._date("२०२४-०१-१५"), "2024-01-15")
        self.assertEqual(clean._number("१,२३४.५"), "1234.5")
        self.assertEqual(clean._date("15/01/2024"), "2024-01-15")
        self.assertEqual(clean._date("01/15/2024", month_first=True), "2024-01-15")
        for bad in ("", "2080-10-01", "99/99/2024", "soon", None):
            with self.assertRaises(clean.Unreadable):
                clean._date(bad)

    def test_kinds_are_whole_words(self):
        for text, kind in (("INITIAL PUBLIC OFFERING 0001 EMERGING NEPAL IPO-80/81", "IPO"), ("IPO BRIGHT FUTURE HYDRO", "IPO"),
                           ("CA-Rights 0003 R-50%", "RIGHT"), ("CA-Merger 0005 CREDIT", "MERGER"), ("Demat of shares", "DEMAT")):
            self.assertEqual(clean.history_row("A", "2024-01-01", "1", "", "1", text)[-1], kind, text)

    def test_private_text_cannot_pass(self):
        for bad in (sites.BOID, sites.NAME, sites.PHONE, "", "=1+1"):
            with self.assertRaises(clean.Unreadable):
                clean._symbol(bad)
        for bad in (sites.BOID, "abc", "-5", "NaN", "Infinity"):
            with self.assertRaises(clean.Unreadable):
                clean._number(bad)
        self.assertEqual(clean.history_row("A", "2024-01-01", "1", "", "1", sites.NAME + sites.BOID)[-1], "OTHER")


class Connecting(Case):
    def test_no_key_before_the_yes(self):
        account, ticket = self.helper.pair(sites.CODE, sites.EMAIL)
        self.assertEqual((account, STORE.kept, self.helper.account()), ("t***@example.com", {}, None))
        self.helper.pair_yes(ticket)
        self.assertEqual(self.helper.account(), "t***@example.com")
        self.assertFalse(gate.sending_is_on or gate.connecting)
        self.assertEqual([s[1] for s in self.site.seen], [helper.PAIR, helper.PAIR_YES])
        for secret in (sites.KEY, sites.CODE, sites.EMAIL, ticket):
            self.assertNotIn(secret, self.written())

    def test_a_code_with_another_address_or_out_of_time(self):
        for code, email in ((sites.CODE, "stranger@example.com"), ("AAAA-AAAA", sites.EMAIL)):
            with self.assertRaisesRegex(Stop, "do not go together"):
                self.helper.pair(code, email)
        self.site.change = {helper.PAIR_YES: (200, {}, {"key": 5})}
        with self.assertRaisesRegex(Stop, "does not know"):
            self.helper.pair_yes("x")
        self.assertEqual((STORE.kept, gate.connecting), ({}, False))

    def test_a_key_kept_by_an_older_helper_is_not_used(self):
        STORE.kept["NEPSE Quant key"] = json.dumps("nqk_old").encode()
        self.assertIsNone(self.helper.account())


class Forgetting(Case):
    def test_everything_goes(self):
        self.read(keep=True)
        STORE.kept.update({"TMS login": b"x", "NEPSE Quant key": b"x"})
        self.put("one.csv", as_csv(TITLES, trade_line("2024010505000001")))
        self.helper.read_files(self.folder)
        self.helper.save_test_result("x")
        (helper.FOLDER / ".DS_Store").write_text("Finder was here")
        self.assertEqual(self.helper.forget_everything(), [])
        self.assertEqual(STORE.kept, {})
        self.assertFalse(helper.FOLDER.exists())
        self.assertTrue((self.folder / "one.csv").exists())


class AfterACrash(Case):
    def test_the_next_start_deletes_what_is_left_and_says_so(self):
        self.assertFalse(self.helper.left_before)
        (helper.FOLDER / "tms window" / "Default").mkdir(parents=True)
        (helper.FOLDER / "tms window" / "Default" / "Cookies").write_text("session")
        again = helper.Helper()
        self.assertTrue(again.left_before)
        self.assertFalse((helper.FOLDER / "tms window").exists())
        self.assertIn("ended without a proper close", again.record.read_text(encoding="utf-8"))


class PretendKeychain:
    """Behaves like Apple's functions, in memory. The real Keychain is not touched."""

    def __init__(self):
        self.kept, self.keep_alive = {}, []

    def SecKeychainAddGenericPassword(self, chain, n1, service, n2, account, n3, secret, item):
        assert (n1.value, n2.value, n3.value) == (len(service), len(account), len(secret))
        self.kept[account] = secret
        return 0

    def SecKeychainFindGenericPassword(self, chain, n1, service, n2, account, size, data, item):
        if account not in self.kept:
            return -25300
        buffer = ctypes.create_string_buffer(self.kept[account], len(self.kept[account]))
        self.keep_alive += [buffer, account]
        size._obj.value, data._obj.value, item._obj.value = len(self.kept[account]), ctypes.addressof(buffer), len(self.keep_alive)
        return 0

    def SecKeychainItemFreeContent(self, a, b):
        return 0

    def SecKeychainItemDelete(self, item):
        del self.kept[self.keep_alive[item.value - 1]]
        return 0


class PretendCredentials:
    """Behaves like the Windows functions, in memory."""

    def __init__(self):
        self.kept, self.keep_alive = {}, []

    def CredWriteW(self, entry, flags):
        e = entry._obj
        self.kept[e.TargetName] = ctypes.string_at(e.Blob, e.BlobSize)
        return 1

    def CredReadW(self, name, kind, flags, found):
        if name not in self.kept:
            return 0
        buffer = ctypes.create_string_buffer(self.kept[name], len(self.kept[name]))
        entry = system_windows.Credential(Blob=ctypes.cast(buffer, ctypes.c_void_p), BlobSize=len(self.kept[name]))
        self.keep_alive += [buffer, entry]
        found._obj.contents = entry
        return 1

    def CredFree(self, found):
        pass

    def CredDeleteW(self, name, kind, flags):
        return 1 if self.kept.pop(name, None) is not None else 0


class PasswordStore(unittest.TestCase):
    def test_both_systems(self):
        for store in (system_mac.Store(PretendKeychain()), system_windows.Store(PretendCredentials(), lambda: 1168)):
            self.assertIsNone(store.load("a"))
            store.delete("a")
            store.save("a", b"one \x00\xe0")
            store.save("a", b"two")
            self.assertEqual(store.load("a"), b"two")
            store.delete("a")
            self.assertIsNone(store.load("a"))


if __name__ == "__main__":
    unittest.main()
