"""The promises about the code itself: what may be asked of a website, and by which file."""

import ast
import base64
import hashlib
import pathlib
import re
import unittest

from nepse_helper import gate, tms_window

CODE = pathlib.Path(gate.__file__).parent
HOST = "tms19.nepsetms.com.np"
FORBIDDEN = re.compile(r"orderapi|orderbook|/orders?/|/order$|edis|apply|applicant|upload|/save|transfer|cancel|modify|"
                       r"delete|fund|withdraw|collateral|changepassword|resetpassword", re.I)

LIST = {
    ("MeroShare", "GET", "/api/meroShare/capital/"),
    ("MeroShare", "POST", "/api/meroShare/auth/"),
    ("MeroShare", "GET", "/api/meroShare/ownDetail/"),
    ("MeroShare", "POST", "/api/meroShareView/myTransaction/"),
    ("MeroShare", "POST", "/api/myPurchase/waccReport/"),
    ("NEPSE Quant", "POST", "/api/cli/helper/pair"),
    ("NEPSE Quant", "POST", "/api/cli/helper/pair/yes"),
    ("NEPSE Quant", "POST", "/api/cli/holdings/import/preview-bundle"),
    ("NEPSE Quant", "POST", "/api/cli/holdings/import/confirm"),
}

# The outside names each file may use. Only gate.py can open a connection, only
# the two system files can start a program (the browser, what cleans up after it, and the computer's own list of what runs every hour) or call the system.
IMPORTS = {
    "app_window.py": {"json", "pathlib", "re", "signal", "threading", "time"},
    "__init__.py": set(),
    "__main__.py": {"sys"},
    "browser.py": {"json", "os", "pathlib", "queue", "shutil", "threading", "time"},
    "clean.py": {"csv", "io", "re", "datetime", "decimal"},
    "daily.py": {"datetime", "hashlib", "json", "pathlib", "shutil"},
    "files.py": {"csv", "io", "re", "zipfile", "collections", "html.parser", "pathlib", "xml.etree"},
    "gate.py": {"http.client", "json", "pathlib", "re", "socket", "ssl", "threading", "urllib.parse"},
    "helper.py": {"json", "os", "shutil", "collections", "datetime", "decimal", "pathlib"},
    "meroshare.py": {"datetime"},
    "password_store.py": {"json"},
    "system.py": {"sys"},
    "system_mac.py": {"ctypes", "fcntl", "os", "pathlib", "plistlib", "subprocess", "sys", "time"},
    "system_windows.py": {"ctypes", "msvcrt", "os", "pathlib", "subprocess", "sys", "xml.sax.saxutils"},
    "tms_window.py": {"json", "re", "shutil", "threading", "time", "base64", "datetime", "pathlib", "urllib.parse"},
    "window.py": {"queue", "signal", "threading", "tkinter"},
}


def bad_rules(rules):
    return [r for r in rules if tuple(r[:3]) not in LIST or r[1] not in ("GET", "POST") or FORBIDDEN.search(r[2])]


def bad_imports(name, source):
    used = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            used |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            used.add(node.module)
        elif isinstance(node, ast.Name) and node.id in ("eval", "exec", "__import__", "compile"):
            used.add(node.id)
        elif isinstance(node, ast.Attribute) and re.match(r"(system|popen|exec[lv]|spawn|posix_spawn|startfile)", node.attr):
            used.add(node.attr)
    return used - IMPORTS[name]


class Rules(unittest.TestCase):
    def test_the_list_is_exactly_this(self):
        self.assertEqual({r[:3] for r in gate.ALLOWED}, LIST)
        self.assertEqual(bad_rules(gate.ALLOWED), [])
        self.assertEqual(gate.HOSTS, {"MeroShare": "webbackend.cdsc.com.np", "NEPSE Quant": "nepsequant.com"})

    def test_this_test_would_notice_an_order_or_a_write(self):
        for rule in (("MeroShare", "POST", "/api/meroShare/applicantForm/share/apply"), ("MeroShare", "PUT", "/api/meroShare/auth/"),
                     ("MeroShare", "POST", "/api/EDIS/transfer/"), ("TMS", "POST", "/tmsapi/orderApi/order/")):
            self.assertEqual(bad_rules([*gate.ALLOWED, rule]), [rule])

    def test_anything_else_stops_before_a_connection(self):
        connect, gate._connect = gate._connect, lambda host: self.fail("a connection was opened")
        gate.sending_is_on = True
        try:
            for site, method, address in (("TMS", "GET", "/login"), ("MeroShare", "DELETE", "/api/meroShare/auth/"),
                                          ("MeroShare", "POST", "/api/meroShare/auth/x"), ("MeroShare", "GET", "/api/meroShare/auth/"),
                                          ("NEPSE Quant", "POST", "/api/meroShare/auth/"), ("NEPSE Quant", "GET", "/api/keys/verify")):
                with self.assertRaises(gate.NotAllowed):
                    gate.request(site, method, address)
            for gate.sending_is_on, gate.connecting in ((False, False), (True, False), (False, True)):
                for site, method, address in LIST:
                    if site != "NEPSE Quant" or (gate.connecting if "/pair" in address else gate.sending_is_on):
                        continue
                    with self.assertRaises(gate.NotAllowed):
                        gate.request(site, method, address)
        finally:
            gate._connect, gate.sending_is_on, gate.connecting = connect, False, False

    def test_each_file_uses_only_what_is_written_here(self):
        self.assertEqual({p.name for p in CODE.glob("*.py")}, set(IMPORTS))
        self.assertEqual([p for p in CODE.rglob("*.py") if p.parent != CODE], [])
        for path in CODE.glob("*.py"):
            self.assertEqual(bad_imports(path.name, path.read_text(encoding="utf-8")), set(), path.name)
        self.assertEqual(bad_imports("meroshare.py", "import socket\nfrom urllib.request import urlopen\nexec('')"),
                         {"socket", "urllib.request", "exec"})
        self.assertEqual((CODE / "system_mac.py").read_text().count("subprocess.Popen("), 1)  # the browser
        self.assertEqual((CODE / "system_windows.py").read_text().count("subprocess.Popen("), 3)  # and the cleaner, and Explorer for one folder
        self.assertIn('"explorer.exe"), str(folder)])', (CODE / "system_windows.py").read_text())
        self.assertIn('["/usr/bin/open", "-R", str(folder)]', (CODE / "system_mac.py").read_text())
        shown = [path.name for path in CODE.glob("*.py") if "here.show_folder(" in path.read_text()]
        self.assertEqual((shown, (CODE / "app_window.py").read_text().count("here.show_folder(FOLDER)")), (["app_window.py"], 1))  # its own folder only


class TmsRules(unittest.TestCase):
    PHASES = (gate.TMS_BEFORE_LOGIN, gate.TMS_READING, gate.TMS_SCREEN, gate.TMS_LEAVING, gate.TMS_LEAVING_BY_HAND)

    def test_the_lists_are_exactly_these(self):
        self.assertEqual([m for m, _ in gate.TMS_BEFORE_LOGIN], ["GET", "GET", "POST"])
        self.assertEqual(gate.TMS_BEFORE_LOGIN[2], ("POST", "/tmsapi/authApi/authenticate"))
        self.assertEqual(gate.TMS_PAST, "/tmsapi/orderTradeApi/tradebook-history/client/[0-9]+")
        self.assertEqual(gate.TMS_READING, (("GET", gate.TMS_PAST + r"\?" + gate.TMS_BOTH_DAYS + gate.TMS_WORDS + "(?:&" + gate.TMS_WORDS + ")*"),))
        self.assertEqual(set(re.findall("[a-zA-Z]{4,}", gate.TMS_WORDS)), {
            "fromDate", "toDate", "startDate", "endDate", "page", "size", "limit", "offset", "pageNo", "pageNumber", "pageSize", "pageIndex",
            "sort", "sortBy", "sortOrder", "sortDir", "orderBy", "direction"})
        self.assertEqual({m for m, _ in gate.TMS_SCREEN}, {"GET"})
        self.assertEqual(gate.TMS_LEAVING_BY_HAND, gate.TMS_SCREEN + gate.TMS_LEAVING)
        self.assertEqual(gate.TMS_MOST_TRIES, 3)
        self.assertEqual(gate.TMS_LEAVING, (("POST", "/tmsapi/authApi/authenticate/logout"),))

    def test_order_addresses_are_never_let_through(self):
        for path in ("orderApi/order/", "order/", "orderApi/order/cancel/", "order/cancel-all/", "ORDERAPI/ORDER/", "authApi/../orderApi/order/",
                     "authApi/order", "authApi%2f..%2forderApi/order/", "orderTradeApi/orderbook-v2/client/5"):
            for rules in self.PHASES:
                for method in ("GET", "POST", "PUT", "DELETE", "PATCH"):
                    self.assertFalse(gate.tms_allows(rules, HOST, method, "https://%s/tmsapi/%s" % (HOST, path)), (method, path))

    def test_layout_is_answered_from_here_before_login_only(self):
        layout = "https://maxcdn.bootstrapcdn.com/bootstrap/4.0.0/css/bootstrap.min.css"
        style = gate.tms_answer_here(gate.TMS_BEFORE_LOGIN, "GET", layout)
        self.assertEqual(base64.b64encode(hashlib.sha384(style).digest()),  # the fingerprint Bootstrap published for 4.0.0
                         b"Gn5384xqQ1aoWXA+058RXPxPg6fy4IWvTNh0E263XmFcJlSAwiGgFAW/dAiS6JXm")
        self.assertIn(b"Licensed under MIT", style[:400])
        self.assertEqual(gate.tms_answer_here(gate.TMS_BEFORE_LOGIN, "GET", "https://fonts.googleapis.com/css?family=Roboto:400"), b"")
        for rules, method, url in ((gate.TMS_READING, "GET", layout), (gate.TMS_LEAVING, "GET", layout), (gate.TMS_BEFORE_LOGIN, "POST", layout),
                                   (gate.TMS_BEFORE_LOGIN, "GET", layout + "?x=1"), (gate.TMS_BEFORE_LOGIN, "GET", layout.replace("https", "http")),
                                   (gate.TMS_BEFORE_LOGIN, "GET", layout.replace("4.0.0", "4.1.0")),
                                   (gate.TMS_BEFORE_LOGIN, "GET", "https://fonts.googleapis.com.evil.test/css")):
            self.assertIsNone(gate.tms_answer_here(rules, method, url), url)
        for url in (layout, *gate.TMS_EMPTY):  # and none of them may ever go out
            self.assertFalse(gate.tms_allows(gate.TMS_BEFORE_LOGIN, HOST, "GET", url))

    def test_before_login_no_other_post(self):
        for path in ("authApi/changePassword", "authApi/authenticate/x", "authApi/authenticate?x=1", "authenticate", "login",
                     "authApi/authenticate/logout", "authApi/logout", "AUTHAPI/authenticate", "market-watch/"):
            self.assertFalse(gate.tms_allows(gate.TMS_BEFORE_LOGIN, HOST, "POST", "https://%s/tmsapi/%s" % (HOST, path)), path)
        for path in ("fundApi/withdraw?amount=1", "orderTradeApi/orderbook-v2/client/5"):
            self.assertFalse(gate.tms_allows(gate.TMS_BEFORE_LOGIN, HOST, "GET", "https://%s/tmsapi/%s" % (HOST, path)), path)

    def test_after_login_only_the_trades_page(self):
        good = "https://" + HOST + gate.TMS_TRADES % ("800123", "2010-01-01", "2024-01-01")
        self.assertTrue(gate.tms_allows(gate.TMS_READING, HOST, "GET", good))
        for method, url in (("POST", good), ("PUT", good), ("GET", good + "&x=1"), ("GET", "https://%s/login" % HOST), ("GET", good + "&"), ("GET", good.split("?")[0]),
                            ("GET", good + "&page=x"), ("GET", good + "&sort=a%2Cb"), ("GET", good + "&size=999999"), ("GET", good.replace("client/", "client/cancel/")),
                            ("GET", good.replace("https", "http")), ("GET", good.replace("tms19", "tms20"))):
            self.assertFalse(gate.tms_allows(gate.TMS_READING, HOST, method, url), url)

    def test_paging_is_the_only_addition(self):
        good = "https://" + HOST + gate.TMS_TRADES % ("800123", "2010-01-01", "2024-01-01")
        for more in ("&page=0&size=50", "&sort=tradeDate,desc", "&pageNo=1"):
            self.assertTrue(gate.tms_allows(gate.TMS_READING, HOST, "GET", good + more), more)

    def test_no_trades_without_both_days(self):
        start = "https://" + HOST + "/tmsapi/orderTradeApi/tradebook-history/client/800123?"
        for query in ("", "fromDate=2010-01-01", "toDate=2024-01-01", "fromDate=&toDate=2024-01-01", "fromDate=2010-01-01&toDate=", "page=0&size=10", "fromDate=2010-01-01&endDate=1",
                      "fromDate=2010-01-01&startDate=2020-01-01&toDate=2024-01-01", "fromDate=2010-01-01&toDate=2024-01-01&toDate=2011-01-01", "sort=fromDate=2010-01-01&toDate=2024-01-01"):
            self.assertFalse(gate.tms_allows(gate.TMS_READING, HOST, "GET", start + query), query)
        for query in ("page=0&fromDate=2010-01-01&size=5&toDate=2024-01-01", "startDate=2010-01-01T00:00:00.000Z&endDate=2024-01-01T00:00:00%2B05:45", "toDate=2024/01/01%2000:00&fromDate=2010/01/01%2000:00"):
            self.assertTrue(gate.tms_allows(gate.TMS_READING, HOST, "GET", start + query), query)

    def test_the_screen_of_past_trades_can_only_read(self):
        for method, path in (("GET", "orderTradeApi/tradebook-history/client/800123?fromDate=2024-01-01&toDate=2024-01-01"), ("GET", "authApi/authenticate/logout"),
                             ("GET", "authApi/captcha/image/1"), ("GET", "user/update?x=1"), ("GET", "collateral/withdraw"), ("POST", "authApi/authenticate"),
                             ("POST", "user/frlist"), ("PUT", "user/1"), ("DELETE", "watchlist/1"), ("GET", "watchlist/remove/1")):
            for rules in (gate.TMS_SCREEN, gate.TMS_LEAVING_BY_HAND):
                self.assertFalse(gate.tms_allows(rules, HOST, method, "https://%s/tmsapi/%s" % (HOST, path)), path)
        for path in ("/tmsapi/collateral/client/5", "/tmsapi/authApi/changePassword", "/tmsapi/ipo/apply", "/tmsapi;a/orderApi/order/1", "/tmsapi;a/orderApi.js",
                     "/tmsapi/member;a/memberCode", "/tmsapi/member%2FmemberCode", "/tmsapi/member/memberCode/", "/tmsapi/member/memberCode?x=1", "/tmsapi/systemoptions/update",
                     "/tmsapi/systemoptions/cached/A/B", "/tmsapi/systemoptions?x=1", "/tmsapi/user/frlist/1", "/tmsapi/x.js", "/tmsapi/orderApi/order.json", "/orderApi/order/1",
                     "/assets/../tmsapi/x.js", "/assets/x", "/login", "/", "/tms/client/dashboard", "/tms/me/trade-book-history?x=1", "/tmsapi/dashboard/client/800123"):
            for rules in (gate.TMS_SCREEN, gate.TMS_LEAVING_BY_HAND):
                self.assertFalse(gate.tms_allows(rules, HOST, "GET", "https://" + HOST + path), path)
        for path in ("/tmsapi;a/orderApi/order/1", "/assets;a/x.js"):  # nor before
            self.assertFalse(gate.tms_allows(gate.TMS_BEFORE_LOGIN, HOST, "GET", "https://" + HOST + path), path)
        for path in ("/tms/me/trade-book-history", "/main.7f1e4a.js", "/12.0dc1.js", "/nepse-font.7f.woff", "/styles.7aa.css", "/assets/js/third-party/highcharts/highstock.js",
                     "/assets/js/a.js?v=1.2", "/assets/images/logo_new.png", "/tmsapi/member/memberCode", "/tmsapi/systemoptions", "/tmsapi/systemoptions/ENABLE_EXCHANGE_ADAPTER",
                     "/tmsapi/systemoptions/cached/OTP_ENABLED", "/tmsapi/user/frlist", "/tmsapi/security-qa/configured", "/tmsapi/notification/count/7",
                     "/tmsapi/dashboard/businessDate", "/tmsapi/dnaApi/exchange/sessionCheck", "/tmsapi/markettypes/currentSession"):
            self.assertTrue(gate.tms_allows(gate.TMS_SCREEN, HOST, "GET", "https://" + HOST + path), path)

    def test_only_the_chosen_broker(self):
        for url in ("https://tms20.nepsetms.com.np/login", "http://%s/login" % HOST, "https://%s.evil.com/login" % HOST,
                    "https://%s@evil.com/login" % HOST, "https://%s:444/login" % HOST, "https://evil.com/login"):
            self.assertFalse(gate.tms_allows(gate.TMS_BEFORE_LOGIN, HOST, "GET", url), url)
        for broker in ("", "1", "19.evil.com/", "19/", "x9", "1234"):
            with self.assertRaises(gate.Stop):
                gate.tms_host(broker)

    def test_no_code_touches_the_captcha_picture_or_presses_login(self):
        """The word appears in one selector, for the box the person types in, and the page's keys
        and pictures cannot be reached: none of the words needed for that is anywhere in the code."""
        source = "\n".join(p.read_text(encoding="utf-8") for p in CODE.glob("*.py"))
        for word in ("screenshot", "canvas", "toDataURL", "drawImage", "getImageData", "createImageBitmap", "getResponseBody",
                     "takeResponseBody", "arrayBuffer", "blob(", "<img", "'img", "\"img", "tesseract", "ocr",
                     ".click(", ".submit(", "dispatchMouseEvent", "dispatchKeyEvent", "KeyboardEvent", "MouseEvent",
                     "AutomationControlled", "user-agent=", "setUserAgentOverride", "webdriver"):
            self.assertNotIn(word.lower(), source.lower().replace("ctypes.wchar", ""), word)
        self.assertEqual(re.findall(r"[^\n]*captcha[^\n]*", tms_window.FILL),
                         ["""  const next = find("#captchaEnter, input[formcontrolname='captcha'], input[name='captcha']");"""])
        self.assertEqual(tms_window.FILL.count("next"), 3)  # found, checked, focused


if __name__ == "__main__":
    unittest.main()
