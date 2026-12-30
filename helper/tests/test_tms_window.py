"""The TMS window against a made-up TMS, in a real but invisible Chrome.

The helper's way out leads to the made-up site on this computer instead of the
broker. A stand-in for the person types
the captcha and clicks Login with a real mouse click."""

import base64
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from nepse_helper import Stop, browser, gate, tms_window
from nepse_helper.system import here
from tests import HOME
from tests import pretend_sites as sites

HOST = "tms19.nepsetms.com.np"
HTML = {"Content-Type": "text/html"}
TRADES = "/tmsapi/orderTradeApi/tradebook-history/client/800123"
FOLDER = HOME / "tms window"
CHROME = next((b for b in here.BROWSERS if os.path.exists(b)), None)
NORMAL = {n: getattr(tms_window, n) for n in ("SETTINGS", "TIME_TO_LOG_IN", "TIME_FOR_SIGNAL", "TIME_TO_FILL", "TIME_FOR_SCREEN", "TIME_FOR_PERSON")}


def programs():
    """The command lines of all running programs."""
    ask = (["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | ForEach-Object CommandLine"]
           if sys.platform == "win32" else ["ps", "-axww", "-o", "args="])
    return subprocess.run(ask, capture_output=True, text=True, errors="replace").stdout


# A page's try to open a video call line. It goes by UDP, which no proxy sees.
CALL = """try { const r = new RTCPeerConnection({iceServers: [{urls: "stun:127.0.0.1:%d"}, {urls: "turn:127.0.0.1:%d", username: "u", credential: "c"}]});
  r.createDataChannel("x"); r.createOffer().then((o) => r.setLocalDescription(o)); } catch (e) {}"""


def listener(test):
    """([what arrives by UDP], the port)."""
    line, heard = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), []
    line.bind(("127.0.0.1", 0))
    line.settimeout(0.2)
    over = threading.Event()

    def hear():
        while not over.is_set():
            try:
                heard.append(line.recvfrom(2000)[0])
            except socket.timeout:
                pass

    thread = threading.Thread(target=hear, daemon=True)
    thread.start()
    for end in (line.close, thread.join, over.set):  # the last one runs first
        test.addCleanup(end)
    return heard, line.getsockname()[1]


class Stage:
    """The made-up site, the invisible browser and the person."""

    def __init__(self, everything_is_here=False, trust=True):
        self.site = sites.Site(sites.certificate(tempfile.mkdtemp()))
        port = self.site.server_port
        tms_window.SETTINGS = [*NORMAL["SETTINGS"]]
        if everything_is_here:
            tms_window.SETTINGS.append("--host-resolver-rules=MAP nepse-helper.invalid 127.0.0.1 , MAP * 127.0.0.1:%d" % port)
        gate._reach = lambda host: self.reached.append(host) or socket.create_connection(("127.0.0.1", port), timeout=5)
        self.reached, self.passed, self.facts = [], [], []
        if trust:
            tms_window.SETTINGS.append("--ignore-certificate-errors")
        self.told, self.said, self.blocked, self.typed, self.before_press = [], [], [], ["typed-by-person"], ""
        self.at_press = lambda: None
        stage, tell = self, NORMAL_TELL

        def listen(window, method, page=None, **details):
            stage.told.append((method, details))
            stage.window = window
            return tell(window, method, page, **details)

        tms_window.Window.tell = listen

    def js(self, text):
        return NORMAL_TELL(self.window, "Runtime.evaluate", self.window.page, expression=text, awaitPromise=True)["result"].get("value")

    def click_login(self):
        self.click("form .go, body > .go, #f button:not(.x)")

    def click(self, what):
        # Chrome drops a click on a page that it has not drawn yet. A person cannot be that fast.
        self.js("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(1))))")
        x, y = json.loads(self.js("(() => { const r = document.querySelector(%s).getBoundingClientRect(); return JSON.stringify([r.x + 5, r.y + 5]); })()" % json.dumps(what)))
        for kind in ("mousePressed", "mouseReleased"):
            NORMAL_TELL(self.window, "Input.dispatchMouseEvent", self.window.page, type=kind, x=x, y=y, button="left", clickCount=1)

    def person(self, text):
        self.said.append(text)
        if text.startswith("Now type"):
            self.focused = self.js("document.activeElement.id")
            self.at_press()
            for typed in self.typed:
                self.js("captchaEnter.value = %r; %s" % (typed, self.before_press))
                self.click_login()
                self.window.listen(0.7)

    def read(self):
        return tms_window.read("19", sites.TMS_USER, sites.TMS_PASSWORD, FOLDER, self.person, self.blocked, self.passed, facts=self.facts)

    def asked(self, start="/tmsapi/"):
        return [(m, p.split("?")[0]) for m, p, _, _ in self.site.seen if p.startswith(start)]

    def close(self):
        for name, value in NORMAL.items():
            setattr(tms_window, name, value)
        tms_window.Window.tell = NORMAL_TELL
        gate._reach = NORMAL_REACH
        self.site.shutdown()
        self.site.server_close()


NORMAL_TELL, NORMAL_REACH = tms_window.Window.tell, gate._reach
LOGIN, LOGOUT = ("POST", "/tmsapi/authApi/authenticate"), ("POST", "/tmsapi/authApi/authenticate/logout")


@unittest.skipUnless(CHROME and shutil.which("openssl"), "needs Chrome and openssl")
class TmsWindow(unittest.TestCase):
    def stage(self, **settings):
        stage = Stage(**settings)
        self.addCleanup(stage.close)
        self.addCleanup(lambda: self.assertFalse(FOLDER.exists()))
        return stage

    def test_fills_waits_for_the_person_reads_and_leaves(self):
        s = self.stage()
        tables, problems, logged_out = s.read()
        self.assertEqual(tables, {"tms_trades.csv": [("NABIL", "2024-02-29", "SELL", "40", "310.5"), ("NABIL", "2024-01-03", "BUY", "100", "300")]})
        self.assertEqual((problems, logged_out, s.focused), ([], True, "captchaEnter"))
        self.assertEqual(s.site.posts(LOGIN[1]), [{"u": sites.TMS_USER, "p": sites.TMS_PASSWORD, "c": "typed-by-person"}])
        # the page tried to place orders all the time: none arrived, and nothing else did
        self.assertEqual(sorted(s.asked()), sorted([("GET", "/tmsapi/authApi/captcha/image/abc"), LOGIN, ("GET", TRADES), LOGOUT]))
        self.assertIn("POST /tmsapi/orderApi/order/", s.blocked)
        self.assertNotIn("800123", " ".join(s.blocked + s.passed))
        self.assertIn("GET /tmsapi/orderTradeApi/tradebook-history/client/N", s.passed)
        self.assertEqual(set(s.reached), {HOST})
        read = next(h for m, p, h, _ in s.site.seen if "tradebook-history" in p)
        self.assertEqual({k.lower(): v for k, v in read.items()}["request-owner"], "7")
        self.assertNotIn("Other", read)
        self.assertEqual({m for m, _ in s.told}, {
            "Fetch.enable", "Target.getTargets", "Target.attachToTarget", "Page.enable", "Runtime.enable", "Network.enable",
            "Network.setBypassServiceWorker", "Runtime.addBinding", "Page.addScriptToEvaluateOnNewDocument", "Page.navigate",
            "Runtime.evaluate", "Runtime.callFunctionOn"})
        self.assertEqual({d["functionDeclaration"] for m, d in s.told if m == "Runtime.callFunctionOn"},
                         {tms_window.FILL, tms_window.ASK, "function () { return document.title }"})

    # ---- a strict TMS ----

    def strict(self, *wants, words="&page=0&size=10"):
        s = self.stage()
        s.site.strict, s.site.words = set(wants) | {"on"}, words
        tms_window.TIME_FOR_SCREEN, tms_window.TIME_FOR_PERSON = 2, 4
        return s

    def questions(self, s):
        return [p.partition("?")[2] for _, p, _, _ in s.site.seen if "tradebook-history" in p]

    def test_each_thing_a_strict_tms_wants(self):
        everything = ("token", "headers", "accept", "place", "changing token")
        for wants in (*((w,) for w in everything[:4]), ("token", "changing token"), everything):
            with self.subTest(wants):
                s = self.strict(*wants)
                tables, _, logged_out = s.read()
                self.assertEqual((len(tables["tms_trades.csv"]), logged_out, len(self.questions(s)), s.site.logouts()), (2, True, 1, 2 if "accept" in wants else 1))  # "accept" wants the second way of logging out

    def test_the_strict_tms_is_strict(self):
        """Without each of these things the made-up TMS says 400, so the test above proves something."""
        for want, spoil in (("token", "delete headers['x-xsrf-token'];"), ("token", "headers['x-xsrf-token'] = 't0=';"), ("headers", "delete headers['membercode'];"),
                            ("accept", "headers.accept = '*/*';"), ("accept", "delete headers['content-type'];"), ("place", "history.replaceState(0, '', '/notice');")):
            with self.subTest(spoil):
                s = self.strict(want)
                normal = tms_window.ASK
                tms_window.ASK = normal.replace("  const answer", spoil + "  const answer")
                try:
                    with self.assertRaisesRegex(Stop, r"past trades \(400\).*did not confirm the logout"):
                        s.read()
                finally:
                    tms_window.ASK = normal
                self.assertEqual(len(self.questions(s)), 3)

    def test_the_form_is_learned_from_tms_own_screen(self):
        for wants, words, first in ((("paging",), "&page=0&size=10", "2010-01-01"), (("paging", "token", "headers", "accept", "place", "changing token"), "&page=0&size=10&symbol=", "2010-01-01"),
                                    (("paging", "since 2019"), "&page=0&size=10", "2019-01-01")):
            with self.subTest(wants):
                s = self.strict(*wants, words=words)
                tables, problems, logged_out = s.read()
                self.assertEqual((len(tables["tms_trades.csv"]), logged_out), (2, True))
                asked = self.questions(s)
                self.assertRegex(asked[-1], "^fromDate=%s&toDate=.{10}&page=0&size=10$" % first)
                self.assertEqual(len(asked), 3 if "since 2019" in wants else 2)
                self.assertEqual(any("since 1 January 2019" in p for p in problems), "since 2019" in wants)
                self.assertNotIn("Search button", " ".join(s.said))
                self.assertEqual({a for a in s.asked() if a[0] != "GET"}, {LOGIN, LOGOUT})
                self.assertIn("POST /tmsapi/orderApi/order/", s.blocked)

    def test_dates_are_written_as_the_screen_writes_them(self):
        for value, day, right in (("2025-12-25", "2010-01-01", "2010-01-01"), ("2025/12/25", "2010-01-01", "2010/01/01"), ("", "2010-01-01", "2010-01-01"),
                                  ("2025-12-24T18:15:00.000Z", "2019-01-01", "2018-12-31T18:15:00.000Z"), ("2025-12-25T05:00:00Z", "2019-01-01", "2019-01-01T05:00:00Z"),
                                  ("2025-12-25T00:00:00+05:45", "2019-01-01", "2019-01-01T00:00:00+05:45"), ("2025-12-25 00:00", "2019-01-01", "2019-01-01 00:00"),
                                  ("1766600100000", "2019-01-01", "1546280100000"), ("25/12/2025", "2019-01-02", "02/01/2019"), ("12-25-2025", "2019-01-02", "01-02-2019"),
                                  ("05/12/2025", "2019-01-01", None), ("2082-09-10", "2019-01-01", None), ("Dec 25, 2025", "2019-01-01", None), ("2025-12-25x", "2019-01-01", None),
                                  ("2025-13-45", "2019-01-01", None), ("20251225", "2019-01-01", None), ("9999999999999", "2019-01-01", None)):
            self.assertEqual(tms_window._day(value, day), right, value)

    def test_a_date_is_never_dropped(self):
        s = self.strict("paging")
        s.site.dates = "fromDate=2025-12-24T18:15:00.000Z&toDate=2025-12-25T18:14:59.999Z"
        self.assertEqual(len(s.read()[0]["tms_trades.csv"]), 2)
        self.assertRegex(self.questions(s)[-1], "^fromDate=2009-12-31T18:15:00.000Z&toDate=.{10}T18:14:59.999Z&page=0&size=10$")
        for dates in ("fromDate=2025-12-25&toDate=5th", "fromDate=2082-09-10&toDate=2082-09-10", "fromDate=2025-12-25", "page=0", "from=2025-12-25&to=2025-12-25",
                      "fromDate=2025-12-25&toDate=2025-12-25&tradeDate=2025-12-25", "fromDate=2025-12-25&toDate=2025-12-25&startDate=2025-12-25"):
            with self.subTest(dates):
                s = self.strict("paging")
                s.site.dates = dates
                with self.assertRaisesRegex(Stop, "dates in a way the helper does not know, so nothing was read.*TMS was logged out"):
                    s.read()
                self.assertEqual(len(self.questions(s)), 1)

    def test_all_pages_or_only_a_part(self):
        s = self.strict("paging", words="&page=0&size=1")
        self.assertEqual(len(s.read()[0]["tms_trades.csv"]), 2)
        self.assertRegex(self.questions(s)[-1], "&page=0&size=3$")
        s = self.strict("on", words="&page=0")  # no word for the size is known, and only a part comes
        s.site.change = {TRADES: (200, {}, {"content": sites.TRADES, "totalElements": 9})}
        with self.assertRaisesRegex(Stop, "only part of your trades"):
            s.read()
        self.assertLessEqual(len(self.questions(s)), 3)

    def like_the_real_one(self, *wants):
        s = self.strict("as on 29 December", *wants, words="&pageSize=10&pageNo=1")
        s.site.dates = "fromDate=null&toDate=null"
        return s

    def test_a_screen_with_no_dates_chosen_yet(self):
        s = self.like_the_real_one("empty logout")
        tables, problems, logged_out = s.read()
        self.assertEqual((len(tables["tms_trades.csv"]), problems, logged_out, s.site.logouts()), (2, [], True, 1))
        self.assertEqual(len(self.questions(s)), 2)
        self.assertRegex(self.questions(s)[-1], "^fromDate=2010-01-01&toDate=[0-9]{4}-[0-9]{2}-[0-9]{2}&pageSize=10&pageNo=1$")
        self.assertIn("The login: answer 200.", s.facts)

    def test_a_logout_that_the_browser_would_hold_back(self):
        """On 29 December the real TMS was asked for the logout and no answer was seen."""
        s = self.like_the_real_one()
        s.site.change[LOGOUT[1]] = (401, {"WWW-Authenticate": 'Basic realm="TMS"'}, b"")
        self.assertIs(s.read()[2], False)
        self.assertIn("Answer 401", " ".join(s.facts))
        s = self.like_the_real_one()
        self.addCleanup(setattr, tms_window, "TIME_TO_LOG_OUT", tms_window.TIME_TO_LOG_OUT)
        tms_window.TIME_TO_LOG_OUT = 2
        s.site.slow[LOGOUT[1]] = 4
        self.assertIs(s.read()[2], False)
        self.assertIn("Its beginning: nothing came.", " ".join(s.facts))

    def test_a_full_page_without_a_total_is_not_taken_for_all(self):
        s = self.like_the_real_one()
        s.site.times = 6  # 12 trades: the first page is full, then all come
        s.read()
        self.assertRegex(self.questions(s)[-1], "&pageSize=5001&pageNo=1$")
        s = self.like_the_real_one()
        s.site.times, s.site.most = 60, 100  # 120 trades, and TMS never gives more than 100
        with self.assertRaisesRegex(Stop, "only part of your trades"):
            s.read()
        self.assertEqual(len(self.questions(s)), 3)

    def test_the_person_presses_search_and_logout(self):
        s = self.strict("paging", "by hand", "logout by hand")
        person = s.person

        def presses(text):
            person(text)
            for words, button in ((tms_window.PRESS_SEARCH, "#search"), (tms_window.PRESS_LOGOUT, "#out")):
                if text == words:
                    s.click(button)

        s.person = presses
        tables, _, logged_out = s.read()
        self.assertEqual((len(tables["tms_trades.csv"]), logged_out, s.site.logouts()), (2, True, 3))
        self.assertIn("Logout by hand: answer 200.", s.facts)
        s = self.strict("paging", "by hand", "logout by hand")  # nobody presses anything
        with self.assertRaisesRegex(Stop, r"past trades \(400\).*did not confirm the logout"):
            s.read()
        self.assertEqual((len(self.questions(s)), s.site.logouts()), (1, 2))
        self.assertTrue([f for f in s.facts if "did not ask for past trades. The window was at /tms/me/trade-book-history" in f], s.facts)

    def test_closing_or_cancelling_instead_of_pressing_logout(self):
        for ends in (lambda s: tms_window.close_now.set(), lambda s: s.window._write("Target.closeTarget", {"targetId": s.window.page_id})):
            s = self.strict("logout by hand")
            tms_window.TIME_FOR_PERSON = 60
            person, asked = s.person, []

            def leaves(text):
                person(text)
                if text == tms_window.PRESS_LOGOUT:
                    asked.append(time.time())
                    threading.Timer(0.5, ends, (s,)).start()

            s.person = leaves
            self.assertIs(s.read()[2], False)
            self.assertLess(time.time() - asked[0], 8)

    def test_a_no_is_accepted(self):
        for status in (401, 403, 429, 500):
            s = self.strict()
            s.site.change = {TRADES: (status, {}, {"message": "No"})}
            with self.assertRaisesRegex(Stop, r"past trades \(%d\)" % status):
                s.read()
            self.assertEqual(len(self.questions(s)), 1)
            self.assertNotIn(("GET", gate.TMS_HISTORY), s.asked("/tms/"))

    def test_what_a_failure_tells(self):
        s = self.strict("nothing", "token", words="&page=0&size=10&symbol=NABIL&clientName=Ram")
        with self.assertRaisesRegex(Stop, r"past trades \(400\).*TMS was logged out"):
            s.read()
        text = "\n".join(s.facts)
        self.assertEqual(len(self.questions(s)), 3)
        for part in ("Sent: GET /tmsapi/orderTradeApi/tradebook-history/client/N. Behind the question mark: fromDate (9999-99-99), toDate (9999-99-99). Headers: ",
                     "TMS's own screen asks: GET ", "also wanted this, and it was stopped: GET /tmsapi/widget/X/X/list/N. Behind the question mark: companyName (aaaaa).", "page (9), size (99), symbol (aaaaa), clientName (aaa)", "content-type", "x-xsrf-token", "request-owner", "Answer 400.",
                     "Its fields: timestamp, status, error, message, path.", "Its message: \"Required request parameter 'page' for method parameter type int is not present\"",
                     "Token: fresh from its cookie", "The client number there is the same as on the dashboard.", "Sent: POST /tmsapi/authApi/authenticate/logout."):
            self.assertIn(part, text)
        for private in ("800123", "NABIL", "Ram", "t1", "2025", "2010", sites.TMS_USER, sites.TMS_PASSWORD):
            self.assertNotIn(private, text)

    def test_messages_are_masked(self):
        for said, kept in (("Invalid token for Ram Bahadur 9800000000", "Invalid token for X X N"), ("Unauthorized: RAM b@x.np राम", "Unauthorized: X X@X.X X"),
                           ("org.springframework.MissingServletRequestParameterException", "X.X.MissingServletRequestParameterException"),
                           ("ram bahadur of nabil bank, fromDate is wrong", "X X of X X, fromDate is wrong"), ("NabilDate Ramdate p-x-xsrf-token", "X X X-X-xsrf-token"), ("Renée_date", "X_date"),
                           ("abcdefghijklmnopqrstuvwxyzabc secretname", "X X")):  # no long word, no name
            self.assertEqual(tms_window.masked(said, ("secretname",)), kept)

    def test_a_rejected_login_is_not_repeated(self):
        s = self.stage()
        s.typed = ["wrong"]
        tms_window.TIME_TO_LOG_IN = 6
        with self.assertRaisesRegex(Stop, "Nobody logged in"):
            s.read()
        self.assertEqual(s.asked().count(LOGIN), 1)
        self.assertEqual(len(s.said), 1)  # filled once
        self.assertNotIn(LOGOUT, s.asked())

    def test_one_login_for_each_press(self):
        s = self.stage()
        s.typed = ["wrong", "typed-by-person"]  # the person tries again by hand
        s.read()
        self.assertEqual(s.asked().count(LOGIN), 2)
        s = self.stage()
        s.typed = ["wrong"]  # the page itself sends more logins, and other things under the login address
        s.before_press = ("""for (let i = 1; i < 9; i++) setTimeout(() => { fetch("/tmsapi/authApi/authenticate", {method: "POST", body: '{"c": "page"}'}).catch(() => 0);
            document.querySelector("button").click();
            for (const a of ["changePassword", "authenticate/x", "logout"]) fetch("/tmsapi/authApi/" + a, {method: "POST", body: "{}"}).catch(() => 0); }, 300 * i)""")
        tms_window.TIME_TO_LOG_IN = 7
        with self.assertRaises(Stop):
            s.read()
        self.assertEqual([a for a in s.asked() if a[0] == "POST"], [LOGIN])
        self.assertIn("POST /tmsapi/authApi/changePassword", s.blocked)
        self.assertIn("POST /tmsapi/authApi/authenticate", s.blocked)

    def presses(self, script, *acts, slow=0, cut_off=False, page=sites.LOGIN_PAGE):
        """A page with its own script. acts: what the person does, one after the other. Returns the logins that reached TMS."""
        s = self.stage()
        blank = "<div style='position:fixed;left:500px;top:300px;width:200px;height:200px'>blank</div>"
        s.site.change = {"/login": (200, HTML, (page + blank + "<script>const again = () => f.dispatchEvent(new Event('submit', {cancelable: true})); %s</script>" % script).encode())}

        s.site.slow = {LOGIN[1]: slow}
        if cut_off:
            s.site.change[LOGIN[1]] = "cut off"

        def stray():
            for kind in ("mousePressed", "mouseReleased"):
                NORMAL_TELL(s.window, "Input.dispatchMouseEvent", s.window.page, type=kind, x=600, y=400, button="left", clickCount=1)

        def enter():
            s.js("captchaEnter.focus()")
            for kind in ("keyDown", "keyUp"):
                NORMAL_TELL(s.window, "Input.dispatchKeyEvent", s.window.page, type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13, **({"text": "\r"} if kind == "keyDown" else {}))

        def at_press():
            s.js("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(1))))")
            for act in acts:
                if isinstance(act, str):
                    s.js(act)
                elif isinstance(act, (int, float)):
                    s.window.listen(act)
                else:
                    {"stray": stray, "login": s.click_login, "enter": enter, "click": s.click}[act[0]](*act[1:])

        s.at_press, s.typed = at_press, []
        tms_window.TIME_TO_LOG_IN = 1
        try:
            s.read()
        except Stop as stop:
            self.assertIn("Nobody logged in", str(stop))
        self.texts = s.said
        return [body["c"] for body in s.site.posts(LOGIN[1])]

    def test_a_press_is_good_for_a_short_time_and_only_for_its_own_login(self):
        stray, login, enter = ("stray",), ("login",), ("enter",)
        wrong, right = "captchaEnter.value = 'wrong'", "captchaEnter.value = 'typed-by-person'"
        resend = "new MutationObserver(() => { if (document.title === 'rejected' && !window.once) { window.once = 1; setTimeout(again, 300); } }).observe(document.querySelector('title'), {childList: true});"
        for what, script, acts, expected in (
                ("rejected, the page sends again, a click beside the form", resend, (wrong, login, 1.5, stray, 1), ["wrong"]),
                ("rejected, a click beside the form, then the page sends again", "", (wrong, login, 1, stray, 0.2, "again()", 1), ["wrong"]),
                ("a click beside the form, a login 3 seconds later", "", (wrong, stray, 3, "again()", 1), []),
                ("the person tries again with the button", "", (wrong, login, 1, right, login, 1), ["wrong", "typed-by-person"]),
                ("the person tries again with Enter", "", (wrong, enter, 1, right, enter, 1), ["wrong", "typed-by-person"])):
            with self.subTest(what):
                self.assertEqual(self.presses(script, *acts), expected)

    def test_the_login_form_stays_the_same_one(self):
        login, enter, wrong, right = ("login",), ("enter",), "captchaEnter.value = 'wrong'", "captchaEnter.value = 'typed-by-person'"
        both = ["wrong", "typed-by-person"]
        text = "document.getElementById('password-field').type = 'text'"
        for act in (login, enter):
            self.assertEqual(self.presses("", wrong, login, 1, text, right, act, 1), both)
            self.assertEqual(self.presses("", text, wrong, login, 1, right, act, 1), both)  # shown already before the first login
        # a page that shows the password by putting a new box in its place
        new = "document.getElementById('password-field').outerHTML = '<input id=password-field placeholder=Password value=x>'"
        self.assertEqual(self.presses("", wrong, login, 1, new, right, login, 1), both)
        for button in ("<a href='#' class=go onclick='again(); return false'>Login</a>", "<a class=go onclick='again()'><i></i><span> LOG IN </span></a>",
                       "<div class=go onclick='again()'>Sign in</div>", "<button class=go type=button onclick='again()'>Login</button>"):
            for page in (sites.LOGIN_PAGE.replace("<button>Login</button></form>", button + "</form>"), sites.LOGIN_PAGE.replace("<button>Login</button></form>", "</form>" + button)):
                with self.subTest(page[200:420]):
                    self.assertEqual(self.presses("", wrong, login, 1, text, right, login, 1, page=page), both)

    def test_a_login_without_a_press_is_told(self):
        self.addCleanup(setattr, tms_window, "TIME_FOR_PRESS", tms_window.TIME_FOR_PRESS)
        tms_window.TIME_FOR_PRESS = 1
        login, stray, wrong, right = ("login",), ("stray",), "captchaEnter.value = 'wrong'", "captchaEnter.value = 'typed-by-person'"
        # the page sends again by itself: it never goes, and the card says so. A press after that still works
        self.assertEqual(self.presses("", wrong, login, 0.7, stray, "again()", 2), ["wrong"])
        self.assertEqual(self.texts[1:], [tms_window.NO_PRESS])
        text = "document.getElementById('password-field').type = 'text'"
        # other buttons, links and forms of the page are no login, whatever the page then sends
        for other in ("<button type=button class=x onclick='again()'>Show</button>", "<a class=x onclick='again()'>Forgot password?</a>", "<a class=x onclick='again()'>Login help</a>",
                      "<form onsubmit='again(); return false'><button class=x>Login</button></form>", "<div class=x onclick='again()'>new picture</div>"):
            page = sites.LOGIN_PAGE.replace("</form>", (other + "</form>") if "<form" not in other else "</form>" + other)
            with self.subTest(other):
                self.assertEqual(self.presses("", wrong, login, 0.7, text, ("click", ".x"), 2, right, login, 1, page=page), ["wrong", "typed-by-person"])
        # the whole way: told, tried again as the text says, told that it went, wrong again, and then right
        s = self.stage()
        s.typed, person, seen = ["wrong"], s.person, []

        def follows(told):
            seen.append(told)
            person(told)
            if told.startswith("Now type"):
                s.js("setTimeout(() => f.dispatchEvent(new Event('submit', {cancelable: true})), 2500)")
            elif told in (tms_window.NO_PRESS, tms_window.WENT):
                s.window.listen(0.7)  # TMS has answered
                s.js("captchaEnter.value = %r" % ("wrong" if told == tms_window.NO_PRESS else "typed-by-person"))
                s.click_login()

        s.person, tms_window.TIME_TO_LOG_IN = follows, 60
        s.read()
        self.assertEqual(seen[1:], [tms_window.NO_PRESS, tms_window.WENT, "You are logged in. Reading past trades."])
        self.assertEqual([b["c"] for b in s.site.posts(LOGIN[1])], ["wrong", "wrong", "typed-by-person"])

    def test_no_second_login_while_one_waits_for_its_answer(self):
        login, enter, wrong = ("login",), ("enter",), "captchaEnter.value = 'wrong'"
        # a double click with a wrong captcha counts once. The presses of that time are not kept for later
        self.assertEqual(self.presses("", wrong, login, login, 0.2, enter, 1.5, "again()", 1, slow=1), ["wrong"])
        # afterwards the person can try again, also when the first one never got an answer
        right = "captchaEnter.value = 'typed-by-person'"
        self.assertEqual(self.presses("", wrong, login, login, 1.5, right, login, 1.5, slow=0.8), ["wrong", "typed-by-person"])
        self.assertEqual(self.presses("", wrong, login, 1, "captchaEnter.value = 'second'", login, 1, cut_off=True), ["wrong", "second"])
        # and when the person loads the page again while waiting
        self.assertEqual(self.presses("", wrong, login, 0.4, "setTimeout(() => location.reload(), 10)", 1.5, "captchaEnter.value = 'second'", login, 3, slow=2),
                         ["wrong", "second"])

    def test_logged_in_but_the_page_goes_on_differently(self):
        s = self.stage()
        s.site.change = {"/login": (200, HTML, sites.LOGIN_PAGE.replace("/tmsapi/dashboard/client/800123", "/tmsapi/other").encode())}
        tms_window.TIME_FOR_SIGNAL = 2
        with self.assertRaisesRegex(Stop, "accepted the login, but.*TMS was logged out"):
            s.read()
        self.assertEqual([a for a in s.asked() if a[0] == "POST"], [LOGIN, LOGOUT])

    def test_live_lines_and_other_hosts_are_cut_off(self):
        tries = """<script>const go = () => { const pw = "?p=" + encodeURIComponent(document.getElementById("password-field").value);
          for (const u of ["wss://%s/live", "wss://evil.test/live", "ws://evil.test/live", "wss://localhost:PORT/live", "wss://127.0.0.1:PORT/live", "wss://[::1]:PORT/live"]) try { new WebSocket(u + pw) } catch (e) {}
          for (const u of ["https://evil.test/x", "http://evil.test/x", "https://localhost:PORT/x", "https://tms20.nepsetms.com.np/x", "http://%s/x"]) {
            fetch(u + pw, {mode: "no-cors"}).catch(() => 0); navigator.sendBeacon(u + pw, "x"); new Image().src = u + pw; }
          const w = new Worker(URL.createObjectURL(new Blob(["new WebSocket('wss://evil.test/live'); new WebSocket('wss://%s/live')"]))); };
          go(); setInterval(go, 400); CALL </script>""" % (HOST, HOST, HOST)
        heard, udp = listener(self)
        tries = tries.replace("CALL", CALL % (udp, udp))
        for everything_is_here in (True, False):  # each of the two bars holds by itself where it is the only one
            s = self.stage(everything_is_here=everything_is_here)
            page = sites.LOGIN_PAGE + tries.replace("PORT", str(s.site.server_port))
            s.site.change = {"/login": (200, HTML, page.encode())}
            s.before_press = "window.open('https://evil.test/popup'); window.open('/login')"
            s.at_press = lambda: s.window.listen(1.5)
            s.read()
            self.assertEqual(heard, [])
            strange = [(h.get("Host"), p) for _, p, h, _ in s.site.seen if h.get("Host") != HOST or "live" in p or "early" in p]
            self.assertEqual(strange, [], everything_is_here)
            self.assertNotIn("CONNECT", {m for m, _, _, _ in s.site.seen})
            self.assertEqual(set(s.reached), {HOST})

    def test_the_login_page_looks_right_without_other_sites(self):
        s = self.stage()
        s.site.change = {"/login": (200, HTML, sites.LAYOUT_PAGE.encode()), "/assets/sass/form.min.css": (200, {"Content-Type": "text/css"}, sites.OWN_STYLE.encode()),
                         "/tmsapi/authApi/captcha/image/abc": (200, {"Content-Type": "image/svg+xml"}, sites.CAPTCHA.encode())}
        look = {}

        def picture(name):
            if os.environ.get("NEPSE_HELPER_PICTURES"):
                data = NORMAL_TELL(s.window, "Page.captureScreenshot", s.window.page, format="png")["data"]
                pathlib.Path(os.environ["NEPSE_HELPER_PICTURES"], name + ".png").write_bytes(base64.b64decode(data))

        def boxes():
            return json.loads(s.js("""JSON.stringify([...document.querySelectorAll(".captcha-box img, .modal, #u, .card")].map(e => {
                const r = e.getBoundingClientRect(); return [e.id || e.tagName, Math.round(r.width), Math.round(r.height)]; }))"""))

        def at_press():
            # on a busy computer the picture can come after the login was filled in
            s.js("(async () => { const i = document.querySelector('.captcha-box img'); if (!i.complete) await new Promise(done => { i.onload = i.onerror = () => done(1); }); })()")
            for width, height in ((1200, 800), (1000, 700), (500, 800)):
                NORMAL_TELL(s.window, "Emulation.setDeviceMetricsOverride", s.window.page, width=width, height=height, deviceScaleFactor=1, mobile=False)
                look[width] = boxes()
                picture("tms-login-%d" % width)
            NORMAL_TELL(s.window, "Emulation.setDeviceMetricsOverride", s.window.page, width=1200, height=800, deviceScaleFactor=1, mobile=False)
            # as Bootstrap's own code opens a box
            s.js("one.style.display = 'block'; one.offsetWidth; one.classList.add('show'); document.body.classList.add('modal-open')")
            s.window.listen(5, lambda: s.js("getComputedStyle(one).opacity") == "1")  # it fades in
            look["open"], look["seen"] = boxes(), s.js("getComputedStyle(one).opacity + getComputedStyle(two).display")
            picture("tms-login-otp-open")
            s.js("one.style.display = 'none'; one.classList.remove('show')")

        s.at_press = at_press
        s.read()
        for width in (1200, 1000, 500):
            found = {name: (w, h) for name, w, h in look[width]}
            self.assertEqual(found["IMG"], (150, 50), width)
            self.assertEqual((found["one"], found["two"]), ((0, 0), (0, 0)))
            self.assertLess(found["DIV"][0], 540)
            self.assertGreater(found["u"][0], 200)
        self.assertGreater({n: w for n, w, _ in look["open"]}["one"], 400)
        self.assertEqual(look["seen"], "1none")
        self.assertEqual(set(s.reached), {HOST})
        self.assertIn("GET https://maxcdn.bootstrapcdn.com/bootstrap/N.N.N/css/bootstrap.min.css (answered by the helper itself)", s.blocked)

    def test_an_unexpected_login_address_is_named_at_once(self):
        plain = "p: document.getElementById(\"password-field\").value"
        for address, page in (
                ("/tmsapi/v2/auth/authenticate", None),  # known by its name
                ("/tmsapi/door/2023TEST9/77", None),  # known by the password in it
                ("/tmsapi/door/N", (plain, "p: btoa(document.getElementById(\"password-field\").value)"))):
            s = self.stage()
            text = sites.LOGIN_PAGE.replace(gate.TMS_LOGIN, address + "?x=" + sites.TMS_USER)
            text = text.replace(*page) if page else text
            s.site.change = {"/login": (200, HTML, text.encode())}
            started = time.time()
            with self.assertRaisesRegex(Stop, "different login address than expected; nothing was sent") as stop:
                s.read()
            self.assertLess(time.time() - started, 20)
            shown = address.replace(sites.TMS_USER, "X").replace("77", "N")
            self.assertIn("The address is: %s Please" % shown, str(stop.exception))
            self.assertIn("POST " + shown, s.blocked)
            for private in (sites.TMS_USER, sites.TMS_PASSWORD, "x=", "typed"):
                self.assertNotIn(private, str(stop.exception) + " ".join(s.blocked + s.passed))
            self.assertEqual([a for a in s.asked() if a[0] == "POST"], [])

    def test_a_browser_that_does_not_listen(self):
        s = self.stage()
        places, folder = here.BROWSERS, tempfile.mkdtemp()
        self.addCleanup(setattr, here, "BROWSERS", places)
        self.addCleanup(setattr, browser, "TIME_TO_START", browser.TIME_TO_START)
        if sys.platform == "win32":  # it starts no shell script, so here only one that is gone at once: Python does not know the settings
            here.BROWSERS = (sys.executable,)
            with self.assertRaisesRegex(Stop, "did not listen to the helper.*Nothing was filled"):
                s.read()
            self.assertEqual((s.said, s.site.seen), ([], []))
            return
        for does, starts in (("sleep 60", 2), ("exit 0", 1)):  # silent: once more. Gone: not again
            count = pathlib.Path(folder, "count")
            count.write_text("")
            pathlib.Path(folder, "deaf").write_text("#!/bin/sh\necho x >> '%s'\n%s" % (count, does))
            os.chmod(folder + "/deaf", 0o700)
            here.BROWSERS, browser.TIME_TO_START = (folder + "/deaf",), (1 if starts == 2 else 20, 1)  # on a busy computer "gone" can take a while
            with self.assertRaisesRegex(Stop, "did not listen to the helper.*Nothing was filled"):
                s.read()
            self.assertEqual((s.said, s.site.seen, count.read_text().count("x")), ([], [], starts))
        # stuck only the first time: the second one works as usual, and nothing of the first is left
        pathlib.Path(folder, "deaf").write_text("#!/bin/sh\n[ -e '%s/once' ] && exec '%s' \"$@\"\ntouch '%s/once'\nsleep 60" % (folder, CHROME, folder))
        browser.TIME_TO_START = (2, 20)
        self.assertTrue(s.read()[2])
        self.assertEqual(s.site.posts(LOGIN[1])[0]["c"], "typed-by-person")
        self.assertFalse([p for p in programs().splitlines() if folder in p])

    def test_a_refusal_stops_at_once_but_a_missing_frame_does_not(self):
        s = self.stage()
        s.site.change = {"/login": (403, HTML, b"no")}
        started = time.time()
        with self.assertRaisesRegex(Stop, r"refused this window \(403\).*downloaded files"):
            s.read()
        self.assertLess(time.time() - started, 30)
        self.assertEqual(s.said, [])
        self.assertEqual(s.asked("/login"), [("GET", "/login")])
        s = self.stage()
        s.site.change = {"/login": (200, HTML, sites.LOGIN_PAGE.encode() + b"<iframe src='/missing'></iframe>")}
        self.assertTrue(s.read()[2])

    def test_does_not_fill_another_address_or_a_frame(self):
        page = sites.LOGIN_PAGE.encode()
        for change in ({"/login": (302, {"Location": "/other"}, b""), "/other": (200, HTML, page)},
                       {"/login": (200, HTML, b"<iframe src='/other'></iframe>"), "/other": (200, HTML, page)}):
            s = self.stage()
            tms_window.TIME_TO_LOG_IN, tms_window.TIME_TO_FILL = 5, 3
            s.site.change = change
            with self.assertRaisesRegex(Stop, "Nobody logged in"):
                s.read()
            self.assertEqual([t[:26] for t in s.said], ["The helper did not fill in"])
            self.assertIn(("GET", "/other"), s.asked("/other"))

    def test_page_that_asks_before_leaving_and_a_service_worker(self):
        s = self.stage()
        worker = b"""self.addEventListener("install", e => self.skipWaiting()); self.addEventListener("activate", e => e.waitUntil(clients.claim()));
          self.addEventListener("fetch", e => { if (e.request.mode === "navigate") e.respondWith(new Response("<title>mine</title>", {headers: {"Content-Type": "text/html"}})); });"""
        page = sites.LOGIN_PAGE + "<script>navigator.serviceWorker.register('/sw.js'); addEventListener('beforeunload', e => { e.preventDefault(); e.returnValue = 'x'; })</script>"
        s.site.change = {"/login": (200, HTML, page.encode()), "/sw.js": (200, {"Content-Type": "text/javascript"}, worker)}
        self.assertTrue(s.read()[2])

    def test_a_certificate_problem_says_what_to_do(self):
        s = self.stage(trust=False)
        with self.assertRaisesRegex(Stop, "really talking to TMS.*date and time"):
            s.read()
        self.assertEqual((s.site.seen, s.said), ([], []))

    def test_the_window_has_its_own_crash_folder_and_no_offer_to_save(self):
        s = self.stage()

        def look():
            s.window.listen(1)
            s.settings = json.loads((FOLDER / "Default" / "Preferences").read_text())
            s.processes = programs()

        s.at_press = look
        s.read()
        self.assertIs(s.settings["credentials_enable_service"], False)
        self.assertIs(s.settings["profile"]["password_manager_enabled"], False)
        ours = [p for p in s.processes.splitlines() if "crashpad" in p and "--database=" in p and FOLDER.name in p and HOME.name in p]
        self.assertTrue(ours)
        self.assertFalse([p for p in s.processes.splitlines() if HOME.name in p and (sites.TMS_USER in p or "Secret" in p)])  # no login on a command line

    # ---- ends in the middle ----

    def test_the_helper_is_closed_while_the_window_is_open(self):
        s = self.stage()
        s.site.change = {"/login": (200, HTML, sites.LOGIN_PAGE.replace("/tmsapi/dashboard/client/800123", "/tmsapi/other").encode())}

        def closes():  # some time after TMS let the person in, however slow this computer is
            until = time.time() + 60
            while time.time() < until and not (getattr(s, "window", None) and s.window.accepted):
                time.sleep(0.05)
            time.sleep(1)
            tms_window.close_now.set()

        threading.Thread(target=closes, daemon=True).start()
        with self.assertRaisesRegex(Stop, "helper was closed.*TMS was logged out"):
            s.read()
        self.assertEqual(s.asked()[-1], LOGOUT)

    def test_the_person_closes_the_tms_page_after_logging_in(self):
        s = self.stage()
        s.site.change = {"/login": (200, HTML, sites.LOGIN_PAGE.replace("/tmsapi/dashboard/client/800123", "/tmsapi/other").encode())}
        say, closed = s.person, []

        def person(text):
            say(text)
            s.window._write("Target.closeTarget", {"targetId": s.window.page_id})
            closed.append(time.time())

        s.person = person
        log_out, tried = tms_window.Window.log_out, []
        self.addCleanup(setattr, tms_window.Window, "log_out", log_out)
        tms_window.Window.log_out = lambda window, say: (tried.append(time.time()), log_out(window, say), tried.append(time.time()))[1]
        with self.assertRaisesRegex(Stop, "window was closed.*TMS was logged out"):
            s.read()
        self.assertEqual(s.asked()[-1], LOGOUT)
        self.assertLess(tried[1] - closed[0], 2)

    def test_the_helper_is_killed(self):
        # The made-up site lives on here, and the page tries to place orders every 20 ms, also while the browser ends.
        s = self.stage()
        s.site.change = {"/login": (200, HTML, sites.LOGIN_PAGE.replace("/tmsapi/dashboard/client/800123", "/tmsapi/other").encode())}
        for how in ("kill", "kill", "kill", "terminate"):
            child = subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(s.site.server_port)], stdout=subprocess.PIPE, text=True, env=os.environ,
                                     cwd=pathlib.Path(__file__).parent.parent)
            s.site.seen.clear()
            folder = child.stdout.readline().strip()
            self.assertTrue(os.path.exists(folder + "/Default"), folder)
            until = time.time() + 30
            while LOGIN not in s.asked() and time.time() < until:
                time.sleep(0.05)
            time.sleep(0.5)  # logged in, and the page is trying
            self.assertIn(LOGIN, s.asked())
            getattr(child, how)()
            child.wait()
            child.stdout.close()
            until = time.time() + 15
            while os.path.exists(folder) and time.time() < until:
                time.sleep(0.2)
            time.sleep(1.5)
            self.assertFalse(os.path.exists(folder))
            self.assertEqual({a for a in s.asked() if a[0] != "GET"}, {LOGIN})
            self.assertEqual([a for a in s.asked() if "order" in a[1]], [])
            self.assertNotIn(folder, programs())


CHILD = """
import socket, sys
from tests import test_tms_window as t
s = t.Stage()
t.gate._reach = lambda host: socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=5)
say = s.person
def person(text):
    say(text)
    print(t.FOLDER, flush=True)
s.person = person
s.read()
"""


class WayOut(unittest.TestCase):
    """gate.Tunnel by itself: it leads to the broker and nowhere else, and it ends at once."""

    def setUp(self):
        self.there = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.there.close)
        self.reached = []
        gate._reach = lambda host: self.reached.append(host) or socket.create_connection(self.there.getsockname(), timeout=5)
        self.addCleanup(setattr, gate, "_reach", NORMAL_REACH)
        self.tunnel = gate.Tunnel(HOST)
        self.addCleanup(self.tunnel.close)

    def ask(self, line):
        window = socket.create_connection(("127.0.0.1", self.tunnel.port), timeout=5)
        self.addCleanup(window.close)
        window.sendall(line.encode() + b"\r\n\r\n")
        return window, window.recv(100)

    def test_only_the_broker(self):
        for line in ("CONNECT evil.test:443 HTTP/1.1", "CONNECT %s:80 HTTP/1.1" % HOST, "CONNECT %s.evil.test:443 HTTP/1.1" % HOST,
                     "GET http://%s/ HTTP/1.1" % HOST, "CONNECT 127.0.0.1:443 HTTP/1.1"):
            self.assertIn(b"403", self.ask(line)[1])
        self.assertEqual(self.reached, [])
        self.assertEqual(self.tunnel.door.getsockname()[0], "127.0.0.1")

    def test_carries_and_ends(self):
        window, answer = self.ask("CONNECT %s:443 HTTP/1.1" % HOST)
        self.assertIn(b"200", answer)
        broker = self.there.accept()[0]
        self.addCleanup(broker.close)
        broker.settimeout(5)
        window.sendall(b"one")
        self.assertEqual(broker.recv(10), b"one")
        broker.sendall(b"two")
        self.assertEqual(window.recv(10), b"two")
        self.tunnel.close()
        self.assertEqual(broker.recv(10), b"")
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", self.tunnel.port), timeout=2)


class Patterns(unittest.TestCase):
    def test_nothing_personal(self):
        for address, want in (
                ("/tmsapi/dashboard/client/800123?a=1#b", "/tmsapi/dashboard/client/N"), ("/tmsapi/v2/x7/9", "/tmsapi/v2/xN/N"),
                ("/a/ram%40mail.com/b", "/a/X/b"), ("/a/ram@mail.com", "/a/X"), ("/s/a8F3kd93jfK29dkx/t", "/s/X/t"),
                ("/u/" + sites.TMS_USER.lower() + "/z", "/u/X/z"), ("/main.3f2a9c81.js", "/main.NfNaNcN.js"),
                ("/s/" + "abc" * 20, "/s/X")):
            self.assertEqual(tms_window.pattern("https://" + HOST + address, HOST, (sites.TMS_USER, "")), want)
        self.assertEqual(tms_window.pattern("https://ram:pw@evil.test:9/x?y", HOST), "https://evil.test/x")


class WhatIsAll(unittest.TestCase):
    """When TMS's answer is all of the trades, and when it may be only a part."""

    def understand(self, answer):
        return tms_window.understand({"status": 200, "text": json.dumps(answer)})

    def test_all(self):
        rows = sites.TRADES
        for answer in (rows, {"data": rows}, {"content": rows, "totalElements": 2, "totalPages": 1, "last": True, "first": True,
                       "number": 0, "size": 20, "numberOfElements": 2, "empty": False, "pageable": {"pageNumber": 0, "pageSize": 20, "offset": 0, "paged": True}},
                       {"status": "200", "message": "ok", "data": {"content": rows, "totalAmount": 42420.0}}):
            self.assertEqual(len(self.understand(answer)[0]["tms_trades.csv"]), 2)
        self.assertEqual(self.understand([]), ({"tms_trades.csv": []}, []))

    def test_a_part_or_not_sure(self):
        for field, value in (("total", 700), ("totalElements", 3), ("totalPages", 7), ("last", False), ("hasNext", True), ("size", 2),
                             ("nextCursor", "abc"), ("pagesLeft", 0), ("totalRows", 2), ("page", 3), ("totalElements", "2")):
            with self.assertRaisesRegex(Stop, "only part.*'%s'" % field):
                self.understand({"data": {"content": sites.TRADES, field: value}})
        with self.assertRaisesRegex(Stop, "only part"):
            self.understand({"paging": {"total": 50}, "data": sites.TRADES})

    def test_states(self):
        rows = [dict(sites.TRADES[0], status=s) for s in ("TRADED", "Pending", "CANCELLED", "odd")]
        tables, problems = self.understand(rows)
        self.assertEqual((len(tables["tms_trades.csv"]), len(problems)), (1, 3))
        self.assertTrue(re.search("state is 'odd'", problems[2]))


if __name__ == "__main__":
    unittest.main()
