"""The helper's own window in a real but invisible Chrome, pressed and typed in like a person does.

NEPSE_HELPER_PICTURES=folder also writes pictures of it there."""

import base64
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from nepse_helper import Stop, app_window, browser, daily, gate, helper, password_store, tms_window
from nepse_helper.system import here
from tests import HOME, SHOWN, STORE
from tests import pretend_sites as sites
from tests.test_tms_window import CALL, CHROME, Stage, listener, programs

PAGE = app_window.PAGE.read_text(encoding="utf-8")


class Page(unittest.TestCase):
    """What the page may not hold. It is read as text."""

    def test_nothing_from_outside_and_nothing_kept(self):
        for word in ("http:", "https:", "//cdn", "src=", "@import", "url(", "@font-face", "fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon",
                     "EventSource", "localStorage", "sessionStorage", "indexedDB", "document.cookie", "caches.", "innerHTML", "eval(",
                     "window.open", "<a ", "<iframe", "serviceWorker", "console."):
            self.assertNotIn(word.lower(), PAGE.lower(), word)
        self.assertIn("default-src 'none'", PAGE)
        self.assertIn("form-action 'none'", PAGE)

    def test_the_look(self):
        for word in ("\u00b7", "\u2022", "gradient", "overflow: auto", "overflow: scroll", "overflow-y", "monospace;", "<aside", "<nav"):
            self.assertNotIn(word, PAGE)
        self.assertTrue(PAGE.isascii())

    def test_every_text_can_be_read_in_both_modes(self):
        """4.5 to 1, as the rules for readable pages ask."""
        def light(color):
            color = color.lstrip("#")
            color = color if len(color) == 6 else "".join(c * 2 for c in color)
            parts = [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]
            return sum(w * (p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4) for w, p in zip((0.2126, 0.7152, 0.0722), parts))

        modes = [dict(re.findall(r"--(\w+): (#[0-9a-f]+)", part)) for part in re.findall(r":root \{(.*?)\}", PAGE, re.S)]
        self.assertEqual(len(modes), 2)
        for mode in modes:
            for ink, ground in [(i, g) for i in ("ink", "soft", "amberink", "ok", "bad") for g in ("bg", "card")] + [
                    ("ink", "fill"), ("soft", "fill"), ("ink", "chosen")]:
                one, two = sorted((light(mode[ink]), light(mode[ground])), reverse=True)
                self.assertGreaterEqual((one + 0.05) / (two + 0.05), 4.5, (ink, ground, mode[ink], mode[ground]))
            self.assertGreater((light(mode["amber"]) + 0.05) / (light("#1d1300") + 0.05), 4.5)

    def test_messages_are_split_for_the_card(self):
        self.assertEqual(app_window.explain("TMS refused this window (403). The helper does not try. The addresses that the TMS page used are listed, "
                                            "without your numbers, in: /a/b.txt"),
                         ("TMS refused this window.", "The helper does not try.",
                          "The addresses that the TMS page used are listed, without your numbers, in: /a/b.txt\nThe answer had the code 403."))
        self.assertEqual(app_window.explain("The Keychain did not allow this (code -128)."), ("The Keychain did not allow this.", "", "The answer had the code 128."))

    def test_every_step_has_words(self):
        said = re.findall(r'step\("([^"]+)"\)', "".join(p.read_text(encoding="utf-8") for p in (app_window.PAGE.parent / "meroshare.py", app_window.PAGE.parent / "tms_window.py")))
        self.assertEqual(set(said), set(app_window.STEPS))


@unittest.skipUnless(CHROME and shutil.which("openssl"), "needs Chrome and openssl")
class AppWindow(unittest.TestCase):
    def setUp(self):
        self.site = sites.Site()
        self.addCleanup(self.site.server_close)
        self.addCleanup(self.site.shutdown)
        self.addCleanup(setattr, gate, "_connect", gate._connect)
        gate._connect = sites.connect_to(self.site)
        self.addCleanup(setattr, gate, "sending_is_on", False)
        STORE.kept.clear()
        shutil.rmtree(helper.FOLDER, ignore_errors=True)

    def open(self, **how):
        self.app = app_window.AppWindow(**how)
        self.addCleanup(self.shut)
        self.app.start()
        self.until("typeof now !== 'undefined' && now !== null")
        return self.app

    def shut(self):
        if self.app:
            app, self.app = self.app, None
            app.close()
            self.assertFalse(app.folder.exists())

    def js(self, text):
        answer = self.app.tell("Runtime.evaluate", self.app.page, expression=text, awaitPromise=True)
        self.assertNotIn("exceptionDetails", answer, text)
        return answer["result"].get("value")

    def until(self, text, seconds=20):
        end = time.time() + seconds
        while not self.js(text):
            self.assertLess(time.time(), end, (text, {k: self.app.state[k] for k in ("busy", "problem", "note", "screen")}))
            self.app.turn(0.05)

    def press(self, what):
        self.js("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => done(1))))")
        x, y = json.loads(self.js("(() => { const r = document.querySelector(%r).getBoundingClientRect(); "
                                  "return JSON.stringify([r.x + r.width / 2, r.y + r.height / 2]); })()" % what))
        for kind in ("mousePressed", "mouseReleased"):
            self.app.tell("Input.dispatchMouseEvent", self.app.page, type=kind, x=x, y=y, button="left", clickCount=1)

    def key(self, name, code, text="", shift=False):
        for kind in ("keyDown", "keyUp"):
            self.app.tell("Input.dispatchKeyEvent", self.app.page, type=kind, key=name, code=name, windowsVirtualKeyCode=code,
                          modifiers=8 if shift else 0, **({"text": text} if text and kind == "keyDown" else {}))

    def fill(self, *values, tick=False):
        """By keyboard only: type, Tab, type, and Enter at the end."""
        self.until("document.querySelector('#box').open && !!document.querySelector('#box input')")
        for value in values:
            self.app.tell("Input.insertText", self.app.page, text=value)
            self.key("Tab", 9)
        if tick:
            self.key(" ", 32, " ")
        self.js("document.querySelector('#box input').focus()")
        self.key("Enter", 13, "\r")

    def sheet(self, text):
        self.until("document.querySelector('#box').open && document.querySelector('#box').textContent.includes(%r)" % text)

    def answer(self, text, yes=True):
        self.sheet(text)
        self.press("#box .go" if yes else "#box .buttons button")

    def says(self, text):
        self.until("!now.busy && document.querySelector('main').textContent.includes(%r)" % text)

    def main(self):
        return self.js("document.querySelector('main').innerText")

    def picture(self, name, width, height, scale=1, dark=False):
        """Also checks that everything fits: nothing scrolls and nothing is cut off."""
        self.app.tell("Emulation.setDeviceMetricsOverride", self.app.page, width=width, height=height, deviceScaleFactor=scale, mobile=False)
        self.app.tell("Emulation.setEmulatedMedia", self.app.page, features=[{"name": "prefers-color-scheme", "value": "dark" if dark else "light"}])
        self.js("new Promise(done => setTimeout(() => requestAnimationFrame(() => done(1)), 300))")
        odd = self.js("""(() => { const odd = [], d = document.scrollingElement, sheet = document.querySelector("dialog[open]");
            if (d.scrollWidth > innerWidth || d.scrollHeight > innerHeight) odd.push("page " + d.scrollWidth + " " + d.scrollHeight);
            const foot = document.querySelector("footer").getBoundingClientRect(), main = document.querySelector("main").getBoundingClientRect();
            for (const e of document.querySelectorAll("main > *, .card, .row, .sums, .sums > *, .share, .share > *, .share small, .over, .under, .tabs, td, th, .text, footer, dialog[open], dialog[open] form, dialog[open] form *, button")) {
              const r = e.getBoundingClientRect(); if (!r.width || (e.tagName === "INPUT")) continue;
              if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth || r.right > innerWidth || r.bottom > innerHeight || r.top < 0 || r.left < 0 || (e.closest("main") && r.bottom > main.bottom + 1))
                odd.push(e.tagName + "." + e.className + " " + e.textContent.slice(0, 40) + " " + [e.scrollWidth, e.clientWidth, Math.round(r.top), Math.round(r.bottom), Math.round(main.bottom)]); }
            if (sheet && sheet.scrollHeight > sheet.clientHeight + 1) odd.push("sheet " + [sheet.scrollHeight, sheet.clientHeight]);
            return odd.join("; "); })()""")
        self.assertEqual(odd, "", (name, width, height))
        folder = os.environ.get("NEPSE_HELPER_PICTURES")
        if folder:
            data = self.app.tell("Page.captureScreenshot", self.app.page)["data"]
            (pathlib.Path(folder) / (name + ".png")).write_bytes(base64.b64decode(data))

    def sizes(self, name):
        self.picture(name + "-800", 800, 600)
        self.picture(name + "-windows-150", 960, 600, 1.5)
        self.picture(name + "-dark", 960, 680, 2, dark=True)
        self.picture(name + "-light", 960, 680, 2)

    # ----

    def test_from_first_start_to_forgetting(self):
        app = self.open()
        self.assertEqual(self.js("document.querySelector('#stays').textContent"), "Everything stays on this computer")
        self.assertEqual(self.js("[...document.querySelectorAll('main .go')].map(b => b.dataset.connect).join()"), "MeroShare")
        self.sizes("1-start")
        self.press("[data-connect=MeroShare]")
        self.sheet("Keep it in my")
        self.sizes("2-login-meroshare")
        self.fill(sites.DP, sites.USER, sites.PASSWORD)
        self.says("Read just now")
        self.assertEqual(STORE.kept, {})
        self.assertEqual(len(list((helper.FOLDER / "test results").iterdir())), 1)
        self.assertFalse([s for s in self.site.seen if s[1].startswith("/api/cli")])
        self.assertEqual(self.js("[...document.querySelectorAll('main .go')].map(b => b.dataset.connect).join()"), "TMS")
        self.sizes("1-start-half")

        # what is typed is not left anywhere: not in the page, its storage, its folder or the helper's records
        self.assertFalse(self.js("document.documentElement.outerHTML.includes(%r) || [...document.querySelectorAll('input[type=password]')].some(i => i.value)" % sites.PASSWORD))
        self.assertNotIn(sites.PASSWORD, json.dumps(app.state))
        for path in helper.FOLDER.rglob("*"):
            if path.is_file():
                try:
                    self.assertNotIn(sites.PASSWORD.encode(), path.read_bytes(), path)
                except PermissionError:  # Windows lets nobody read what the open browser holds
                    self.assertTrue(sys.platform == "win32" and "app window" in path.parts, path)
        self.assertNotIn(sites.PASSWORD, programs())

        self.press("[data-show]")
        self.says("What you paid for 1 company. 1 more without a cost.")
        self.assertIn("Rs 30,150", self.main())
        self.assertIn("Cost is for 115 shares", self.main())

        # the sheet shows exactly what would go, and closing it leaves sending off
        self.press("main [data-send]")
        self.sheet("Send this to NEPSE Quant?")
        for file in app.helper.message()["files"]:
            self.press("#box [data-tab='%d']" % [f["name"] for f in app.helper.message()["files"]].index(file["name"]))
            cells = self.js("[...document.querySelectorAll('#box tr')].map(r => [...r.children].map(c => c.textContent).join()).join('\\n')")
            self.assertEqual(cells.strip(), file["text"].strip())
            self.assertIn(file["name"], self.js("document.querySelector('#box').textContent"))
        self.sizes("6-send-first-time")
        self.answer("Send this to", yes=False)
        self.until("!document.querySelector('#box').open")
        app.turn(0.2)
        self.assertEqual((gate.sending_is_on, app.agreed), (False, None))
        self.js("helper(JSON.stringify({do: 'send'}))")  # without the sheet
        app.turn(0.2)
        self.assertFalse([s for s in self.site.seen if s[1].startswith("/api/cli")])

        # a wrong code is said in the same sheet
        self.press("main [data-send]")
        self.answer("Send this to")
        self.sheet("somebody sent you a code")
        self.sizes("6-connect")
        self.fill("AAAA-AAAA", sites.EMAIL)
        self.sheet("do not go together")
        # the account is not theirs: nothing is kept
        self.fill(sites.CODE, sites.EMAIL)
        self.answer("The code belongs to the account t***@example.com", yes=False)
        self.says("Not connected")
        self.assertEqual((STORE.kept, gate.sending_is_on), ({}, False))

        self.press("main [data-send]")
        self.answer("Send this to")
        self.fill(sites.CODE, sites.EMAIL)
        self.sheet("The code belongs to the account t***@example.com")
        self.sizes("6-account")
        self.answer("The code belongs to the account t***@example.com")
        self.sheet("to the account t***@example.com")
        self.assertFalse(gate.sending_is_on)
        self.assertEqual(self.site.posts(helper.PREVIEW), [])
        self.sizes("6-send")
        self.answer("to the account t***@example.com")
        self.sheet("NEPSE Quant received it")
        self.assertEqual(self.site.posts(helper.PREVIEW), [app.helper.message()])
        self.assertFalse(gate.sending_is_on)
        self.assertRegex(self.js("document.querySelector('#stays').textContent"), r"^Sent to NEPSE Quant on .* at ..:..: 5 lines$")
        self.sizes("6-sent")
        self.answer("received it")
        self.shut()

        app = self.open()  # and the foot still says so after the next start
        self.assertIn("Sent to NEPSE Quant on", self.js("document.querySelector('#stays').textContent"))
        self.assertFalse(gate.sending_is_on)
        self.press("#settings")
        self.sheet("Results and records")
        self.sizes("7-settings")
        self.assertNotIn(str(helper.FOLDER), self.js("document.querySelector('#box').innerText"))
        self.press("[data-folder]")
        app.turn(0.2)
        self.assertEqual(SHOWN, [helper.FOLDER])
        self.press("[data-forget]")
        self.sheet("Forget everything?")
        self.assertNotIn(str(helper.FOLDER), self.js("document.querySelector('#box').innerText"))
        self.sizes("7-forget")
        self.answer("Forget everything?")
        self.answer("Everything is forgotten")
        while not app.finished:
            app.turn(0.1)
        self.assertEqual(STORE.kept, {})
        self.shut()
        self.assertEqual(list(helper.FOLDER.iterdir()), [])

    def test_a_refused_sending(self):
        app = self.open()
        app.helper.direct = {"meroshare_history.csv": [("NABIL", "2024-05-01", "10", "0", "10", "IPO")]}
        helper.password_store.save(helper.password_store.KEY, {"key": sites.KEY, "account": "t***@example.com"})
        self.site.change = {helper.PREVIEW: (429, {}, {})}
        app.ready()
        app.push(screen="done")
        self.press("main [data-send]")
        self.answer("to the account t***")
        self.says("It was not sent")
        self.assertFalse(gate.sending_is_on)
        self.assertIn("Tried to send to NEPSE Quant", self.js("document.querySelector('#stays').textContent"))

    def ready_to_send(self):
        app = self.open()
        app.helper.direct = {"meroshare_history.csv": [("NABIL", "2024-05-01", "10", "0", "10", "IPO")]}
        helper.password_store.save(helper.password_store.KEY, {"key": sites.KEY, "account": "t***@example.com"})
        app.ready()
        app.push(screen="done")
        self.press("main [data-send]")
        self.sheet("to the account t***")
        return app

    def test_an_unknown_error_while_sending_switches_it_off(self):
        app, on = self.ready_to_send(), []

        def breaks(shown):
            on.append(gate.sending_is_on)
            raise KeyError("something private")

        app.helper.send = breaks
        self.answer("to the account t***")
        self.says("It was not sent")
        self.assertEqual((on, gate.sending_is_on), ([True], False))
        self.assertIn("Tried to send to NEPSE Quant", self.js("document.querySelector('#stays').textContent"))
        self.assertNotIn("private", self.js("document.body.textContent"))

    def test_a_reload_drops_the_agreement(self):
        app = self.ready_to_send()
        self.assertTrue(app.agreed)
        self.js("window.old = 1")
        app.tell("Page.reload", app.page)
        self.until("typeof now !== 'undefined' && now !== null && !window.old")
        self.assertIsNone(app.agreed)
        self.js("helper(JSON.stringify({do: 'send'}))")
        app.turn(0.5)
        app.turn(0.5)
        self.assertEqual((gate.sending_is_on, self.site.seen, app.state["busy"]), (False, [], None))

    def test_a_login_without_a_press_is_on_the_card(self):
        app = self.open()
        app.push(busy={"site": "TMS", "title": "Reading TMS", "text": "", "more": "", "next": "", "part": 2, "parts": 4, "turn": True})
        app.call(tms_window.NO_PRESS)
        self.until("document.querySelector('main').innerText.includes('A login was not sent')")
        self.assertIn("press the Enter key in its box", self.main())
        self.assertIn("Your turn", self.main())
        self.sizes("4-no-press")
        for text, name in ((tms_window.PRESS_SEARCH, "4-press-search"), (tms_window.PRESS_LOGOUT, "4-press-logout")):
            app.call(text)
            self.until("document.querySelector('main').innerText.includes(%r)" % text.split(". ")[0])
            self.sizes(name)

    def test_what_was_read_changed_before_the_last_press(self):
        app = self.open()
        app.helper.direct = {"meroshare_history.csv": [("NABIL", "2024-05-01", "10", "0", "10", "IPO")]}
        helper.password_store.save(helper.password_store.KEY, {"key": sites.KEY, "account": "t***@example.com"})
        app.ready()
        app.push(screen="done")
        self.press("main [data-send]")
        self.sheet("to the account t***")
        app.helper.direct = {"meroshare_history.csv": [("NTC", "2024-05-01", "10", "0", "10", "IPO")]}
        self.answer("to the account t***")
        self.sheet("NTC")
        self.assertEqual(self.site.seen, [])

    def test_problems(self):
        app = self.open()
        self.site.change = {"/api/meroShare/auth/": (401, {}, {})}
        self.press("[data-connect=MeroShare]")
        self.fill(sites.DP, sites.USER, sites.PASSWORD)
        self.says("MeroShare was not read")
        self.assertNotIn("401", self.main())  # only under Details
        self.assertEqual(self.js("document.querySelectorAll('main button').length"), 1)
        self.sizes("8-wrong-login")
        self.press("main summary")
        self.assertIn("401", self.main())
        self.press("[data-solve]")
        self.says("Bring in your shares")
        app.failed("TMS", Stop("TMS refused this window (403). The helper does not try to get round that. You can download the trade file from TMS "
                               "yourself and use 'Use downloaded files'. The addresses that the TMS page used are listed, without your numbers, in: "
                               "/Users/somebody/NEPSE Quant Helper/records/2026-12-25 11-22-33-123456 TMS addresses.txt", 403))
        self.says("TMS was not read")
        self.sizes("8-refused")
        # what TMS answered, under Details. It has to fit too
        facts = [('Answer 400. Its error: "Bad Request". Its message: "Required request parameter \'page\' is not present". '
                 "Token: fresh from its cookie, %s." % what)[:230] for what in ("the page's last one was older", "the same as the page's last one")]
        app.failed("TMS", Stop("TMS did not show the past trades (400). You can download the trade file from TMS yourself and use 'Use downloaded files'. TMS was logged out. "
                               "The addresses that the TMS page used are listed, without your numbers, in: /Users/somebody/NEPSE Quant Helper/records/x TMS addresses.txt\n" + "\n".join(facts)))
        self.until("document.querySelector('main').innerText.includes('did not show the past trades')")
        self.assertNotIn("Required request parameter", self.main())
        self.press("main summary")
        self.assertIn("Required request parameter", self.main())
        self.sizes("8-trades-details")
        self.site.change = {"/api/meroShare/capital/": (503, {}, {})}
        app.failed("MeroShare", Stop("MeroShare gave an answer the helper does not expect (503).", 503))
        self.until("document.querySelector('[data-solve]').textContent === 'Try again'")
        self.press("[data-solve]")
        self.sheet("Log in to MeroShare")

    def test_tms_beside_it(self):
        stage = Stage()
        self.addCleanup(stage.close)
        app = self.open()
        call = app.call

        def person(text):
            call(text)
            if text.startswith("Now type"):
                self.ready.wait(60)
            stage.person(text)

        self.ready, app.call = threading.Event(), person
        self.press("[data-connect=TMS]")
        self.sheet("TMS itself advises against")
        self.sizes("2-login-tms")
        self.fill("19", sites.TMS_USER, sites.TMS_PASSWORD, tick=True)
        self.until("document.title.startsWith('Your turn')")
        for text in ("Your turn", "Type the captcha in the TMS window, then press Login.", "already filled in", "Next: reading your trades"):
            self.assertIn(text, self.main())
        self.assertTrue(self.js("document.querySelector('#settings').disabled"))
        self.sizes("4-your-turn")
        for text in ("{do: 'forget'}", "{do: 'opensend'}", "{do: 'connect', site: 'MeroShare'}"):
            self.js("helper(JSON.stringify(%s))" % text)  # nothing else starts while it works
        self.press("[data-front]")
        app.turn(0.2)
        self.assertTrue(tms_window.show_now.is_set())
        self.ready.set()
        self.says("Read just now")
        self.assertFalse(tms_window.show_now.is_set())
        self.assertFalse(self.js("document.querySelector('#box').open"))
        self.assertEqual(list(STORE.kept), ["TMS login"])
        self.press("[data-show]")
        self.says("Bought for Rs 30,000, sold for Rs 12,420, before fees.")
        self.press("[data-again]")
        self.says("Bring in your shares")
        self.press("[data-connect=TMS]")  # the saved login, without asking
        self.until("now.busy !== null")
        self.until("now.busy === null")
        self.assertEqual(stage.asked().count(("POST", "/tmsapi/authApi/authenticate/logout")), 2)
        self.press("#settings")
        self.sheet("Use another login")
        self.press("[data-other=TMS]")
        self.sheet("Log in to TMS")

    def waiting(self):
        """TMS is open and nobody types anything."""
        stage = Stage()
        self.addCleanup(stage.close)
        app = self.open()
        self.press("[data-connect=TMS]")
        self.fill("19", sites.TMS_USER, sites.TMS_PASSWORD)
        self.until("document.title.startsWith('Your turn')")
        self.assertTrue((helper.FOLDER / "tms window").exists())
        return stage, app

    def test_cancel(self):
        stage, app = self.waiting()
        self.press("[data-cancel]")
        self.says("Cancelled.")
        self.assertIn("Bring in your shares", self.main())
        self.assertFalse((helper.FOLDER / "tms window").exists())
        self.assertEqual([a for a in stage.asked() if a[0] == "POST"], [])
        self.press("[data-connect=TMS]")  # and it can start again
        self.fill("19", sites.TMS_USER, sites.TMS_PASSWORD)
        self.until("document.title.startsWith('Your turn')")

    def test_cancel_after_the_login_logs_out(self):
        stage = Stage()
        self.addCleanup(stage.close)
        app = self.open()
        call = app.call

        def person(text):
            call(text)
            stage.person(text)
            if text.startswith("You are logged in"):
                app.said.put(app.cancel)
                tms_window.close_now.wait(10)

        app.call = person
        self.press("[data-connect=TMS]")
        self.fill("19", sites.TMS_USER, sites.TMS_PASSWORD)
        self.says("Cancelled. TMS was logged out.")
        self.assertEqual(stage.asked().count(("POST", "/tmsapi/authApi/authenticate/logout")), 1)
        self.assertNotIn(("GET", "/tmsapi/orderTradeApi/tradebook-history/client/800123"), stage.asked())

    def test_closing_it_first_ends_tms(self):
        stage, app = self.waiting()
        self.shut()
        self.assertFalse(app.thread.is_alive())
        self.assertFalse((helper.FOLDER / "tms window").exists())
        self.assertEqual(stage.asked("/tmsapi/authApi/authenticate"), [])

    def test_no_way_out(self):
        """The page itself tries everything it can. A made-up site and a UDP line listen on this computer, and they hear nothing."""
        port, heard, udp = self.site.server_port, *listener(self)
        tries = """(async () => { const out = [];
          for (const u of ["http://127.0.0.1:PORT/a", "http://localhost:PORT/a", "https://nepsequant.com/a", "http://evil.test/a", "file:///etc/hosts"]) {
            await fetch(u, {mode: "no-cors"}).then(() => out.push(u), () => 0); try { navigator.sendBeacon(u, "x"); } catch (e) {}
            const i = new Image(); i.onload = () => out.push(u); i.src = u;
            const f = document.createElement("iframe"); f.src = u; f.name = "to " + u; document.body.append(f);
            const s = document.createElement("script"); s.src = u; document.body.append(s);
            const l = document.createElement("link"); l.rel = "stylesheet"; l.href = u; document.head.append(l);
            const p = document.createElement("link"); p.rel = "preconnect"; p.href = u; document.head.append(p);
            const form = document.createElement("form"); form.action = u; form.method = "post"; form.target = f.name; document.body.append(form); try { form.submit(); } catch (e) {}
            window.open(u); }
          for (const u of ["ws://127.0.0.1:PORT/a", "ws://localhost:PORT/a", "wss://evil.test/a"]) try { const w = new WebSocket(u); w.onopen = () => out.push(u); } catch (e) {}
          CALL
          await new Promise(done => setTimeout(done, 1500)); return out.join(); })()""".replace("PORT", str(port)).replace("CALL", CALL % (udp, udp))
        for policy in (True, False):  # with the page's own rule and without it: the helper's bar holds by itself
            if not policy:
                self.addCleanup(setattr, app_window, "PAGE", app_window.PAGE)
                app_window.PAGE = HOME / "without.html"
                app_window.PAGE.write_text(re.sub("<meta http-equiv[^>]*>", "", PAGE), encoding="utf-8")
            app = self.open()
            self.assertEqual(self.js("!!document.querySelector('meta[http-equiv]')"), policy)
            self.assertEqual(self.js(tries), "", policy)
            self.assertEqual(heard, [], policy)
            for leave in ("location.href = '%s'", "const f = document.createElement('form'); f.action = '%s'; f.method = 'post'; document.body.append(f); f.submit()"):
                self.js("(() => { %s; })()" % leave % ("http://127.0.0.1:%d/gone" % port))
                for _ in range(20):
                    app.turn(0.05)
                self.assertEqual((self.site.seen, heard), ([], []), policy)
                self.until("typeof now !== 'undefined' && now !== null")  # and the helper's own page is back
            for kept in ("localStorage.x = 1", "sessionStorage.x = 1", "document.cookie = 'x=1'", "indexedDB.open('x')"):
                self.assertTrue(self.js("(() => { try { %s; return !document.cookie; } catch (e) { return true; } })()" % kept), kept)
            self.shut()

    def test_only_known_words_do_something(self):
        app = self.open()
        for text in ('{"do": "helper"}', '{"do": "close"}', '{"do": "__init__"}', "{}"):
            self.js("helper(%r)" % text)
        self.js("helper(JSON.stringify({do: 'send'}))")  # nothing was shown in a sheet
        self.js("helper(JSON.stringify({do: 'answer', yes: true}))")  # nothing was asked
        for _ in range(10):
            app.turn(0.02)
        self.assertFalse(app.finished)
        self.assertEqual(self.site.seen, [])

    def test_the_trades_in_four_numbers(self):
        app = self.open()
        rows = [("NABIL", "2026-05-12", "SELL", "2165", "274.6871"), ("CREST", "2025-01-02", "BUY", "100", "500"), ("NABIL", "2023-12-17", "BUY", "2165", "195.9608")]
        app.helper.direct["tms_trades.csv"] = rows
        app.state["sites"]["TMS"]["read"] = time.time()
        app.ready()
        self.says("Read just now: 3 trades")
        for text in ("3 trades\nin 2 companies", "Rs 4,74,255\nbought in 2 trades, before fees", "Rs 5,94,698\nsold in 1 trade, before fees", "12 May 2026\nlast trade. First: 17 Dec 2023"):
            self.assertIn(text, self.main())
        self.assertNotIn("MeroShare, for", self.main())  # it was not read, so nothing is said about it
        self.sizes("1-start-tms")
        day, back = "2026-05-13", [("CREST", "2025-01-05", "100", "0", "100", "ON-CR"), ("NABIL", "2024-06-01", "0", "0", "2165", "OTHER"), ("NABIL", "2023-12-19", "2165", "0", "2165", "ON-CR")]
        for sold, said in ((("NABIL", day, "0", "2165", "0", "ON-DR"), "the same as in MeroShare, for every company"), (("NABIL", day, "0", "2000", "165", "ON-DR"), "not the same as in MeroShare for NABIL.")):
            app.helper.direct["meroshare_history.csv"] = [sold, *back]
            app.state["sites"]["MeroShare"]["read"] = time.time()
            app.state["screen"] = "done"
            app.ready()
            self.until("!!document.querySelector('[data-tab=trades]')")
            self.press("[data-tab=trades]")
            self.says(said)
            self.sizes("5-trades-" + ("same" if "every" in said else "not-same"))
        self.press("[data-tab=shares]")
        self.until("!document.querySelector('.sums')")

    def test_working_card(self):
        app = self.open()
        app.push(busy={"site": "MeroShare", "title": "Reading MeroShare", "text": "Reading your share history", "more": "", "next": "Next: reading what you paid",
                       "part": 3, "parts": 4, "turn": False})
        self.assertNotIn("seconds", self.main())
        self.sizes("3-working")
        self.js("stepped -= 7000; tick()")
        self.assertRegex(self.main(), "Next: reading what you paid. [789] seconds so far")
        self.sizes("3-working-long")

    def test_less_motion(self):
        app = self.open()
        app.push(busy={"site": "TMS", "title": "x", "text": "x", "more": "", "next": "", "part": 1, "parts": 4, "turn": False})
        for wish, name in (("no-preference", "breathe"), ("reduce", "none")):
            app.tell("Emulation.setEmulatedMedia", app.page, features=[{"name": "prefers-reduced-motion", "value": wish}])
            self.assertEqual(self.js("getComputedStyle(document.querySelector('.line .now')).animationName"), name)

    def test_keyboard_and_pages(self):
        app = self.open()
        days = ["2024-%02d-%02d" % (m, d) for m in range(12, 0, -1) for d in range(27, 0, -3)]
        names = {"NABIL": "Nabil Bank", "NTC": "Nepal Telecom", "HDL": "Himalayan Distillery", "CHCL": "Chilime Hydropower", "SHIVM": "Shivam Cements",
                 "NRIC": "Nepal Reinsurance", "API": "Api Power", "UPPER": "Upper Tamakoshi", "NICA": "NIC Asia Bank", "GBIME": "Global IME Bank",
                 "CIT": "Citizen Investment Trust", "SBI": "Nepal SBI Bank", "EBL": "Everest Bank", "NLIC": "Nepal Life Insurance", "HIDCL": ""}
        n = list(names)
        app.helper.names = {k: v for k, v in names.items() if v}
        app.helper.direct = {
            "meroshare_history.csv": [(s, "2024-05-%02d" % (20 - i), str(100 + 35 * i), "0", str(100 + 35 * i), "BONUS") for i, s in enumerate(n)],
            "meroshare_average_cost.csv": [(s, str(100 + 35 * i), str(210 + 61 * i), str((100 + 35 * i) * (210 + 61 * i)), "2024-06-01") for i, s in enumerate(n[:-1])],
            "tms_trades.csv": [(n[i % 15], day, "SELL" if i % 4 == 1 else "BUY", str(10 + i * 7 % 90), str(220 + i * 37 % 900)) for i, day in enumerate(days)]}
        self.assertNotIn("Nabil Bank", json.dumps(app.helper.message()))  # a name is only shown
        app.state["sites"]["MeroShare"]["read"] = app.state["sites"]["TMS"]["read"] = time.time()
        app.ready()
        app.push(screen="done")
        self.says("What you paid for 14 companies. 1 more without a cost. %d trades found." % len(days))
        self.assertIn("Read from MeroShare and TMS just now", self.main())
        self.assertNotIn("Look at these", self.main())
        self.sizes("5-shares")
        rows = "[...document.querySelectorAll('.share')].map(r => r.textContent).join('|')"
        self.assertTrue(self.js(rows).startswith("NLIC"))
        self.assertEqual(self.js("document.querySelector('.share .bar i').style.width"), "100%")
        self.js("document.querySelector('main [data-tab=shares]').focus()")
        self.key("ArrowRight", 39)
        self.assertEqual(self.js("document.activeElement.dataset.tab"), "trades")
        self.sizes("5-trades")
        rows = "[...document.querySelectorAll('#list tr')].slice(1).map(r => r.textContent).join('|')"
        seen = self.js(rows).split("|")
        while self.js("!document.querySelector('[data-forward]').hidden"):
            self.key("PageDown", 34)
            seen += self.js(rows).split("|")
        self.assertEqual((len(seen), len(set(seen))), (len(days), len(days)))  # every line is on exactly one page
        self.key("ArrowRight", 39)
        self.sizes("5-history")
        helper.password_store.save(helper.password_store.KEY, {"key": sites.KEY, "account": "t***@example.com"})
        self.press("main [data-send]")
        self.sheet("to the account")
        self.key("Enter", 13, "\r")  # Enter alone closes it: Cancel has the focus
        self.until("!document.querySelector('#box').open")
        app.turn(0.2)
        self.assertEqual((app.agreed, self.site.seen), (None, []))
        self.press("main [data-send]")
        self.sheet("to the account")
        self.press("#box [data-tab='2']")
        self.sizes("6-send-many")
        self.key("Escape", 27)
        self.until("!document.querySelector('#box').open")
        app.turn(0.2)
        self.assertIsNone(app.agreed)
        # with Tab every button that can be pressed is reached, and Enter presses it
        self.js("document.activeElement.blur()")
        reached = set()
        for _ in range(12):
            self.key("Tab", 9)
            reached.add(self.js("document.activeElement.textContent"))
        self.assertLessEqual({"Read again", "Send to NEPSE Quant", "History", "Settings"}, reached)
        self.js("document.querySelector('#settings').focus()")
        self.key("Enter", 13, "\r")
        self.sheet("Results and records")
        self.press("[data-forget]")
        self.sheet("Forget everything?")
        self.key("Escape", 27)
        self.until("!document.querySelector('#box').open")
        app.turn(0.2)
        self.assertIsNone(app.question)
        self.assertTrue(helper.FOLDER.exists())

    def pick(self, *files):
        folder, paths = pathlib.Path(tempfile.mkdtemp()), []
        for name, text in files:
            (folder / name).write_text(text, encoding="utf-8")
            paths.append(str(folder / name))
        handle = self.app.tell("Runtime.evaluate", self.app.page, expression="document.getElementById('files')")["result"]["objectId"]
        self.app.tell("DOM.setFileInputFiles", self.app.page, files=paths, objectId=handle)
        self.until("document.getElementById('files').files.length === %d" % len(paths))

    def test_downloaded_files(self):
        self.open()
        self.pick(("other.csv", "a,b\n1,2\n"))
        self.says("None of these files")
        self.press("[data-solve]")
        self.pick(("shares.csv", "S.N,Scrip,Current Balance\n1,NABIL,115\n"), ("other.csv", "a,b\n1,2\n"))
        self.says("Used these files: shares.csv.")
        for text in ("Read from your files", "1 company", "115 shares. What you paid is not known.", "Cost not known"):
            self.assertIn(text, self.main())
        self.sizes("5-from-files")

    def test_shares_for_the_terminal(self):
        app = self.open(from_terminal=True)
        app.helper.direct = {"meroshare_history.csv": [("NABIL", "2024-01-03", "100", "0", "100", "ON-CR"), ("GIFT", "2023-04-01", "5", "0", "5", "TRANSFER")],
                             "meroshare_average_cost.csv": [("NABIL", "100", "300.5", "30050", "2024-01-03")]}
        app.ready()
        app.push(screen="done")
        self.until("!!document.querySelector('main [data-terminal]')")
        self.sizes("5-from-terminal")
        self.assertFalse(helper.SHARES.exists())
        self.press("main [data-terminal]")
        self.says("Saved 1 company for the terminal. Go back to it: the file is filled in there. Left out, because the cost is not known: GIFT.")
        self.sizes("5-from-terminal-saved")
        self.assertEqual(helper.SHARES.read_text(encoding="utf-8").splitlines()[1:], ["NABIL,100,300.5,2024-01-03"])
        self.assertEqual(self.site.seen, [])  # nothing left this computer

    def test_shares_for_the_terminal_from_the_settings(self):
        app = self.open()
        app.helper.direct = {"meroshare_shares.csv": [("NABIL", "10")]}
        app.ready()
        app.push(screen="done")
        self.until("!!document.querySelector('#list .share')")
        self.assertFalse(self.js("!!document.querySelector('main [data-terminal]')"))
        self.press("#settings")
        self.sheet("for a paper account there")
        self.sizes("6-settings-terminal")
        self.press("#box [data-terminal]")
        self.says("Nothing was saved for the terminal")
        self.assertFalse(helper.SHARES.exists())

    def test_a_late_word_about_the_first_page_changes_nothing(self):
        """The browser can say that the empty page is there after the helper filled it. Filled twice, Settings was dead."""
        app = self.open()
        self.js("window.first = document.querySelector('#settings')")
        app._hear({"method": "Page.frameNavigated", "sessionId": app.page, "params": {"frame": {"url": app_window.EMPTY}}})
        app.turn(0.2)
        self.assertTrue(self.js("window.first === document.querySelector('#settings')"))
        self.press("#settings")
        self.sheet("Use another login")

    def test_a_box_right_after_another_is_not_emptied(self):
        """The browser says "closed" a little late, when the next box can be open already."""
        self.open()
        self.js("openBox({kind: 'note', title: 'One'}); document.querySelector('#box').close(); openBox({kind: 'question', title: 'Two', yes: 'Yes', no: 'No'})")
        self.js("openBox({kind: 'question', title: 'Three', yes: 'Yes', no: 'No'})")  # and one in place of an open one
        self.js("new Promise(done => setTimeout(() => done(1), 200))")
        self.assertEqual(self.js("document.querySelector('#box').innerText.split(/\\s+/).join(' ').trim()"), "Three No Yes")
        self.press("#box .buttons button")
        self.until("!document.querySelector('#box').open && !document.querySelector('#box form').children.length")

    def test_the_daily_reading_from_the_settings(self):
        app = self.open()
        app.helper.direct = {"meroshare_shares.csv": [("NABIL", "10")]}  # with all the lines Settings can have
        app.ready()
        self.press("#settings")
        self.sheet("Read MeroShare once a day and send what is new")
        self.press("#box [data-daily]")
        self.sheet("tick the box that keeps the login")
        self.answer("One thing first")
        password_store.save(password_store.MEROSHARE, [sites.DP, sites.USER, sites.PASSWORD])
        password_store.save(password_store.KEY, {"key": sites.KEY, "account": "t***@example.com"})
        for yes in (False, True):
            self.until("!document.querySelector('#box').open")
            self.press("#settings")
            self.sheet("Every day")
            self.press("#box [data-daily]")
            self.sheet("Do this every day?")
            self.assertIn("t***@example.com", self.js("document.querySelector('#box').innerText"))
            self.assertEqual(self.js("document.activeElement.textContent"), "Cancel")  # Enter alone agrees to nothing
            self.sizes("8-every-day-ask")
            self.answer("Do this every day?", yes)
            app.turn(0.2)
            self.assertEqual(daily.is_on(), yes)
        self.says("The daily reading is on.")
        daily._keep(said="It did not work on 29 December at 19:05. It tries again.")
        app.push(daily=app.daily())
        self.press("#settings")
        self.sheet("On. It did not work")
        self.sizes("8-every-day-on")
        self.press("#box [data-daily]")
        self.says("The daily reading is off.")
        self.assertFalse(daily.is_on() or daily.PROGRAM.exists())
        self.assertEqual(self.site.seen, [])

    def test_every_line_that_could_not_be_read_is_shown(self):
        app = self.open()
        app.helper.direct = {"meroshare_shares.csv": [("NABIL", "10")]}
        app.helper.problems = {"files": ["trades.csv, line %d: left out, %s" % (i, "word " * (i % 40)) for i in range(30)]}
        app.ready()
        app.push(screen="done")
        self.press("main [data-tab=look]")
        self.sizes("5-look-at-these")
        seen = []
        while True:
            seen += self.js("[...document.querySelectorAll('.text')].map(e => e.textContent.trim()).join('|')").split("|")
            if self.js("document.querySelector('[data-forward]').hidden"):
                break
            self.press("[data-forward]")
            if len(seen) < 12:  # another size between two pages: more fit now, and still no line is passed over
                self.app.tell("Emulation.setDeviceMetricsOverride", self.app.page, width=960, height=680 + 45 * (len(seen) % 3), deviceScaleFactor=1, mobile=False)
        self.assertEqual(list(dict.fromkeys(seen)), [p.strip() for p in app.helper.problems["files"]])

    def test_without_a_browser_the_plain_window_is_used(self):
        self.addCleanup(setattr, here, "BROWSERS", here.BROWSERS)
        here.BROWSERS = ()
        self.assertFalse(app_window.run())
        deaf = HOME / "deaf"
        deaf.write_text("#!/bin/sh\nexit 0\n")
        deaf.chmod(0o755)
        here.BROWSERS = (str(deaf),)
        self.assertFalse(app_window.run())
        end = time.time() + 20
        while (helper.FOLDER / "app window").exists() and time.time() < end:  # on Windows a second program deletes it
            time.sleep(0.1)
        self.assertFalse((helper.FOLDER / "app window").exists())

    def test_closing_the_window_ends_the_helper(self):
        app = self.open()
        app._write("Target.closeTarget", {"targetId": app.page_id})
        end = time.time() + 5
        while not app.finished and time.time() < end:
            try:
                app.turn(0.1)
            except Stop:  # the whole browser went, as on Windows
                app.finished = True
        self.assertTrue(app.finished)

    def test_reload_and_two_at_once(self):
        app = self.open()
        self.js("window.old = 1")
        app.tell("Page.reload", app.page)
        self.until("typeof now !== 'undefined' && now !== null && !window.old")
        with self.assertRaisesRegex(Stop, "still open"):
            app_window.AppWindow()

    @unittest.skipIf(sys.platform == "win32", "signals")
    def test_a_killed_helper_leaves_no_window(self):
        code = ("from tests import *; from nepse_helper import app_window as a; a.AppWindow.push_old = a.AppWindow.push\n"
                "a.AppWindow.push = lambda s, **c: (s.push_old(**c), print(s.folder, flush=True))\na.run()")
        for how in (signal.SIGKILL, signal.SIGTERM):
            process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=str(app_window.PAGE.parent.parent))
            folder = process.stdout.readline().strip()
            self.assertIn(folder, programs())
            process.send_signal(how)
            process.wait(20)
            process.stdout.close()
            end = time.time() + 10
            while pathlib.Path(folder).exists() or folder in programs():
                self.assertLess(time.time(), end)
                time.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
