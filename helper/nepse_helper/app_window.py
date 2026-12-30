"""The helper's own window: one page of this program (window.html) in a Chrome or Edge window.

The page has no way out at all: no website, no address on this computer, no
storage. It only tells this file which button was pressed and shows what this
file gives it, over the same kind of private line as the TMS window. What the
person types there comes over that line and is written nowhere.
It decides nothing: see helper.py."""

import json
import re
import signal
import threading
import time
from pathlib import Path

from . import VERSION, Stop, browser, daily, gate, password_store, tms_window
from .helper import CONNECT, FOLDER, LEFT_BEFORE, SHARES, TMS_ADVICE, Helper
from .system import here

PAGE = Path(__file__).parent / "window.html"
EMPTY = "data:text/html,<title>NEPSE Quant helper</title><meta name='color-scheme' content='light dark'>"
NO_WAY_OUT = ["--proxy-server=http://nepse-helper.invalid:1", "--proxy-bypass-list=<-loopback>", "--host-resolver-rules=MAP * ~NOTFOUND"]
SIZE = ["--window-size=960,708"]
KEEP = "Keep it in my " + {"Mac": "Keychain"}.get(here.COMPUTER, "Windows Credential Manager")
FORMS = {
    "MeroShare": {"title": "Log in to MeroShare", "text": "This goes to MeroShare only.",
                  "fields": ["DP number, for example 13700", "User name", "Password"], "keep": KEEP},
    "TMS": {"title": "Log in to TMS", "text": "A TMS window opens and this is filled in there. You type the captcha and press Login yourself.",
            "fields": ["Broker number, for example 19", "Client code or user name", "Password"], "keep": KEEP, "advice": TMS_ADVICE},
    "NEPSE Quant": {"title": "Connect to NEPSE Quant", "text": CONNECT,
                    "fields": ["Code from the website", "Your own email address on NEPSE Quant"], "keep": ""},
}
STORED = {"MeroShare": password_store.MEROSHARE, "TMS": password_store.TMS}
TITLES = {"meroshare_history.csv": "History", "meroshare_average_cost.csv": "Average cost", "meroshare_shares.csv": "Shares", "tms_trades.csv": "Trades"}
TEXTS = {"Scrip", "Scrip Name", "Symbol", "Transaction Date", "Trade Date", "Last Modification Date", "History Description", "Buy/Sell"}  # the others are numbers
FAILED = {"MeroShare": "MeroShare was not read", "TMS": "TMS was not read", "NEPSE Quant": "It was not sent", "connecting": "Not connected",
          "files": "The files were not read", "daily": "The daily reading was not turned on", "terminal": "Nothing was saved for the terminal"}
# What each step is called: (part of the progress line, what happens now, what comes next).
STEPS = {
    "Finding your DP": (1, "Finding your DP", "Next: logging in"),
    "Logging in to MeroShare": (2, "Logging in", "Next: reading your share history"),
    "Reading your share history": (3, "Reading your share history", "Next: reading what you paid"),
    "Reading your average costs": (4, "Reading what you paid", ""),
    "Opening the TMS window": (1, "Opening the TMS window", "Next: filling in your login"),
    "Loading the login page": (1, "Waiting for the login page", "Next: filling in your login"),
    "Waiting for you to log in": (2, "Waiting for you to log in", "Next: reading your trades, then logging out for you"),
    "Reading your past trades": (3, "Reading your past trades", "Next: logging out for you"),
    "Logging out and closing the TMS window": (4, "Logging out and closing the TMS window", ""),
}


def explain(text):
    """A message for the person as (what happened, what to do, details). Codes and file names are details."""
    details = []
    text = text.replace("and use 'Use downloaded files'", "and choose it under Settings")
    text, _, listed = text.partition(" The addresses that the TMS page used are listed")
    if listed:
        details.append("The addresses that the TMS page used are listed" + listed)
    codes = re.findall(r" \((?:code )?-?([0-9]+)\)", text)
    if codes:
        details.append("The answer had the code " + ", ".join(codes) + ".")
        text = re.sub(r" \((?:code )?-?[0-9]+\)", "", text)
    what, _, advice = text.partition(". ")
    return what.rstrip(".") + ".", advice, "\n".join(details)


class AppWindow(browser.Line):
    GONE = "The helper's window was closed."

    def __init__(self, from_terminal=False):
        super().__init__(FOLDER / "app window")
        browser.leftovers(self.folder, "window")
        self.helper, self.finished, self.asked_to_end = Helper(), False, False
        self.agreed, self.thread, self.question, self.cancelled = None, None, None, False
        self.came, self.started = None, False  # which empty page is there, and whether the helper's page may go in
        self.state = {
            "version": VERSION, "folder": FOLDER.name, "files_app": here.FILES, "screen": "start", "busy": None, "problem": None,
            "note": LEFT_BEFORE if self.helper.left_before else "", "stays": self.helper.last_sending() or "Everything stays on this computer",
            "daily": self.daily(), "from_terminal": from_terminal, "sites": {site: {"read": None} for site in STORED}, "files": False}
        self.again = None  # what "Try again" does
        daily.refresh()

    @staticmethod
    def daily():
        """The line about the daily reading under Settings."""
        kept = daily.plan()
        return {"on": kept.get("on") is True, "text": ("On. " if kept.get("on") is True else "") + (kept.get("said") or ("It begins within an hour." if kept.get("on") is True else ""))}

    # ---- the window ----

    def start(self):
        self.open([*NO_WAY_OUT, *browser.SETTINGS, *SIZE], "--app=" + EMPTY)
        self.tell("Fetch.enable", patterns=[{"urlPattern": "*"}])
        self.page_id = self.first_page()
        self.page = self.tell("Target.attachToTarget", targetId=self.page_id, flatten=True)["sessionId"]
        self.tell("Page.enable", self.page)
        self.tell("Runtime.enable", self.page)
        self.tell("Runtime.addBinding", self.page, name="helper")
        # The browser may still be bringing its first empty page, and that would push out what is in the window by then.
        # So the helper asks for one of its own and waits for exactly that one.
        own = self.tell("Page.navigate", self.page, url=EMPTY).get("loaderId")
        self.listen(self.TIME, lambda: self.came == own)
        if not own or self.came != own:
            raise Stop(self.SLOW)
        self.started = True
        self._fill()

    def _fill(self):
        """Put the helper's page in the empty one. Not a second time in the same: its script runs only once there, and
        the buttons of the second would do nothing."""
        there = self.tell("Runtime.evaluate", self.page, expression="typeof openBox").get("result", {}).get("value")
        if there == "function":
            return
        self.tell("Page.setDocumentContent", self.page, frameId=self.page_id, html=PAGE.read_text(encoding="utf-8"))

    def _meanwhile(self):
        if self.asked_to_end:
            self.finished = True

    def _hear(self, message):
        what, details = message.get("method"), message.get("params", {})
        if what == "Fetch.requestPaused":  # nothing leaves this window
            self._write("Fetch.failRequest", {"requestId": details["requestId"], "errorReason": "BlockedByClient"})
        elif what == "Runtime.bindingCalled" and details["name"] == "helper":
            self.todo.append(lambda: self.pressed(json.loads(details["payload"])))
        elif what == "Page.frameNavigated" and message.get("sessionId") == self.page:  # for example after "reload"
            self.agreed = self.question = None  # an open sheet is gone, and with it what could be agreed to in it
            self.came = details["frame"].get("loaderId")
            if not self.started:
                return
            if details["frame"]["url"].startswith("data:"):
                self.todo.append(self._fill)
            else:
                self._write("Page.navigate", {"url": EMPTY}, self.page)
        elif what == "Target.detachedFromTarget" and details.get("sessionId") == self.page:
            self.finished = True

    def loop(self):
        while not self.finished:
            self.turn(1)

    def turn(self, seconds):
        """Wait at most so long for the page or the work beside it, and do what they want."""
        message = self._next(time.time() + seconds)
        if message:
            self._hear(message)
        while self.todo and not self.finished:
            self.todo.pop(0)()

    def close(self):
        """Close the helper. An open TMS window is logged out, closed and deleted first."""
        tms_window.close_now.set()
        if self.browser:
            self.end()
        for _ in range(120):
            if not self.thread or not self.thread.is_alive():
                break
            tms_window.close_now.set()  # again: a TMS window that was only just starting began with "not closed"
            self.thread.join(0.5)

    def push(self, **change):
        """Show the present state in the page."""
        self.state.update(change)
        self._write("Runtime.evaluate", {"expression": "show(%s)" % json.dumps(self.state)}, self.page)

    def push_data(self):
        """What was read. It goes to the page only when it changed."""
        self._write("Runtime.evaluate", {"expression": "load(%s)" % json.dumps(self.helper.view())}, self.page)

    def open_box(self, **box):
        self._write("Runtime.evaluate", {"expression": "openBox(%s)" % json.dumps(box)}, self.page)

    def ask(self, title, text, yes, then, no="Cancel", careful=False, advice="", more=""):
        self.question = then
        self.open_box(kind="question", title=title, text=text, yes=yes, no=no, careful=careful, advice=advice, more=more)

    # ---- work beside the window ----

    def work(self, name, title, text, job, done, failed=None):
        """name: the site, "files" and so on. failed(stop) is called instead of showing the problem,
        for an unknown error too."""
        wrong = failed or (lambda stop: self.failed(name, stop))

        def run():
            try:
                value, then = job(), done
            except Stop as stop:
                value, then = stop, wrong
            except Exception as error:  # only the kind is shown: its text could hold something private
                value, then = Stop("The helper stopped because of an error it does not know. Close it and start it again. "
                                   "Kind of error: %s." % type(error).__name__), wrong

            def finish():
                self.state["busy"] = None
                then(value)

            self.said.put(finish)

        self.cancelled = False
        self.push(problem=None, note="", busy={"site": name if name in STORED else "other", "title": title, "text": text,
                                               "more": "", "next": "", "part": 0, "parts": 0, "turn": False})
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def failed(self, name, stop):
        """One card: what happened, what to do, one button."""
        if self.cancelled:
            text = str(stop)
            self.push(screen="start", note="Cancelled." + (" TMS was logged out." if "TMS was logged out" in text else
                      " TMS did not confirm the logout. The window and its cookies are deleted." if "did not confirm" in text else ""))
            return
        what, advice, details = explain(str(stop))
        self.again = None
        if name in STORED and not stop.wrong_login and not (name == "TMS" and stop.status):
            self.again = lambda: self.connect(name)
        elif name == "files":
            self.push(screen="start")
        self.push(problem={"title": FAILED[name], "what": what, "advice": advice, "details": details, "files": name == "files" or name == "TMS" and bool(stop.status),
                           "button": "Try again" if self.again else "Choose files" if name in ("files", "TMS") else "Back"})

    def step(self, text):
        """From the working thread: the next step begins now."""
        part, words, after = STEPS[text]

        def begin():
            if self.state["busy"]:
                self.state["busy"].update(part=part, parts=4, text=words, next=after, more="", turn=False,
                                          title="Reading " + self.state["busy"]["site"])
                self.push()

        self.said.put(begin)

    def call(self, text):
        """From the working thread: something the person has to do now. The next step says when it is done."""
        filled = text.startswith("Now type the captcha")
        what, _, more = text.partition(". ")

        def show():
            if self.state["busy"] and not text.startswith("You are logged in"):
                self.state["busy"].update(turn=True, title="Your turn", text="Type the captcha in the TMS window, then press Login." if filled else what.rstrip(".") + ".",
                                          more="Your user name and password are already filled in." if filled else more)
                self.push()
                if not filled:  # the person is looking at the TMS window and would miss it
                    self._write("Page.bringToFront", {}, self.page)

        self.said.put(show)

    # ---- the buttons ----

    def pressed(self, what):
        """The page says which button was pressed. Only these names do anything."""
        does = {"ready": self.ready, "connect": self.connect, "login": self.login, "files": self.files, "terminal": self.for_terminal, "daily": self.every_day,
                "opensend": self.open_send, "unsend": self.unsend, "pair": self.pair, "send": self.send, "forget": self.forget,
                "answer": self.answer, "go": self.go, "solve": self.solve, "folder": self.show_folder, "front": tms_window.show_now.set, "cancel": self.cancel}
        name = what.pop("do", None)
        if name in does and (name in ("ready", "answer", "front", "cancel", "unsend") or not self.state["busy"]):
            try:
                does[name](**what)
            except Stop as stop:
                self.failed(what.get("site") if what.get("site") in FAILED else name if name in ("terminal", "daily") else "NEPSE Quant", stop)

    @staticmethod
    def show_folder():
        here.show_folder(FOLDER)

    def ready(self):
        self.push_data()
        self.push()

    def answer(self, yes):
        then, self.question = self.question, None
        if then:
            then(yes)

    def go(self, screen):
        if screen in ("start", "done"):
            self.push(screen=screen, note="")

    def solve(self):
        again, self.again = self.again, None
        self.push(problem=None)
        if again:
            again()

    def cancel(self):
        """TMS only: it is logged out if somebody logged in, and its window closes."""
        if self.state["busy"] and self.state["busy"]["site"] == "TMS" and self.state["busy"]["part"]:
            self.cancelled = True
            self.state["busy"].update(turn=False, title="Closing TMS", text="Logging out if needed", more="", next="", part=0, parts=0)
            self.push()
            tms_window.close_now.set()

    def connect(self, site, other=False):
        saved = None if other else password_store.load(STORED[site])
        if saved:
            self.read(site, saved, True)
        else:
            self.open_box(kind="form", site=site, **FORMS[site])

    def login(self, site, values, keep):
        login = [v if name == "Password" else v.strip() for v, name in zip(values, FORMS[site]["fields"])]
        if len(login) != len(FORMS[site]["fields"]) or not all(login):
            return
        if site == "NEPSE Quant":
            self.work("connecting", "Connecting to NEPSE Quant", "Asking whose code this is", lambda: self.helper.pair(*login), self.paired,
                      lambda stop: (self.push(), self.pair(str(stop))))
        else:
            self.read(site, login, keep)

    def read(self, site, login, keep):
        def done(logged_out):
            self.state["sites"][site]["read"] = time.time()
            self.was_read("TMS did not confirm the logout. Its window and cookies were deleted." if logged_out is False else "",
                          "done" if all(s["read"] for s in self.state["sites"].values()) else "start")

        if site == "TMS":
            self.work(site, "Reading TMS", "Starting", lambda: self.helper.read_tms(*login, keep, self.call, self.step), done)
        else:
            self.work(site, "Reading MeroShare", "Starting", lambda: self.helper.read_meroshare(*login, keep, self.step), done)

    def was_read(self, note, screen):
        self.helper.save_test_result(self.helper.show())
        self.push_data()
        self._write("Page.bringToFront", {}, self.page)
        self.push(note=note, screen=screen)

    def files(self, count):
        """The files the person picked in the browser's own window. Only where they are is asked, and they are read from there."""
        paths = []
        for number in range(min(int(count), 100)):
            handle = self.tell("Runtime.evaluate", self.page, expression="document.getElementById('files').files[%d]" % number)
            paths.append(self.tell("DOM.getFileInfo", self.page, objectId=handle["result"]["objectId"])["path"])

        def done(used):
            self.state["files"] = bool(used)
            if used:
                self.was_read("Used these files: %s." % ", ".join(used), "done")
            else:
                self.failed("files", Stop("None of these files is a TMS or MeroShare file. Choose the files you downloaded there, just as they are."))

        if paths:
            self.work("files", "Reading your files", "Only the files you chose", lambda: self.helper.read_chosen(paths), done)

    def for_terminal(self):
        """Save the shares where the NEPSE Quant Terminal finds them. Nothing leaves this computer."""
        saved, without = self.helper.save_for_terminal()
        self.push(note="Saved %d compan%s for the terminal. %s%s" % (
            len(saved), "y" if len(saved) == 1 else "ies",
            "Go back to it: the file is filled in there." if self.state["from_terminal"] else 'The file is "%s", in the folder "%s".' % (SHARES.name, FOLDER.name),
            " Left out, because the cost is not known: %s." % ", ".join(without) if without else ""))

    def every_day(self, on):
        """Under Settings: turn the daily reading on, after a yes, or off at once."""
        def answered(yes):
            if yes:
                try:
                    daily.turn_on(self.helper)
                    self.push(daily=self.daily(), note="The daily reading is on. Look under Settings how it went, or to turn it off.")
                except Stop as stop:
                    self.failed("daily", stop)

        first = daily.missing(self.helper) if on else None
        if first:
            self.open_box(kind="note", title="One thing first", text=first)
        elif on:
            self.ask(daily.TITLE, daily.AGREE % self.helper.account(), "Turn it on", answered, careful=True, advice=daily.ADVICE)
        else:
            daily.turn_off(self.helper)
            self.push(daily=self.daily(), note="The daily reading is off.")

    # ---- sending. It is off until the person presses Send in the sheet, and off again after ----

    def open_send(self):
        """The sheet with exactly what would go. Nothing goes yet."""
        files, account = self.helper.outgoing(), self.helper.account()
        if not files:
            return
        self.agreed = self.helper.message()
        self.open_box(kind="send", careful=True, title="Send this to NEPSE Quant?", account=account, files=[
            {**f, "title": TITLES[f["name"]], "numbers": [i for i, c in enumerate(f["columns"]) if c not in TEXTS]} for f in files],
            text="This is all that is sent" + (", to the account %s." % account if account else ". First you connect the helper to your account."),
            after="Your NEPSE Quant key goes along, so that the site knows whose account it is. No name, no BOID, no client number and no password is sent.")

    def unsend(self):
        """The sheet was closed."""
        self.agreed = None
        if gate.sending_is_on:
            self.helper.switch_sending(False)

    def pair(self, wrong=""):
        self.open_box(kind="form", site="NEPSE Quant", wrong=wrong, **FORMS["NEPSE Quant"])

    def paired(self, answer):
        account, ticket = answer

        def answered(yes):
            if yes:
                self.work("connecting", "Connecting to NEPSE Quant", "Getting this helper's own key", lambda: self.helper.pair_yes(ticket),
                          lambda _: (self.push(), self.open_send()))
            else:
                self.helper.note("You said the account is not yours. Nothing was kept.")
                self.push(note="Not connected. Nothing was sent.")

        self.push()
        self.ask("Is this your own account?", "The code belongs to the account %s. What you send will go there." % account, "Yes, it is mine", answered, no="No", careful=True)

    def send(self):
        """The last press: Send in the sheet."""
        agreed, self.agreed = self.agreed, None
        if not agreed or not self.helper.account():
            return
        if agreed != self.helper.message():
            self.open_send()
            return
        lines = sum(len(f["rows"]) for f in self.helper.outgoing())
        began = time.strftime("%d %B at %H:%M").lstrip("0")
        words = "%d line%s" % (lines, "" if lines == 1 else "s")

        def ended(text):
            self.helper.switch_sending(False)
            self.helper.remember_sending(text)
            self.state["stays"] = text

        def sent(_):
            ended("Sent to NEPSE Quant on %s: %s" % (began, words))
            self.push()
            self.open_box(kind="sent", title="NEPSE Quant received it", text="%s arrived. If something in them does not fit what is saved there, "
                          "NEPSE Quant asks you on the website before it saves." % words.capitalize())

        def not_sent(stop):
            ended("Tried to send to NEPSE Quant on %s. It did not finish" % began)
            self.failed("NEPSE Quant", stop)

        self.helper.switch_sending(True)
        try:
            shown = self.helper.show()
            self.work("NEPSE Quant", "Sending to NEPSE Quant", words.capitalize(), lambda: self.helper.send(shown), sent, not_sent)
        except BaseException:
            self.helper.switch_sending(False)
            raise

    def forget(self):
        def finish(_):
            self.finished = True

        def answered(yes):
            if yes:
                left = self.helper.forget_everything(window_open=True)
                self.ask("Some things are left" if left else "Everything is forgotten", "Not deleted: " + "; ".join(left) if left else
                         "The helper closes now.", "Close", finish, no="")

        self.ask("Forget everything?", "This deletes the saved logins, the connection to NEPSE Quant, and the folder \"%s\" in your home folder with all records and "
                 "results. It cannot be undone." % FOLDER.name, "Forget everything", answered, careful=True)


def run(from_terminal=False):
    """Open the window and stay until it closes. False if this computer has no browser for it."""
    if not browser.installed():
        return False
    window = AppWindow(from_terminal)
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # for example when the starter's text window is closed
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: setattr(window, "asked_to_end", True))
    try:
        try:
            window.start()
        except Stop:
            return False
        try:
            window.loop()
        except Stop:
            pass  # the person closed the window
        return True
    finally:
        window.close()
        try:
            FOLDER.rmdir()  # only when it is empty: after "Forget everything"
        except OSError:
            pass
