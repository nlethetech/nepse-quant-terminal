"""Starts a Chrome or Edge window and talks with it over a private line.

Both windows of the helper use this: the TMS window (tms_window.py) and the
helper's own window (app_window.py). Each has its own folder, which knows
nothing of the person's own browser and is deleted when the window closes."""

import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path

from . import Stop
from .system import here

SETTINGS = ["--remote-debugging-pipe",  # the private line, by which this file holds back and reads the window's requests
            "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-background-networking",
            "--dns-prefetch-disable",
            "--use-mock-keychain"]  # the window does not touch the person's Keychain
# In the window's own settings: no offer to save a password or an address, and no video call lines (WebRTC) past the
# way out. Chrome obeys the last one only here, not as a word at the start.
PREFERENCES = {"credentials_enable_service": False, "profile": {"password_manager_enabled": False},
               "autofill": {"profile_enabled": False, "credit_card_enabled": False},
               "webrtc": {"ip_handling_policy": "disable_non_proxied_udp"}}
# Chrome 159 on a Mac gets stuck in its own start about once in some thousand starts and never says a word. It has
# opened nothing by then, so the helper ends it and starts it once more. Seconds for the first start and the second:
TIME_TO_START = (10, 20)


def installed():
    return next((b for b in here.BROWSERS if os.path.exists(b)), None)


def leftovers(folder, name="TMS window"):
    """Delete what an earlier window left, for example after a power cut. True if there was something."""
    folder = Path(folder)
    if not folder.exists():
        return False
    if here.browser_is_open(folder):
        raise Stop("A %s of the helper is still open. Close it first." % name)
    shutil.rmtree(folder, ignore_errors=True)
    return True


class Line:
    """One browser and the line to it. What it says is taken one message at a time."""

    GONE = "The window was closed."
    SLOW = "The window took too long to answer."
    NEXT_STEP = ""  # advice after a browser that does not listen
    TIME = 40

    def __init__(self, folder):
        self.folder, self.browser, self.said = Path(folder), None, queue.Queue()
        self.waiting, self.count, self.page, self.page_id = b"", 0, None, None
        self.todo = []  # what another thread wants done here

    def open(self, settings, address):
        """Start the browser. leftovers() comes first."""
        first, second = TIME_TO_START
        self._start(settings, address)
        if self._first_word(first):
            return
        gone, self.browser = self.end(), None
        self.said, self.waiting = queue.Queue(), b""
        if gone:
            self._start(settings, address)
        if not gone or not self._first_word(second):
            raise Stop(self._deaf())

    def _start(self, settings, address):
        here.private_folder(self.folder)
        (self.folder / "Default").mkdir()
        (self.folder / "Default" / "Preferences").write_text(json.dumps(PREFERENCES), encoding="utf-8")
        self.browser = here.Browser(installed(), self.folder, ["--user-data-dir=" + str(self.folder), *settings, address],
                                    {**os.environ, "BREAKPAD_DUMP_LOCATION": str(self.folder / "crash")})
        threading.Thread(target=self._listen, args=(self.browser, self.said), daemon=True).start()

    def _first_word(self, seconds):
        """Does the browser listen to the helper at all? Without that nothing is opened or filled in. False: it said nothing."""
        try:
            number = self._write("Browser.getVersion", {})
            message = self._next(time.time() + seconds)
            if message is None:
                return False
        except Stop:
            self._meanwhile()
            message = None
        if not message or message.get("id") != number:
            raise Stop(self._deaf())
        return True

    def _deaf(self):
        return ("The browser opened but did not listen to the helper, so the helper closed it. Nothing was filled "
                "in or sent. On a work or school computer its owner may have switched this off." + self.NEXT_STEP)

    def first_page(self):
        return next(t for t in self.tell("Target.getTargets")["targetInfos"] if t["type"] == "page")["targetId"]

    @staticmethod
    def _listen(browser, said):
        """Beside the rest: put what the browser says in line. An empty piece means that the browser is gone."""
        more = True
        while more:
            try:
                more = os.read(browser.read_from, 1 << 16)
            except OSError:
                more = b""
            said.put(more)
        os.close(browser.read_from)

    def _write(self, method, details, page=None):
        self.count += 1
        message = {"id": self.count, "method": method, "params": details}
        if page:
            message["sessionId"] = page
        data = json.dumps(message).encode() + b"\0"
        try:
            while data:
                data = data[os.write(self.browser.write_to, data):]
        except OSError:
            raise Stop(self.GONE) from None
        return self.count

    def _meanwhile(self):
        """Called again and again while waiting. It may raise Stop."""

    def _next(self, until):
        """The next message of the browser, or None when the time is over."""
        while b"\0" not in self.waiting:
            self._meanwhile()
            if time.time() >= until:
                return None
            try:
                more = self.said.get(timeout=min(0.1, max(0.001, until - time.time())))
            except queue.Empty:
                continue
            if callable(more):
                self.todo.append(more)
                return {}
            if not more:
                self.said.put(more)  # it stays gone
                raise Stop(self.GONE)
            self.waiting += more
        message, self.waiting = self.waiting.split(b"\0", 1)
        return json.loads(message)

    def _hear(self, message):
        """What the browser says by itself."""

    def listen(self, seconds, enough=lambda: False):
        """Answer the browser for so long, or until enough() is true."""
        until = time.time() + seconds
        while not enough():
            message = self._next(until)
            if message is None:
                return
            self._hear(message)

    def tell(self, method, page=None, **details):
        number, until = self._write(method, details, page), time.time() + self.TIME
        while True:
            message = self._next(until)
            if message is None:
                raise Stop(self.SLOW)
            if message.get("id") == number:
                return message.get("result", {})
            self._hear(message)

    def end(self):
        """End the browser and delete its folder. True if nothing is left. Its folder goes anyway, so the browser
        gets no time to tidy up."""
        os.close(self.browser.write_to)
        self.browser.end()
        for _ in range(50):
            shutil.rmtree(self.folder, ignore_errors=True)
            if not self.folder.exists():
                return True
            time.sleep(0.1)
        return False
