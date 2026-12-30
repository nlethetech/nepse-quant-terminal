"""Every test runs with a throw-away home folder, a stand-in for the password
store, and a guard: a connection to anything but this computer ends the test."""

import os
import pathlib
import socket
import sys
import tempfile

HOME = pathlib.Path(tempfile.mkdtemp(prefix="nepse-helper-test-"))
REAL = os.environ.get("USERPROFILE")
os.environ["HOME"] = os.environ["USERPROFILE"] = str(HOME)


def _guard(event, details):
    if event == "socket.connect" and details[0].family in (socket.AF_INET, socket.AF_INET6) and details[1][0] != "127.0.0.1":
        raise RuntimeError("a test tried to leave this computer: %r" % (details[1],))
    if event == "socket.getaddrinfo" and details[0] not in ("127.0.0.1", "localhost", None):
        raise RuntimeError("a test looked up %r" % (details[0],))


sys.addaudithook(_guard)

from nepse_helper import browser  # noqa: E402

browser.SETTINGS += ["--headless=new", "--mute-audio"]  # before the others copy it: no test ever shows a browser window

from nepse_helper import helper, password_store, system_mac, system_windows  # noqa: E402

assert str(helper.FOLDER).startswith(str(HOME))
if sys.platform == "win32":  # the folders are settled above, and Chrome on Windows does not answer with a made-up home
    os.environ["USERPROFILE"] = REAL


class PretendStore:
    def __init__(self):
        self.kept = {}

    def save(self, name, secret):
        self.kept[name] = secret

    def load(self, name):
        return self.kept.get(name)

    def delete(self, name):
        self.kept.pop(name, None)


STORE = PretendStore()
SHOWN = []
helper.here.show_folder = SHOWN.append  # no test opens a Finder window
RAN = []  # what the computer was asked to start every hour, or to stop. No test really asks
system_mac._launchctl = system_windows._schtasks = lambda *words: RAN.append(words) or 0
password_store._store = lambda: STORE
