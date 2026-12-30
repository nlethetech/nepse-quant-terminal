"""Everything that is special to a Mac: Keychain, private files, starting the browser."""

import ctypes
import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

from . import Stop

SERVICE = "NEPSE Quant read-only helper"
BROWSERS = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")

COMPUTER = "Mac"  # how the website lists this helper


class Store:
    """The Keychain functions of Apple's Security framework."""

    NOT_FOUND = -25300

    def __init__(self, library=None, keychain=None, service=SERVICE):
        self.lib = library or ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
        self.service = service
        self.keychain = keychain  # None is the person's normal Keychain

    @staticmethod
    def _ok(code):
        if code != 0:
            raise Stop("The Keychain did not allow this (code %d)." % code)

    def _label(self, name):
        service, account = self.service.encode(), name.encode()
        return ctypes.c_uint32(len(service)), service, ctypes.c_uint32(len(account)), account

    def _find(self, name):
        size, data, item = ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_void_p()
        code = self.lib.SecKeychainFindGenericPassword(
            self.keychain, *self._label(name), ctypes.byref(size), ctypes.byref(data), ctypes.byref(item))
        if code == self.NOT_FOUND:
            return None, None
        self._ok(code)
        secret = ctypes.string_at(data, size.value)
        self.lib.SecKeychainItemFreeContent(None, data)
        return secret, item

    def load(self, name):
        return self._find(name)[0]

    def save(self, name, secret):
        self.delete(name)
        self._ok(self.lib.SecKeychainAddGenericPassword(
            self.keychain, *self._label(name), ctypes.c_uint32(len(secret)), secret, None))

    def delete(self, name):
        item = self._find(name)[1]
        if item is not None:
            self._ok(self.lib.SecKeychainItemDelete(item))


def private_folder(path):
    """Make a folder that only this computer user can open."""
    Path(path).mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def browser_is_open(folder):
    """Does a browser still use this folder? It writes its process number there."""
    try:
        os.kill(int(os.readlink(Path(folder) / "SingletonLock").rsplit("-", 1)[1]), 0)
        return True
    except (OSError, ValueError, IndexError):
        return False


def tell(text):
    """For when there is no window yet. The starter's text window shows it."""
    print(text)


JOB = "com.nepsequant.helper.every-day"
JOBS = Path.home() / "Library" / "LaunchAgents"


def _launchctl(*words):
    return subprocess.run(["/bin/launchctl", *words], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode


def start_every_hour(program):
    """Ask macOS to start the daily reading every hour while the person is logged in. The reading itself decides whether today is done."""
    JOBS.mkdir(parents=True, exist_ok=True)
    path = JOBS / (JOB + ".plist")
    path.write_bytes(plistlib.dumps({
        "Label": JOB, "ProgramArguments": [sys.executable, "-B", "-m", "nepse_helper", "--every-day"], "WorkingDirectory": str(program),
        "StartInterval": 3600, "RunAtLoad": True, "ProcessType": "Background"}))
    _launchctl("bootout", "gui/%d/%s" % (os.getuid(), JOB))
    for wait in (0, 1, 3):  # an earlier one may still be ending
        time.sleep(wait)
        if not _launchctl("bootstrap", "gui/%d" % os.getuid(), str(path)):
            break
    else:
        path.unlink(missing_ok=True)
        raise Stop("macOS did not let the helper start by itself. Look in System Settings under General, Login Items.")


def stop_every_hour(inside=False):
    """inside: called by the daily reading itself, which macOS would end in the middle. Then only its file goes, and what is left does nothing."""
    path = JOBS / (JOB + ".plist")
    there = path.exists()
    path.unlink(missing_ok=True)
    if there and not inside:
        _launchctl("bootout", "gui/%d/%s" % (os.getuid(), JOB))


FILES = "Finder"


def show_folder(folder):
    subprocess.run(["/usr/bin/open", "-R", str(folder)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def prepare_window():
    """Nothing to do: a Mac scales the window by itself."""


class Browser:
    """The started browser, and the private line to it (two pipes, not a network port).

    The shell that starts the browser waits until the helper is gone in any way,
    also by force. It then ends the browser at once and deletes the folder."""

    def __init__(self, program, folder, settings, environment):
        import fcntl  # only on a Mac, and this file is also read on Windows by the tests
        there_in, self.write_to = os.pipe()
        self.read_from, there_out = os.pipe()
        waits, self.alive = os.pipe()  # nothing is ever written here: it only breaks when the helper is gone
        low = (there_in, there_out, waits)
        there_in, there_out, waits = (fcntl.fcntl(f, fcntl.F_DUPFD, 20) for f in low)  # the browser uses numbers 3 and 4
        self.process = subprocess.Popen(
            ["/bin/sh", "-c", 'set -m; "$0" "$@" 3<&{0} 4>&{1} & exec {0}<&- {1}>&-; read -r gone <&{2}; kill -9 %1; '
             'for i in 1 2 3 4 5 6 7 8 9; do rm -rf "$HELPER_FOLDER"; [ -e "$HELPER_FOLDER" ] || break; sleep 1; done'.format(there_in, there_out, waits), program, *settings],
            env={**environment, "HELPER_FOLDER": str(folder)}, pass_fds=(there_in, there_out, waits), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for f in (*low, there_in, there_out, waits):
            os.close(f)

    def end(self):
        """End the browser and everything it started, at once: the shell does the same as when the helper is gone."""
        os.close(self.alive)
        self.process.wait()
