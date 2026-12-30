"""What is special to Windows, with stand-ins for the Windows calls.

On a real Windows computer the last class runs too, without stand-ins."""

import ctypes
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

from nepse_helper import Stop, system_windows
from nepse_helper import __main__ as start
from nepse_helper.system import here

ROOT = pathlib.Path(__file__).parent.parent


class PretendWindows:
    """Stands in for advapi32 and kernel32."""

    def __init__(self, refuse=None):
        self.said, self.refuse, self.freed = [], refuse, 0
        self.OpenProcessToken = lambda process, access, token: self.refuse != "token"  # a plain function, so it can be given argtypes
        self.GetCurrentProcess = lambda: 1

    def GetTokenInformation(self, token, kind, user, size, needed):
        ctypes.cast(user, ctypes.POINTER(ctypes.c_void_p))[0] = 77
        return kind == 1

    def ConvertSidToStringSidW(self, number, text):
        assert number.value == 77
        text._obj.value = "S-1-5-21-1-2-3-1001"
        return 1

    def ConvertStringSecurityDescriptorToSecurityDescriptorW(self, text, version, rule, size):
        self.said.append(text)
        rule._obj.value = 55
        return 1

    def SetFileSecurityW(self, path, what, rule):
        self.said.append((path, what, rule.value))
        return self.refuse != "set"

    def LocalFree(self, what):
        self.freed += 1

    def CloseHandle(self, what):
        self.freed += 1


class WithStandIns(unittest.TestCase):
    def setUp(self):
        self.folder = pathlib.Path(tempfile.mkdtemp())

    def test_a_folder_only_for_this_person(self):
        windows, path = PretendWindows(), self.folder / "one" / "two"
        system_windows.private_folder(path, windows, windows)
        self.assertEqual(windows.said, ["D:P(A;OICI;FA;;;S-1-5-21-1-2-3-1001)", (str(path), 4, 55)])
        self.assertEqual(windows.freed, 3)
        self.assertTrue(path.is_dir())

    def test_no_private_folder_means_stop(self):
        for refuse in ("token", "set"):
            windows, path = PretendWindows(refuse), self.folder / refuse
            with self.assertRaisesRegex(Stop, "private folder"):
                system_windows.private_folder(path, windows, windows)
            self.assertFalse(path.exists())

    def test_the_browser_gets_two_pipe_ends_and_nothing_else(self):
        started, inheritable = [], []

        def popen(command, **details):
            started.append((command, details))
            return mock.Mock()

        info = lambda **details: types.SimpleNamespace(**details)
        with mock.patch.dict(sys.modules, {"msvcrt": types.SimpleNamespace(get_osfhandle=lambda f: 1000 + f)}), \
                mock.patch.object(os, "set_handle_inheritable", lambda h, yes: inheritable.append((h, yes)), create=True), \
                mock.patch.object(subprocess, "STARTUPINFO", info, create=True), \
                mock.patch.object(system_windows, "start_cleaner", lambda folder: mock.Mock()), \
                mock.patch.object(subprocess, "Popen", popen):
            browser = system_windows.Browser("chrome.exe", self.folder, ["--one", "about:blank"], {"A": "b"})
        command, details = started[0]
        ends = details["startupinfo"].lpAttributeList["handle_list"]
        self.assertEqual(inheritable, [(e, True) for e in ends])
        self.assertEqual(command, ["chrome.exe", "--remote-debugging-io-pipes=%d,%d" % tuple(ends), "--one", "about:blank"])
        self.assertTrue(details["close_fds"])
        self.assertNotIn("shell", details)
        self.assertEqual(len({*ends, 1000 + browser.write_to, 1000 + browser.read_from}), 4)  # the helper keeps its own two ends
        for end in ends:
            with self.assertRaises(OSError):
                os.fstat(end - 1000)  # the browser's ends are closed here, so the line breaks with the helper
        os.close(browser.write_to)
        os.close(browser.read_from)

    def test_the_cleaner_deletes_only_after_the_helper_ended(self):
        target = self.folder / "tms window"
        (target / "Default").mkdir(parents=True)
        cleaner = system_windows.start_cleaner(target)
        time.sleep(0.7)
        self.assertTrue(target.exists())
        cleaner.stdin.close()  # the system does this too when the helper is ended by force
        cleaner.wait(10)
        self.assertFalse(target.exists())

    def test_an_open_browser_is_noticed_by_its_lock_file(self):
        self.assertFalse(system_windows.browser_is_open(self.folder))
        (self.folder / "lockfile").write_text("")
        with mock.patch.object(pathlib.Path, "unlink", side_effect=PermissionError):
            self.assertTrue(system_windows.browser_is_open(self.folder))
        self.assertFalse(system_windows.browser_is_open(self.folder))

    def test_browser_places(self):
        names = [os.path.basename(b) for b in system_windows.BROWSERS]
        self.assertEqual(names, ["chrome.exe"] * 3 + ["msedge.exe"] * 3)

    def test_errors_at_the_start_are_shown_in_a_box(self):
        shown = []
        user32 = types.SimpleNamespace(MessageBoxW=lambda *details: shown.append(details))
        system_windows.tell("why", user32)
        self.assertEqual(shown, [(None, "why", "NEPSE Quant helper", 0x10)])
        for error, text in ((Stop("no private folder"), "no private folder"), (OSError("C:/private/name"), r"\(OSError\)"),
                            (ImportError("no tkinter"), "no tkinter")):
            told = []
            with mock.patch.dict(sys.modules, {"nepse_helper.window": types.SimpleNamespace(run=mock.Mock(side_effect=error))}), \
                    mock.patch("nepse_helper.app_window.run", lambda from_terminal: False), mock.patch.object(here, "tell", told.append):
                self.assertEqual(start.main(), 1)
            self.assertRegex(told[0], text)
            self.assertNotIn("private/name", told[0])
        told = []
        with mock.patch("nepse_helper.app_window.run", side_effect=Stop("A window of the helper is still open.")), mock.patch.object(here, "tell", told.append):
            self.assertEqual(start.main(), 1)
        self.assertIn("still open", told[0])

    @unittest.skipIf(sys.platform == "win32", "needs a Mac")
    def test_the_mac_starter(self):
        text = (ROOT / "Start the helper.command").read_text()
        for place in ("/Library/Frameworks/Python.framework/Versions/Current/bin/python3", "/usr/local/bin/python3", "/opt/homebrew/bin/python3"):
            text = text.replace(place, str(self.folder / "missing"))
        file, called = self.folder / "start.command", self.folder / "called"
        file.write_text(text)
        out = subprocess.run(["/bin/sh", str(file)], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertIn("python.org/downloads", out.stdout)
        self.assertLess(text.index('= /usr/bin/python3 ] && continue'), text.index("import sys, tkinter"))
        (self.folder / "python3").write_text('#!/bin/sh\necho "$@" >> "%s"\n' % called)
        (self.folder / "python3").chmod(0o700)
        subprocess.run(["/bin/sh", str(file)], env={"PATH": "%s:/usr/bin:/bin" % self.folder}, capture_output=True)
        self.assertIn("-B -m nepse_helper", called.read_text())

    def test_both_starters(self):
        bat = (ROOT / "Start the helper.bat").read_bytes()
        self.assertEqual(bat.count(b"\n"), bat.count(b"\r\n"))
        bat.decode("ascii")
        self.assertLess(bat.index(b"goto extract"), bat.index(b"py -3"))
        self.assertIn(b"Extract first", bat.split(b":extract")[1])
        self.assertIn(b"PYTHON_MANAGER_AUTOMATIC_INSTALL=false", bat)
        self.assertNotIn(b"\r", (ROOT / "Start the helper.command").read_bytes())


@unittest.skipUnless(sys.platform == "win32", "needs Windows")
class OnWindows(unittest.TestCase):
    """The real calls. The password store is tried with a name of its own, which is deleted again."""

    def test_folder(self):
        path = pathlib.Path(tempfile.mkdtemp()) / "private"
        system_windows.private_folder(path)
        (path / "file.txt").write_text("x")
        for what in (path, path / "file.txt"):
            rules = subprocess.run(["icacls", str(what)], capture_output=True, text=True).stdout
            self.assertEqual(rules.count(":("), 1, rules)
            self.assertIn(os.environ["USERNAME"].lower(), rules.lower())

    def test_password_store(self):
        with mock.patch.object(system_windows, "SERVICE", "NEPSE helper test"):
            store = system_windows.Store()
            self.assertIsNone(store.load("test"))
            store.save("test", "पासवर्ड".encode())
            self.assertEqual(store.load("test").decode(), "पासवर्ड")
            store.delete("test")
            self.assertIsNone(store.load("test"))


if __name__ == "__main__":
    unittest.main()
