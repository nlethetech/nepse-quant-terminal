"""Everything that is special to Windows: Credential Manager, private files, starting the browser."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from . import Stop

SERVICE = "NEPSE Quant read-only helper"
BROWSERS = tuple(os.path.join(os.environ.get(place, "C:\\Program Files"), *program) for program in (
    ("Google", "Chrome", "Application", "chrome.exe"), ("Microsoft", "Edge", "Application", "msedge.exe"))
    for place in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"))

COMPUTER = "Windows"  # how the website lists this helper


class Credential(ctypes.Structure):
    """CREDENTIALW, as Windows describes it."""

    _fields_ = [
        ("Flags", ctypes.c_uint32), ("Type", ctypes.c_uint32), ("TargetName", ctypes.c_wchar_p),
        ("Comment", ctypes.c_wchar_p), ("LastWritten", ctypes.c_uint32 * 2), ("BlobSize", ctypes.c_uint32),
        ("Blob", ctypes.c_void_p), ("Persist", ctypes.c_uint32), ("AttributeCount", ctypes.c_uint32),
        ("Attributes", ctypes.c_void_p), ("TargetAlias", ctypes.c_wchar_p), ("UserName", ctypes.c_wchar_p)]


class Store:
    """The credential functions of Windows (advapi32)."""

    NOT_FOUND, GENERIC, THIS_COMPUTER = 1168, 1, 2

    def __init__(self, library=None, last_error=None):
        self.lib = library or ctypes.WinDLL("advapi32", use_last_error=True)
        self.last_error = last_error or ctypes.get_last_error

    def _failed(self):
        code = self.last_error()
        if code != self.NOT_FOUND:
            raise Stop("Windows Credential Manager did not allow this (code %d)." % code)

    def load(self, name):
        found = ctypes.POINTER(Credential)()
        if not self.lib.CredReadW(SERVICE + ": " + name, self.GENERIC, 0, ctypes.byref(found)):
            return self._failed()
        secret = ctypes.string_at(found.contents.Blob, found.contents.BlobSize)
        self.lib.CredFree(found)
        return secret

    def save(self, name, secret):
        blob = ctypes.create_string_buffer(secret, len(secret))
        entry = Credential(Type=self.GENERIC, TargetName=SERVICE + ": " + name, UserName=name, BlobSize=len(secret),
                           Blob=ctypes.cast(blob, ctypes.c_void_p), Persist=self.THIS_COMPUTER)
        if not self.lib.CredWriteW(ctypes.byref(entry), 0):
            raise Stop("Windows Credential Manager did not save it (code %d)." % self.last_error())

    def delete(self, name):
        if not self.lib.CredDeleteW(SERVICE + ": " + name, self.GENERIC, 0):
            self._failed()


# ---- private files ----

def _my_number(advapi, kernel):
    """This Windows user's own number (SID), as text."""
    token, size, text = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_wchar_p()
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    advapi.OpenProcessToken.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), 8, ctypes.byref(token)):  # 8: may ask
        raise OSError
    try:
        user = ctypes.create_string_buffer(256)
        if not advapi.GetTokenInformation(token, 1, user, len(user), ctypes.byref(size)):  # 1: the user
            raise OSError
        number = ctypes.cast(user, ctypes.POINTER(ctypes.c_void_p))[0]
        if not advapi.ConvertSidToStringSidW(ctypes.c_void_p(number), ctypes.byref(text)):
            raise OSError
        try:
            return text.value
        finally:
            kernel.LocalFree(text)
    finally:
        kernel.CloseHandle(token)


def private_folder(path, advapi=None, kernel=None):
    """Make a folder that only this computer user can open. What is made inside it later is the same."""
    if Path(path).is_dir():
        return
    Path(path).mkdir(parents=True)
    advapi, kernel = advapi or ctypes.WinDLL("advapi32"), kernel or ctypes.WinDLL("kernel32")
    rule = ctypes.c_void_p()
    try:
        # P: nothing from the folder above. A;OICI;FA: allow everything, also inside, to this user only
        text = "D:P(A;OICI;FA;;;%s)" % _my_number(advapi, kernel)
        if not advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(text, 1, ctypes.byref(rule), None):
            raise OSError
        if not advapi.SetFileSecurityW(str(path), 4, rule):  # 4: who may open it
            raise OSError
    except OSError:
        Path(path).rmdir()
        raise Stop("Windows did not let the helper make a private folder, so it stops.") from None
    finally:
        if rule:
            kernel.LocalFree(rule)


def browser_is_open(folder):
    """Does a browser still use this folder? Then Windows does not let its lock file be deleted."""
    try:
        (Path(folder) / "lockfile").unlink()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def tell(text, user32=None):
    """For when there is no window yet. The starter leaves no text window behind, so a small box shows it."""
    (user32 or ctypes.WinDLL("user32")).MessageBoxW(None, text, "NEPSE Quant helper", 0x10)


FILES = "Explorer"


JOB = "NEPSE Quant Helper, every day"
TASK = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><TimeTrigger><Repetition><Interval>PT1H</Interval></Repetition><StartBoundary>2024-01-01T00:10:00</StartBoundary></TimeTrigger></Triggers>
  <Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy><DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries><StartWhenAvailable>true</StartWhenAvailable><ExecutionTimeLimit>PT15M</ExecutionTimeLimit></Settings>
  <Actions Context="Author"><Exec><Command>%s</Command><Arguments>-B -m nepse_helper --every-day</Arguments><WorkingDirectory>%s</WorkingDirectory></Exec></Actions>
</Task>
"""


def _schtasks(*words):
    return subprocess.run([os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "schtasks.exe"), *words], stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode


def start_every_hour(program):
    """Ask Windows to start the daily reading every hour while the person is logged in. The reading itself decides whether today is done."""
    quiet = Path(sys.executable).with_name("pythonw.exe")  # the Python without a text window
    path = Path(program) / "task.xml"
    path.write_text(TASK % (escape(str(quiet if quiet.exists() else sys.executable)), escape(str(program))), encoding="utf-16")
    try:
        if _schtasks("/Create", "/F", "/TN", JOB, "/XML", str(path)):
            raise Stop("Windows did not let the helper start by itself. On a work or school computer its owner may have switched this off.")
    finally:
        path.unlink(missing_ok=True)


def stop_every_hour(inside=False):
    """It is no error if there was none."""
    _schtasks("/Delete", "/F", "/TN", JOB)


def show_folder(folder):
    subprocess.Popen([os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe"), str(folder)])


def prepare_window():
    """Sharp text on screens that Windows enlarges."""
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


# ---- the browser ----

# A second small Python waits until the helper has ended in any way, also by force, and then deletes the folder.
CLEANER = """import os, shutil, sys, time
while os.read(0, 1): pass
for i in range(60):
    shutil.rmtree(sys.argv[1], ignore_errors=True)
    if not os.path.exists(sys.argv[1]): break
    time.sleep(0.5)
"""


def start_cleaner(folder):
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    return subprocess.Popen([str(python), "-I", "-c", CLEANER, str(folder)], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class Browser:
    """The started browser, and the private line to it (two pipes without a name, not a network port).

    Windows gives the browser exactly these two pipe ends and no other handle of
    the helper. No other program can connect to them by a name or number. When
    the helper ends, the line breaks and the browser quits."""

    def __init__(self, program, folder, settings, environment):
        import msvcrt  # only on Windows, and this file is also read on a Mac by the tests
        self.cleaner = start_cleaner(folder)
        there_in, self.write_to = os.pipe()
        self.read_from, there_out = os.pipe()
        ends = [msvcrt.get_osfhandle(f) for f in (there_in, there_out)]
        for end in ends:
            os.set_handle_inheritable(end, True)
        try:
            self.process = subprocess.Popen(
                [program, "--remote-debugging-io-pipes=%d,%d" % tuple(ends), *settings], env=environment, close_fds=True,
                startupinfo=subprocess.STARTUPINFO(lpAttributeList={"handle_list": ends}),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            os.close(self.write_to)
            os.close(self.read_from)
            self.cleaner.stdin.close()
            raise Stop("Windows could not start the browser.") from None
        finally:
            os.close(there_in)
            os.close(there_out)

    def end(self):
        """End the browser at once. Its helpers end with it, and the cleaner deletes the folder."""
        self.process.kill()
        self.process.wait()
        self.cleaner.stdin.close()
        try:
            self.cleaner.wait(35)
        except subprocess.TimeoutExpired:
            self.cleaner.kill()
            self.cleaner.wait()
