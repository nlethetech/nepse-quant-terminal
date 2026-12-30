"""Once a day, only if the person turned it on: read MeroShare and hand in what changed.

It has no window and never opens TMS. The computer starts it every hour (system_mac.py,
system_windows.py), and it ends at once if today is done already. It turns itself off
when MeroShare refuses the saved login, when the website ended the connection, or when
the helper is connected to another account than the one the person agreed to.

It runs from its own copy of this program, in FOLDER, so that the downloaded folder can be
moved or deleted. What the person agreed to, and how it went, is in FOLDER / "every day.json".
"""

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

from . import Stop, password_store
from .helper import FOLDER, Helper, write_private
from .system import here

PLAN, PROGRAM = FOLDER / "every day.json", FOLDER / "program"
CODE = Path(__file__).resolve().parent
MOST_TRIES = 3  # in one day, when a site or the internet does not answer
TITLE = "Do this every day?"
AGREE = ("Once a day, while this computer is on, the helper reads MeroShare by itself with the login you saved. If something changed there, it sends your share "
         "history and average costs to the account %s, without showing them to you first. NEPSE Quant adds only what is new.")
ADVICE = ("TMS is never opened for this. You can turn it off here at any time, or press Disconnect on the website. "
          "Your computer may tell you that Python was added to what runs in the background: that is this.")
FIRST = {
    "login": "Connect MeroShare first, and tick the box that keeps the login. Without it the helper cannot read MeroShare by itself.",
    "account": "Send your shares to NEPSE Quant once by hand first. That connects the helper to your account.",
}


def plan():
    """What was agreed to and how it went last. {} if it was never turned on."""
    try:
        kept = json.loads(PLAN.read_text(encoding="utf-8"))
        return kept if isinstance(kept, dict) else {}
    except (OSError, ValueError):
        return {}


def _keep(**change):
    kept = {**plan(), **change}
    PLAN.unlink(missing_ok=True)
    write_private(PLAN, json.dumps(kept))


def is_on():
    return plan().get("on") is True


def missing(helper):
    """What has to be done first, in words, or None."""
    if not password_store.load(password_store.MEROSHARE):
        return FIRST["login"]
    return None if helper.account() else FIRST["account"]


def _copy_program():
    if CODE.parent == PROGRAM:
        return
    shutil.rmtree(PROGRAM, ignore_errors=True)
    here.private_folder(FOLDER)
    here.private_folder(PROGRAM)
    shutil.copytree(CODE, PROGRAM / CODE.name, ignore=shutil.ignore_patterns("__pycache__"))


def turn_on(helper):
    """The person said yes to TITLE."""
    first = missing(helper)
    if first:
        raise Stop(first)
    _copy_program()
    _keep(on=True, account=helper.account(), day="", tries=0, sent="", said="")
    try:
        here.start_every_hour(PROGRAM)
    except Stop:
        turn_off(helper)
        raise
    helper.note("The daily reading was turned on by hand, for the account %s." % helper.account())


def turn_off(helper, why=""):
    """By hand, or by itself with the reason."""
    inside = CODE.parent == PROGRAM
    if PLAN.exists():
        _keep(on=False, said=why)
    here.stop_every_hour(inside)
    if not inside:
        shutil.rmtree(PROGRAM, ignore_errors=True)
    helper.note("The daily reading was turned off%s" % (": " + why if why else " by hand."))


def refresh():
    """A newer helper was opened: the copy that runs every day becomes this one."""
    if is_on():
        _copy_program()


def run(now=datetime.now):
    """What the computer starts every hour."""
    kept, today = plan(), now().strftime("%Y-%m-%d")
    if not is_on():
        here.stop_every_hour(True)
        return
    tries = kept.get("tries", 0) if kept.get("day") == today else 0
    if tries < 0 or tries >= MOST_TRIES or here.browser_is_open(FOLDER / "app window"):  # done, given up for today, or the person is using the helper
        return
    _keep(day=today, tries=tries + 1)  # before anything else, so that a crash cannot repeat a login all day
    helper = Helper()
    at = now().strftime("%d %B at %H:%M").lstrip("0")
    try:
        login, account = password_store.load(password_store.MEROSHARE), helper.account()
        if not login or not account or account != kept.get("account"):
            turn_off(helper, "The saved MeroShare login is gone." if not login else "The helper is no longer connected to %s." % kept.get("account"))
            return
        helper.read_meroshare(*login, True)
        message = helper.message()
        what = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
        if what == kept.get("sent"):
            helper.note("Nothing changed since the last time, so nothing was sent.")
            _keep(tries=-1, said="On %s nothing was new." % at)
            return
        helper.switch_sending(True, "for the daily reading")
        try:
            helper.send(helper.show())
        finally:
            helper.switch_sending(False, "after the daily reading")
        _keep(tries=-1, sent=what, said="On %s it sent what MeroShare has." % at)
        helper.remember_sending("Sent to NEPSE Quant by itself on %s" % at)
    except Stop as stop:
        if stop.wrong_login or not password_store.load(password_store.MEROSHARE):
            turn_off(helper, "MeroShare did not accept the saved login. It was deleted, and nothing is tried again.")
        elif not helper.account():
            turn_off(helper, "This helper was disconnected on the website.")
        else:
            _keep(said="It did not work on %s. It tries again." % at)  # why is in the records
