"""The daily reading, against made-up sites. Nothing is really started every hour."""

import contextlib
import json
import pathlib
import plistlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock
from xml.etree import ElementTree

from nepse_helper import Stop, __main__, daily, gate, helper, password_store, system_mac, system_windows
from tests import RAN, STORE
from tests import pretend_sites as sites

PREVIEW, CONFIRM, AUTH, HISTORY = helper.PREVIEW, helper.CONFIRM, "/api/meroShare/auth/", "/api/meroShareView/myTransaction/"
ACCOUNT = "t***@example.com"


class Daily(unittest.TestCase):
    def setUp(self):
        self.site = sites.Site()
        self.addCleanup(self.site.server_close)
        self.addCleanup(self.site.shutdown)
        self.addCleanup(setattr, gate, "_connect", gate._connect)
        gate._connect = sites.connect_to(self.site)
        STORE.kept.clear()
        RAN.clear()
        shutil.rmtree(helper.FOLDER, ignore_errors=True)
        self.addCleanup(shutil.rmtree, helper.FOLDER, True)
        self.helper = helper.Helper()

    def agree(self):
        password_store.save(password_store.MEROSHARE, [sites.DP, sites.USER, sites.PASSWORD])
        password_store.save(password_store.KEY, {"key": sites.KEY, "account": ACCOUNT})
        daily.turn_on(self.helper)

    def run_at(self, day, hour=9):
        """As the computer does it, from the copy. Returns the addresses that were asked."""
        before = len(self.site.seen)
        with mock.patch.object(daily, "CODE", daily.PROGRAM / "nepse_helper"):
            daily.run(lambda: datetime(2026, 1, day, hour))
        self.assertFalse(gate.sending_is_on)
        return [path for _, path, _, _ in self.site.seen[before:]]

    def test_it_is_off_until_the_person_says_yes(self):
        self.assertFalse(daily.is_on())
        self.assertEqual((self.run_at(5), self.site.seen), ([], []))
        with self.assertRaisesRegex(Stop, "keeps the login"):
            daily.turn_on(self.helper)
        password_store.save(password_store.MEROSHARE, [sites.DP, sites.USER, sites.PASSWORD])
        with self.assertRaisesRegex(Stop, "once by hand"):
            daily.turn_on(self.helper)
        self.assertEqual((daily.PLAN.exists(), daily.PROGRAM.exists()), (False, False))

    def test_once_a_day_and_only_what_changed_is_sent(self):
        self.agree()
        self.assertEqual(sorted(p.name for p in daily.PROGRAM.rglob("*.py")), sorted(p.name for p in daily.CODE.glob("*.py")))
        asked = self.run_at(5)
        self.assertEqual((asked.count(AUTH), asked[-2:]), (1, [PREVIEW, CONFIRM]))
        self.assertFalse([path for path in asked if "tmsapi" in path])
        sent = json.loads(next(body for _, path, _, body in self.site.seen if path == PREVIEW))
        self.assertEqual([f["name"] for f in sent["files"]], ["meroshare_history.csv", "meroshare_average_cost.csv"])
        for word in sites.PRIVATE:
            self.assertNotIn(word, json.dumps(sent))
        self.assertEqual(self.run_at(5, 10) + self.run_at(5, 23), [])  # done for today
        asked = self.run_at(6)
        self.assertEqual((asked.count(AUTH), asked.count(PREVIEW)), (1, 0))  # read, and nothing was new
        self.assertIn("nothing was new", daily.plan()["said"])
        self.site.change["/api/myPurchase/waccReport/"] = (200, {}, {"waccReportResponse": [{**sites.WACC[0], "totalCost": 25000, "averageBuyRate": 333.3333}, *sites.WACC[1:]]})
        self.assertEqual(self.run_at(7)[-2:], [PREVIEW, CONFIRM])
        self.assertTrue(helper.Helper.last_sending().startswith("Sent to NEPSE Quant by itself on 7 January"))

    def test_a_refused_login_is_never_tried_again(self):
        self.agree()
        self.site.change[AUTH] = (401, {}, {})
        self.assertEqual(self.run_at(5).count(AUTH), 1)
        self.assertFalse(daily.is_on())
        self.assertIn("did not accept the saved login", daily.plan()["said"])
        self.assertNotIn(password_store.MEROSHARE, STORE.kept)
        self.assertEqual([self.run_at(d) for d in (5, 6, 7)], [[], [], []])

    def test_a_site_that_does_not_answer_is_tried_three_times_a_day(self):
        self.agree()
        self.site.change[HISTORY] = (500, {}, {})
        self.assertEqual([self.run_at(5, hour).count(AUTH) for hour in range(8, 14)], [1, 1, 1, 0, 0, 0])
        self.assertTrue(daily.is_on())
        self.assertIn("did not work", daily.plan()["said"])
        del self.site.change[HISTORY]
        self.assertIn(CONFIRM, self.run_at(6))

    def test_a_sending_that_did_not_finish_is_sent_again(self):
        self.agree()
        self.site.change[CONFIRM] = (409, {}, {})
        self.run_at(5)
        self.assertEqual(daily.plan()["sent"], "")
        del self.site.change[CONFIRM]
        self.assertIn(CONFIRM, self.run_at(5, 10))

    def test_it_ends_with_the_connection_and_never_moves_to_another_account(self):
        self.agree()
        self.site.change[PREVIEW] = (401, {}, {})
        self.run_at(5)
        self.assertEqual((daily.is_on(), daily.plan()["said"]), (False, "This helper was disconnected on the website."))
        del self.site.change[PREVIEW]
        self.agree()
        password_store.save(password_store.KEY, {"key": sites.KEY, "account": "o***@example.com"})
        self.assertEqual((self.run_at(6), daily.is_on()), ([], False))
        self.assertIn("no longer connected to " + ACCOUNT, daily.plan()["said"])

    def test_not_while_the_person_uses_the_helper(self):
        self.agree()
        with mock.patch.object(daily.here, "browser_is_open", lambda folder: folder.name == "app window"):
            self.assertEqual(self.run_at(5), [])
        self.assertIn(CONFIRM, self.run_at(5, 10))

    def test_off_and_forgetting_leave_nothing(self):
        self.agree()
        daily.turn_off(self.helper)
        self.assertEqual((daily.is_on(), daily.PROGRAM.exists(), self.run_at(5)), (False, False, []))
        self.agree()
        self.assertEqual(self.helper.forget_everything(), [])
        self.assertEqual((helper.FOLDER.exists(), STORE.kept), (False, {}))

    def test_a_newer_helper_replaces_the_copy(self):
        self.agree()
        old = daily.PROGRAM / "nepse_helper" / "gate.py"
        old.write_text("old")
        daily.refresh()
        self.assertEqual(old.read_text(encoding="utf-8"), (daily.CODE / "gate.py").read_text(encoding="utf-8"))
        with mock.patch.object(daily, "CODE", daily.PROGRAM / "nepse_helper"):
            daily.refresh()  # the copy does not replace itself
        self.assertTrue(old.exists())

    def test_the_copy_starts_by_itself_and_ends_quietly(self):
        self.agree()
        daily._keep(on=False)
        done = subprocess.run([sys.executable, "-B", "-m", "nepse_helper", "--every-day"], cwd=daily.PROGRAM, capture_output=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, b"", b""))
        with mock.patch.object(sys, "argv", ["x", "--every-day"]), mock.patch.object(daily, "run", side_effect=Stop("locked")):
            self.assertEqual(__main__.main(), 1)


class EveryHour(unittest.TestCase):
    """What the computer is asked to do."""

    def setUp(self):
        RAN.clear()
        self.folder = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)

    def test_mac(self):
        with mock.patch.object(system_mac, "JOBS", self.folder / "LaunchAgents"), mock.patch.object(system_mac.os, "getuid", lambda: 501, create=True):
            system_mac.start_every_hour(self.folder / "program")
            path = system_mac.JOBS / (system_mac.JOB + ".plist")
            job = plistlib.loads(path.read_bytes())
            self.assertEqual((job["ProgramArguments"], job["WorkingDirectory"], job["StartInterval"]),
                             ([sys.executable, "-B", "-m", "nepse_helper", "--every-day"], str(self.folder / "program"), 3600))
            self.assertEqual([w[0] for w in RAN], ["bootout", "bootstrap"])
            system_mac.stop_every_hour(inside=True)
            self.assertEqual((path.exists(), len(RAN)), (False, 2))  # it does not end itself in the middle
            system_mac.stop_every_hour()
            self.assertEqual(len(RAN), 2)  # there was none
            with mock.patch.object(system_mac, "_launchctl", lambda *words: 5), mock.patch.object(system_mac.time, "sleep"), self.assertRaisesRegex(Stop, "Login Items"):
                system_mac.start_every_hour(self.folder / "program")
            self.assertFalse(path.exists())

    def test_windows(self):
        kept = []
        place = self.folder / "R & D"
        place.mkdir()
        with mock.patch.object(system_windows, "_schtasks", lambda *words: kept.append((words, pathlib.Path(words[-1]).read_text(encoding="utf-16"))) or 0):
            system_windows.start_every_hour(place)
        words, text = kept[0]
        self.assertEqual((words[:5], list(place.iterdir())), (("/Create", "/F", "/TN", system_windows.JOB, "/XML"), []))
        task = ElementTree.fromstring(text.partition("?>")[2])
        said = {e.tag.partition("}")[2]: e.text for e in task.iter()}
        self.assertEqual((said["Arguments"], said["WorkingDirectory"], said["Interval"], said["RunLevel"]), ("-B -m nepse_helper --every-day", str(place), "PT1H", "LeastPrivilege"))
        with mock.patch.object(system_windows, "_schtasks", lambda *words: 1), self.assertRaisesRegex(Stop, "work or school"):
            system_windows.start_every_hour(place)
        with mock.patch.object(system_windows, "_schtasks", lambda *words: 1):
            system_windows.stop_every_hour()


@unittest.skipUnless(sys.platform == "win32", "only on Windows")
class RealWindows(unittest.TestCase):
    def test_windows_takes_the_task_and_forgets_it(self):
        folder = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)

        def ask(*words):
            return subprocess.run(["schtasks.exe", *words], stdin=subprocess.DEVNULL, capture_output=True, timeout=60).returncode

        with mock.patch.object(system_windows, "_schtasks", ask), mock.patch.object(system_windows, "JOB", "NEPSE Quant Helper, a test"), contextlib.ExitStack() as after:
            after.callback(system_windows.stop_every_hour)
            system_windows.start_every_hour(folder)
            self.assertEqual(ask("/Query", "/TN", system_windows.JOB), 0)
            system_windows.stop_every_hour()
            self.assertNotEqual(ask("/Query", "/TN", system_windows.JOB), 0)


if __name__ == "__main__":
    unittest.main()
