"""The file with the shares that the NEPSE Quant Terminal can start a paper account from."""

import stat
import sys
import unittest

from nepse_helper import Stop, gate, helper

from . import HOME  # noqa: F401  the throw-away home folder comes first

HISTORY = [("NABIL", "2024-02-29", "0", "40", "60", "ON-DR"), ("NABIL", "2024-01-03", "100", "0", "100", "ON-CR"),
           ("OLD", "2023-05-02", "0", "10", "0", "ON-DR"), ("OLD", "2023-05-01", "10", "0", "10", "IPO"),
           ("GIFT", "2023-04-01", "5", "0", "5", "TRANSFER")]
COSTS = [("NABIL", "60", "300.5", "18030", "2024-03-01"), ("OLD", "10", "100", "1000", "2023-05-01")]


class ForTheTerminal(unittest.TestCase):
    def setUp(self):
        self.helper = helper.Helper()
        self.addCleanup(self.helper.forget_everything)

    def test_only_what_is_held_and_has_a_cost(self):
        self.helper.direct = {"meroshare_history.csv": HISTORY, "meroshare_average_cost.csv": COSTS}
        self.assertEqual(self.helper.save_for_terminal(), (["NABIL"], ["GIFT"]))
        self.assertEqual(helper.SHARES.read_text(encoding="utf-8"), "Symbol,Quantity,Buy_Price,Entry_Date\nNABIL,60,300.5,2024-01-03\n")
        if sys.platform != "win32":
            self.assertEqual(stat.S_IMODE(helper.SHARES.stat().st_mode), 0o600)
        self.assertFalse(gate.sending_is_on)
        self.helper.save_for_terminal()  # a second time replaces the first
        self.helper.forget_everything()
        self.assertFalse(helper.FOLDER.exists())

    def test_my_shares_decides_over_a_downloaded_history(self):
        """The history file can be old: 60 NABIL there, 80 in My Shares, NTC only there, and GIFT gone."""
        self.helper.from_files = {"meroshare_history.csv": HISTORY, "meroshare_shares.csv": [("NABIL", "80"), ("NTC", "50")],
                                  "meroshare_average_cost.csv": [("NABIL", "80", "300.5", "24040", ""), ("NTC", "50", "900", "45000", "")]}
        self.assertEqual(self.helper.save_for_terminal(), (["NABIL", "NTC"], []))
        self.assertIn("\nNABIL,80,300.5,2024-01-03\nNTC,50,900,", helper.SHARES.read_text(encoding="utf-8"))
        seen = {row[0]: (row[3], row[2]) for row in self.helper.view()["shares"]}
        self.assertEqual(seen, {"NABIL": ("80", "The history says 60"), "NTC": ("50", "The history says 0"), "GIFT": ("0", "The history says 5")})

    def test_nothing_with_a_cost_leaves_no_file(self):
        for tables in ({}, {"meroshare_shares.csv": [("NABIL", "10")]}):
            self.helper.direct = tables
            with self.assertRaises(Stop):
                self.helper.save_for_terminal()
            self.assertFalse(helper.SHARES.exists())


if __name__ == "__main__":
    unittest.main()
