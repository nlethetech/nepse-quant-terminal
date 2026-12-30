"""The read-only helper in helper/: how the terminal starts it and takes its shares."""

from __future__ import annotations

import re
import sys

import pandas as pd
import pytest

from apps.cli import connect, helper_app
from apps.tui.io.csv_import import _normalize_import_portfolio


class _Process:
    def __init__(self, said="", then=lambda: None):
        self.said, self.then = said, then

    def communicate(self, timeout=None):
        self.then()
        return self.said, None


def _save(text="Symbol,Quantity,Buy_Price,Entry_Date\nNABIL,60,300.5,2024-01-03\n"):
    helper_app.shares_file().parent.mkdir(parents=True, exist_ok=True)
    helper_app.shares_file().write_text(text, encoding="utf-8")


def test_the_terminal_looks_where_the_helper_saves():
    code = (helper_app.HELPER_DIR / "nepse_helper" / "helper.py").read_text(encoding="utf-8")
    folder = re.search(r'^FOLDER = Path\.home\(\) / "(.+)"$', code, re.M)[1]
    name = re.search(r'^SHARES = FOLDER / "(.+)"$', code, re.M)[1]
    assert helper_app.shares_file().parts[-2:] == (folder, name)


def test_the_saved_shares_start_a_paper_account():
    _save()
    row = _normalize_import_portfolio(pd.read_csv(helper_app.shares_file())).iloc[0]
    assert (row["Symbol"], row["Quantity"], row["Buy_Price"], row["Entry_Date"]) == ("NABIL", 60, 300.5, "2024-01-03")
    assert row["Total_Cost_Basis"] == 18030


def test_the_helper_is_started_without_the_terminals_code_or_keys(monkeypatch):
    started = {}
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(helper_app.subprocess, "Popen", lambda command, **how: started.update(how, command=command))
    helper_app.start()
    assert started["command"][1:] == ["-B", "-m", "nepse_helper", "--from-terminal"]
    assert started["cwd"] == helper_app.HELPER_DIR
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="macOS and Windows only"):
        helper_app.start()


def test_the_command_says_what_happened(monkeypatch, capsys):
    monkeypatch.setattr(helper_app, "start", lambda: _Process(then=_save))
    assert connect.main(["helper"]) == 0
    assert str(helper_app.shares_file()) in capsys.readouterr().out
    monkeypatch.setattr(helper_app, "start", lambda: _Process())
    assert "Nothing was saved" in helper_app.run()
    monkeypatch.setattr(helper_app, "start", lambda: _Process("The helper cannot start."))
    assert helper_app.run() == "The helper cannot start."
