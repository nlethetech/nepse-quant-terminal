"""NEPSE-Q as the analyst of the terminal: the default, the chat, and what stays with the rules."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time

import pytest

from apps.cli import connect
from apps.tui.state.mixins import agent_chat
from backend.agents import agent_analyst as aa
from backend.agents import llm_ollama, nepse_briefing, proactive, runtime_config, user_context


@pytest.fixture(autouse=True)
def own_files(monkeypatch, tmp_path):
    database = tmp_path / "market.db"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE stock_prices (symbol TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    today = dt.date.today()
    for i in range(40):
        day = (today - dt.timedelta(days=40 - i)).isoformat()
        db.executemany("INSERT INTO stock_prices VALUES (?,?,?,?,?,?,?)", [(s, day, c + i, c + i, c + i, c + i, 1000 + i) for s, c in (("NABIL", 500), ("NTC", 800))])
    db.commit()
    db.close()
    monkeypatch.setenv("NEPSE_DB_FILE", str(database))
    monkeypatch.setattr(runtime_config, "ACTIVE_AGENT_FILE", tmp_path / "active_agent.json")
    monkeypatch.setattr(aa, "AGENT_HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(aa, "AGENT_ARCHIVE_FILE", tmp_path / "archive.json")
    monkeypatch.setattr(aa, "ANALYSIS_FILE", tmp_path / "analysis.json")
    user_context.set_provider(lambda: {"holdings": [{"symbol": "NABIL", "qty": 10, "avg_cost": 400.0}]})
    yield
    user_context.set_provider(None)


# ── the default, and a saved choice ──────────────────────────────────────────
def test_it_is_the_default_for_people_who_chose_nothing():
    assert runtime_config.load_active_agent_config()["backend"] == "nepse_q"
    assert aa.agent_display_label() == "NEPSE-Q"


@pytest.mark.parametrize("preset", ["ollama", "openai", "anthropic", "claude", "gemma4_mlx"])
def test_a_saved_choice_is_kept(preset):
    runtime_config.set_active_agent(preset)
    assert runtime_config.load_active_agent_config()["selected_preset"] == preset


def test_a_choice_saved_by_an_older_version_is_kept():
    runtime_config.ACTIVE_AGENT_FILE.write_text(json.dumps({"backend": "ollama", "model": "llama3"}))
    assert runtime_config.load_active_agent_config()["backend"] == "ollama"


def test_it_has_no_model_and_both_spellings_work():
    assert runtime_config.set_active_agent("NEPSE-Q", model="llama3")["model"] == ""
    assert runtime_config.load_active_agent_config()["selected_preset"] == "nepse_q"


# ── the chat ─────────────────────────────────────────────────────────────────
def test_the_chat_answers_without_any_model(monkeypatch):
    for name in ("_call_primary_agent", "_call_ollama", "_call_openai", "_call_anthropic", "_call_claude"):
        monkeypatch.setattr(aa, name, lambda *a, **k: pytest.fail("a model was asked"))
    said = aa.ask("How is NABIL doing?", persist_history=True)
    assert said.startswith("NABIL closed at Rs 539") and "\n" in said
    assert "NTC closed at" in aa.ask("and NTC?", persist_history=True)
    assert "10 paper shares of NABIL" in aa.ask("Do I own NABIL?", persist_history=False)
    saved = aa.load_agent_history()
    assert [x["role"] for x in saved] == ["YOU", "AGENT", "YOU", "AGENT"] and saved[1]["provider"] == "nepse_q"
    assert aa.last_call_info()["backend"] == "nepse_q" and aa.last_call_info()["ok"]


def test_the_question_that_the_terminal_saved_already_is_not_read_twice():
    aa.append_external_agent_chat_message("YOU", "How is NABIL doing?", source="tui_chat", provider="nepse_q")
    aa.append_external_agent_chat_message("YOU", "and NTC?", source="tui_chat", provider="nepse_q")
    assert aa.ask("and NTC?", persist_history=False).startswith("NTC closed at")


def test_an_old_talk_is_over(monkeypatch):
    aa.ask("How is NABIL doing?", persist_history=True)
    later = time.time() + aa.NEPSE_Q_TALK_SECS + 60
    monkeypatch.setattr(aa.time, "time", lambda: later)
    assert "NABIL" not in aa.ask("last month?", persist_history=False).split("You can ask")[0]


def test_a_pasted_key_is_never_read_or_stored():
    assert aa.ask("sk-" + "a" * 40, persist_history=True) == aa.KEY_IN_CHAT_MESSAGE
    assert aa.load_agent_history() == []


def test_a_fault_is_said_and_does_not_break_the_chat(monkeypatch):
    monkeypatch.setattr("backend.nepse_q.answer", lambda *a: 1 / 0)
    assert aa.ask("How is NABIL doing?", persist_history=False).startswith("ERROR: NEPSE-Q could not answer")


# ── the picks and the trade veto ─────────────────────────────────────────────
def _reviewed(monkeypatch, backend: str) -> tuple[dict, list]:
    signals = [
        {"symbol": "NABIL", "direction": "BUY", "strength": 1.4, "confidence": 0.95, "score": 0.95, "type": "quality", "reasoning": "strong and steady"},
        {"symbol": "NTC", "direction": "BUY", "strength": 0.1, "confidence": 0.1, "score": 0.1, "type": "volume", "reasoning": "weak"},
    ]
    context = {"session_date": "2026-04-13", "regime": "neutral", "signals": signals, "prices": {"NABIL": 539.0, "NTC": 839.0}, "signal_metrics": {}, "portfolio": [], "portfolio_account": {"id": "account_1"}, "macro_market": {}, "news": []}
    monkeypatch.setattr(aa, "_gather_context", lambda **_: json.loads(json.dumps(context)))
    monkeypatch.setattr(nepse_briefing, "fetch_briefing", lambda *a, **k: None)
    monkeypatch.setattr(aa, "_call_claude", lambda *a, **k: pytest.fail("the Claude CLI was asked"))
    monkeypatch.setattr(aa, "_call_ollama", lambda *a, **k: llm_ollama.not_running_message("http://localhost:11434"))
    monkeypatch.setenv("NEPSE_AGENT_BACKEND", backend)
    result = aa.analyze(force=True)
    return result, [aa.check_trade_approval(s, "BUY")[0] for s in ("NABIL", "NTC", "UPPER")]


def test_the_veto_is_the_same_as_with_a_model_that_cannot_be_reached(monkeypatch):
    before, allowed_before = _reviewed(monkeypatch, "ollama")
    now, allowed_now = _reviewed(monkeypatch, "nepse_q")
    rows = lambda x: [(s["symbol"], s["verdict"], s["conviction"], s.get("auto_entry_candidate")) for s in x["stocks"]]  # noqa: E731
    assert rows(now) == rows(before) and now["trade_today"] == before["trade_today"]
    assert allowed_now == allowed_before and allowed_now[1] is False  # the weak one is refused
    assert not any(s.get("auto_entry_candidate") for s in now["stocks"])
    assert now["raw_response"] == aa.NEPSE_Q_NO_REVIEW and "./nqt-connect ai setup" in now["raw_response"]


def test_no_brief_is_written():
    ready, why = proactive.provider_ready()
    assert not ready and "./nqt-connect ai setup" in why


# ── the commands ─────────────────────────────────────────────────────────────
def test_setup_and_status_list_it_first(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _="": "")
    monkeypatch.setattr("getpass.getpass", lambda _="": pytest.fail("no key is needed"))
    monkeypatch.setattr(llm_ollama, "installed_models", lambda *a, **k: [])
    runtime_config.set_active_agent("claude")
    assert connect.main(["ai", "setup"]) == 0
    assert "1) nepse_q" in capsys.readouterr().out
    assert runtime_config.load_active_agent_config()["backend"] == "nepse_q"
    assert connect.main(["ai", "status"]) == 0
    assert capsys.readouterr().out.startswith("AI analyst: NEPSE-Q (fixed rules, no AI model and no key)")


def test_the_terminal_commands(monkeypatch):
    class Terminal(agent_chat.AgentChatMixin):
        def __init__(self):
            self.notes = []

        def _append_chat_note(self, text):
            self.notes.append(text)

        def _set_status(self, text):
            self.status = text

        def _populate_agent_tab(self):
            pass

    monkeypatch.setattr(agent_chat, "ACTIVE_AGENT_FILE", runtime_config.ACTIVE_AGENT_FILE)
    runtime_config.set_active_agent("ollama")
    terminal = Terminal()
    assert terminal._handle_agent_chat_command("/agent nepse_q") and "NEPSE-Q" in terminal.status
    assert terminal._handle_agent_chat_command("/model llama3") and "no model to choose" in terminal.notes[-1]
    assert terminal._handle_agent_chat_command("/agent list") and "nepse_q (no AI model or key needed)" in terminal.notes[-1]
    assert runtime_config.load_active_agent_config()["backend"] == "nepse_q"
