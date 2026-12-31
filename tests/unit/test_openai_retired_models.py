"""A model that OpenAI shuts down: the terminal moves on by itself, only to a model of its own list, and says so."""

from __future__ import annotations

import datetime as dt
import io
import json
import urllib.error

import pytest

from backend.agents import agent_tools, ai_settings, llm_openai, runtime_config

KEY = "sk-proj-" + "a" * 40
SOON = (dt.date.today() + dt.timedelta(days=3)).isoformat()
LATER = (dt.date.today() + dt.timedelta(days=60)).isoformat()
PAST = (dt.date.today() - dt.timedelta(days=3)).isoformat()


class Reply:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class OpenAI:
    """model -> its shutdown day or None; a model that is not here is unknown to it."""

    def __init__(self, models, *, down=False):
        self.models, self.down, self.looked, self.asked = models, down, [], []

    def __call__(self, request, timeout=None):
        assert request.get_header("Authorization") == f"Bearer {KEY}"
        url = request.full_url
        if "/models/" in url:
            name = url.rsplit("/", 1)[-1]
            self.looked.append(name)
            if self.down:
                raise urllib.error.URLError("no network")
            if name in self.models:
                return Reply({"id": name, "object": "model", "shutdown_date": self.models[name]})
        else:
            body = json.loads(request.data)
            self.asked.append(body)
            name = body["model"]
            if name in self.models and not (self.models[name] and self.models[name] <= dt.date.today().isoformat()):
                return Reply({"model": name, "choices": [{"message": {"content": "NABIL closed at 555."}, "finish_reason": "stop"}]})
        raise urllib.error.HTTPError(url, 404, "no", {}, io.BytesIO(b'{"error": {"code": "model_not_found", "message": "gone"}}'))


@pytest.fixture(autouse=True)
def openai(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setattr(llm_openai, "_CHECKED", {})
    monkeypatch.setattr(llm_openai, "_MOVED", {})
    monkeypatch.setattr(runtime_config, "ACTIVE_AGENT_FILE", tmp_path / "active_agent.json")


def ask(server, model, purpose="chat"):
    runtime_config.set_active_agent("openai", model=model)
    return llm_openai.call_openai("q", system="s", max_tokens=100, purpose=purpose, model=model, urlopen=server)


def test_a_model_in_its_last_week_is_replaced_saved_and_told():
    server = OpenAI({"gpt-6.1-terra": SOON, "gpt-6-luna": None})
    answer = ask(server, "gpt-6.1-terra")
    assert [b["model"] for b in server.asked] == ["gpt-6-luna"]
    assert answer == f"NABIL closed at 555.\n\nOpenAI shuts gpt-6.1-terra down on {SOON}, so the terminal now uses gpt-6-luna. Choose another with /model <name>."
    assert ai_settings.remembered_model("openai") == "gpt-6-luna"
    assert runtime_config.load_active_agent_config()["model"] == "gpt-6-luna"


@pytest.mark.parametrize("day", [None, LATER])
def test_a_model_with_time_left_stays_and_is_looked_up_once_a_day(day):
    server = OpenAI({"gpt-6.1-terra": day, "gpt-6-luna": None})
    assert ask(server, "gpt-6.1-terra") == ask(server, "gpt-6.1-terra") == "NABIL closed at 555."
    assert server.looked == ["gpt-6.1-terra"]


@pytest.mark.parametrize(("model", "new"), [("gpt-4o-mini", "gpt-6-luna"), ("gpt-4.1-nano", "gpt-6-luna"), ("gpt-4o", "gpt-6.1-terra")])
def test_a_model_that_is_gone_is_replaced_after_the_refusal(model, new):
    server = OpenAI({"gpt-6.1-terra": None, "gpt-6-luna": None})
    answer = ask(server, model)
    assert [b["model"] for b in server.asked] == [model, new]
    assert f"OpenAI no longer offers {model}, so the terminal now uses {new}." in answer
    assert "temperature" in server.asked[0] and "temperature" not in server.asked[1]


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-4o-mini"])
def test_a_model_that_is_still_asked_for_does_not_come_back(model):
    """NEPSE_AGENT_MODEL is not ours to change: it names the old model again with every question."""
    server = OpenAI({"gpt-6.1-terra": SOON, "gpt-6-luna": None})
    answers = [ask(server, model) for _ in range(3)]
    assert [b["model"] for b in server.asked][-3:] == ["gpt-6-luna"] * 3
    assert all("so the terminal now uses gpt-6-luna" in a for a in answers)
    assert server.looked.count(model) == (1 if model == "gpt-6.1-terra" else 2)


def test_a_shut_down_day_in_the_past_counts_as_gone():
    answer = ask(OpenAI({"gpt-4o": PAST, "gpt-6.1-terra": None}), "gpt-4o")
    assert "OpenAI no longer offers gpt-4o" in answer


def test_answers_that_look_things_up_move_on_too():
    server = OpenAI({"gpt-6.1-terra": None})
    session = agent_tools.ToolSession({})
    answer = llm_openai.call_openai_tools("q", system="s", max_tokens=100, session=session, model="gpt-4o", urlopen=server)
    assert "now uses gpt-6.1-terra" in answer
    assert server.asked[-1]["reasoning_effort"] == "none" and server.asked[-1]["tools"]


def test_an_analysis_is_left_as_the_model_wrote_it():
    assert ask(OpenAI({"gpt-6.1-terra": SOON, "gpt-6-luna": None}), "gpt-6.1-terra", purpose="analysis") == "NABIL closed at 555."


def test_nothing_on_the_list_is_left():
    answer = ask(OpenAI({}), "gpt-4o")
    assert answer.startswith("ERROR: OpenAI has no model") and ai_settings.remembered_model("openai") != "gpt-6-luna"


def test_no_network_for_the_look_up_does_not_stop_the_question():
    assert ask(OpenAI({"gpt-6.1-terra": None}, down=True), "gpt-6.1-terra") == "NABIL closed at 555."


def test_it_can_be_turned_off_and_leaves_other_servers_alone(monkeypatch):
    server = OpenAI({"gpt-6.1-terra": SOON, "gpt-6-luna": None})
    monkeypatch.setenv("NQT_OPENAI_KEEP_MODEL", "1")
    assert ask(server, "gpt-6.1-terra") == "NABIL closed at 555."
    monkeypatch.delenv("NQT_OPENAI_KEEP_MODEL")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://models.example.com/v1")
    assert ask(server, "gpt-6.1-terra") == "NABIL closed at 555."
    assert server.looked == []


def test_every_model_it_may_move_to_is_asked_the_right_way():
    assert llm_openai.DEFAULT_OPENAI_MODEL in llm_openai.NEXT_MODELS
    assert not set(llm_openai.NEXT_MODELS) & llm_openai.RETIRED_MODELS
    assert all(llm_openai.is_reasoning_model(m) for m in llm_openai.NEXT_MODELS)
