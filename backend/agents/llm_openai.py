"""OpenAI (or any OpenAI-compatible server) for the AI analyst, on the user's own key.

Plain Chat Completions over urllib, so no extra package is needed:

    POST {base}/chat/completions      base default https://api.openai.com/v1

``OPENAI_BASE_URL`` (or ``openai_base_url`` in ai.json) points it at another
OpenAI-compatible server; https is required unless the server is on this
computer. The key comes from ``OPENAI_API_KEY`` or ``./nqt-connect ai setup``.

Reasoning models (gpt-5 and later, o-series) take ``max_completion_tokens`` (which
also covers their hidden reasoning), a ``reasoning_effort`` and no temperature.
From gpt-6 on, Chat Completions runs function tools only with ``reasoning_effort``
"none", so answers that may look things up are sent that way.

OpenAI retires its models. Once a day the model in use is looked up at
``GET /models/{model}``, which says when it will be shut down. Within
``MOVE_DAYS`` of that day, or when OpenAI has no such model any more, the next one
of ``NEXT_MODELS`` that is still offered takes its place, is saved, and the chat
says so. Only models of that list are ever chosen: each was looked at first, for
what it costs and how it must be asked. ``NQT_OPENAI_KEEP_MODEL=1`` turns this off.
Dates: https://developers.openai.com/api/docs/deprecations.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

from backend.agents.ai_settings import get_api_key, redact_keys, setting, update_ai_settings
from backend.agents.runtime_config import DEFAULT_OPENAI_MODEL

# Shut down by OpenAI on 11 December 2026. Other servers may still offer them.
RETIRED_MODELS = frozenset({"gpt-5", "gpt-5-2025-08-07", "gpt-5-mini", "gpt-5-mini-2025-08-07"})
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
USER_AGENT = "nepse-quant-terminal/agent"
TIMEOUTS_S = {"chat": 60.0, "analysis": 300.0}
EFFORT = {"chat": "low", "analysis": "medium"}

_LAST_USAGE: dict[str, Any] = {}


def base_url() -> str:
    url = (os.environ.get("OPENAI_BASE_URL") or setting("openai_base_url") or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(url)
    local = parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    if parsed.scheme != "https" and not local:
        raise ValueError("OPENAI_BASE_URL must use https (or http://localhost), so your key is never sent unencrypted.")
    return url


# What may take the place of a retired model, in this order. The small ones ("mini",
# "nano") are followed by the cheapest first, so nobody's bill grows unasked.
NEXT_MODELS = ("gpt-6.1-terra", "gpt-6-luna")
MOVE_DAYS = 7
CHECK_EVERY_S = 86400.0
CHECK_TIMEOUT_S = 5.0
_CHECKED: dict[str, float] = {}  # model -> when its shutdown day was last looked up
_MOVED: dict[str, tuple[str, str]] = {}  # model -> what took its place then, and the line that says so


def served_model(model: Optional[str]) -> str:
    """The model to ask: the default one when none is set or OpenAI has shut it down."""
    name = str(model or "").strip()
    if name.lower() not in RETIRED_MODELS:
        return name or DEFAULT_OPENAI_MODEL
    return DEFAULT_OPENAI_MODEL if _at_openai() else name


def _gpt_generation(model: str) -> int:
    """5 for "gpt-5-mini", 6 for "gpt-6.1-terra", 0 for anything else."""
    found = re.match(r"gpt-(\d+)(?![\da-z])", str(model or "").strip().lower().rsplit("/", 1)[-1])
    return int(found.group(1)) if found else 0


def is_reasoning_model(model: str) -> bool:
    name = str(model or "").strip().lower().rsplit("/", 1)[-1]
    return _gpt_generation(name) >= 5 or name.startswith(("o1", "o3", "o4"))


def build_request(
    prompt: str,
    *,
    system: str,
    model: str,
    max_tokens: int,
    purpose: str = "chat",
    history: Optional[list[dict]] = None,
) -> dict[str, Any]:
    messages = [{"role": "system", "content": system}]
    messages += [{"role": m["role"], "content": m["content"]} for m in list(history or [])]
    messages.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {"model": model, "messages": messages, "max_completion_tokens": int(max_tokens)}
    if is_reasoning_model(model):
        body["reasoning_effort"] = EFFORT.get(purpose, "low")
    else:
        body["temperature"] = 0.15
    return body


def _who(url: str) -> str:
    host = urllib.parse.urlparse(url).hostname or url
    return "OpenAI" if host == "api.openai.com" else f"the OpenAI-compatible server at {host}"


def _error_detail(exc: urllib.error.HTTPError) -> tuple[str, str]:
    """(error code, message) from an OpenAI error body, when it has one."""
    try:
        payload = json.loads(exc.read().decode("utf-8"))
    except Exception:
        return "", ""
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return "", ""
    code = str(error.get("code") or error.get("type") or "")
    message = " ".join(str(error.get("message") or "").split())[:200]
    return code, message


_NO_MODEL = "has no model"


def http_error_message(exc: urllib.error.HTTPError, *, model: str, who: str = "OpenAI") -> str:
    code, message = _error_detail(exc)
    status = int(getattr(exc, "code", 0) or 0)
    if status == 401:
        return f"ERROR: {who} did not accept the API key (401). Save a new one with ./nqt-connect ai setup."
    if status in (404, 410) or code == "model_not_found":
        return f"ERROR: {who} {_NO_MODEL} \"{model}\" for this key. Choose another with /model <name>, e.g. /model {DEFAULT_OPENAI_MODEL}."
    if status == 429 and code == "insufficient_quota":
        return f"ERROR: {who} says this key has no credit left. Add billing on platform.openai.com, or switch with /agent ollama."
    if status == 429:
        return f"ERROR: {who} rate limit reached (429). Wait a minute and try again."
    if status == 403:
        return f"ERROR: {who} refused this key for \"{model}\" (403){': ' + message if message else ''}. Try /model <name>."
    if status >= 500:
        return f"ERROR: {who} is having problems ({status}). Try again shortly."
    return f"ERROR: {who} refused the request ({status}){': ' + message if message else ''}."


def _at_openai() -> bool:
    try:
        return urllib.parse.urlparse(base_url()).hostname == "api.openai.com"
    except ValueError:  # a server address that will be refused anyway
        return False


def _look_up(model: str, urlopen: Optional[Callable[..., Any]]) -> tuple[bool, Optional[dt.date]]:
    """(does OpenAI offer it, the day it is shut down if one is announced). Raises when that cannot be learned."""
    key, _source = get_api_key("openai")
    if urlopen is None:
        from apps.cli.connect import open_keyed as urlopen  # never follows a redirect with the key
    request = urllib.request.Request(
        f"{base_url()}/models/{urllib.parse.quote(model, safe='')}",
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json", "User-Agent": USER_AGENT},
    )
    try:
        with urlopen(request, timeout=CHECK_TIMEOUT_S) as response:  # noqa: S310 - scheme checked in base_url
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            return False, None
        raise
    day = data.get("shutdown_date") if isinstance(data, dict) else None
    return True, dt.date.fromisoformat(str(day)[:10]) if day else None


def _next_model(model: str, today: dt.date, urlopen: Optional[Callable[..., Any]]) -> str:
    """The first of ``NEXT_MODELS`` that OpenAI offers and will go on offering, or ""."""
    small = any(word in model.lower() for word in ("mini", "nano"))
    for name in reversed(NEXT_MODELS) if small else NEXT_MODELS:
        if name == model:
            continue
        offered, day = _look_up(name, urlopen)
        if offered and (day is None or (day - today).days > MOVE_DAYS):
            return name
    return ""


def _remember(model: str) -> None:
    """The new model is the saved one from now on, and the one in the header."""
    from backend.agents.runtime_config import load_active_agent_config, set_active_agent

    try:
        update_ai_settings(model=model, model_provider="openai")
        if load_active_agent_config().get("backend") == "openai":
            set_active_agent("openai", model=model)
    except OSError:  # nothing can be saved here: it is found again next time
        pass


def _moved(model: str, *, gone: bool, urlopen: Optional[Callable[..., Any]], today: Optional[dt.date] = None) -> tuple[str, str]:
    """(the model to ask, a line for the person when it is another one). ``gone``: OpenAI just refused it as unknown."""
    if os.environ.get("NQT_OPENAI_KEEP_MODEL", "").strip() == "1" or not get_api_key("openai")[0] or not _at_openai():
        return model, ""
    now = time.monotonic()
    if not gone and now - _CHECKED.get(model, float("-inf")) < CHECK_EVERY_S:
        return _MOVED.get(model, (model, ""))  # NEPSE_AGENT_MODEL goes on naming the old one
    _CHECKED[model] = now
    _MOVED.pop(model, None)
    today = today or dt.date.today()
    try:
        offered, day = _look_up(model, urlopen)
        if gone and offered and (day is None or day > today):
            return model, ""  # it is still there: the refusal was about something else
        if not gone and (not offered or day is None or (day - today).days > MOVE_DAYS):
            return model, ""
        new = _next_model(model, today, urlopen)
    except Exception:  # the look-up is a courtesy: the question is asked all the same
        return model, ""
    if not new:
        return model, ""
    _remember(new)
    _CHECKED[new] = now
    when = f"OpenAI shuts {model} down on {day.isoformat()}" if day and day > today else f"OpenAI no longer offers {model}"
    _MOVED[model] = new, f"{when}, so the terminal now uses {new}. Choose another with /model <name>."
    return _MOVED[model]


def _noted(answer: str, note: str, purpose: str) -> str:
    """The note under a chat answer; an analysis is read by the terminal and is left as it is."""
    return f"{answer}\n\n{note}" if note and purpose == "chat" and not answer.startswith("ERROR:") else answer


def last_usage() -> dict[str, Any]:
    return dict(_LAST_USAGE)


def _usage_from(data: Any, model: str) -> dict[str, Any]:
    usage = dict(data.get("usage") or {}) if isinstance(data, dict) else {}
    return {
        "model": str(data.get("model") or model) if isinstance(data, dict) else model,
        "input_tokens": usage.get("prompt_tokens"),
        "cached_input_tokens": dict(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "output_tokens": usage.get("completion_tokens"),
    }


def _post(
    body: dict[str, Any],
    *,
    model: str,
    purpose: str,
    timeout: Optional[float],
    urlopen: Optional[Callable[..., Any]],
) -> tuple[Optional[dict], str]:
    """(reply JSON, "") or (None, one-line ``ERROR: ...``)."""
    key, _source = get_api_key("openai")
    if not key:
        return None, "ERROR: No OpenAI API key. Run ./nqt-connect ai setup (or set OPENAI_API_KEY), or switch with /agent ollama."
    try:
        url = base_url()
    except ValueError as exc:
        return None, f"ERROR: {exc}"
    who = _who(url)
    request = urllib.request.Request(
        url + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    wait = float(timeout or TIMEOUTS_S.get(purpose, 60.0))
    if urlopen is None:
        from apps.cli.connect import open_keyed  # never follows a redirect with the key

        opener = open_keyed
    else:
        opener = urlopen
    try:
        with opener(request, timeout=wait) as response:  # noqa: S310 - scheme checked in base_url
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return None, redact_keys(http_error_message(exc, model=model, who=who))
    except (TimeoutError, socket.timeout):
        return None, f"ERROR: {who} did not answer within {int(wait)}s. Try again, or ask a shorter question."
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            return None, f"ERROR: {who} did not answer within {int(wait)}s. Try again, or ask a shorter question."
        return None, f"ERROR: Could not reach {who}. Check your internet connection."
    except ValueError:
        return None, f"ERROR: {who} sent a reply that is not JSON."
    return (data if isinstance(data, dict) else {}), ""


def _message_text(message: dict) -> str:
    content = message.get("content") or ""
    if isinstance(content, list):  # some compatible servers send content parts
        content = "".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
    return str(content).strip()


def _final_text(data: dict, choice: dict, message: dict) -> str:
    text = _message_text(message)
    if text:
        return text
    who = _who(base_url())
    if message.get("refusal"):
        return f"ERROR: The model declined: {' '.join(str(message['refusal']).split())[:200]}"
    if choice.get("finish_reason") == "length":
        return "ERROR: The model used its whole token allowance before answering. Ask a narrower question, or try another model with /model."
    return f"ERROR: {who} returned an empty answer."


def call_openai(
    prompt: str,
    *,
    system: str,
    max_tokens: int,
    purpose: str = "chat",
    history: Optional[list[dict]] = None,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
    urlopen: Optional[Callable[..., Any]] = None,
) -> str:
    """One answer from the model, or a one-line ``ERROR: ...`` saying what to do."""
    model = served_model(model)
    model, note = _moved(model, gone=False, urlopen=urlopen)
    started = time.monotonic()
    while True:
        body = build_request(prompt, system=system, model=model, max_tokens=max_tokens, purpose=purpose, history=history)
        data, error = _post(body, model=model, purpose=purpose, timeout=timeout, urlopen=urlopen)
        if not error:
            break
        asked = model
        if _NO_MODEL in error and not note:
            model, note = _moved(model, gone=True, urlopen=urlopen)
        if model == asked:
            return error
    choices = data.get("choices")
    choice = dict((choices or [{}])[0] or {})
    message = dict(choice.get("message") or {})
    _LAST_USAGE.clear()
    _LAST_USAGE.update(_usage_from(data, model))
    _LAST_USAGE["seconds"] = round(time.monotonic() - started, 2)
    return _noted(_final_text(data, choice, message), note, purpose)


def call_openai_tools(
    prompt: str,
    *,
    system: str,
    max_tokens: int,
    session: Any,
    purpose: str = "chat",
    history: Optional[list[dict]] = None,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
    urlopen: Optional[Callable[..., Any]] = None,
    max_rounds: int = 4,
    deadline_s: float = 60.0,
) -> str:
    """An answer that may look things up first (Chat Completions function tools).

    ``session`` is an agent_tools.ToolSession: it runs each requested tool and
    enforces the per-answer cap. After ``max_rounds`` tool rounds, the cap, or
    ``deadline_s`` seconds, the model is asked to answer with tools switched off
    (``tool_choice: "none"``). Every requested call gets a reply, even refused ones."""
    model = served_model(model)
    model, note = _moved(model, gone=False, urlopen=urlopen)

    def ask(model: str) -> dict[str, Any]:
        body = build_request(prompt, system=system, model=model, max_tokens=max_tokens, purpose=purpose, history=history)
        if _gpt_generation(model) >= 6:
            body["reasoning_effort"] = "none"  # with any other value Chat Completions refuses tools
        body["tools"] = session.openai_tools()
        body["tool_choice"] = "auto"
        return body

    body = ask(model)
    started = time.monotonic()
    totals = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
    rounds = 0
    data: dict = {}
    while True:
        final = rounds >= max_rounds or session.exhausted or (time.monotonic() - started) > deadline_s
        if final:
            body["tool_choice"] = "none"
        data, error = _post(body, model=model, purpose=purpose, timeout=timeout, urlopen=urlopen)
        if error:
            asked = model
            if _NO_MODEL in error and not note and not rounds:
                model, note = _moved(model, gone=True, urlopen=urlopen)
            if model == asked:
                return error
            body = ask(model)
            continue
        usage = _usage_from(data, model)
        for k in totals:
            totals[k] += int(usage.get(k) or 0)
        choices = data.get("choices")
        choice = dict((choices or [{}])[0] or {})
        message = dict(choice.get("message") or {})
        calls = [c for c in list(message.get("tool_calls") or []) if isinstance(c, dict)]
        if not calls or final:
            break
        rounds += 1
        body["messages"].append(
            {"role": "assistant", "content": message.get("content") or None, "tool_calls": calls}
        )
        for call in calls:
            fn = dict(call.get("function") or {})
            text, _is_error = session.run(fn.get("name"), fn.get("arguments"))
            body["messages"].append({"role": "tool", "tool_call_id": str(call.get("id") or ""), "content": text})
    _LAST_USAGE.clear()
    _LAST_USAGE.update(
        {
            "model": str(data.get("model") or model),
            **totals,
            "requests": rounds + 1,
            "seconds": round(time.monotonic() - started, 2),
        }
    )
    return _noted(_final_text(data, choice, message), note, purpose)
