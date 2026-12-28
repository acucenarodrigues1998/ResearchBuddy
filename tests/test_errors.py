import io
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
import requests
from llama_index.core.llms import MockLLM
from streamlit.testing.v1 import AppTest

from scripts import logs, utils
from scripts.errors import UNEXPECTED_MESSAGE
from scripts.sources import google_scholar

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
ANTHROPIC_KEY = "anthropic-key-without-a-known-format"
SERPAPI_KEY = "serpapi-key-without-a-known-format"
LEAK = f"failed with {ANTHROPIC_KEY} at /search.json?api_key={SERPAPI_KEY}&q=x"

SEARCH = 'Thought: I need a tool.\nAction: google_scholar_query\nAction Input: {"query": "lungs"}'
THEME = 'Thought: I need a tool.\nAction: extract_theme\nAction Input: {"query": "lungs"}'
ANSWER = "Thought: I can answer.\nAnswer: mocked answer"
PAPERS = {"organic_results": [{"title": "paper"}]}


def reply(status=200, data=None):
    return MagicMock(status_code=status, json=MagicMock(return_value=data or {}))


def api_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(LEAK, response=httpx2.Response(status, request=request), body=None)


def connection_error():
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIConnectionError(message=LEAK, request=request)


@pytest.fixture
def log():
    """Collect everything that the app's log format writes, from all loggers at DEBUG level."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logs.JsonFormatter())
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield stream
    root.setLevel(level)
    root.removeHandler(handler)


@pytest.fixture
def ask(monkeypatch, log):
    """Ask a question in the real app. `steps` are the model's outputs, `search` is SerpAPI's reply."""
    def _ask(steps, search=None, complete_error=None):
        steps = iter(steps)
        calls = []

        class ScriptedLLM(MockLLM):
            def _generate_text(self, length):
                return calls[-1]

            async def astream_chat(self, messages, **kwargs):
                step = next(steps)
                if isinstance(step, Exception):
                    raise step
                calls.append(step)
                return await super().astream_chat(messages, **kwargs)

            def complete(self, *args, **kwargs):
                raise complete_error

        monkeypatch.setenv("LLM_MODEL", "model-a")
        monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
        monkeypatch.setenv("SERPAPI_API_KEY", SERPAPI_KEY)
        monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: ScriptedLLM(max_tokens=200))
        monkeypatch.setattr(google_scholar, "BACKOFF_SECONDS", 0)
        monkeypatch.setattr(google_scholar.requests, "get", MagicMock(side_effect=search))
        session = AppTest.from_file(APP_PATH, default_timeout=60).run()
        session.chat_input[0].set_value("Any question?").run()
        assert not session.exception
        return session.chat_message[-1].markdown[0].value
    return _ask


FAILURES = {
    "no papers": ({"steps": [SEARCH, ANSWER], "search": [reply()]}, "couldn't find any papers"),
    "serpapi auth": ({"steps": [SEARCH], "search": [reply(401)]}, "SerpAPI rejected the API key"),
    "serpapi rate limit": ({"steps": [SEARCH], "search": [reply(429)]}, "SerpAPI search limit"),
    "serpapi network": ({"steps": [SEARCH], "search": [requests.ConnectionError(LEAK)] * 3}, "connect to SerpAPI"),
    "serpapi server": ({"steps": [SEARCH], "search": [reply(500)] * 3}, "SerpAPI could not complete"),
    "anthropic auth": ({"steps": [api_error(anthropic.AuthenticationError, 401)]}, "Anthropic rejected the API key"),
    "anthropic rate limit": ({"steps": [api_error(anthropic.RateLimitError, 429)]}, "Anthropic usage limit"),
    "anthropic network": ({"steps": [connection_error()]}, "connect to Anthropic"),
    "anthropic model": ({"steps": [api_error(anthropic.NotFoundError, 404)]}, "LLM_MODEL"),
    "anthropic server": ({"steps": [api_error(anthropic.InternalServerError, 500)]}, "Anthropic could not complete"),
    "unexpected": ({"steps": [RuntimeError(LEAK)]}, UNEXPECTED_MESSAGE),
}


@pytest.mark.parametrize("scenario, expected", FAILURES.values(), ids=FAILURES.keys())
def test_each_failure_has_its_own_message_and_never_leaks_keys(ask, log, scenario, expected):
    message = ask(**scenario)
    assert expected in message
    others = [text for _, text in FAILURES.values() if text != expected]
    assert not any(text in message for text in others)

    written = log.getvalue()
    for key in (ANTHROPIC_KEY, SERPAPI_KEY):
        assert key not in message
        assert key not in written
    entries = [json.loads(line) for line in written.splitlines()]
    assert any(entry["logger"] == "researchbuddy.app" and entry["error_type"] for entry in entries)


def test_model_error_inside_a_tool_is_reported(ask):
    error = api_error(anthropic.RateLimitError, 429)
    assert "Anthropic usage limit" in ask([THEME], complete_error=error)


def test_failed_search_is_ignored_when_papers_were_already_found(ask):
    assert ask([SEARCH, SEARCH, ANSWER], search=[reply(data=PAPERS), reply(429)]) == "mocked answer"


def test_empty_search_is_ignored_when_another_one_finds_papers(ask):
    assert ask([SEARCH, SEARCH, ANSWER], search=[reply(), reply(data=PAPERS)]) == "mocked answer"


@pytest.mark.parametrize("key", ["sk-ant-api03-abc_DEF-123", "0123456789abcdef" * 4])
def test_known_key_formats_are_redacted_in_every_field(log, key):
    try:
        raise RuntimeError(f"traceback {key}")
    except RuntimeError:
        logging.getLogger("any.library").exception("message %s", key, extra={"detail": {"key": key}})
    entry = json.loads(log.getvalue())
    assert key not in log.getvalue()
    assert entry["message"] == "message ***"
    assert "RuntimeError: traceback ***" in entry["exception"]


def test_setup_logging_adds_one_handler_and_drops_plain_ones(monkeypatch):
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [logging.StreamHandler()])
    logs.setup_logging()
    logs.setup_logging()
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, logs.JsonFormatter)


@pytest.mark.parametrize("value, expected", [(None, False), ("", False), ("false", False), ("0", False),
                                             ("true", True), ("1", True)])
def test_verbose_is_off_by_default_and_configurable(monkeypatch, value, expected):
    monkeypatch.delenv("AGENT_VERBOSE", raising=False)
    if value is not None:
        monkeypatch.setenv("AGENT_VERBOSE", value)
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: MockLLM())
    agent = utils.create_agent([])
    assert agent._verbose is expected
