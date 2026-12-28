"""The app works with or without the SerpAPI key: Google Scholar is enabled only when the key is set."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from llama_index.core.llms import MockLLM
from streamlit.testing.v1 import AppTest

from scripts import utils
from scripts.sources import google_scholar

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
NO_SOURCE = "No search source is enabled"


@pytest.fixture
def model(monkeypatch):
    """Mock the model and count its calls. An empty value is set, not deleted: load_dotenv keeps it, so a local
    .env file cannot add the SerpAPI key back."""
    calls = []

    class CountingLLM(MockLLM):
        def _generate_text(self, length):
            calls.append(length)
            return "Thought: I can answer.\nAnswer: mocked answer"

    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.setenv("SERPAPI_API_KEY", "")
    monkeypatch.delenv("SEARCH_SOURCES", raising=False)
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: CountingLLM(max_tokens=100))
    monkeypatch.setattr(google_scholar.requests, "get", MagicMock(side_effect=AssertionError("live SerpApi request")))
    return calls


def open_app(serpapi_in_sidebar=""):
    session = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not session.exception
    if serpapi_in_sidebar:
        session.sidebar.text_input[1].input(serpapi_in_sidebar).run()
    return session


def sidebar_text(session):
    return " ".join(caption.value for caption in session.sidebar.caption)


def answers(session):
    return [block.value for message in session.chat_message for block in message.markdown]


def test_without_the_key_the_app_opens_and_says_no_source_is_enabled(model):
    session = open_app()
    assert not session.error
    assert "Search sources: none" in sidebar_text(session)
    assert any(NO_SOURCE in text for text in answers(session))


def test_without_the_key_a_question_gets_the_notice_and_never_reaches_the_model(model):
    session = open_app()
    session.chat_input[0].set_value("What is new in soil carbon research?").run()
    assert not session.exception
    texts = answers(session)
    assert "What is new in soil carbon research?" in texts
    assert NO_SOURCE in texts[-1]
    assert model == []


def test_with_the_key_in_the_environment_google_scholar_is_enabled(model, monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "serpapi-key")
    session = open_app()
    assert "Search sources: google_scholar" in sidebar_text(session)
    session.chat_input[0].set_value("Any question?").run()
    assert not session.exception
    assert session.session_state["messages"][-1] == {"role": "assistant", "content": "mocked answer"}
    assert model


def test_a_key_typed_in_the_sidebar_enables_google_scholar(model):
    session = open_app(serpapi_in_sidebar="serpapi-key")
    assert "Search sources: google_scholar" in sidebar_text(session)
    assert not any(NO_SOURCE in text for text in answers(session))


def test_an_unknown_source_in_the_configuration_is_reported(model, monkeypatch):
    monkeypatch.setenv("SEARCH_SOURCES", "nonexistent")
    session = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not session.exception
    assert "Unknown search source 'nonexistent'" in session.error[0].value
