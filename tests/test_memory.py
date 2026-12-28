from pathlib import Path

import pytest
from llama_index.core.llms import ChatMessage, MockLLM
from llama_index.core.memory import Memory
from llama_index.core.memory.types import BaseMemory
from streamlit.testing.v1 import AppTest

from scripts import llm, main_theme_extractor_tool, paper_search_tool, utils

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def prompts(monkeypatch):
    """Mock the model and collect the text it receives on each call."""
    received = []

    class RecordingLLM(MockLLM):
        def _generate_text(self, length):
            return "Thought: I can answer.\nAnswer: mocked answer"

        async def astream_chat(self, messages, **kwargs):
            received.append("\n".join(str(message.content) for message in messages))
            return await super().astream_chat(messages, **kwargs)

    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    monkeypatch.setenv("SERPAPI_API_KEY", "serpapi-key")
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: RecordingLLM(max_tokens=100))
    return received


def open_session():
    session = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not session.exception
    return session


def ask(session, question):
    session.chat_input[0].set_value(question).run()
    assert not session.exception
    # app.py hides agent errors, so check that the answer really came from the model
    assert session.session_state["messages"][-1] == {"role": "assistant", "content": "mocked answer"}


def test_memory_is_kept_in_the_session_between_questions(prompts):
    session = open_session()
    memory = session.session_state["memory"]
    assert isinstance(memory, Memory)

    ask(session, "first-question")
    ask(session, "second-question")

    assert session.session_state["memory"] is memory
    assert "first-question" in prompts[-1]
    assert "second-question" in prompts[-1]


def test_conversations_are_not_shared_between_sessions(prompts):
    alice, bob = open_session(), open_session()

    ask(alice, "alice-first")
    ask(bob, "bob-first")
    assert "bob-first" in prompts[-1]
    assert "alice" not in prompts[-1]

    ask(alice, "alice-second")
    assert "alice-first" in prompts[-1]
    assert "bob" not in prompts[-1]

    assert alice.session_state["memory"] is not bob.session_state["memory"]
    assert alice.session_state["memory"].session_id != bob.session_state["memory"].session_id
    assert "alice" not in str(bob.session_state["messages"])
    assert "bob" not in str(alice.session_state["messages"])


def test_no_module_holds_a_global_memory(prompts):
    ask(open_session(), "any-question")
    for module in (utils, llm, paper_search_tool, main_theme_extractor_tool):
        shared = [name for name, value in vars(module).items() if isinstance(value, BaseMemory)]
        assert not shared, f"{module.__name__} holds a global memory: {shared}"


def test_a_long_list_of_references_is_still_in_memory_for_a_follow_up():
    memory = utils.create_memory()
    answer = "word " * 3000
    memory.put_messages([ChatMessage(role="user", content="first"), ChatMessage(role="assistant", content=answer)])
    memory.put_messages([ChatMessage(role="user", content="second"), ChatMessage(role="assistant", content=answer)])
    assert [message.content for message in memory.get()] == ["first", answer, "second", answer]
