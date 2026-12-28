from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.llms import MockLLM

from scripts import llm, utils
from scripts.main_theme_extractor_tool import ThemeExtractorTool
from scripts.sources.google_scholar import GoogleScholarSource


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.mark.parametrize("model_id", ["model-a", "model-b"])
def test_model_and_key_come_from_the_environment(monkeypatch, model_id):
    monkeypatch.setenv("LLM_MODEL", model_id)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    with patch.object(llm, "Anthropic") as client:
        assert llm.gen_llm() is client.return_value
    assert client.call_args.kwargs["model"] == model_id
    assert client.call_args.kwargs["api_key"] == "env-key"


def test_explicit_key_is_used_when_given(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "model-a")
    with patch.object(llm, "Anthropic") as client:
        llm.gen_llm("sidebar-key")
    assert client.call_args.kwargs["api_key"] == "sidebar-key"


def test_missing_model_raises_a_clear_error():
    with pytest.raises(ValueError, match="LLM_MODEL"):
        llm.gen_llm("key")


def test_missing_key_raises_a_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "model-a")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        llm.gen_llm()


def test_theme_extractor_uses_the_client_answer():
    client = MagicMock()
    client.complete.return_value.text = "  lung nodule segmentation \n"
    question = "How are lung nodules segmented?"
    assert ThemeExtractorTool(client).extract_theme(question) == "lung nodule segmentation"
    assert question in client.complete.call_args.args[0]


def test_agent_runs_with_a_mocked_client(monkeypatch):
    class FakeLLM(MockLLM):
        def _generate_text(self, length):
            return "Thought: I can answer.\nAnswer: mocked answer"

    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: FakeLLM(max_tokens=100))
    tools = utils.get_tools_list([GoogleScholarSource("serpapi-key")])
    agent = utils.create_agent(tools)
    response = utils.run_agent(agent, "Any question?", utils.create_memory())
    assert {tool.metadata.name for tool in tools} == {"google_scholar_query", "extract_theme"}
    assert str(response) == "mocked answer"


def test_the_agent_knows_todays_date(monkeypatch):
    """Without the date, the model cannot turn "this year" into a year for the search."""
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: MockLLM())
    agent = utils.create_agent([])
    assert f"Today's date is {date.today().isoformat()}." in agent.system_prompt
