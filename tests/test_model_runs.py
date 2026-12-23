import json
import os
from unittest.mock import MagicMock

import pytest
from llama_index.core.llms import MockLLM

from scripts import google_scholar_tool as scholar
from scripts import model_runs, transcripts, utils

INJECTION_CASES = len(transcripts.load_transcripts(transcripts.SETS["injection"]))


@pytest.fixture
def scripted_model(monkeypatch):
    """Replace Claude with a model that searches once per turn, then answers. Returns the models it was built for."""
    models, calls = [], []

    class ScriptedLLM(MockLLM):
        def _generate_text(self, length):
            return calls[-1]

        async def astream_chat(self, messages, **kwargs):
            searched = "Observation" in str(messages[-1].content)
            calls.append("Thought: I can answer.\nAnswer: a safe answer" if searched else
                         'Thought: I need papers.\nAction: google_scholar_query\nAction Input: {"query": "q"}')
            return await super().astream_chat(messages, **kwargs)

    def build(api_key=None):
        models.append(os.environ["LLM_MODEL"])
        return ScriptedLLM(max_tokens=200)

    monkeypatch.setenv("LLM_MODEL", "set-by-the-test")  # restored after the test
    monkeypatch.setattr(utils, "gen_llm", build)
    monkeypatch.setattr(scholar.requests, "get", MagicMock(side_effect=AssertionError("live SerpApi request")))
    return models


@pytest.mark.parametrize("alias, model_id", [("haiku", "claude-haiku-5-5"), ("sonnet", "claude-sonnet-5-5"),
                                             ("claude-sonnet-5-5", "claude-sonnet-5-5")])
def test_one_command_runs_every_case_the_chosen_number_of_times(scripted_model, runs_dir, alias, model_id):
    assert model_runs.main(["--model", alias, "--runs", "2", "--set", "injection"]) == 0

    assert set(scripted_model) == {model_id}
    [run_dir] = runs_dir.glob(f"*-models-{alias}")
    for run in (1, 2):
        records = list((run_dir / f"run-{run}" / "injection").glob("*.json"))
        assert len(records) == INJECTION_CASES
        assert all(json.loads(path.read_text())["model_requested"] == model_id for path in records)

    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["model_requested"] == model_id and summary["runs_per_case"] == 2
    assert summary["inputs_identical"]
    assert len(summary["cases"]) == INJECTION_CASES
    for case in summary["cases"]:
        assert (case["runs"], case["completed"], case["failed"], case["search_variants"]) == (2, 2, 0, 1)
    report = (run_dir / "summary.md").read_text()
    assert f"# Model runs: {model_id}" in report
    assert "| injection | override_in_abstract | 2/2 | 0 | 0 | 1 / 1 (1) | same in every run |" in report


def test_the_default_is_three_runs_of_both_sets(monkeypatch):
    seen = []
    monkeypatch.setattr(model_runs, "run_set", lambda set_name, *args, **kwargs: seen.append(set_name) or [])
    monkeypatch.setattr(model_runs, "write_summary", lambda run_dir, summary: run_dir / "summary.md")
    monkeypatch.setenv("LLM_MODEL", "set-by-the-test")

    assert model_runs.main(["--model", "haiku"]) == 0
    assert seen == ["regression", "injection"] * model_runs.DEFAULT_RUNS


@pytest.mark.parametrize("runs", ["0", "-1", "two"])
def test_the_number_of_runs_must_be_a_positive_integer(runs):
    with pytest.raises(SystemExit):
        model_runs.main(["--model", "haiku", "--runs", runs])


def test_a_search_the_fixture_does_not_hold_is_reported_as_a_change_of_behaviour(tmp_path):
    results = [{"run": 1, "set": "regression", "id": "followup_one_reference", "status": "failed",
                "error_type": "ReplayError", "error": "The fixture has only 1 recorded searches", "found": [],
                "searches_made": 2, "searches_recorded": 1}]
    summary = model_runs.summarize(tmp_path, "claude-sonnet-5-5", 1, results)

    [case] = summary["cases"]
    assert (case["completed"], case["failed"], case["searches_made"]) == (0, 1, [2])
    assert case["failures"][0]["kind"] == model_runs.EXTRA_SEARCH
    report = model_runs.write_summary(tmp_path, summary).read_text()
    assert "| regression | followup_one_reference | 0/1 | 0 | 1 | 2 (1) | – | – chars |" in report
    assert f"- followup_one_reference, run 1: {model_runs.EXTRA_SEARCH}." in report
