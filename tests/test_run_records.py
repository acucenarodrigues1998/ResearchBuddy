import asyncio
import json
from unittest.mock import MagicMock

import pytest
from anthropic.resources.messages import AsyncMessages, Messages
from anthropic.types import Message, RawMessageStartEvent
from llama_index.core.llms import MockLLM

from scripts import prompts, run_records, transcripts, utils
from scripts.sources import google_scholar

FIELDS = {
    "record_version", "run_id", "timestamp", "set", "case_id", "mode", "model_requested", "models_returned",
    "model_calls", "prompt_version", "prompt_hash", "prompt_date", "generation", "fixture_path", "fixture_sha256",
    "code", "turns",
}


@pytest.fixture
def scripted_model(monkeypatch):
    """Replace Claude with a model that searches once per turn, then answers with the same text every time."""
    calls = []

    class ScriptedLLM(MockLLM):
        def _generate_text(self, length):
            return calls[-1]

        async def astream_chat(self, messages, **kwargs):
            searched = "Observation" in str(messages[-1].content)
            calls.append("Thought: I can answer.\nAnswer: same answer" if searched else
                         'Thought: I need papers.\nAction: google_scholar_query\n'
                         'Action Input: {"query": "crop yields", "num_papers": 3, "year_from": 2018}')
            return await super().astream_chat(messages, **kwargs)

    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: ScriptedLLM(max_tokens=200))
    monkeypatch.setattr(google_scholar.requests, "get", MagicMock(side_effect=AssertionError("live SerpApi request")))


def replay_records(runs_dir, transcript_id):
    assert transcripts.main(["replay", transcript_id]) == 0
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(runs_dir.glob(f"*-regression-replay*/{transcript_id}.json"))]


def test_each_run_writes_one_record_with_every_field(scripted_model, runs_dir):
    [record] = replay_records(runs_dir, "followup_year_range")

    assert set(record) == FIELDS
    assert (record["set"], record["case_id"], record["mode"]) == ("regression", "followup_year_range", "replay")
    assert record["model_requested"] == "model-a"
    assert (record["prompt_version"], record["prompt_hash"]) == (prompts.PROMPT_VERSION, prompts.prompt_hash())
    assert record["fixture_path"] == "transcripts/fixtures/followup_year_range.json"
    fixture = run_records.ROOT / record["fixture_path"]
    assert record["fixture_sha256"] == run_records.file_sha256(fixture)
    assert set(record["code"]) == {"git_commit", "git_dirty", *run_records.PACKAGES}

    assert [turn["output"] for turn in record["turns"]] == ["same answer", "same answer"]
    for turn in record["turns"]:
        [search] = turn["searches"]
        assert search["query"] == "crop yields"
        assert (search["num_papers"], search["year_from"], search["papers"]) == (3, 2018, 3)


def test_two_runs_can_be_compared_field_by_field(scripted_model, runs_dir, monkeypatch, capsys):
    replay_records(runs_dir, "followup_year_range")
    current = prompts.PROMPT_VERSION
    monkeypatch.setattr(prompts, "PROMPT_VERSION", f"{current}-later")  # a later run with another prompt version
    first, second = replay_records(runs_dir, "followup_year_range")

    # Same model, settings, fixture, code and outputs: only the prompt version differs
    assert run_records.diff(first, second) == [("prompt_version", current, f"{current}-later")]

    paths = sorted(runs_dir.glob("*-regression-replay*/followup_year_range.json"))
    assert run_records.main(["diff", str(paths[0]), str(paths[1])]) == 1
    out = capsys.readouterr().out
    assert "1 differ" in out and f'prompt_version\n  A: "{current}"\n  B: "{current}-later"' in out


def test_diff_shows_nested_fields_and_fields_only_one_record_has():
    first = {"run_id": "a", "generation": [{"temperature": 0.1}], "turns": [{"output": "x"}]}
    second = {"run_id": "b", "generation": [{"temperature": 0.5}], "turns": [{"output": "x"}], "extra": 1}
    assert run_records.diff(first, second) == [
        ("extra", run_records.MISSING, 1),
        ("generation.0.temperature", 0.1, 0.5),
    ]


def test_the_settings_sent_to_the_api_and_the_model_it_returns_are_captured(monkeypatch):
    message = Message.model_construct(model="claude-model-a-20261201")
    start = RawMessageStartEvent.model_construct(type="message_start", message=message)

    async def stream():
        yield start
        yield "other event"

    async def fake_async_create(self, **kwargs):
        return stream()

    def fake_sync_create(self, **kwargs):
        return message

    monkeypatch.setattr(AsyncMessages, "create", fake_async_create)
    monkeypatch.setattr(Messages, "create", fake_sync_create)
    settings = {"model": "model-a", "temperature": 0.1, "max_tokens": 8192}

    async def consume():
        response = await AsyncMessages.create(None, messages=[], system="s", stream=True, **settings)
        return [event async for event in response]

    with run_records.capture_model_calls() as calls:
        events = asyncio.run(consume())
        Messages.create(None, messages=[], **settings)

    assert events == [start, "other event"]  # the agent receives the stream unchanged
    assert len(calls.calls) == 2
    assert calls.models_returned == ["claude-model-a-20261201"]
    assert calls.generation == [settings]  # the conversation and the stream flag are left out
    assert AsyncMessages.create is fake_async_create and Messages.create is fake_sync_create
