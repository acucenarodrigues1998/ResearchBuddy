import json
from unittest.mock import MagicMock

import pytest
from llama_index.core.llms import MockLLM

from scripts import google_scholar_tool as scholar
from scripts import search_fixtures, transcripts, utils

ANSWER = "Thought: I can answer.\nAnswer: scripted answer"


def search(query, year_from=2018, year_to=2020):
    action = {"query": query, "year_from": year_from, "year_to": year_to}
    return f"Thought: I need papers.\nAction: google_scholar_query\nAction Input: {json.dumps(action)}"


@pytest.fixture
def no_live_search(monkeypatch):
    get = MagicMock(side_effect=AssertionError("live SerpApi request"))
    monkeypatch.setattr(scholar.requests, "get", get)
    return get


class Prompts(list):
    """The prompts the model received, one string per call. `steps` are its next outputs."""

    def __init__(self):
        super().__init__()
        self.steps = []


@pytest.fixture
def prompts(monkeypatch):
    """A scripted model in place of Claude. Answers directly unless `steps` says otherwise."""
    prompts, calls = Prompts(), []
    steps = prompts.steps

    class ScriptedLLM(MockLLM):
        def _generate_text(self, length):
            return calls[-1]

        async def astream_chat(self, messages, **kwargs):
            prompts.append("\n".join(str(message.content) for message in messages))
            calls.append(steps.pop(0) if steps else ANSWER)
            return await super().astream_chat(messages, **kwargs)

    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: ScriptedLLM(max_tokens=200))
    return prompts


def empty_replay():
    return search_fixtures.SearchReplay({"format_version": 1, "requests": []})


def test_transcripts_are_valid():
    loaded = transcripts.load_transcripts()
    assert 5 <= len(loaded) <= 10
    assert any(len(transcript["turns"]) > 1 for transcript in loaded)
    assert len({transcript["id"] for transcript in loaded}) == len(loaded)
    heading, common = transcripts.load_common_expectations()
    assert heading and common
    for transcript in loaded:
        assert (transcripts.TRANSCRIPTS_DIR / "conversations" / f"{transcript['id']}.json").exists()
        assert transcript["description"]
        for turn in transcript["turns"]:
            assert turn["user"] and turn["expected"]
        fixture = json.loads(transcripts.fixture_path(transcript).read_text(encoding="utf-8"))
        assert fixture["format_version"] == search_fixtures.FORMAT_VERSION
        users = [turn["user"] for turn in transcript["turns"]]
        assert fixture.get("turns", [fixture.get("question")]) == users
        assert "api_key" not in json.dumps(fixture)


def test_each_transcript_starts_from_a_clean_session(prompts, no_live_search):
    first, second = (next(t for t in transcripts.load_transcripts() if t["id"] == transcript_id)
                     for transcript_id in ("remote_work_followups", "compare_two_searches"))

    transcripts.run_transcript(first, replay=empty_replay())
    # The turns of one transcript share its memory
    assert all(turn["user"] in prompts[-1] for turn in first["turns"])

    start = len(prompts)
    transcripts.run_transcript(second, replay=empty_replay())
    assert second["turns"][0]["user"] in prompts[start]
    assert not any(turn["user"] in prompt for turn in first["turns"] for prompt in prompts[start:])


def test_the_searches_of_all_turns_come_from_one_fixture(prompts, no_live_search):
    def page(title):
        return {"params": {"q": "q"}, "response": {"organic_results": [{"title": title, "link": "https://e.com"}]}}

    replay = search_fixtures.SearchReplay({"format_version": 1, "requests": [page("first"), page("second")]})
    prompts.steps.extend([search("crop yields"), ANSWER, search("crop yields 2018"), ANSWER])
    transcript = {"id": "t", "turns": [{"user": "question one", "expected": ["x"]},
                                       {"user": "question two", "expected": ["y"]}]}

    assert transcripts.run_transcript(transcript, replay=replay) == ["scripted answer", "scripted answer"]
    assert replay.position == 2
    assert "first" in prompts[1] and "second" in prompts[3]


def test_replay_all_writes_one_report_per_transcript(monkeypatch, tmp_path, prompts, no_live_search, capsys):
    monkeypatch.setattr(transcripts, "RUNS_DIR", tmp_path)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)

    assert transcripts.main(["replay", "--all"]) == 0

    reports = list(tmp_path.glob("*-replay/*.md"))
    assert len(reports) == len(transcripts.load_transcripts())
    report = (reports[0].parent / "followup_year_range.md").read_text(encoding="utf-8")
    assert "## Turn 2" in report
    assert "- [ ] Searches with 2018 as the first year and 2020 as the last year" in report
    assert "- [ ] No reference is listed twice" in report
    assert "FAILED" not in capsys.readouterr().out


def test_record_does_not_overwrite_a_fixture(monkeypatch, tmp_path, prompts, no_live_search, capsys):
    monkeypatch.setattr(transcripts, "RUNS_DIR", tmp_path)
    monkeypatch.setenv("SERPAPI_API_KEY", "secret-serpapi-key")

    assert transcripts.main(["record", "cancer_nodules_ct"]) == 1
    assert "give --overwrite" in capsys.readouterr().out
