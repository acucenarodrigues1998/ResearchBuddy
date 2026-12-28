import json
from unittest.mock import MagicMock

import pytest
from llama_index.core.llms import MockLLM

from scripts import golden_set, run_records, utils
from scripts import google_scholar_tool as scholar
from scripts import search_fixtures as fixtures
from scripts.sources import google_scholar

CASE_ID = "cancer_nodules_ct"
API_KEY = "secret-serpapi-key"


@pytest.fixture
def no_live_search(monkeypatch):
    """Fail if anything tries a live SerpApi request. The conftest guard also blocks the network."""
    get = MagicMock(side_effect=AssertionError("live SerpApi request in replay mode"))
    monkeypatch.setattr(google_scholar.requests, "get", get)
    return get


@pytest.fixture
def replay():
    return fixtures.SearchReplay.from_file(fixtures.fixture_path(fixtures.get_case(CASE_ID)))


def test_every_golden_set_case_has_a_valid_fixture():
    cases = fixtures.load_golden_set()
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        fixture = json.loads(fixtures.fixture_path(case).read_text(encoding="utf-8"))
        assert fixture["format_version"] == fixtures.FORMAT_VERSION
        assert (fixture["id"], fixture["question"]) == (case["id"], case["question"])
        assert fixture["requests"]
        for request in fixture["requests"]:
            assert set(request["params"]) <= set(fixtures.KEPT_PARAMS)
            assert set(request["response"]) <= set(fixtures.KEPT_RESPONSE_KEYS)
        assert "api_key" not in json.dumps(fixture)


def test_cancer_nodules_case_returns_five_papers_from_its_fixture(no_live_search, replay):
    tool = scholar.GoogleScholarToolSpec(replay=replay)
    papers = tool.google_scholar_query("any query the model writes", num_papers=5)
    recorded = replay.fixture["requests"][0]["response"]["organic_results"]
    assert [paper["title"] for paper in papers] == [result["title"] for result in recorded[:5]]
    assert all(paper["url"] for paper in papers)
    assert not no_live_search.called


def test_replay_gives_the_same_results_every_time(no_live_search, replay):
    first = scholar.GoogleScholarToolSpec(replay=replay).google_scholar_query("q", num_papers=5)
    replay.position = 0
    assert scholar.GoogleScholarToolSpec(replay=replay).google_scholar_query("other q", num_papers=5) == first


def test_replay_never_falls_back_to_the_live_api(no_live_search, replay):
    tool = scholar.GoogleScholarToolSpec(API_KEY, replay=replay)
    tool.google_scholar_query("q")
    with pytest.raises(fixtures.ReplayError):
        tool.google_scholar_query("a search that was not recorded")
    assert not no_live_search.called


def test_unknown_format_version_is_refused():
    with pytest.raises(ValueError, match="format"):
        fixtures.SearchReplay({"format_version": 99, "requests": []})


def test_recording_saves_a_fixture_without_the_key_that_replays_the_same_papers(monkeypatch, tmp_path):
    page = {
        "organic_results": [{"title": f"paper-{i}", "snippet": "s", "link": f"https://example.com/{i}"}
                            for i in range(10)],
        "serpapi_pagination": {"next": "https://serpapi.com/search.json?start=10"},
        "search_metadata": {"id": "dropped"},
    }
    monkeypatch.setattr(google_scholar.requests, "get", MagicMock(return_value=MagicMock(
        status_code=200, json=MagicMock(return_value=page))))
    case = {"id": "test", "question": "A question?"}
    recorder = fixtures.SearchRecorder(case)
    live = scholar.GoogleScholarToolSpec(API_KEY, recorder=recorder).google_scholar_query("q", num_papers=5)

    path = recorder.save(tmp_path / "test.json", secrets=(API_KEY,))
    text = path.read_text(encoding="utf-8")
    assert API_KEY not in text
    assert "search_metadata" not in text

    monkeypatch.setattr(google_scholar.requests, "get", MagicMock(side_effect=AssertionError("live request")))
    replay = fixtures.SearchReplay.from_file(path)
    assert scholar.GoogleScholarToolSpec(replay=replay).google_scholar_query("q", num_papers=5) == live


def test_recorder_refuses_to_save_a_key(tmp_path):
    recorder = fixtures.SearchRecorder({"id": "test", "question": "q"})
    recorder.add({"q": "q"}, {"organic_results": [{"title": f"leaked {API_KEY}"}]})
    with pytest.raises(ValueError, match="API key"):
        recorder.save(tmp_path / "test.json", secrets=(API_KEY,))
    assert not (tmp_path / "test.json").exists()


def test_recorder_refuses_an_empty_run(tmp_path):
    with pytest.raises(ValueError, match="no searches"):
        fixtures.SearchRecorder({"id": "test", "question": "q"}).save(tmp_path / "test.json")


def test_cancer_nodules_case_runs_the_agent_from_its_fixture(monkeypatch, tmp_path, no_live_search, capsys):
    """The whole agent, with a scripted model in place of Claude and no SerpApi key."""
    search = ('Thought: I need papers.\nAction: google_scholar_query\n'
              'Action Input: {"query": "cancer nodule segmentation CT", "num_papers": 5}')
    steps = iter([search, "Thought: I can answer.\nAnswer: replayed answer"])
    observations = []
    calls = []

    class ScriptedLLM(MockLLM):
        def _generate_text(self, length):
            return calls[-1]

        async def astream_chat(self, messages, **kwargs):
            observations.extend(str(message.content) for message in messages)
            calls.append(next(steps))
            return await super().astream_chat(messages, **kwargs)

    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "model-a")
    monkeypatch.setattr(run_records, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: ScriptedLLM(max_tokens=200))
    response = golden_set.main(["replay", CASE_ID])

    assert "replayed answer" in str(response)
    assert "Replayed 1 search(es)" in capsys.readouterr().out
    fixture = json.loads(fixtures.fixture_path(fixtures.get_case(CASE_ID)).read_text(encoding="utf-8"))
    titles = [result["title"] for result in fixture["requests"][0]["response"]["organic_results"]]
    seen = "\n".join(observations)
    assert all(title in seen for title in titles[:5])
    assert not any(title in seen for title in titles[5:])
    assert not no_live_search.called
