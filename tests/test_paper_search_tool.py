"""The agent's search tool, over fake sources."""
import threading
import time
from datetime import datetime

import pytest

from scripts import paper_search_tool
from scripts.errors import SearchError, SearchNetworkError, user_message
from scripts.paper_search_tool import PaperSearchTool
from scripts.sources import Paper
from scripts.sources.fake import FakeSource

YEAR = datetime.now().year


def paper(title, **fields):
    return Paper(**{"title": title, "year": YEAR, "source": "x", "authors": ("Ana Lima",), **fields})


def source(name, *titles, error=None, **fields):
    return FakeSource([paper(title, **fields) for title in titles], name=name, error=error)


def down(name):
    return source(name, error=SearchNetworkError("down", user_message=f"{name} is down."))


def titles(result):
    return [item["title"] for item in result["papers"]]


# One source or several

def test_the_agent_can_search_one_source():
    alpha, beta = source("alpha", "Soil A"), source("beta", "Soil B")
    result = PaperSearchTool([alpha, beta]).search_papers("soil", sources=["beta"])
    assert titles(result) == ["Soil B"]
    assert alpha.queries == []


@pytest.mark.parametrize("chosen", [["alpha", "beta"], None, [], "alpha, beta", ["Alpha", "BETA", "beta"]])
def test_the_agent_can_search_several_sources(chosen):
    sources = [source("alpha", "Soil A"), source("beta", "Soil B")]
    result = PaperSearchTool(sources).search_papers("soil", sources=chosen)
    assert titles(result) == ["Soil A", "Soil B"]
    assert [item["sources"] for item in result["papers"]] == [["Alpha"], ["Beta"]]
    assert "unavailable_sources" not in result


def test_an_unknown_source_is_refused_with_the_known_ones():
    with pytest.raises(ValueError, match="Unknown sources: scopus. Available: alpha"):
        PaperSearchTool([source("alpha")]).search_papers("soil", sources=["scopus", "alpha"])


def test_a_repeated_paper_appears_once_with_all_its_sources():
    sources = [source("alpha", "Soil A", doi="10.1/a"), source("beta", "Soil A", doi="10.1/a")]
    [found] = PaperSearchTool(sources).search_papers("soil")["papers"]
    assert found["sources"] == ["Alpha", "Beta"]


def test_the_number_of_papers_is_the_total_of_all_sources():
    sources = [source(name, *(f"Soil {name} {i}" for i in range(30))) for name in ("alpha", "beta")]
    tool = PaperSearchTool(sources)
    assert len(tool.search_papers("soil", num_papers=3)["papers"]) == 3
    assert len(tool.search_papers("soil", num_papers=500)["papers"]) == paper_search_tool.MAX_PAPERS


@pytest.mark.parametrize("years, found", [
    ({}, [YEAR]), ({"year_from": 2015, "year_to": 2018}, [2016]), ({"year_from": 2016}, [YEAR, 2016]),
])
def test_the_years_apply_to_every_source(years, found):
    sources = [FakeSource([paper(f"Soil {name} {year}", year=year) for year in (YEAR, 2016, 1990)], name=name)
               for name in ("alpha", "beta")]
    result = PaperSearchTool(sources).search_papers("soil", num_papers=20, **years)
    assert sorted({item["year"] for item in result["papers"]}, reverse=True) == found


def test_what_the_agent_reads_of_a_paper():
    long = paper("Soil A", authors=[f"Author {i}" for i in range(50)], abstract="word " * 1000, doi="10.1/a",
                 url="https://example.org/a")
    [found] = PaperSearchTool([FakeSource([long], name="alpha")]).search_papers("soil")["papers"]
    assert set(found) == {"title", "authors", "year", "abstract", "doi", "url", "sources"}
    assert found["authors"][-1] == "and 40 more"
    assert len(found["abstract"]) <= paper_search_tool.MAX_ABSTRACT + 2


# Failures

def test_a_source_that_fails_does_not_lose_the_others():
    result = PaperSearchTool([down("alpha"), source("beta", "Soil B")]).search_papers("soil")
    assert titles(result) == ["Soil B"]
    assert result["unavailable_sources"] == {"Alpha": "alpha is down."}


def test_the_other_sources_replace_the_chosen_ones_when_they_fail():
    log = []
    tool = PaperSearchTool([down("alpha"), source("beta", "Soil B")], log)
    result = tool.search_papers("soil", sources=["alpha"])
    assert titles(result) == ["Soil B"]
    assert result["unavailable_sources"] == {"Alpha": "alpha is down."}
    assert log[0]["sources"] == ["alpha", "beta"]


def test_no_match_in_the_chosen_source_does_not_search_the_others():
    beta = source("beta", "Soil B")
    assert PaperSearchTool([source("alpha"), beta]).search_papers("soil", sources=["alpha"]) == {"papers": []}
    assert beta.queries == []


def test_the_search_fails_only_when_every_source_fails():
    with pytest.raises(SearchNetworkError) as raised:
        PaperSearchTool([down("alpha")]).search_papers("soil")
    assert user_message(raised.value) == "alpha is down."
    with pytest.raises(SearchError) as raised:
        PaperSearchTool([down("alpha"), down("beta")]).search_papers("soil")
    assert user_message(raised.value) == (
        "None of the search sources is returning results right now (Alpha, Beta). Try again in a few minutes.")


class SlowSource(FakeSource):
    release = None

    def search(self, *args, **kwargs):
        self.release.wait(10)
        return super().search(*args, **kwargs)


@pytest.fixture
def slow():
    source = SlowSource([paper("Soil slow")], name="slow")
    source.release = threading.Event()
    yield source
    source.release.set()


def test_a_slow_source_is_left_behind_when_others_have_papers(monkeypatch, slow):
    monkeypatch.setattr(paper_search_tool, "PATIENCE_SECONDS", 0.1)
    started = time.monotonic()
    result = PaperSearchTool([slow, source("beta", "Soil B")]).search_papers("soil")
    assert time.monotonic() - started < 2
    assert titles(result) == ["Soil B"]
    assert result["unavailable_sources"] == {"Slow": "Slow did not answer in time."}


def test_a_slow_source_is_awaited_when_the_others_found_nothing(monkeypatch, slow):
    monkeypatch.setattr(paper_search_tool, "PATIENCE_SECONDS", 0.1)
    threading.Timer(0.4, slow.release.set).start()
    assert titles(PaperSearchTool([slow, source("beta")]).search_papers("soil")) == ["Soil slow"]


# What the model reads, and the log

def test_the_description_has_only_the_enabled_sources_and_what_they_are_good_for():
    alpha = source("alpha")
    alpha.good_for = "Everything about soil."
    [tool] = PaperSearchTool([alpha]).to_tool_list()
    assert tool.metadata.name == "search_papers"
    assert "- alpha (Alpha): Everything about soil." in tool.metadata.description
    assert "PubMed" not in tool.metadata.description
    schema = tool.metadata.get_parameters_dict()
    assert set(schema["properties"]) == {"query", "sources", "num_papers", "year_from", "year_to"}
    assert schema["required"] == ["query"]


def test_every_search_is_logged():
    log = []
    tool = PaperSearchTool([source("alpha", "Soil A")], log)
    tool.search_papers("soil", num_papers=3, year_from=2020, year_to=YEAR)
    assert log == [{"query": "soil", "sources": ["alpha"], "num_papers": 3, "year_from": 2020, "year_to": YEAR,
                    "papers": 1}]
    with pytest.raises(SearchError):
        PaperSearchTool([down("alpha")], log).search_papers("soil")
    assert log[1]["papers"] is None
