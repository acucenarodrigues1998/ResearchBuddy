from datetime import UTC, datetime

import pytest

from scripts.errors import SearchNetworkError
from scripts.sources import Paper, SearchSource, SourceRegistry, enabled_names, normalize_doi, resolve_years
from scripts.sources import registry as app_registry
from scripts.sources.fake import FakeSource
from tests.source_contract import SearchSourceContract

PAPERS = [
    Paper(title="Graph neural networks for molecule property prediction", authors=("A. Silva", "B. Chen"),
          year=2024, abstract="We apply graph neural networks to chemistry.", doi="10.1000/gnn.1", source="fake"),
    Paper(title="A survey of graph neural networks", authors=("C. Okafor",), year=2023,
          url="https://example.org/survey", source="fake"),
    Paper(title="Scaling graph neural networks to billions of edges", year=2025, source="fake"),
    Paper(title="Soil carbon in tropical forests", authors=("D. Lima",), year=2022, source="fake"),
]


class TestFakeSourceContract(SearchSourceContract):
    source_name = "fake"

    @pytest.fixture
    def source(self):
        return FakeSource(PAPERS)

    @pytest.fixture
    def empty_source(self):
        return FakeSource([])

    @pytest.fixture
    def failing_source(self):
        return FakeSource(PAPERS, error=SearchNetworkError("the fake source is down"))


def test_fake_source_matches_every_word_of_the_query():
    titles = [paper.title for paper in FakeSource(PAPERS).search("tropical soil", 5)]
    assert titles == ["Soil carbon in tropical forests"]


# Paper schema

def test_paper_normalizes_its_fields():
    paper = Paper(title="  A title ", authors=["A. Silva", " ", "B. Chen "], doi="https://doi.org/10.1000/ABC",
                  source="fake")
    assert paper.title == "A title"
    assert paper.authors == ("A. Silva", "B. Chen")
    assert paper.doi == "10.1000/abc"
    assert paper.retrieved_at.tzinfo is not None


@pytest.mark.parametrize("raw, expected", [
    (None, None), ("", None), ("10.1/X", "10.1/x"), ("doi:10.1/x", "10.1/x"), ("http://dx.doi.org/10.1/x", "10.1/x"),
])
def test_normalize_doi(raw, expected):
    assert normalize_doi(raw) == expected


@pytest.mark.parametrize("kwargs, error", [
    ({"title": " "}, ValueError),
    ({"source": ""}, ValueError),
    ({"authors": "A. Silva"}, TypeError),
    ({"year": "2024"}, TypeError),
    ({"doi": "not-a-doi"}, ValueError),
    ({"retrieved_at": datetime(2026, 1, 1)}, ValueError),
])
def test_paper_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        Paper(**{"title": "A title", "source": "fake", **kwargs})


def test_paper_to_dict_is_json_ready():
    retrieved_at = datetime(2026, 12, 1, 10, 30, tzinfo=UTC)
    paper = Paper(title="A title", authors=("A. Silva",), year=2024, source="fake", retrieved_at=retrieved_at)
    assert paper.to_dict() == {
        "title": "A title", "authors": ["A. Silva"], "year": 2024, "abstract": None, "doi": None, "url": None,
        "source": "fake", "retrieved_at": "2026-12-01T10:30:00+00:00",
    }


# Registry

@pytest.fixture
def registry():
    registry = SourceRegistry()
    registry.register("fake", lambda config: FakeSource(PAPERS))
    registry.register("other", lambda config: FakeSource(name="other"))
    return registry


def test_registry_builds_the_sources_listed_in_the_configuration(registry):
    sources = registry.from_config({"SEARCH_SOURCES": " other, fake ,other,"})
    assert [source.name for source in sources] == ["other", "fake"]
    assert all(isinstance(source, SearchSource) for source in sources)


def test_factories_receive_the_configuration():
    received = []
    registry = SourceRegistry()
    registry.register("fake", lambda config: received.append(config) or FakeSource())
    config = {"SEARCH_SOURCES": "fake", "FAKE_API_KEY": "key"}
    registry.from_config(config)
    assert received == [config]


@pytest.mark.parametrize("config", [{}, {"SEARCH_SOURCES": ""}, {"SEARCH_SOURCES": " , "}])
def test_without_a_list_every_registered_source_is_a_candidate(registry, config):
    assert enabled_names(config) == []
    assert [source.name for source in registry.from_config(config)] == ["fake", "other"]


def test_a_source_that_is_not_configured_is_left_out():
    registry = SourceRegistry()
    registry.register("needs_key", lambda config: FakeSource(name="needs_key") if config.get("KEY") else None)
    registry.register("fake", lambda config: FakeSource())
    assert [source.name for source in registry.from_config({})] == ["fake"]
    assert [source.name for source in registry.from_config({"KEY": "k"})] == ["fake", "needs_key"]
    assert registry.from_config({"SEARCH_SOURCES": "needs_key"}) == []


def test_the_open_sources_need_no_settings_and_the_others_need_their_key():
    def names(config):
        return [source.name for source in app_registry.from_config(config)]

    assert names({}) == ["arxiv", "openalex", "pubmed"]
    assert names({"SERPAPI_API_KEY": "k"}) == ["arxiv", "google_scholar", "openalex", "pubmed"]
    assert names({"SEMANTIC_SCHOLAR_API_KEY": "k"}) == ["arxiv", "openalex", "pubmed", "semantic_scholar"]
    assert names({"SEARCH_SOURCES": "google_scholar"}) == []
    assert names({"SEARCH_SOURCES": "semantic_scholar"}) == ["semantic_scholar"]  # it works without a key too


CURRENT_YEAR = datetime.now().year


@pytest.mark.parametrize("years, expected", [
    ((None, None), (CURRENT_YEAR - 2, CURRENT_YEAR)), ((2015, 2018), (2015, 2018)), ((None, 2020), (2018, 2020)),
    ((2010, None), (2010, CURRENT_YEAR)), ((CURRENT_YEAR, CURRENT_YEAR + 5), (CURRENT_YEAR, CURRENT_YEAR)),
])
def test_resolve_years(years, expected):
    assert resolve_years(*years) == expected


def test_reversed_years_are_refused():
    with pytest.raises(ValueError, match="year_from"):
        resolve_years(2024, 2020)


def test_an_unknown_source_is_an_error(registry):
    with pytest.raises(ValueError, match="Available: fake, other"):
        registry.from_config({"SEARCH_SOURCES": "fake,missing"})


def test_a_name_registers_only_once(registry):
    with pytest.raises(ValueError, match="already registered"):
        registry.register("fake", lambda config: FakeSource())


def test_the_factory_must_return_a_source_with_its_name():
    registry = SourceRegistry()
    registry.register("not_a_source", lambda config: object())
    registry.register("wrong_name", lambda config: FakeSource(name="fake"))
    with pytest.raises(TypeError):
        registry.build(["not_a_source"], {})
    with pytest.raises(ValueError, match="returned a source named"):
        registry.build(["wrong_name"], {})

