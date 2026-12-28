"""The Semantic Scholar adapter, against responses recorded from the live API (tests/fixtures/semantic_scholar)."""
import json
import logging
import traceback
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError, user_message
from scripts.sources import registry
from scripts.sources import semantic_scholar as s2
from tests.source_contract import SearchSourceContract

FIXTURES = Path(__file__).parent / "fixtures" / "semantic_scholar"
UNAVAILABLE = ("Semantic Scholar is not returning results right now. Use anot"
               "her search source, or try again in a few minutes.")
API_KEY = "secret-semantic-scholar-key"


def reply(content=b"{}", status=200):
    """A real Response, so that JSON decoding and its errors are the real ones."""
    response = requests.Response()
    response.status_code = status
    response._content = content
    return response


def recorded(name, status=200):
    return reply((FIXTURES / name).read_bytes(), status)


def results(*items, total=None):
    return reply(json.dumps({"total": len(items) if total is None else total, "offset": 0, "data": items}).encode())


@pytest.fixture
def get(monkeypatch, clock):
    mock = MagicMock()
    monkeypatch.setattr(requests, "get", mock)
    return mock


@pytest.fixture
def source():
    return s2.SemanticScholarSource()


@pytest.mark.parametrize("api_key", [None, API_KEY], ids=["without-key", "with-key"])
class TestSemanticScholarContract(SearchSourceContract):
    source_name = "semantic_scholar"

    @pytest.fixture
    def source(self, get, api_key):
        get.return_value = recorded("success.json")
        return s2.SemanticScholarSource(api_key)

    @pytest.fixture
    def empty_source(self, get, api_key):
        get.return_value = recorded("empty.json")
        return s2.SemanticScholarSource(api_key)

    @pytest.fixture
    def failing_source(self, get, api_key):
        get.return_value = recorded("rate_limited.json", 429)
        return s2.SemanticScholarSource(api_key)


# API key

@pytest.mark.parametrize("config, headers", [
    ({}, {}), ({"SEMANTIC_SCHOLAR_API_KEY": "  "}, {}),
    ({"SEMANTIC_SCHOLAR_API_KEY": f" {API_KEY} "}, {"x-api-key": API_KEY}),
])
def test_the_key_is_sent_only_when_there_is_one(get, config, headers):
    get.return_value = recorded("success.json")
    [source] = registry.from_config({"SEARCH_SOURCES": "semantic_scholar", **config})
    assert source.search("soil", 3)
    assert get.call_args.kwargs["headers"] == headers
    assert get.call_args.kwargs["allow_redirects"] is False


def test_a_rejected_key_is_reported_without_retries(get):
    get.return_value = recorded("invalid_key.json", 403)
    with pytest.raises(SearchAuthError) as raised:
        s2.SemanticScholarSource(API_KEY).search("soil", 3)
    assert get.call_count == 1
    assert user_message(raised.value) == s2.AUTH_MESSAGE


def test_the_key_is_not_in_errors_or_logs(get, caplog):
    caplog.set_level(logging.DEBUG)
    get.side_effect = requests.exceptions.InvalidHeader(f"Invalid header value: {API_KEY}")
    with pytest.raises(SearchError) as raised:
        s2.SemanticScholarSource(API_KEY).search("soil", 3)
    assert "InvalidHeader" in caplog.text
    assert API_KEY not in caplog.text + "".join(traceback.format_exception(raised.value))


def test_without_a_key_the_source_is_enabled_only_when_it_is_named():
    assert s2.from_config({}) is None
    assert s2.from_config({"SEARCH_SOURCES": "arxiv, semantic_scholar"}).api_key is None
    assert s2.from_config({"SEMANTIC_SCHOLAR_API_KEY": API_KEY}).api_key == API_KEY


# Request

def test_request_parameters(get, source):
    get.return_value = recorded("empty.json")
    source.search("covid-19  chest x\u2011ray", 1000)
    assert get.call_args.args == (s2.API_URL,)
    assert get.call_args.kwargs["params"] == {"query": "covid 19 chest x ray", "fields": s2.FIELDS, "limit": 100}


@pytest.mark.parametrize("years, expected", [
    ({"year_from": 2018, "year_to": 2020}, "2018-2020"), ({"year_from": 2018}, "2018-"), ({"year_to": 2020}, "-2020"),
])
def test_years(get, source, years, expected):
    get.return_value = recorded("empty.json")
    source.search("soil", 5, **years)
    source.search("soil", 5)
    with_years, without_years = [call.kwargs["params"] for call in get.call_args_list]  # they are cached apart
    assert with_years["year"] == expected
    assert "year" not in without_years


def test_a_query_with_only_hyphens_sends_no_request(get, source):
    assert source.search("--", 5) == []
    assert not get.called


def test_requests_are_one_second_apart_across_sources(get, clock):
    times = []
    get.side_effect = lambda *args, **kwargs: times.append(clock.now) or recorded("empty.json")
    for query in ["a", "b", "c"]:
        s2.SemanticScholarSource().search(query, 5)
    assert times == [100, 101, 102]


# Mapping

def test_recorded_papers_are_normalized(get, source):
    get.return_value = recorded("success.json")
    paper = source.search("graph neural networks", 3)[0]
    assert (paper.title, paper.year) == ("How Powerful are Graph Neural Networks?", 2018)
    assert paper.authors == ("Keyulu Xu", "Weihua Hu", "J. Leskovec", "S. Jegelka")
    assert paper.abstract.startswith("Graph Neural Networks (GNNs) are an effective framework")
    assert paper.doi == "10.48550/arxiv.1810.00826"
    assert paper.url == "https://www.semanticscholar.org/paper/62ed9bf1d83c8db1f9cbf92ea2f57ea90ef683d9"


def test_the_whole_result_is_mapped(get, source):
    get.return_value = results({
        "paperId": "abc", "title": "Soil carbon in tropical forests", "year": 2021, "abstract": "We measure carbon.",
        "externalIds": {"DOI": "10.1000/ABC.1", "CorpusId": 1},
        "url": "https://www.semanticscholar.org/paper/abc",
        "authors": [{"authorId": "1", "name": "Ana Lima"}, {"authorId": None, "name": "Bo Chen"}],
    })
    [paper] = source.search("soil", 5)
    assert (paper.title, paper.authors, paper.year) == (
        "Soil carbon in tropical forests", ("Ana Lima", "Bo Chen"), 2021)
    assert (paper.abstract, paper.doi) == ("We measure carbon.", "10.1000/abc.1")
    assert (paper.url, paper.source) == ("https://www.semanticscholar.org/paper/abc", "semantic_scholar")


@pytest.mark.parametrize("fields", [
    {}, {"authors": None, "year": None, "abstract": None, "externalIds": None, "url": None},
    {"authors": [], "externalIds": {"DOI": "in press"}},
])
def test_missing_fields_become_empty_and_results_without_a_title_are_skipped(get, source, fields):
    get.return_value = results({"title": None}, {"title": "Paper", **fields})
    [paper] = source.search("q", 5)
    assert (paper.title, paper.authors, paper.year, paper.abstract, paper.doi, paper.url) == (
        "Paper", (), None, None, None, None)


# Errors

@pytest.mark.parametrize("content", [
    b"", b"<html>Down</html>", b"[]", b"null", b"{}", b'{"total": "many"}', b'{"total": 7, "data": []}',
    b'{"total": 1, "data": ["text"]}', b'{"total": 1, "data": [{"title": "Paper", "year": "2024"}]}',
])
def test_malformed_responses_raise_a_search_error(get, source, content):
    get.return_value = reply(content)
    with pytest.raises(SearchError) as raised:
        source.search("q", 5)
    assert get.call_count == 1
    assert user_message(raised.value) == UNAVAILABLE


@pytest.mark.parametrize("failure, error", [
    ((429, "rate_limited.json"), SearchRateLimitError), (requests.Timeout(), SearchNetworkError),
    (requests.ConnectionError(), SearchNetworkError), ((503, None), SearchError),
], ids=["429", "timeout", "connection", "503"])
def test_transient_failures_are_retried_with_growing_waits(get, source, clock, failure, error):
    if isinstance(failure, tuple):
        status, name = failure
        failure = recorded(name, status) if name else reply(status=status)
    get.side_effect = [failure, recorded("success.json")]
    assert len(source.search("q", 3)) == 3

    get.reset_mock()
    clock.now += 60
    clock.sleep.reset_mock()
    get.side_effect = [failure] * 5
    with pytest.raises(error) as raised:
        source.search("another query", 3)
    assert get.call_count == 5
    assert [call.args[0] for call in clock.sleep.call_args_list] == [1, 2, 4, 8]
    assert user_message(raised.value) == UNAVAILABLE


def test_other_errors_are_not_retried(get, source):
    # The example in the API documentation, not a recording
    get.return_value = reply(b'{"error": "Unrecognized or unsupported fields: [garbage]"}', 400)
    with pytest.raises(SearchError, match="HTTP 400"):
        source.search("q", 3)
    assert get.call_count == 1
