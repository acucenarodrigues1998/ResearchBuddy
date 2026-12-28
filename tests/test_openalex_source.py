"""The OpenAlex adapter, against responses recorded from the live API (tests/fixtures/openalex)."""
import json
import logging
import traceback
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError, user_message
from scripts.sources import openalex, registry
from tests.source_contract import SearchSourceContract

FIXTURES = Path(__file__).parent / "fixtures" / "openalex"
API_KEY = "secret-openalex-key"


def reply(content=b"{}", status=200, headers=None):
    """A real Response, so that JSON decoding and its errors are the real ones."""
    response = requests.Response()
    response.status_code = status
    response._content = content
    response.headers.update(headers or {})
    return response


def recorded(name, status=200):
    return reply((FIXTURES / name).read_bytes(), status)


def works(*items, count=None):
    data = {"meta": {"count": len(items) if count is None else count}, "results": items}
    return reply(json.dumps(data).encode())


@pytest.fixture
def clock(monkeypatch):
    """A clock that moves only when the adapter sleeps."""
    clock = MagicMock(now=100.0)
    clock.monotonic.side_effect = lambda: clock.now
    clock.sleep.side_effect = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(openalex, "time", clock)
    return clock


@pytest.fixture
def get(monkeypatch, clock):
    mock = MagicMock()
    monkeypatch.setattr(openalex.requests, "get", mock)
    return mock


@pytest.fixture
def source():
    return openalex.OpenAlexSource()


class TestOpenAlexContract(SearchSourceContract):
    @pytest.fixture
    def source(self, get):
        get.return_value = recorded("success.json")
        return openalex.OpenAlexSource()

    @pytest.fixture
    def empty_source(self, get):
        get.return_value = recorded("empty.json")
        return openalex.OpenAlexSource()

    @pytest.fixture
    def failing_source(self, get):
        get.return_value = reply(status=500)
        return openalex.OpenAlexSource()


# Mapping

def test_recorded_papers_are_normalized(get, source):
    get.return_value = recorded("success.json")
    without_abstract, paper, _ = source.search("graph neural networks", 3)
    assert (paper.title, paper.year) == ("The Graph Neural Network Model", 2008)
    assert paper.authors[:2] == ("Franco Scarselli", "Marco Gori")
    assert (paper.doi, paper.url) == ("10.1109/tnn.2008.2005605", "https://doi.org/10.1109/tnn.2008.2005605")
    assert paper.source == "openalex"
    assert paper.abstract.startswith(
        "Many underlying relationships among data in several areas of science and engineering, e.g., computer vision, "
        "molecular chemistry, molecular biology, pattern recognition, and data mining, can be represented in terms of "
        "graphs.")
    assert without_abstract.title == "Graph neural networks"
    assert without_abstract.abstract is None


@pytest.mark.parametrize("index, abstract", [
    ({"carbon": [1, 4], "Soil": [0], "stores": [2], "more": [3]}, "Soil carbon stores more carbon"),
    ({"P<0.001).": [2], "fell": [0], "(95%": [1]}, "fell (95% P<0.001)."),
    ({"last": [10], "first": [2]}, "first last"),  # positions with gaps
    ({"two\nlines": [0], "": [1]}, "two lines"),
    (None, None), ({}, None), ({"word": []}, None), ({"word": None}, None), ({"a": ["x"], "b": [1]}, None),
    ("plain text", None),
])
def test_rebuild_abstract(index, abstract):
    assert openalex.rebuild_abstract(index) == abstract


@pytest.mark.parametrize("fields", [
    {}, {"doi": None, "publication_year": None, "authorships": None, "primary_location": None},
    {"doi": "in press?", "authorships": []},
])
def test_missing_fields_become_empty_and_works_without_a_title_are_skipped(get, source, fields):
    get.return_value = works({"display_name": None}, {"display_name": "Paper", **fields})
    [paper] = source.search("q", 5)
    assert (paper.title, paper.authors, paper.year, paper.abstract, paper.doi) == ("Paper", (), None, None, None)


@pytest.mark.parametrize("work, url", [
    ({"primary_location": {"landing_page_url": "https://example.org/p"}, "doi": "https://doi.org/10.1/x"},
     "https://example.org/p"),
    ({"primary_location": {"landing_page_url": None}, "doi": "https://doi.org/10.1/x"}, "https://doi.org/10.1/x"),
    ({"id": "https://openalex.org/W1"}, "https://openalex.org/W1"),
])
def test_the_best_available_link_is_used(get, source, work, url):
    get.return_value = works({"display_name": "Paper", **work})
    assert source.search("q", 5)[0].url == url


def test_an_author_without_a_profile_keeps_the_printed_name(get, source):
    get.return_value = works({"display_name": "Paper", "authorships": [
        {"author": {"display_name": "Ana Lima"}}, {"author": None, "raw_author_name": "B. Chen"}]})
    assert source.search("q", 5)[0].authors == ("Ana Lima", "B. Chen")


# Request

@pytest.mark.parametrize("query, expected", [
    ("What is new in soil carbon?", "What is new in soil carbon"),
    ('"remote work" covid-19', '"remote work" covid-19'),
    ("cats OR dogs NOT (birds*)", "cats or dogs not birds"),
    ('unclosed "quote', "unclosed quote"),
    ("educação", "educação"),
    ('?! " "', ""),
])
def test_build_query(query, expected):
    assert openalex.build_query(query) == expected


def test_long_queries_are_cut_between_words():
    query = openalex.build_query("carbon " * 1000)
    assert len(query) <= openalex.MAX_QUERY_LENGTH
    assert set(query.split()) == {"carbon"}


def test_request_parameters(get, source):
    get.return_value = recorded("empty.json")
    source.search("soil", 1000)
    assert get.call_args.args == (openalex.API_URL,)
    assert get.call_args.kwargs["params"] == {"search": "soil", "per_page": 100, "select": openalex.FIELDS}


def test_a_query_with_only_punctuation_sends_no_request(get, source):
    assert source.search("?!", 5) == []
    assert not get.called


# API key

@pytest.mark.parametrize("config, headers", [
    ({}, {}), ({"OPENALEX_API_KEY": "  "}, {}),
    ({"OPENALEX_API_KEY": f" {API_KEY} "}, {"Authorization": f"Bearer {API_KEY}"}),
])
def test_the_key_is_sent_only_when_there_is_one(get, config, headers):
    get.return_value = recorded("success.json")
    [source] = registry.from_config({"SEARCH_SOURCES": "openalex", **config})
    assert source.search("soil", 3)
    assert get.call_args.kwargs["headers"] == headers


def test_a_rejected_key_is_reported_without_retries(get):
    get.return_value = recorded("invalid_key.json", 401)
    with pytest.raises(SearchAuthError) as raised:
        openalex.OpenAlexSource(API_KEY).search("soil", 3)
    assert get.call_count == 1
    assert user_message(raised.value) == openalex.AUTH_MESSAGE


def test_the_key_is_not_in_errors_or_logs(get, caplog):
    caplog.set_level(logging.DEBUG)
    get.side_effect = requests.exceptions.InvalidHeader(f"Invalid header value: {API_KEY}")
    with pytest.raises(SearchError) as raised:
        openalex.OpenAlexSource(API_KEY).search("soil", 3)
    assert "InvalidHeader" in caplog.text
    assert API_KEY not in caplog.text + "".join(traceback.format_exception(raised.value))


def test_the_source_is_enabled_only_when_it_is_named():
    assert "openalex" in registry.available()
    assert registry.from_config({"OPENALEX_API_KEY": API_KEY}) == []


# Errors

@pytest.mark.parametrize("content", [
    b"", b"<html>Down</html>", b"[]", b"null", b"{}", b'{"meta": {"count": 0}}', b'{"meta": null, "results": []}',
    b'{"meta": {"count": 7}, "results": []}', b'{"meta": {"count": 1}, "results": ["text"]}',
])
def test_malformed_responses_raise_a_search_error(get, source, content):
    get.return_value = reply(content)
    with pytest.raises(SearchError) as raised:
        source.search("q", 5)
    assert get.call_count == 1
    assert user_message(raised.value) == openalex.UNAVAILABLE_MESSAGE


def test_a_bad_request_is_not_retried(get, source):
    get.return_value = recorded("bad_request.json", 400)
    with pytest.raises(SearchError, match="HTTP 400"):
        source.search("q", 3)
    assert get.call_count == 1


@pytest.mark.parametrize("failure, error", [
    (reply(b'{"reason": "requests_per_second"}', 429), SearchRateLimitError), (reply(b"text", 429), SearchRateLimitError),
    (reply(status=503), SearchError), (requests.Timeout(), SearchNetworkError),
    (requests.ConnectionError(), SearchNetworkError),
], ids=["429", "429-text", "503", "timeout", "connection"])
def test_transient_failures_are_retried_with_growing_waits(get, source, clock, failure, error):
    get.side_effect = [failure, recorded("success.json")]
    assert len(source.search("q", 3)) == 3

    get.reset_mock()
    clock.sleep.reset_mock()
    get.side_effect = [failure] * 4
    with pytest.raises(error) as raised:
        source.search("q", 3)
    assert get.call_count == 4
    assert [call.args[0] for call in clock.sleep.call_args_list] == [1, 2, 4]
    assert user_message(raised.value) == openalex.UNAVAILABLE_MESSAGE


@pytest.mark.parametrize("retry_after, sleeps", [("5", [5]), ("3600", [])])
def test_retry_after_is_respected_when_there_is_time(get, source, clock, retry_after, sleeps):
    get.side_effect = [reply(status=503, headers={"Retry-After": retry_after}), reply(status=400)]
    with pytest.raises(SearchError):
        source.search("q", 3)
    assert [call.args[0] for call in clock.sleep.call_args_list] == sleeps


def test_the_daily_budget_is_not_retried(get, source):
    # From the API documentation, not a recording: spending the budget would block the whole network for a day
    get.return_value = reply(b'{"error": "Rate limit exceeded", "reason": "daily_budget"}', 429)
    with pytest.raises(SearchRateLimitError) as raised:
        source.search("q", 3)
    assert get.call_count == 1
    assert user_message(raised.value) == openalex.DAILY_BUDGET_MESSAGE


def test_a_search_has_a_total_time_limit(get, source, clock):
    timeouts = []

    def hang(*args, timeout, **kwargs):
        timeouts.append(timeout)
        clock.now += timeout
        raise requests.Timeout

    get.side_effect = hang
    with pytest.raises(SearchNetworkError):
        source.search("q", 5)
    assert timeouts == [15, 14]
    assert clock.now == 100 + openalex.SEARCH_SECONDS
