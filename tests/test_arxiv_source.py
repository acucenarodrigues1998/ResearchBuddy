"""The arXiv adapter, against responses recorded from the live API (tests/fixtures/arxiv)."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from scripts.errors import SearchError, SearchNetworkError, SearchRateLimitError, user_message
from scripts.sources import arxiv
from scripts.sources.http_client import CACHE_SECONDS
from tests.source_contract import SearchSourceContract

FIXTURES = Path(__file__).parent / "fixtures" / "arxiv"
FEED = ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom" '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">{}</feed>')
UNAVAILABLE = "arXiv is not returning results right now. Use another search source, or try again in {}."
TOTAL = "<opensearch:totalResults>{}</opensearch:totalResults>"


def recorded(name):
    return (FIXTURES / name).read_bytes()


def reply(content=b"", status=200):
    return MagicMock(status_code=status, content=content, headers={})


def feed(*entries, total=None):
    return FEED.format(TOTAL.format(len(entries) if total is None else total) + "".join(entries)).encode()


@pytest.fixture
def get(monkeypatch, clock):
    mock = MagicMock()
    monkeypatch.setattr(requests, "get", mock)
    return mock


@pytest.fixture
def source():
    return arxiv.ArxivSource()


class TestArxivContract(SearchSourceContract):
    source_name = "arxiv"

    @pytest.fixture
    def source(self, get):
        get.return_value = reply(recorded("success.xml"))
        return arxiv.ArxivSource()

    @pytest.fixture
    def empty_source(self, get):
        get.return_value = reply(recorded("empty.xml"))
        return arxiv.ArxivSource()

    @pytest.fixture
    def failing_source(self, get):
        get.return_value = reply(recorded("unavailable.html"), status=503)
        return arxiv.ArxivSource()


# Mapping

def test_recorded_papers_are_normalized(get, source):
    get.return_value = reply(recorded("success.xml"))
    paper = source.search("graph neural networks", 3)[0]
    assert paper.title == "MECCH: Metapath Context Convolution-based Heterogeneous Graph Neural Networks"
    assert (paper.authors, paper.year) == (("Xinyu Fu", "Irwin King"), 2022)
    assert paper.abstract.startswith("Heterogeneous graph neural networks (HGNNs) were proposed")
    assert paper.doi == "10.1016/j.neunet.2023.11.030"
    assert paper.url == "https://arxiv.org/abs/2211.12792v2"
    assert paper.source == "arxiv"


def test_the_whole_entry_is_mapped(get, source):
    get.return_value = reply(feed("""<entry>
        <id>http://arxiv.org/abs/2101.00001v2</id>
        <title>Soil carbon in\n  tropical forests</title>
        <published>2021-01-01T00:00:00Z</published><updated>2023-05-01T00:00:00Z</updated>
        <summary>  First line\n  second line. </summary>
        <author><name>Ana Lima</name><arxiv:affiliation>Some University</arxiv:affiliation></author>
        <author><name>Bo Chen</name></author>
        <arxiv:doi>10.1000/ABC.1</arxiv:doi>
        <link rel="related" title="pdf" href="http://arxiv.org/pdf/2101.00001v2"/>
        <link rel="alternate" type="text/html" href="http://arxiv.org/abs/2101.00001v2"/>
    </entry>"""))
    [paper] = source.search("soil", 5)
    assert (paper.title, paper.authors) == ("Soil carbon in tropical forests", ("Ana Lima", "Bo Chen"))
    assert paper.year == 2021  # the first version, not the last update
    assert paper.abstract == "First line second line."
    assert (paper.doi, paper.url) == ("10.1000/abc.1", "https://arxiv.org/abs/2101.00001v2")


def test_missing_fields_become_empty_and_entries_without_a_title_are_skipped(get, source):
    get.return_value = reply(feed("<entry><title> </title></entry>", "<entry><title>Paper</title></entry>"))
    [paper] = source.search("q", 5)
    assert (paper.title, paper.authors, paper.year, paper.abstract, paper.doi, paper.url) == (
        "Paper", (), None, None, None, None)


@pytest.mark.parametrize("raw, doi", [("10.1000/a 10.1000/b", "10.1000/a"), ("in press", None), ("", None)])
def test_dois_typed_by_authors(get, source, raw, doi):
    get.return_value = reply(feed(f"<entry><title>Paper</title><arxiv:doi>{raw}</arxiv:doi></entry>"))
    assert source.search("q", 5)[0].doi == doi


# Query

@pytest.mark.parametrize("query, expected", [
    ("soil carbon", 'all:"soil" AND all:"carbon"'),
    ('"remote work" productivity', 'all:"remote work" AND all:"productivity"'),
    ("covid-19 (x-ray)", 'all:"covid-19" AND all:"x-ray"'),
    ("cats OR ti:dogs", 'all:"cats" AND all:"OR" AND all:"ti" AND all:"dogs"'),
    ('unclosed "quote', 'all:"unclosed" AND all:"quote"'),
    ("educação", 'all:"educação"'),
    ('?! " "', ""),
])
def test_build_query(query, expected):
    assert arxiv.build_query(query) == expected


def test_request_parameters(get, source):
    get.return_value = reply(recorded("empty.xml"))
    source.search("soil", 1000)
    assert get.call_args.args == (arxiv.API_URL,)
    assert get.call_args.kwargs["timeout"] == 30
    assert get.call_args.kwargs["params"] == {
        "search_query": 'all:"soil"', "start": 0, "max_results": arxiv.MAX_PAPERS,
        "sortBy": "relevance", "sortOrder": "descending"}


@pytest.mark.parametrize("years, dates", [
    ({"year_from": 2018, "year_to": 2020}, "[201801010000 TO 202012312359]"),
    ({"year_from": 2018}, "[201801010000 TO 999912312359]"), ({"year_to": 2020}, "[199101010000 TO 202012312359]"),
])
def test_years(get, source, years, dates):
    get.return_value = reply(recorded("empty.xml"))
    source.search("soil", 5, **years)
    assert get.call_args.kwargs["params"]["search_query"] == f'all:"soil" AND submittedDate:{dates}'


def test_a_query_with_only_punctuation_sends_no_request(get, source):
    assert source.search("?!", 5) == []
    assert not get.called


# Errors

@pytest.mark.parametrize("content", [
    b"", b"Rate exceeded.", b"<html><body>Down</body></html>", recorded("success.xml")[:1500],
    b'<?xml version="1.0" encoding="nope"?><feed/>', FEED.format("").encode(), feed(total="many"), feed(total=7),
], ids=["empty", "text", "html", "truncated", "encoding", "no-total", "bad-total", "missing-entries"])
def test_malformed_responses_raise_a_search_error(get, source, content):
    get.return_value = reply(content)
    with pytest.raises(SearchError):
        source.search("q", 5)
    assert get.call_count == 1


def test_an_error_entry_is_not_a_paper(get, source):
    """The example in the API manual, not a recording: the live API answered the same request with an empty feed."""
    get.return_value = reply(feed("""<entry>
        <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234.12345</id>
        <title>Error</title><summary>incorrect id format for 1234.12345</summary>
        <author><name>arXiv api core</name></author>
    </entry>"""))
    with pytest.raises(SearchError, match="incorrect id format"):
        source.search("q", 5)


def test_rate_limit_is_not_retried(get, source):
    get.return_value = reply(recorded("rate_limited.txt"), status=429)
    with pytest.raises(SearchRateLimitError):
        source.search("q", 5)
    assert get.call_count == 1


@pytest.mark.parametrize("failure, error", [
    (requests.Timeout(), SearchNetworkError), (requests.ConnectionError(), SearchNetworkError),
    (reply(status=503), SearchError),
])
def test_transient_failures_are_retried_a_few_times(get, source, clock, failure, error):
    get.side_effect = [failure, reply(recorded("success.xml"))]
    assert len(source.search("q", 3)) == 3
    get.reset_mock()
    get.side_effect = [failure] * 3
    clock.sleep.reset_mock()
    with pytest.raises(error) as raised:
        source.search("another query", 3)
    assert get.call_count == 3
    assert [call.args[0] for call in clock.sleep.call_args_list][-2:] == [3, 10]
    assert user_message(raised.value) == UNAVAILABLE.format("5 minutes")


def test_a_search_has_a_total_time_limit(get, source, clock):
    timeouts = []

    def hang(*args, timeout, **kwargs):
        timeouts.append(timeout)
        clock.now += timeout
        raise requests.Timeout

    get.side_effect = hang
    with pytest.raises(SearchNetworkError):
        source.search("q", 5)
    assert timeouts == [30, 12]
    assert clock.now == 100 + 45


# Block after HTTP 429

def test_after_a_429_searches_fail_at_once_until_the_block_ends(get, source, clock):
    get.return_value = reply(recorded("rate_limited.txt"), status=429)
    with pytest.raises(SearchRateLimitError) as raised:
        source.search("q", 5)
    assert user_message(raised.value) == UNAVAILABLE.format("5 minutes")

    get.return_value = reply(recorded("success.xml"))
    for elapsed, wait in [(130, "3 minutes"), (120, "1 minute")]:
        clock.now += elapsed
        with pytest.raises(SearchRateLimitError) as raised:
            arxiv.ArxivSource().search("q", 5)
        assert user_message(raised.value) == UNAVAILABLE.format(wait)
    assert get.call_count == 1
    assert not clock.sleep.called

    clock.now += 50
    assert len(source.search("q", 3)) == 3


# Cache

def test_expired_results_are_used_when_arxiv_fails(get, source, clock):
    get.return_value = reply(recorded("success.xml"))
    papers = source.search("q", 3)
    clock.now += CACHE_SECONDS
    get.return_value = reply(status=429)
    assert source.search("q", 3) == papers  # equal retrieved_at too: the date of the real search


# Terms of use

def test_requests_are_three_seconds_apart_across_sources(get, clock):
    times = []
    get.side_effect = lambda *args, **kwargs: times.append(clock.now) or reply(recorded("empty.xml"))
    for query in ["a", "b", "c"]:
        arxiv.ArxivSource().search(query, 5)
    assert times == [100, 103, 106]


# Registration

def test_the_source_needs_no_settings():
    assert isinstance(arxiv.from_config({}), arxiv.ArxivSource)
