"""The Google Scholar adapter. The recorded page is in tests/fixtures/google_scholar; the other responses are made up."""
import json
import logging
import threading
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError
from scripts.sources import Paper
from scripts.sources import google_scholar as scholar
from tests.source_contract import SearchSourceContract

API_KEY = "secret-serpapi-key"
FIXTURES = Path(__file__).parent / "fixtures" / "google_scholar"


def reply(status=200, results=(), has_next=False):
    data = {"organic_results": list(results)}
    if has_next:
        data["serpapi_pagination"] = {"next": "https://serpapi.com/search.json?start=10"}
    return MagicMock(status_code=status, headers={}, json=MagicMock(return_value=data))


def recorded(name):
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return MagicMock(status_code=200, headers={}, json=MagicMock(return_value=data))


def page(size=10, has_next=True):
    return reply(results=[{"title": f"paper-{i}"} for i in range(size)], has_next=has_next)


@pytest.fixture
def sleep(clock):
    return clock.sleep


@pytest.fixture
def get(monkeypatch, sleep):
    mock = MagicMock()
    monkeypatch.setattr(requests, "get", mock)
    return mock


@pytest.fixture
def source():
    return scholar.GoogleScholarSource(API_KEY)


def test_success_returns_a_paper_with_every_field(get, source):
    get.return_value = reply(results=[{
        "title": "Lung nodule segmentation",
        "snippet": "We review segmentation methods.",
        "publication_info": {"summary": "A Silva, B Souza - Medical Imaging, 2025 - Elsevier"},
        "link": "https://doi.org/10.1000/ABC.1",
        "position": 0,
    }])
    [paper] = source.search("lung nodules", 5)
    assert isinstance(paper, Paper)
    assert (paper.title, paper.authors, paper.year) == ("Lung nodule segmentation", ("A Silva", "B Souza"), 2025)
    assert paper.abstract == "We review segmentation methods."
    assert (paper.doi, paper.url) == ("10.1000/abc.1", "https://doi.org/10.1000/ABC.1")
    assert paper.source == "google_scholar"
    assert paper.retrieved_at.tzinfo is not None


def test_the_recorded_page_is_normalized(get, source):
    get.return_value = recorded("success.json")
    papers = source.search("spaced repetition", 10)
    assert len(papers) == 10
    assert (papers[1].title, papers[1].authors, papers[1].year) == (
        "The science of effective learning with spacing and retrieval practice",
        ("SK Carpenter", "SC Pan", "AC Butler"), 2022)
    assert papers[1].url == "https://www.nature.com/articles/s44159-022-00089-1"
    assert papers[2].doi == "10.1177/01455613231163726"
    assert all(paper.authors and paper.year and paper.abstract and paper.url for paper in papers)


@pytest.mark.parametrize("data", [
    {},
    {"organic_results": []},
    {"organic_results": None},
    {"error": "Google hasn't returned any results for this query."},
])
def test_empty_results_return_an_empty_list(get, source, data):
    get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=data))
    assert source.search("q", 5) == []
    assert get.call_count == 1


def test_server_error_ends_the_call_after_bounded_retries(get, sleep, source):
    get.return_value = reply(status=500)
    with pytest.raises(SearchError, match="HTTP 500"):
        source.search("q", 5)
    assert get.call_count == 3
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]


@pytest.mark.parametrize("status, error", [(400, SearchError), (401, SearchAuthError), (429, SearchRateLimitError)])
def test_permanent_errors_are_not_retried(get, source, status, error):
    get.return_value = reply(status=status)
    with pytest.raises(error) as raised:
        source.search("q", 5)
    assert raised.type is error
    assert get.call_count == 1


@pytest.mark.parametrize("failure", [requests.Timeout(), requests.ConnectionError(), reply(status=503)])
def test_transient_error_is_retried(get, source, failure):
    get.side_effect = [failure, page(5)]
    assert len(source.search("q", 5)) == 5
    assert get.call_count == 2


def test_error_on_a_later_page_keeps_the_papers_already_found(get, source):
    get.side_effect = [page(), reply(status=401)]
    assert len(source.search("q", 20)) == 10


def test_invalid_json_ends_the_call(get, source):
    response = reply()
    response.json.side_effect = requests.exceptions.JSONDecodeError("bad", "", 0)
    get.return_value = response
    with pytest.raises(SearchError):
        source.search("q", 5)
    assert get.call_count == 1


def test_one_request_per_page(get, source):
    get.side_effect = [page(), page()]
    assert len(source.search("lung & CT", 15)) == 15
    assert [call.kwargs["params"]["start"] for call in get.call_args_list] == [0, 10]
    for call in get.call_args_list:
        assert call.args == (scholar.SERPAPI_URL,)
        assert call.kwargs["params"]["q"] == "lung & CT"
        assert call.kwargs["params"]["api_key"] == API_KEY
        assert call.kwargs["timeout"] == 30


@pytest.mark.parametrize("last_page", [page(3, has_next=False), page(0)])
def test_stops_when_results_run_out(get, source, last_page):
    get.side_effect = [last_page]
    source.search("q", 10)
    assert get.call_count == 1


def test_the_number_of_pages_is_limited(get, source):
    """Pages without usable results, which always announce a next one, must not go on forever: each one is billed."""
    get.return_value = reply(results=[{"title": ""}], has_next=True)
    assert source.search("q", 20) == []
    assert get.call_count == scholar.MAX_PAGES


def test_a_repeated_search_is_not_billed_again(get, source):
    get.side_effect = [page(), page(5, has_next=False)]
    papers = source.search("q", 20)
    assert scholar.GoogleScholarSource("another-key").search("q", 20) == papers  # with the original retrieved_at
    assert get.call_count == 2
    assert API_KEY not in repr(scholar.client._cache)


def test_a_recording_never_uses_the_cache(get, source):
    get.return_value = page(5, has_next=False)
    source.search("q", 5)
    recorder = MagicMock()
    scholar.GoogleScholarSource(API_KEY, recorder=recorder).search("q", 5)
    assert get.call_count == 2
    assert recorder.add.call_count == 1


def test_num_papers_is_capped(get, source):
    get.return_value = page()
    assert len(source.search("q", 1000)) == scholar.MAX_PAPERS
    assert get.call_count == scholar.MAX_PAPERS / scholar.PAGE_SIZE


@pytest.mark.parametrize("result", [{"title": "paper"}, {"title": "paper", "publication_info": None},
                                    {"title": "paper", "publication_info": {}}])
def test_missing_fields_become_empty(get, source, result):
    get.return_value = reply(results=[result])
    [paper] = source.search("q", 5)
    assert (paper.authors, paper.year, paper.abstract, paper.doi, paper.url) == ((), None, None, None, None)


def test_results_without_a_title_are_skipped(get, source):
    get.return_value = reply(results=[{}, {"title": " "}, {"title": "paper"}])
    assert [paper.title for paper in source.search("q", 5)] == ["paper"]


@pytest.mark.parametrize("summary, authors, year", [
    ("A Silva, B Souza - Medical Imaging, 2025 - Elsevier", ("A Silva", "B Souza"), 2025),
    ("C Gao, L Wu, M Xu… - European …, 2025 - Springer", ("C Gao", "L Wu", "M Xu"), 2025),
    ("N Fnu, A Bansal - 2024 1st International Conference on …, 2024 - ieeexplore.ieee.org",
     ("N Fnu", "A Bansal"), 2024),
    ("J Doe - arxiv.org", ("J Doe",), None),
    ("Medical Imaging, 2023", (), 2023),
    (None, (), None),
])
def test_parse_summary(summary, authors, year):
    assert scholar.parse_summary(summary) == (authors, year)


@pytest.mark.parametrize("link, doi", [
    ("https://doi.org/10.1000/xyz", "10.1000/xyz"),
    ("https://dl.acm.org/doi/abs/10.1145/3583780.3615000", "10.1145/3583780.3615000"),
    ("https://onlinelibrary.wiley.com/doi/full/10.1002/ima.70001?af=R", "10.1002/ima.70001"),
    ("https://www.sciencedirect.com/science/article/pii/S1746809423009424", None),
    (None, None),
])
def test_doi_from_link(link, doi):
    assert scholar.doi_from_link(link) == doi


def test_external_network_is_blocked(no_external_network, sleep, source):
    with pytest.raises(SearchNetworkError):
        source.search("q", 5)
    assert no_external_network
    no_external_network.clear()  # these attempts were expected


def test_api_key_is_not_logged_by_real_requests(monkeypatch, sleep, caplog, source):
    """Use a local server so that the logs and errors of requests/urllib3 are the real ones."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"organic_results": [{"title": "paper"}]}).encode())

        def log_message(self, *args):
            pass

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    caplog.set_level(logging.DEBUG)
    server = HTTPServer(("127.0.0.1", 0), Handler)
    monkeypatch.setattr(scholar, "SERPAPI_URL", f"http://127.0.0.1:{server.server_port}/search.json")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        assert len(source.search("q", 5)) == 1
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert API_KEY in received[0]
    assert "api_key=***" in caplog.text

    # The server is closed: the connection error text has the URL, and it must not leak
    with pytest.raises(SearchNetworkError) as raised:
        source.search("another query", 5)
    assert API_KEY not in "".join(traceback.format_exception(raised.value))
    assert "ConnectionError" in caplog.text
    assert API_KEY not in caplog.text


CURRENT_YEAR = datetime.now().year


@pytest.mark.parametrize("years, expected", [
    ({}, (CURRENT_YEAR - 2, CURRENT_YEAR)),
    ({"year_from": CURRENT_YEAR, "year_to": CURRENT_YEAR}, (CURRENT_YEAR, CURRENT_YEAR)),
    ({"year_from": 2015, "year_to": 2018}, (2015, 2018)),
    ({"year_to": 2020}, (2018, 2020)),
    ({"year_from": 2010}, (2010, CURRENT_YEAR)),
    ({"year_from": CURRENT_YEAR, "year_to": CURRENT_YEAR + 5}, (CURRENT_YEAR, CURRENT_YEAR)),
])
def test_the_agent_chooses_the_years(get, source, years, expected):
    get.return_value = page(5, has_next=False)
    source.search("q", 5, **years)
    params = get.call_args.kwargs["params"]
    assert (params["as_ylo"], params["as_yhi"]) == expected


def test_reversed_years_are_refused_before_searching(get, source):
    with pytest.raises(ValueError, match="year_from"):
        source.search("q", 5, year_from=2024, year_to=2020)
    assert not get.called



# Shared contract (tests/source_contract.py)

class TestGoogleScholarContract(SearchSourceContract):
    source_name = "google_scholar"

    @pytest.fixture
    def source(self, get):
        get.return_value = recorded("success.json")
        return scholar.GoogleScholarSource(API_KEY)

    @pytest.fixture
    def empty_source(self, get):
        get.return_value = reply(results=[])
        return scholar.GoogleScholarSource(API_KEY)

    @pytest.fixture
    def failing_source(self, get):
        get.return_value = reply(status=500)
        return scholar.GoogleScholarSource(API_KEY)


# Optional source: enabled only when the key is set

@pytest.mark.parametrize("config", [{}, {"SERPAPI_API_KEY": ""}, {"SERPAPI_API_KEY": "  "}])
def test_the_source_is_disabled_without_a_key(config):
    assert scholar.from_config(config) is None


def test_the_source_is_enabled_with_a_key():
    source = scholar.from_config({"SERPAPI_API_KEY": API_KEY})
    assert isinstance(source, scholar.GoogleScholarSource)
    assert source.api_key == API_KEY
