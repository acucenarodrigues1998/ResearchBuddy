import json
import logging
import threading
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import pytest
import requests

from scripts import google_scholar_tool as scholar
from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError

API_KEY = "secret-serpapi-key"


def reply(status=200, results=(), has_next=False):
    data = {"organic_results": list(results)}
    if has_next:
        data["serpapi_pagination"] = {"next": "https://serpapi.com/search.json?start=10"}
    return MagicMock(status_code=status, json=MagicMock(return_value=data))


def page(size=10, has_next=True):
    return reply(results=[{"title": f"paper-{i}"} for i in range(size)], has_next=has_next)


@pytest.fixture
def sleep(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(scholar.time, "sleep", mock)
    return mock


@pytest.fixture
def get(monkeypatch, sleep):
    mock = MagicMock()
    monkeypatch.setattr(scholar.requests, "get", mock)
    return mock


@pytest.fixture
def tool():
    return scholar.GoogleScholarToolSpec(API_KEY)


def test_success_returns_every_field_of_the_paper(get, tool):
    get.return_value = reply(results=[{
        "title": "Lung nodule segmentation",
        "snippet": "We review segmentation methods.",
        "publication_info": {"summary": "A Silva, B Souza - Medical Imaging, 2025"},
        "link": "https://example.com/paper",
        "position": 0,
    }])
    assert tool.google_scholar_query("lung nodules") == [{
        "title": "Lung nodule segmentation",
        "abstract": "We review segmentation methods.",
        "authors_reviews_year_pub": "A Silva, B Souza - Medical Imaging, 2025",
        "link": "https://example.com/paper",
    }]


@pytest.mark.parametrize("data", [
    {},
    {"organic_results": []},
    {"organic_results": None},
    {"error": "Google hasn't returned any results for this query."},
])
def test_empty_results_return_an_empty_list(get, tool, data):
    get.return_value = MagicMock(status_code=200, json=MagicMock(return_value=data))
    assert tool.google_scholar_query("q") == []
    assert get.call_count == 1


def test_server_error_ends_the_call_after_bounded_retries(get, sleep, tool):
    get.return_value = reply(status=500)
    with pytest.raises(SearchError, match="HTTP 500"):
        tool.google_scholar_query("q")
    assert get.call_count == scholar.MAX_ATTEMPTS
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]


@pytest.mark.parametrize("status, error", [(400, SearchError), (401, SearchAuthError), (429, SearchRateLimitError)])
def test_permanent_errors_are_not_retried(get, tool, status, error):
    get.return_value = reply(status=status)
    with pytest.raises(error) as raised:
        tool.google_scholar_query("q")
    assert raised.type is error
    assert get.call_count == 1


@pytest.mark.parametrize("failure", [requests.Timeout(), requests.ConnectionError(), reply(status=503)])
def test_transient_error_is_retried(get, tool, failure):
    get.side_effect = [failure, page(5)]
    assert len(tool.google_scholar_query("q")) == 5
    assert get.call_count == 2


def test_error_on_a_later_page_keeps_the_papers_already_found(get, tool):
    get.side_effect = [page(), reply(status=401)]
    assert len(tool.google_scholar_query("q", num_papers=20)) == 10


def test_invalid_json_ends_the_call(get, tool):
    response = reply()
    response.json.side_effect = requests.exceptions.JSONDecodeError("bad", "", 0)
    get.return_value = response
    with pytest.raises(SearchError):
        tool.google_scholar_query("q")
    assert get.call_count == 1


def test_one_request_per_page(get, tool):
    get.side_effect = [page(), page()]
    assert len(tool.google_scholar_query("lung & CT", num_papers=15)) == 15
    assert [call.kwargs["params"]["start"] for call in get.call_args_list] == [0, 10]
    for call in get.call_args_list:
        assert call.args == (scholar.SERPAPI_URL,)
        assert call.kwargs["params"]["q"] == "lung & CT"
        assert call.kwargs["params"]["api_key"] == API_KEY
        assert call.kwargs["timeout"] == scholar.TIMEOUT_SECONDS


@pytest.mark.parametrize("last_page", [page(3, has_next=False), page(0)])
def test_stops_when_results_run_out(get, tool, last_page):
    get.side_effect = [last_page]
    tool.google_scholar_query("q", num_papers=10)
    assert get.call_count == 1


def test_num_papers_is_capped(get, tool):
    get.return_value = page()
    assert len(tool.google_scholar_query("q", num_papers=1000)) == scholar.MAX_PAPERS
    assert get.call_count == scholar.MAX_PAPERS / scholar.PAGE_SIZE


@pytest.mark.parametrize("paper", [{}, {"publication_info": None}, {"publication_info": {}}])
def test_missing_fields_become_none(get, tool, paper):
    get.return_value = reply(results=[paper])
    assert tool.google_scholar_query("q") == [
        {"title": None, "abstract": None, "authors_reviews_year_pub": None, "link": None}
    ]


def test_external_network_is_blocked(no_external_network, sleep, tool):
    with pytest.raises(SearchNetworkError):
        tool.google_scholar_query("q")
    assert no_external_network
    no_external_network.clear()  # these attempts were expected


def test_api_key_is_not_logged_by_real_requests(monkeypatch, sleep, caplog, tool):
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
        assert len(tool.google_scholar_query("q")) == 1
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert API_KEY in received[0]
    assert "api_key=***" in caplog.text

    # The server is closed: the connection error text has the URL, and it must not leak
    with pytest.raises(SearchNetworkError) as raised:
        tool.google_scholar_query("q")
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
def test_the_agent_chooses_the_years(get, tool, years, expected):
    get.return_value = page(5, has_next=False)
    tool.google_scholar_query("q", **years)
    params = get.call_args.kwargs["params"]
    assert (params["as_ylo"], params["as_yhi"]) == expected


def test_reversed_years_are_refused_before_searching(get, tool):
    with pytest.raises(ValueError, match="year_from"):
        tool.google_scholar_query("q", year_from=2024, year_to=2020)
    assert not get.called


def test_the_tool_tells_the_agent_about_the_years(tool):
    schema = tool.to_tool_list()[0].metadata.get_parameters_dict()
    assert {"year_from", "year_to"} <= set(schema["properties"])
    assert schema["required"] == ["query"]
