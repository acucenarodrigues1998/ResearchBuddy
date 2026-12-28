"""The shared HTTP layer. The tests with a local server use real sockets and the real clock."""
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest
import requests

from scripts import logs
from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError, user_message
from scripts.sources import arxiv, google_scholar, http_client, openalex, pubmed, semantic_scholar
from scripts.sources.http_client import CACHE_SECONDS, HttpClient, Policy

URL = "https://api.example.org/search"


def reply(status=200, headers=None, content=b"{}"):
    response = requests.Response()
    response.status_code = status
    response._content = content
    response.headers.update(headers or {})
    return response


@pytest.fixture
def get(monkeypatch, clock):
    mock = MagicMock(return_value=reply())
    monkeypatch.setattr(requests, "get", mock)
    return mock


def client(**policy):
    return HttpClient(Policy(label="Example", **policy))


def sleeps(clock):
    return [call.args[0] for call in clock.sleep.call_args_list]


# Retries

@pytest.mark.parametrize("failure, error", [
    (requests.Timeout(), SearchNetworkError), (requests.ConnectionError(), SearchNetworkError),
    (reply(429), SearchRateLimitError), (reply(500), SearchError), (reply(502), SearchError),
    (reply(503), SearchError), (reply(504), SearchError),
], ids=["timeout", "connection", "429", "500", "502", "503", "504"])
def test_transient_failures_are_retried_a_limited_number_of_times(get, clock, failure, error):
    get.side_effect = [failure, reply()]
    assert client().request("get", URL).status_code == 200

    get.reset_mock()
    clock.sleep.reset_mock()
    get.side_effect = [failure] * 10
    with pytest.raises(error) as raised:
        client().request("get", URL)
    assert raised.type is error
    assert get.call_count == 4
    assert sleeps(clock) == [1, 2, 4]
    assert user_message(raised.value) == (
        "Example is not returning results right now. Use another search source, or try again in a few minutes.")


@pytest.mark.parametrize("failure, error", [
    (reply(302), SearchError), (reply(400), SearchError), (reply(401), SearchAuthError), (reply(403), SearchAuthError),
    (reply(404), SearchError), (requests.TooManyRedirects(), SearchError), (requests.exceptions.InvalidURL(), SearchError),
])
def test_permanent_failures_are_not_retried(get, failure, error):
    get.side_effect = [failure]
    with pytest.raises(error) as raised:
        client().request("get", URL)
    assert raised.type is error


def test_an_adapter_can_recognize_a_permanent_failure(get):
    get.return_value = reply(429)
    known = SearchRateLimitError("no quota left")
    with pytest.raises(SearchRateLimitError) as raised:
        client().request("get", URL, classify=lambda response: known)
    assert raised.value is known
    assert get.call_count == 1


@pytest.mark.parametrize("retry_after, expected", [
    ("5", [5]), ("0", [1]), ("3600", []), ("Wed, 21 Oct 2026 07:28:00 GMT", [1]),
])
def test_retry_after_is_respected_when_there_is_time(get, clock, retry_after, expected):
    get.side_effect = [reply(503, {"Retry-After": retry_after}), reply(400)]
    with pytest.raises(SearchError):
        client().request("get", URL)
    assert sleeps(clock) == expected


def test_errors_and_logs_never_have_the_text_of_the_exception(get, caplog):
    get.side_effect = requests.exceptions.InvalidHeader("Invalid header value: my-secret")
    with pytest.raises(SearchError, match="InvalidHeader") as raised:
        client().request("get", URL)
    assert "my-secret" not in caplog.text + repr(raised.value) + repr(raised.value.__context__)


# Time limits

def test_every_request_has_a_timeout_and_the_retries_share_one_limit(get, clock):
    timeouts = []

    def hang(url, timeout):
        timeouts.append(timeout)
        clock.now += timeout
        raise requests.Timeout

    get.side_effect = hang
    with pytest.raises(SearchNetworkError):
        client(timeout=15, total=30).request("get", URL)
    assert timeouts == [15, 14]
    assert clock.now == 130


@pytest.fixture
def server(monkeypatch):
    """A local server that answers in the way named by the path."""
    stop = threading.Event()
    requested = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested.append(self.path)
            if self.path == "/silent":
                stop.wait(10)
                return
            if self.path == "/slow-headers":
                while not stop.wait(0.05):
                    self.wfile.write(b"H")
                return
            if self.path == "/500":
                self.send_response(500)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            for _ in range(1000):
                if self.path == "/slow-body" and stop.wait(0.05):
                    return
                self.wfile.write(b"x")

        def log_message(self, *args):
            pass

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except OSError:
                self.close_connection = True

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(http_client, "MIN_ATTEMPT_SECONDS", 0.1)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}", requested
    stop.set()
    httpd.shutdown()
    thread.join()
    httpd.server_close()


@pytest.mark.parametrize("path", ["/silent", "/slow-headers", "/slow-body"])
def test_no_server_can_hold_a_search(server, path):
    """/slow-* send a byte at a time, which restarts the timeout of requests: only the total limit stops them."""
    url, _ = server
    started = time.monotonic()
    with pytest.raises(SearchNetworkError):
        client(timeout=0.5, total=1, backoff=(0.1, 0.1)).request("get", url + path)
    assert time.monotonic() - started < 2


def test_real_responses_and_real_errors(server):
    url, requested = server
    assert len(client().request("get", url + "/ok").content) == 1000
    with pytest.raises(SearchError, match="HTTP 500"):
        client(backoff=(0.01, 0.01)).request("get", url + "/500")
    assert requested == ["/ok", "/500", "/500", "/500"]


def test_logs_of_the_request_still_hide_the_session_keys(server, monkeypatch):
    """The request runs in another thread, which must know the secrets of the session."""
    seen = []
    real_get = requests.get
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: seen.append(logs.redact("key: my-secret"))
                        or real_get(*args, **kwargs))
    logs.set_secrets("my-secret")
    try:
        client().request("get", server[0] + "/ok")
    finally:
        logs.set_secrets()
    assert seen == ["key: ***"]


# Request limits

def test_requests_keep_their_interval(get, clock):
    times = []
    get.side_effect = lambda *args, **kwargs: times.append(clock.now) or reply()
    shared = client(interval=2)
    for _ in range(3):
        shared.request("get", URL)
    client(interval=2).request("get", URL)  # another provider has its own limit
    shared.request("get", URL, interval=0.5)
    assert times == [100, 102, 104, 104, 106]


def test_a_request_that_cannot_start_in_time_fails_without_waiting(get, clock):
    shared = client(interval=60)
    shared.request("get", URL)
    with pytest.raises(SearchError, match="no time left"):
        shared.request("get", URL)
    assert get.call_count == 1
    assert not clock.sleep.called


def test_one_at_a_time_never_opens_two_connections(monkeypatch):
    active, most = [], []

    def slow(url, timeout):
        active.append(url)
        most.append(len(active))
        time.sleep(0.05)
        active.pop()
        return reply()

    monkeypatch.setattr(requests, "get", slow)
    shared = client(one_at_a_time=True)
    threads = [threading.Thread(target=shared.request, args=("get", URL)) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert most == [1] * 5


def test_after_a_429_a_provider_can_stay_blocked(get, clock):
    shared = client(retry_429=False, block_seconds=300)
    get.return_value = reply(429)
    for elapsed, wait in [(0, "5 minutes"), (130, "3 minutes"), (120, "1 minute")]:
        clock.now += elapsed
        with pytest.raises(SearchRateLimitError) as raised:
            shared.request("get", URL)
        assert user_message(raised.value).endswith(f"try again in {wait}.")
    assert get.call_count == 1
    clock.now += 51
    get.return_value = reply()
    assert shared.request("get", URL).status_code == 200


# Cache

def test_a_repeated_query_is_served_from_the_cache_for_a_day(clock):
    shared = client()
    load = MagicMock(side_effect=["first", "second"])
    assert [shared.cached("q", load), shared.cached("q", load)] == ["first", "first"]
    clock.now += CACHE_SECONDS
    assert shared.cached("q", load) == "second"
    assert load.call_count == 2


def test_failures_are_not_cached_and_expired_values_replace_them(clock, caplog):
    shared = client()
    with pytest.raises(SearchError):
        shared.cached("q", MagicMock(side_effect=SearchError("down")))
    shared.cached("q", lambda: "old")
    clock.now += CACHE_SECONDS
    with caplog.at_level(logging.WARNING):
        assert shared.cached("q", MagicMock(side_effect=SearchError("down"))) == "old"
    assert "Using expired Example results" in caplog.text


def test_an_expired_value_does_not_hide_a_rejected_key(clock):
    shared = client()
    shared.cached("q", lambda: "old")
    clock.now += CACHE_SECONDS
    with pytest.raises(SearchAuthError):
        shared.cached("q", MagicMock(side_effect=SearchAuthError("rejected")))


def test_values_that_should_not_be_kept_are_loaded_again(clock):
    load = MagicMock(side_effect=[[], ["paper"]])
    shared = client()
    assert [shared.cached("q", load, keep=bool), shared.cached("q", load, keep=bool)] == [[], ["paper"]]


def test_the_cache_drops_the_oldest_value(clock, monkeypatch):
    monkeypatch.setattr(http_client, "CACHE_SIZE", 2)
    shared = client()
    for key in "abc":
        shared.cached(key, lambda key=key: key)
    assert list(shared._cache) == ["b", "c"]


# Every source uses this layer

@pytest.mark.parametrize("make, method, body", [
    (arxiv.ArxivSource, "get", "arxiv/success.xml"),
    (semantic_scholar.SemanticScholarSource, "get", "semantic_scholar/success.json"),
    (openalex.OpenAlexSource, "get", "openalex/success.json"),
    (pubmed.PubMedSource, "post", None),
    (lambda: google_scholar.GoogleScholarSource("key"), "get", None),
], ids=["arxiv", "semantic_scholar", "openalex", "pubmed", "google_scholar"])
def test_every_source_caches_and_limits_its_time(monkeypatch, clock, make, method, body):
    from tests.test_pubmed_source import recorded as pubmed_recorded

    fixtures = pubmed_recorded.__globals__["FIXTURES"].parent

    def answer(url, **kwargs):
        if body:
            return reply(content=(fixtures / body).read_bytes())
        if method == "post":
            return pubmed_recorded("search.json" if url == pubmed.SEARCH_URL else "fetch.xml")
        return reply(content=b'{"organic_results": [{"title": "Paper"}]}')

    send = MagicMock(side_effect=answer)
    monkeypatch.setattr(requests, method, send)
    papers = make().search("soil carbon", 3)
    sent = send.call_count
    assert papers
    assert make().search("soil carbon", 3) == papers
    assert send.call_count == sent

    def hang(url, timeout, **kwargs):
        clock.now += timeout
        raise requests.Timeout

    send.side_effect = hang
    started = clock.now
    with pytest.raises(SearchNetworkError):
        make().search("another query", 3)
    assert clock.now - started <= 45
