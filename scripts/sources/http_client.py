"""The HTTP layer that every source shares: time limits, retries, request limits and a cache.

Each adapter creates one HttpClient with the Policy of its provider. No request is sent outside this module.
"""
from __future__ import annotations

import contextvars
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError

logger = logging.getLogger(__name__)

SERVER_ERRORS = {500, 502, 503, 504}
STATUS_ERRORS = {401: SearchAuthError, 403: SearchAuthError, 429: SearchRateLimitError}
MIN_ATTEMPT_SECONDS = 3  # with less time left than this, another attempt is not worth it
CACHE_SECONDS = 24 * 60 * 60
CACHE_SIZE = 128  # searches per source


@dataclass(frozen=True, kw_only=True)
class Policy:
    """How to treat one provider.

    label: the provider's name in errors and messages.
    timeout: the longest wait for the server to connect, or to send more data, in one attempt.
    total: the longest time for a whole search, with every request, wait and retry. A user is waiting.
    backoff: the wait before each new attempt. Its length limits the number of attempts.
    interval: the shortest time between the start of two requests, for the whole process.
    one_at_a_time: never open two connections, and count the interval from the end of the previous request.
    retry_429: retry HTTP 429. Turn it off when a short wait does not help.
    block_seconds: after HTTP 429, fail at once for this long, without calling the provider.
    user_messages: give each error a message for the user. When off, the app uses the default ones, about SerpAPI.
    """

    label: str
    timeout: float = 15
    total: float = 30
    backoff: tuple[float, ...] = (1, 2, 4)
    interval: float = 0
    one_at_a_time: bool = False
    retry_429: bool = True
    block_seconds: float = 0
    user_messages: bool = True


# An adapter can recognize a permanent failure of its provider in a response that is not HTTP 200.
# It returns the error to raise, or None to follow the normal rules
Classifier = Callable[[requests.Response], SearchError | None]


class HttpClient:
    """Send requests under one Policy. Every source of a provider shares one client, and so its limits and cache."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        self._schedule = threading.Lock()  # protects the two times below
        self._next_start = 0.0
        self._blocked_until = 0.0
        self._connection = threading.Lock()  # held during a request when one_at_a_time
        self._cache: dict[Hashable, tuple[float, object]] = {}  # key -> (when it was saved, value), oldest first
        self._cache_lock = threading.Lock()

    def error(self, reason: str, error_type: type[SearchError] = SearchError, wait: float | None = None) -> SearchError:
        """Create an error that tells the user to try another source, or this one again later."""
        if not self.policy.user_messages:
            return error_type(reason)
        wait = wait or self.policy.block_seconds
        minutes = math.ceil(wait / 60)
        later = f"in {minutes} minute{'s' if minutes > 1 else ''}" if wait else "in a few minutes"
        return error_type(reason, user_message=(
            f"{self.policy.label} is not returning results right now. Use another search source, "
            f"or try again {later}."))

    def deadline(self) -> float:
        """Return the time limit of a search that starts now. Give it to every request of that search."""
        return time.monotonic() + self.policy.total

    def request(self, method: str, url: str, *, deadline: float | None = None, interval: float | None = None,
                classify: Classifier | None = None, **kwargs) -> requests.Response:
        """
        Return the HTTP 200 response, retrying transient failures while there is time. Raises SearchError.

        method: "get" or "post". interval: replaces the one of the policy. kwargs: passed on to requests.
        Error messages and logs never have the URL, the parameters or the headers: they can contain an API key.
        """
        deadline = self.deadline() if deadline is None else deadline
        interval = self.policy.interval if interval is None else interval
        attempts = len(self.policy.backoff) + 1
        for attempt in range(1, attempts + 1):
            retry_after = 0
            known_error = None
            try:
                with self._turn(interval, deadline):
                    response = self._send(method, url, deadline, kwargs)
                    if response.status_code == 429 and self.policy.block_seconds:
                        self._blocked_until = time.monotonic() + self.policy.block_seconds
                if response.status_code == 200:
                    return response
                reason = f"HTTP {response.status_code}"
                error_type = STATUS_ERRORS.get(response.status_code, SearchError)
                transient = (response.status_code in SERVER_ERRORS
                             or response.status_code == 429 and self.policy.retry_429)
                retry_after = _retry_after(response)
                known_error = classify(response) if classify else None
            except requests.RequestException as exc:
                reason = type(exc).__name__  # the text of the exception can contain an API key
                transient = isinstance(exc, (requests.ConnectionError, requests.Timeout))
                error_type = SearchNetworkError if transient else SearchError

            logger.warning("%s request failed (attempt %d/%d): %s", self.policy.label, attempt, attempts, reason)
            if known_error is not None:
                raise known_error
            if not transient or attempt == attempts:
                break
            wait = max(self.policy.backoff[attempt - 1], retry_after)
            if deadline - time.monotonic() - wait < MIN_ATTEMPT_SECONDS:
                break
            time.sleep(wait)
        raise self.error(f"{self.policy.label} request failed: {reason}", error_type)

    def json(self, response: requests.Response) -> object:
        """Return the decoded body. Raises SearchError when it is not JSON."""
        try:
            return response.json()
        except ValueError as exc:  # includes the JSON error of requests
            raise self.error(f"{self.policy.label} returned a response that is not JSON") from exc

    def cached(self, key: Hashable, load: Callable[[], object], keep: Callable[[object], bool] = lambda _: True):
        """
        Return the saved value of `key`, or the result of load(), which is then saved for a day.

        An expired value is used when load() raises SearchError, except for a rejected API key. Failures are never saved, nor values that `keep`
        refuses. The key must not contain secrets, and nobody may change the value.
        """
        with self._cache_lock:
            saved = self._cache.get(key)
        if saved is not None and time.monotonic() - saved[0] < CACHE_SECONDS:
            return saved[1]
        try:
            value = load()
        except SearchError as error:
            if saved is None or isinstance(error, SearchAuthError):  # the user must know about a rejected key
                raise
            logger.warning("Using expired %s results: %s", self.policy.label, error)
            return saved[1]
        if keep(value):
            with self._cache_lock:
                self._cache.pop(key, None)  # so that a refreshed value goes to the end
                self._cache[key] = (time.monotonic(), value)
                if len(self._cache) > CACHE_SIZE:
                    del self._cache[next(iter(self._cache))]
        return value

    @contextmanager
    def _turn(self, interval: float, deadline: float) -> Iterator[None]:
        """Wait until a request may start. Raises SearchError at once if that is after the deadline."""
        serial = self.policy.one_at_a_time
        label = self.policy.label
        if serial and not self._connection.acquire(timeout=max(0, deadline - time.monotonic())):
            raise self.error(f"{label} request not sent: other searches are waiting")
        try:
            with self._schedule:
                now = time.monotonic()
                if now < self._blocked_until:
                    raise self.error(f"{label} request not sent: blocked after an earlier HTTP 429",
                                     SearchRateLimitError, self._blocked_until - now)
                start = max(now, self._next_start)
                if deadline - start < MIN_ATTEMPT_SECONDS:
                    raise self.error(f"{label} request not sent: no time left")
                self._next_start = start + interval
            if start > now:
                time.sleep(start - now)
            try:
                yield
            finally:
                if serial:
                    self._next_start = time.monotonic() + interval
        finally:
            if serial:
                self._connection.release()

    def _send(self, method: str, url: str, deadline: float, kwargs: dict) -> requests.Response:
        """
        Send one request and return its response, or raise requests.Timeout at the deadline.

        The timeout of requests restarts with every byte, so a server that sends its answer very slowly could hold
        a search forever. The request runs in a thread, and the search stops waiting for it at the deadline. The
        connection then stays open in the background until the server ends it or goes silent.
        """
        remaining = deadline - time.monotonic()
        send = getattr(requests, method)
        result: queue.SimpleQueue = queue.SimpleQueue()

        def run() -> None:
            try:
                result.put((send(url, timeout=min(self.policy.timeout, remaining), **kwargs), None))
            except Exception as exc:  # noqa: BLE001 - raised again below, in the thread of the search
                result.put((None, exc))

        # The copy of the context has the secrets that the logs must hide (see scripts.logs)
        threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True,
                         name=f"http-{self.policy.label}").start()
        try:
            response, error = result.get(timeout=remaining)
        except queue.Empty:
            raise requests.Timeout("The response took too long") from None
        if error is not None:
            raise error
        return response


def _retry_after(response: requests.Response) -> int:
    """Return the seconds that the server asks to wait, or 0. The form with a date is not used by our providers."""
    value = response.headers.get("Retry-After", "")
    return int(value) if value.isdecimal() else 0
