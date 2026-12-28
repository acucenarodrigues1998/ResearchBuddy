"""arXiv preprints, through the arXiv API, behind the SearchSource interface. It needs no API key.

API manual: https://info.arxiv.org/help/api/user-manual.html
Terms of use: https://info.arxiv.org/help/api/tou.html (one request every three seconds, one connection at a time)
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchError, SearchNetworkError, SearchRateLimitError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.registry import enabled_names, registry

logger = logging.getLogger(__name__)

NAME = "arxiv"
API_URL = "https://export.arxiv.org/api/query"
MAX_PAPERS = 100  # one request per search. The API allows up to 2000 results per request
TIMEOUT_SECONDS = 30  # per request
SEARCH_SECONDS = 45  # for the whole search, with its retries: a user is waiting
MIN_ATTEMPT_SECONDS = 5  # with less time left than this, another attempt is not worth it
BACKOFF_SECONDS = (3, 10)  # wait before the second and the third attempt
REQUEST_INTERVAL_SECONDS = 3  # required by the terms of use
# After HTTP 429, searches fail at once for this long, without calling arXiv: more requests do not help.
# arXiv does not document how long a block lasts
BLOCK_SECONDS = 5 * 60
# The manual asks clients to cache: results change only when new papers are added, at most once a day
CACHE_SECONDS = 24 * 60 * 60
CACHE_SIZE = 256
TRANSIENT_STATUS = {500, 502, 503, 504}

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
ERROR_ID = "/api/errors"  # the API reports an error as an entry with this in its id

# A "quoted phrase", or a word that may have inner hyphens, dots or apostrophes
TERM_PATTERN = re.compile(r'"([^"]+)"|(\w+(?:[-.\'’]\w+)*)')

# The limits apply to all requests together, so every ArxivSource in the process shares them
_request_lock = threading.Lock()
_last_request_end: float | None = None
_blocked_until: float | None = None

# (search_query, limit) -> (when it was saved, papers). In memory, shared by every ArxivSource, oldest first
_cache: dict[tuple[str, int], tuple[float, tuple[Paper, ...]]] = {}
_cache_lock = threading.Lock()


def _unavailable(error_type: type[SearchError], reason: str, wait_seconds: float = BLOCK_SECONDS) -> SearchError:
    """Create an error that tells the user to try another source, or arXiv again later."""
    minutes = max(1, math.ceil(wait_seconds / 60))
    return error_type(reason, user_message=(
        "arXiv is not returning results right now. Use another search source, "
        f"or try again in {minutes} minute{'s' if minutes > 1 else ''}."))


def build_query(query: str) -> str:
    """Turn plain text into an arXiv query that requires every word, in any field. "Quoted phrases" stay together.

    Each term is quoted, so a word such as AND, or a character such as a parenthesis, is never read as query syntax.
    """
    terms = []
    for phrase, word in TERM_PATTERN.findall(query):
        term = word or " ".join(re.findall(r"\w+(?:[-.'’]\w+)*", phrase))
        if term:
            terms.append(f'all:"{term}"')
    return " AND ".join(terms)


def _text(element: ET.Element, tag: str) -> str | None:
    """Return the text of a child element on one line, or None. arXiv breaks titles and abstracts into lines."""
    return " ".join((element.findtext(tag) or "").split()) or None


def _doi(entry: ET.Element) -> str | None:
    """Return the DOI of the published version. Authors type it, so a value that is not a DOI is ignored."""
    values = (_text(entry, f"{ARXIV}doi") or "").split()
    try:
        return normalize_doi(values[0]) if values else None
    except ValueError:
        return None


def _url(entry: ET.Element) -> str | None:
    """Return the link to the abstract page, over HTTPS."""
    links = [link.get("href") for link in entry.findall(f"{ATOM}link") if link.get("rel") == "alternate"]
    url = (links[0] if links else None) or _text(entry, f"{ATOM}id")
    return re.sub(r"^http://", "https://", url) if url else None


def paper_from_entry(entry: ET.Element, retrieved_at: datetime) -> Paper | None:
    """Turn one Atom entry into a Paper. Returns None for an entry without a title."""
    title = _text(entry, f"{ATOM}title")
    if title is None:
        return None
    year = re.match(r"\d{4}", _text(entry, f"{ATOM}published") or "")
    return Paper(
        title=title,
        authors=tuple(_text(author, f"{ATOM}name") or "" for author in entry.findall(f"{ATOM}author")),
        year=int(year.group()) if year else None,
        abstract=_text(entry, f"{ATOM}summary"),
        doi=_doi(entry),
        url=_url(entry),
        source=NAME,
        retrieved_at=retrieved_at,
    )


def parse_feed(content: bytes, retrieved_at: datetime) -> list[Paper]:
    """Return the papers of an API response. Raises SearchError when it is malformed or reports an error."""
    try:
        feed = ET.fromstring(content)
    except (ET.ParseError, LookupError, ValueError) as exc:  # the last two: an unknown or unsupported encoding
        raise _unavailable(SearchError, "arXiv returned a response that is not valid XML") from exc
    total = _text(feed, f"{OPENSEARCH}totalResults")
    if feed.tag != f"{ATOM}feed" or total is None or not total.isdecimal():
        raise _unavailable(SearchError, "arXiv returned a response that is not a search feed")

    entries = feed.findall(f"{ATOM}entry")
    for entry in entries:
        if ERROR_ID in (_text(entry, f"{ATOM}id") or ""):
            reason = _text(entry, f"{ATOM}summary") or "no reason given"
            raise SearchError(f"arXiv rejected the search: {reason}",
                              user_message="arXiv could not understand this search. Try writing it in a different way.")
    papers = [paper for entry in entries if (paper := paper_from_entry(entry, retrieved_at)) is not None]
    if not papers and int(total) > 0:
        raise _unavailable(SearchError, f"arXiv reported {total} results but returned no papers")
    return papers


def _get(params: dict, deadline: float) -> requests.Response:
    """Send one request, at least REQUEST_INTERVAL_SECONDS after the previous one ended, and never two at a time.

    Raises a SearchError without sending it while arXiv blocks this client, or when the deadline is too close.
    """
    global _last_request_end, _blocked_until
    if not _request_lock.acquire(timeout=max(0, deadline - time.monotonic())):
        raise _unavailable(SearchError, "arXiv request not sent: other searches are waiting for arXiv")
    try:
        now = time.monotonic()
        if _blocked_until is not None and now < _blocked_until:
            raise _unavailable(SearchRateLimitError, "arXiv request not sent: blocked after an earlier HTTP 429",
                               _blocked_until - now)
        wait = 0 if _last_request_end is None else max(0, _last_request_end + REQUEST_INTERVAL_SECONDS - now)
        if deadline - now - wait < MIN_ATTEMPT_SECONDS:
            raise _unavailable(SearchError, "arXiv request not sent: no time left")
        if wait:
            time.sleep(wait)
        try:
            timeout = min(TIMEOUT_SECONDS, deadline - time.monotonic())
            response = requests.get(API_URL, params=params, timeout=timeout)
        finally:
            _last_request_end = time.monotonic()
        if response.status_code == 429:
            _blocked_until = _last_request_end + BLOCK_SECONDS
        return response
    finally:
        _request_lock.release()


def _fetch(params: dict) -> bytes:
    """Return the body of the response, retrying transient failures while there is time."""
    deadline = time.monotonic() + SEARCH_SECONDS
    attempts = len(BACKOFF_SECONDS) + 1
    for attempt in range(1, attempts + 1):
        try:
            response = _get(params, deadline)
            if response.status_code == 200:
                return response.content
            reason = f"HTTP {response.status_code}"
            error_type = SearchRateLimitError if response.status_code == 429 else SearchError
            transient = response.status_code in TRANSIENT_STATUS
        except requests.RequestException as exc:
            reason = type(exc).__name__
            transient = isinstance(exc, (requests.ConnectionError, requests.Timeout))
            error_type = SearchNetworkError if transient else SearchError

        logger.warning("arXiv request failed (attempt %d/%d): %s", attempt, attempts, reason)
        if not transient or attempt == attempts:
            break
        backoff = BACKOFF_SECONDS[attempt - 1]
        if deadline - time.monotonic() - backoff < MIN_ATTEMPT_SECONDS:
            break
        time.sleep(backoff)
    raise _unavailable(error_type, f"arXiv request failed: {reason}")


def _save(key: tuple[str, int], papers: list[Paper]) -> None:
    with _cache_lock:
        _cache.pop(key, None)  # so that a refreshed entry goes to the end
        _cache[key] = (time.monotonic(), tuple(papers))
        while len(_cache) > CACHE_SIZE:
            del _cache[next(iter(_cache))]


class ArxivSource:
    name = NAME

    def search(self, query: str, limit: int) -> list[Paper]:
        """Return up to `limit` preprints (at most MAX_PAPERS) that contain every word of the query.

        Results are cached for a day. Expired ones are used when arXiv fails; Paper.retrieved_at has their real date.
        """
        query = check_search_args(query, limit)
        limit = min(limit, MAX_PAPERS)
        search_query = build_query(query)
        if not search_query:
            return []  # only punctuation: nothing to search for
        key = (search_query, limit)
        with _cache_lock:
            saved = _cache.get(key)
        if saved is not None and time.monotonic() - saved[0] < CACHE_SECONDS:
            return list(saved[1])
        try:
            content = _fetch({
                "search_query": search_query,
                "start": 0,
                "max_results": limit,
                "sortBy": "relevance",
                "sortOrder": "descending",
            })
            papers = parse_feed(content, datetime.now(UTC))[:limit]
        except SearchError as error:
            if saved is None:
                raise
            logger.warning("Using expired arXiv results: %s", error)
            return list(saved[1])
        _save(key, papers)
        return papers


def from_config(config: Mapping[str, str]) -> ArxivSource | None:
    """Enable the source only when SEARCH_SOURCES names it.

    It has no key to wait for, and the agent has no tool for it yet: on by default, it would break every question.
    """
    return ArxivSource() if NAME in enabled_names(config) else None


registry.register(NAME, from_config)
