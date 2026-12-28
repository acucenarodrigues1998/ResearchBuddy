"""Semantic Scholar, through its Academic Graph API, behind the SearchSource interface. The API key is optional.

API documentation: https://api.semanticscholar.org/api-docs/graph
License: https://www.semanticscholar.org/product/api/license (published results must credit "Semantic Scholar")
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.registry import enabled_names, registry

logger = logging.getLogger(__name__)

NAME = "semantic_scholar"
CONFIG_KEY = "SEMANTIC_SCHOLAR_API_KEY"
API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,authors,year,abstract,externalIds,url"
MAX_PAPERS = 100  # the most the API returns per request
TIMEOUT_SECONDS = 15  # per request
SEARCH_SECONDS = 30  # for the whole search, with its retries: a user is waiting
MIN_ATTEMPT_SECONDS = 3  # with less time left than this, another attempt is not worth it
BACKOFF_SECONDS = (1, 2, 4, 8)  # wait before each new attempt
REQUEST_INTERVAL_SECONDS = 1  # the limit of a new API key
# 429 is here because, without a key, all anonymous users share one limit: the next attempt often works
TRANSIENT_STATUS = {429, 500, 502, 503, 504}
STATUS_ERRORS = {401: SearchAuthError, 403: SearchAuthError, 429: SearchRateLimitError}

UNAVAILABLE_MESSAGE = ("Semantic Scholar is not returning results right now. Use another search source, "
                       "or try again in a few minutes.")
AUTH_MESSAGE = f"Semantic Scholar rejected the API key. Check the {CONFIG_KEY} setting."

# The limit applies to all requests together, so every SemanticScholarSource in the process shares it
_schedule_lock = threading.Lock()
_next_request = 0.0


def _wait_for_turn(deadline: float) -> bool:
    """Wait until a request may start, REQUEST_INTERVAL_SECONDS after the previous one. False if it is too late."""
    global _next_request
    with _schedule_lock:
        now = time.monotonic()
        start = max(now, _next_request)
        if deadline - start < MIN_ATTEMPT_SECONDS:
            return False
        _next_request = start + REQUEST_INTERVAL_SECONDS
    if start > now:
        time.sleep(start - now)
    return True


def _doi(result: dict) -> str | None:
    try:
        return normalize_doi((result.get("externalIds") or {}).get("DOI"))
    except ValueError:
        return None


def paper_from_result(result: dict, retrieved_at: datetime) -> Paper | None:
    """Turn one search result into a Paper. Returns None for a result without a title."""
    if not (result.get("title") or "").strip():
        return None
    return Paper(
        title=result["title"],
        authors=tuple(author.get("name") or "" for author in result.get("authors") or []),
        year=result.get("year"),
        abstract=result.get("abstract"),  # often missing: some publishers do not allow it
        doi=_doi(result),
        url=result.get("url"),
        source=NAME,
        retrieved_at=retrieved_at,
    )


def parse_response(data: object, retrieved_at: datetime) -> list[Paper]:
    """Return the papers of an API response. Raises SearchError when it is malformed."""
    try:
        total = int(data["total"])
        results = data.get("data") or []
        papers = [paper for result in results if (paper := paper_from_result(result, retrieved_at)) is not None]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SearchError("Semantic Scholar returned a malformed response", user_message=UNAVAILABLE_MESSAGE) from exc
    if total > 0 and not papers:
        raise SearchError(f"Semantic Scholar reported {total} results but returned no papers",
                          user_message=UNAVAILABLE_MESSAGE)
    return papers


class SemanticScholarSource:
    name = NAME

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def _fetch(self, params: dict) -> object:
        """Return the decoded response, retrying transient failures while there is time."""
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        deadline = time.monotonic() + SEARCH_SECONDS
        error_type, reason = SearchError, "too many searches are waiting"
        for backoff in (*BACKOFF_SECONDS, None):
            if not _wait_for_turn(deadline):
                break
            try:
                # requests would send the key along to the target of a redirect
                response = requests.get(API_URL, params=params, headers=headers, allow_redirects=False,
                                        timeout=min(TIMEOUT_SECONDS, deadline - time.monotonic()))
                if response.status_code == 200:
                    return response.json()
                reason = f"HTTP {response.status_code}"
                error_type = STATUS_ERRORS.get(response.status_code, SearchError)
                transient = response.status_code in TRANSIENT_STATUS
            except requests.RequestException as exc:
                # The exception text can contain the header with the API key: keep only the type
                reason = type(exc).__name__
                transient = isinstance(exc, (requests.ConnectionError, requests.Timeout))
                error_type = SearchNetworkError if transient else SearchError

            logger.warning("Semantic Scholar request failed: %s", reason)
            if not transient or backoff is None or deadline - time.monotonic() - backoff < MIN_ATTEMPT_SECONDS:
                break
            time.sleep(backoff)
        rejected_key = error_type is SearchAuthError and self.api_key
        raise error_type(f"Semantic Scholar request failed: {reason}",
                         user_message=AUTH_MESSAGE if rejected_key else UNAVAILABLE_MESSAGE)

    def search(self, query: str, limit: int) -> list[Paper]:
        """Return up to `limit` papers (at most MAX_PAPERS), best match first."""
        query = check_search_args(query, limit)
        # The API finds nothing for terms with a hyphen, and asks for a space instead
        query = " ".join(re.sub(r"[-\u2010-\u2015]", " ", query).split())
        if not query:
            return []  # only hyphens: nothing to search for
        limit = min(limit, MAX_PAPERS)
        data = self._fetch({"query": query, "fields": FIELDS, "limit": limit})
        return parse_response(data, datetime.now(UTC))[:limit]


def from_config(config: Mapping[str, str]) -> SemanticScholarSource | None:
    """Enable the source only when SEARCH_SOURCES names it, with the API key if there is one.

    The agent has no tool for it yet: on by default, it would break every question.
    """
    if NAME not in enabled_names(config):
        return None
    return SemanticScholarSource((config.get(CONFIG_KEY) or "").strip() or None)


registry.register(NAME, from_config)
