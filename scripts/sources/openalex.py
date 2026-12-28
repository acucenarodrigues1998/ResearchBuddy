"""OpenAlex, an open catalog of scholarly works, behind the SearchSource interface. The API key is optional.

API documentation: https://help.openalex.org/api/ (searching, authentication and errors)
The data is CC0. Attribution is welcome but not required.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.registry import enabled_names, registry

logger = logging.getLogger(__name__)

NAME = "openalex"
CONFIG_KEY = "OPENALEX_API_KEY"
API_URL = "https://api.openalex.org/works"
FIELDS = "id,doi,display_name,publication_year,authorships,abstract_inverted_index,primary_location"
MAX_PAPERS = 100  # the most the API documents per page
MAX_QUERY_LENGTH = 1500  # the API rejects longer searches
TIMEOUT_SECONDS = 15  # per request
SEARCH_SECONDS = 30  # for the whole search, with its retries: a user is waiting
MIN_ATTEMPT_SECONDS = 3  # with less time left than this, another attempt is not worth it
BACKOFF_SECONDS = (1, 2, 4)  # wait before each new attempt, unless the API asks for longer
TRANSIENT_STATUS = {429, 500, 502, 503, 504}
STATUS_ERRORS = {401: SearchAuthError, 403: SearchAuthError, 429: SearchRateLimitError}
DAILY_BUDGET = "daily_budget"  # the reason of a 429 that lasts until the next day

UNAVAILABLE_MESSAGE = ("OpenAlex is not returning results right now. Use another search source, "
                       "or try again in a few minutes.")
DAILY_BUDGET_MESSAGE = "The daily OpenAlex limit was reached. Use another search source, or try again tomorrow."
AUTH_MESSAGE = f"OpenAlex rejected the API key. Check the {CONFIG_KEY} setting."

# A "quoted phrase", or a word that may have inner hyphens, dots or apostrophes
WORD = r"\w+(?:[-.'’]\w+)*"
TERM_PATTERN = re.compile(rf'"([^"]+)"|({WORD})')


def build_query(query: str) -> str:
    """Turn plain text into an OpenAlex search. "Quoted phrases" stay together.

    Search syntax is removed: characters such as * and ? can make the API reject the search, and AND, OR and NOT
    are operators only in upper case.
    """
    terms, length = [], 0
    for phrase, word in TERM_PATTERN.findall(query):
        term = word or " ".join(re.findall(WORD, phrase))
        if not term:
            continue
        if phrase:
            term = f'"{term}"'
        elif term in {"AND", "OR", "NOT"}:
            term = term.lower()
        length += len(term) + 1
        if length > MAX_QUERY_LENGTH:
            break
        terms.append(term)
    return " ".join(terms)


def rebuild_abstract(index: Mapping[str, list[int]] | None) -> str | None:
    """Rebuild the abstract from OpenAlex's inverted index, which maps each word to its positions in the text.

    Nothing else is cleaned: a "<" is usually real text, as in "P<0.001". Returns None without a usable index, so
    that one bad abstract does not lose the other papers.
    """
    if not index:
        return None
    try:
        words = sorted((position, word) for word, positions in index.items() for position in positions)
        return " ".join(" ".join(word for _, word in words).split()) or None
    except (AttributeError, TypeError):
        logger.warning("OpenAlex returned an abstract in an unknown format")
        return None


def _doi(work: dict) -> str | None:
    try:
        return normalize_doi(work.get("doi"))
    except ValueError:
        return None


def paper_from_work(work: dict, retrieved_at: datetime) -> Paper | None:
    """Turn one OpenAlex work into a Paper. Returns None for a work without a title."""
    if not (work.get("display_name") or "").strip():
        return None
    authors = [(authorship.get("author") or {}).get("display_name") or authorship.get("raw_author_name") or ""
               for authorship in work.get("authorships") or []]
    return Paper(
        title=work["display_name"],
        authors=tuple(authors),
        year=work.get("publication_year"),
        abstract=rebuild_abstract(work.get("abstract_inverted_index")),
        doi=_doi(work),
        url=(work.get("primary_location") or {}).get("landing_page_url") or work.get("doi") or work.get("id"),
        source=NAME,
        retrieved_at=retrieved_at,
    )


def parse_response(data: object, retrieved_at: datetime) -> list[Paper]:
    """Return the papers of an API response. Raises SearchError when it is malformed."""
    try:
        total = int(data["meta"]["count"])
        papers = [paper for work in data["results"] if (paper := paper_from_work(work, retrieved_at)) is not None]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SearchError("OpenAlex returned a malformed response", user_message=UNAVAILABLE_MESSAGE) from exc
    if total > 0 and not papers:
        raise SearchError(f"OpenAlex reported {total} results but returned no papers",
                          user_message=UNAVAILABLE_MESSAGE)
    return papers


def _is_daily_budget(response: requests.Response) -> bool:
    """Tell a 429 for the daily budget, which a short wait does not fix, from one for too many requests per second."""
    try:
        return response.json().get("reason") == DAILY_BUDGET
    except (requests.RequestException, AttributeError):
        return False


def _retry_after(response: requests.Response) -> int:
    value = response.headers.get("Retry-After", "")
    return int(value) if value.isdecimal() else 0


class OpenAlexSource:
    name = NAME

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def _fetch(self, params: dict) -> object:
        """Return the decoded response, retrying transient failures while there is time."""
        # A header keeps the key out of the URL, which libraries log
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        deadline = time.monotonic() + SEARCH_SECONDS
        for backoff in (*BACKOFF_SECONDS, None):
            wait = backoff
            message = UNAVAILABLE_MESSAGE
            try:
                response = requests.get(API_URL, params=params, headers=headers,
                                        timeout=min(TIMEOUT_SECONDS, deadline - time.monotonic()))
                if response.status_code == 200:
                    return response.json()
                reason = f"HTTP {response.status_code}"
                error_type = STATUS_ERRORS.get(response.status_code, SearchError)
                transient = response.status_code in TRANSIENT_STATUS
                if error_type is SearchAuthError and self.api_key:
                    message = AUTH_MESSAGE
                elif response.status_code == 429 and _is_daily_budget(response):
                    reason, message, transient = f"{reason}, {DAILY_BUDGET}", DAILY_BUDGET_MESSAGE, False
                if backoff is not None:
                    wait = max(backoff, _retry_after(response))
            except requests.RequestException as exc:
                # The exception text can contain the header with the API key: keep only the type
                reason = type(exc).__name__
                transient = isinstance(exc, (requests.ConnectionError, requests.Timeout))
                error_type = SearchNetworkError if transient else SearchError

            logger.warning("OpenAlex request failed: %s", reason)
            if not transient or wait is None or deadline - time.monotonic() - wait < MIN_ATTEMPT_SECONDS:
                break
            time.sleep(wait)
        raise error_type(f"OpenAlex request failed: {reason}", user_message=message)

    def search(self, query: str, limit: int) -> list[Paper]:
        """Return up to `limit` papers (at most MAX_PAPERS), best match first."""
        query = build_query(check_search_args(query, limit))
        if not query:
            return []  # only punctuation: nothing to search for
        limit = min(limit, MAX_PAPERS)
        data = self._fetch({"search": query, "per_page": limit, "select": FIELDS})
        return parse_response(data, datetime.now(UTC))[:limit]


def from_config(config: Mapping[str, str]) -> OpenAlexSource | None:
    """Enable the source only when SEARCH_SOURCES names it, with the API key if there is one.

    The agent has no tool for it yet: on by default, it would break every question.
    """
    if NAME not in enabled_names(config):
        return None
    return OpenAlexSource((config.get(CONFIG_KEY) or "").strip() or None)


registry.register(NAME, from_config)
