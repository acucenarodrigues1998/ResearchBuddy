"""Semantic Scholar, through its Academic Graph API, behind the SearchSource interface. The API key is optional.

API documentation: https://api.semanticscholar.org/api-docs/graph
License: https://www.semanticscholar.org/product/api/license (published results must credit "Semantic Scholar")
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchAuthError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.http_client import HttpClient, Policy
from scripts.sources.registry import enabled_names, registry

NAME = "semantic_scholar"
CONFIG_KEY = "SEMANTIC_SCHOLAR_API_KEY"
API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = "title,authors,year,abstract,externalIds,url"
MAX_PAPERS = 100  # the most the API returns per request
AUTH_MESSAGE = f"Semantic Scholar rejected the API key. Check the {CONFIG_KEY} setting."

# One request per second is the limit of a new API key. HTTP 429 is retried because, without a key, all anonymous
# users share one limit: the next attempt often works
client = HttpClient(Policy(label="Semantic Scholar", backoff=(1, 2, 4, 8), interval=1))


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
        raise client.error("Semantic Scholar returned a malformed response") from exc
    if total > 0 and not papers:
        raise client.error(f"Semantic Scholar reported {total} results but returned no papers")
    return papers


class SemanticScholarSource:
    name = NAME
    label = "Semantic Scholar"
    good_for = ("Papers from every field, strongest in computer science and biomedicine. Good at ranking by relevance, "
                "and at finding a paper by a description of its topic.")

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key

    def _rejected_key(self, response: requests.Response) -> SearchAuthError | None:
        if self.api_key and response.status_code in {401, 403}:
            return SearchAuthError("Semantic Scholar rejected the API key", user_message=AUTH_MESSAGE)
        return None

    def search(self, query: str, limit: int, year_from: int | None = None,
               year_to: int | None = None) -> list[Paper]:
        """Return up to `limit` papers (at most MAX_PAPERS), best match first."""
        query = check_search_args(query, limit)
        # The API finds nothing for terms with a hyphen, and asks for a space instead
        query = " ".join(re.sub(r"[-\u2010-\u2015]", " ", query).split())
        if not query:
            return []  # only hyphens: nothing to search for
        limit = min(limit, MAX_PAPERS)
        params = {"query": query, "fields": FIELDS, "limit": limit}
        if year_from or year_to:
            params["year"] = f"{year_from or ''}-{year_to or ''}"

        def load() -> tuple[Paper, ...]:
            # requests would send the key along to the target of a redirect
            response = client.request("get", API_URL, params=params,
                                      headers={"x-api-key": self.api_key} if self.api_key else {},
                                      allow_redirects=False, classify=self._rejected_key)
            return tuple(parse_response(client.json(response), datetime.now(UTC))[:limit])

        return list(client.cached((query, limit, year_from, year_to), load))


def from_config(config: Mapping[str, str]) -> SemanticScholarSource | None:
    """Enable the source when there is an API key, or when SEARCH_SOURCES names it.

    It works without a key, but most requests then fail with HTTP 429, and every search would wait for its retries.
    """
    api_key = (config.get(CONFIG_KEY) or "").strip()
    return SemanticScholarSource(api_key or None) if api_key or NAME in enabled_names(config) else None


registry.register(NAME, from_config)
