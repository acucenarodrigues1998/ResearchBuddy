"""Google Scholar, through SerpApi, behind the SearchSource interface.

The source is enabled only when SERPAPI_API_KEY is set. Replay mode (a SearchReplay) needs no key.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError
from scripts.logs import redact
from scripts.sources.base import Paper, check_search_args
from scripts.sources.registry import registry

logger = logging.getLogger(__name__)

NAME = "google_scholar"
CONFIG_KEY = "SERPAPI_API_KEY"
SERPAPI_URL = "https://serpapi.com/search.json"
PAGE_SIZE = 10  # Google Scholar results per page
MAX_PAPERS = 20  # each page is a billed search
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 1
# 429 is left out: SerpApi uses it for exhausted quotas, which a short wait does not fix
TRANSIENT_STATUS = {500, 502, 503, 504}
STATUS_ERRORS = {401: SearchAuthError, 403: SearchAuthError, 429: SearchRateLimitError}

# "A Silva, B Souza - Medical Imaging, 2025 - Elsevier": authors, then venue and year, then publisher
YEAR_PATTERN = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
DOI_IN_LINK = re.compile(r"(?:doi\.org/|/doi/(?:abs/|full/|pdf/|epdf/)?)(10\.\d{4,9}/[^\s?#]+)", re.IGNORECASE)


def _redact_api_key(record: logging.LogRecord) -> bool:
    """Hide the API key in the request URLs that urllib3 logs at DEBUG level."""
    message = record.getMessage()
    if "api_key=" in message:
        record.msg = redact(message)
        record.args = ()
    return True


logging.getLogger("urllib3.connectionpool").addFilter(_redact_api_key)


def parse_summary(summary: str | None) -> tuple[tuple[str, ...], int | None]:
    """Return the authors and the year of a publication_info summary. Scholar shortens long lists with "…"."""
    if not summary:
        return (), None
    parts = [part.strip() for part in summary.split(" - ")]
    authors = ()
    if len(parts) > 1:
        authors = tuple(name.strip(" …") for name in parts[0].split(",") if name.strip(" …"))
    years = YEAR_PATTERN.findall(parts[1] if len(parts) > 1 else parts[0])
    return authors, int(years[-1]) if years else None


def doi_from_link(link: str | None) -> str | None:
    """Return the DOI when the link points to a DOI page (doi.org/..., .../doi/10....), else None."""
    match = DOI_IN_LINK.search(link or "")
    return match.group(1).rstrip("/.") if match else None


def paper_from_result(result: dict, retrieved_at: datetime) -> Paper | None:
    """Turn one SerpApi organic result into a Paper. Returns None for a result without a title."""
    if not (result.get("title") or "").strip():
        return None
    authors, year = parse_summary((result.get("publication_info") or {}).get("summary"))
    return Paper(
        title=result["title"],
        authors=authors,
        year=year,
        abstract=result.get("snippet"),
        doi=doi_from_link(result.get("link")),
        url=result.get("link"),
        source=NAME,
        retrieved_at=retrieved_at,
    )


class GoogleScholarSource:
    name = NAME

    def __init__(self, api_key: str | None = None, replay=None, recorder=None, search_log=None) -> None:
        """
        replay: a SearchReplay. When given, the pages come from its fixture and SerpApi is never called.
        recorder: a SearchRecorder that receives every live page, to save it as a fixture.
        search_log: a list that receives the arguments and the number of papers of every search, for run records.
        """
        self.api_key = api_key
        self.replay = replay
        self.recorder = recorder
        self.search_log = search_log

    def _fetch_page(self, params: dict) -> dict:
        """Return one page of results, from the replay fixture or from SerpApi."""
        if self.replay is not None:
            return self.replay.next_response(params)
        data = self._fetch_live_page(params)
        if self.recorder is not None:
            self.recorder.add(params, data)
        return data

    def _fetch_live_page(self, params: dict) -> dict:
        """Return one page of results, or raise a SearchError that does not contain the API key."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = requests.get(SERPAPI_URL, params=params, timeout=TIMEOUT_SECONDS)
                if response.status_code == 200:
                    return response.json()
                reason = f"HTTP {response.status_code}"
                error_type = STATUS_ERRORS.get(response.status_code, SearchError)
                transient = response.status_code in TRANSIENT_STATUS
            except requests.RequestException as exc:
                # The exception text can contain the URL with the API key: keep only the type
                reason = type(exc).__name__
                transient = isinstance(exc, (requests.ConnectionError, requests.Timeout))
                error_type = SearchNetworkError if transient else SearchError

            logger.warning("SerpApi request failed (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, reason)
            if not transient:
                break
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
        raise error_type(f"SerpApi request failed: {reason}")

    def search(self, query: str, limit: int, year_from: int | None = None, year_to: int | None = None) -> list[Paper]:
        """
        Return up to `limit` papers (at most MAX_PAPERS) published between year_from and year_to, both included.

        Without years, the search covers the last two years. A failure on a later page keeps the papers already found.
        """
        query = check_search_args(query, limit)
        limit = min(limit, MAX_PAPERS)
        current_year = datetime.now().year
        year_to = min(year_to or current_year, current_year)  # no paper is published in the future
        year_from = year_from or year_to - 2
        if year_from > year_to:
            raise ValueError(f"year_from ({year_from}) must not be after year_to ({year_to})")
        params = {
            "engine": "google_scholar",
            "q": query,
            "api_key": self.api_key,
            "as_ylo": year_from,
            "as_yhi": year_to,
            "start": 0,
        }
        papers = []
        if self.search_log is not None:
            entry = {"query": query, "num_papers": limit, "year_from": year_from, "year_to": year_to, "papers": None}
            self.search_log.append(entry)

        while len(papers) < limit:
            try:
                data = self._fetch_page(params)
            except SearchError:
                if not papers:
                    raise
                break  # keep the papers from the previous pages
            retrieved_at = datetime.now(UTC)
            results = data.get("organic_results") or []
            for result in results:
                if len(papers) == limit:
                    break
                paper = paper_from_result(result, retrieved_at)
                if paper is not None:
                    papers.append(paper)
            if not results or not (data.get("serpapi_pagination") or {}).get("next"):
                break
            params = {**params, "start": params["start"] + PAGE_SIZE}

        if self.search_log is not None:
            entry["papers"] = len(papers)
        return papers


def from_config(config: Mapping[str, str]) -> GoogleScholarSource | None:
    """Enable the source only when the SerpApi key is set."""
    api_key = (config.get(CONFIG_KEY) or "").strip()
    return GoogleScholarSource(api_key) if api_key else None


registry.register(NAME, from_config)
