import logging
import time
from datetime import datetime

import requests
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError
from scripts.logs import redact

logger = logging.getLogger(__name__)

SERPAPI_URL = "https://serpapi.com/search.json"
PAGE_SIZE = 10  # Google Scholar results per page
MAX_PAPERS = 20  # each page is a billed search
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 3
BACKOFF_SECONDS = 1
# 429 is left out: SerpApi uses it for exhausted quotas, which a short wait does not fix
TRANSIENT_STATUS = {500, 502, 503, 504}
STATUS_ERRORS = {401: SearchAuthError, 403: SearchAuthError, 429: SearchRateLimitError}


def _redact_api_key(record: logging.LogRecord) -> bool:
    """Hide the API key in the request URLs that urllib3 logs at DEBUG level."""
    message = record.getMessage()
    if "api_key=" in message:
        record.msg = redact(message)
        record.args = ()
    return True


logging.getLogger("urllib3.connectionpool").addFilter(_redact_api_key)


class GoogleScholarToolSpec(BaseToolSpec):
    spec_functions = ["google_scholar_query"]

    def __init__(self, api_key: str | None = None, replay=None, recorder=None, search_log=None) -> None:
        """
        Initialize with parameters.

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

    def google_scholar_query(
        self, query: str, num_papers: int = 5, year_from: int | None = None, year_to: int | None = None
    ) -> list[dict]:
        """
        Make a query to Google Scholar to find papers with their titles, abstracts, authors, publication year, publication venue, and DOI.
        Only papers published between year_from and year_to (both included) are returned.
        Without years, the search covers the last two years. Put the years in year_from and year_to, not in the query.

        Example inputs:
            query="deep learning"
            query="quantum mechanics applications", year_from=2020, year_to=2022
            query="lung nodule segmentation", year_from=<current year>, year_to=<current year> for this year's papers

        Args:
            query (str): The query to be passed to Google Scholar.
            num_papers (int): The maximum number of papers to retrieve, up to 20.
            year_from (int | None): First publication year. Defaults to two years before year_to.
            year_to (int | None): Last publication year. Defaults to the current year.
        """
        num_papers = min(num_papers, MAX_PAPERS)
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
            entry = {"query": query, "num_papers": num_papers, "year_from": year_from, "year_to": year_to,
                     "papers": None}
            self.search_log.append(entry)

        while len(papers) < num_papers:
            try:
                data = self._fetch_page(params)
            except SearchError:
                if not papers:
                    raise
                break  # keep the papers from the previous pages
            results = data.get("organic_results") or []
            for paper in results[:num_papers - len(papers)]:
                papers.append({
                    "title": paper.get("title"),
                    "abstract": paper.get("snippet"),
                    "authors_reviews_year_pub": (paper.get("publication_info") or {}).get("summary"),
                    "link": paper.get("link"),
                })
            if not results or not (data.get("serpapi_pagination") or {}).get("next"):
                break
            params = {**params, "start": params["start"] + PAGE_SIZE}

        if self.search_log is not None:
            entry["papers"] = len(papers)
        return papers


# Example usage: python -m scripts.google_scholar_tool
if __name__ == "__main__":
    import os

    from dotenv import load_dotenv

    load_dotenv()
    scholar_tool = GoogleScholarToolSpec(api_key=os.environ["SERPAPI_API_KEY"])
    query = "classification of lung diseases on CT images"
    num_papers = 10  # Set how many papers to return
    results = scholar_tool.google_scholar_query(query, num_papers=num_papers)
    for paper in results:
        print(f"Title: {paper['title']}")
        print(f"Abstract: {paper['abstract']}")
        print(f"{paper['authors_reviews_year_pub']}")
        print(f"Link: {paper['link']}\n")
