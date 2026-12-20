import logging
import time
from datetime import datetime
from typing import Dict, List, Optional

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

    def __init__(self, api_key: Optional[str] = None) -> None:
        """Initialize with parameters."""
        self.api_key = api_key

    def _fetch_page(self, params: Dict) -> Dict:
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

    def google_scholar_query(self, query: str, num_papers: int = 5) -> List[Dict]:
        """
        Make a query to Google Scholar to find papers with their titles, abstracts, authors, publication year, publication venue, and DOI.
        Filters the results to only include papers from the last two years using as_ylo and as_yhi parameters.

        Example inputs:
            "deep learning"
            "quantum mechanics applications"

        Args:
            query (str): The query to be passed to Google Scholar.
            num_papers (int): The maximum number of papers to retrieve, up to 20.
        """
        num_papers = min(num_papers, MAX_PAPERS)
        current_year = datetime.now().year
        params = {
            "engine": "google_scholar",
            "q": query,
            "api_key": self.api_key,
            "as_ylo": current_year - 2,
            "as_yhi": current_year,
            "start": 0,
        }
        papers = []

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
