"""PubMed, biomedical literature, through the NCBI E-utilities, behind the SearchSource interface.

A search takes two requests: ESearch returns the IDs of the best matches, and EFetch returns their records.

E-utilities manual: https://www.ncbi.nlm.nih.gov/books/NBK25497/
Usage policy: https://www.ncbi.nlm.nih.gov/home/about/policies/ (section "Guidelines for Scripting Calls")
"""
from __future__ import annotations

import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.registry import enabled_names, registry

logger = logging.getLogger(__name__)

NAME = "pubmed"
CONFIG_KEY = "NCBI_API_KEY"
EMAIL_CONFIG_KEY = "NCBI_EMAIL"
TOOL = "ResearchBuddy"  # sent with the email, so that NCBI can contact whoever runs the app
SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PAPER_URL = "https://pubmed.ncbi.nlm.nih.gov/{}/"
MAX_PAPERS = 100  # full records are large: 100 take about 1 MB and 4 seconds
TIMEOUT_SECONDS = 15  # per request
SEARCH_SECONDS = 30  # for both steps, with their retries: a user is waiting
MIN_ATTEMPT_SECONDS = 3  # with less time left than this, another attempt is not worth it
BACKOFF_SECONDS = (1, 2, 4)  # wait before each new attempt of a step
# NCBI allows 3 requests per second without a key, and 10 with one
REQUEST_INTERVAL_SECONDS = 0.35
REQUEST_INTERVAL_WITH_KEY_SECONDS = 0.11
TRANSIENT_STATUS = {429, 500, 502, 503, 504}
STATUS_ERRORS = {401: SearchAuthError, 403: SearchAuthError, 429: SearchRateLimitError}

UNAVAILABLE_MESSAGE = ("PubMed is not returning results right now. Use another search source, "
                       "or try again in a few minutes.")
AUTH_MESSAGE = f"PubMed rejected the API key. Check the {CONFIG_KEY} setting."

# A "quoted phrase", or a word that may have inner hyphens, dots or apostrophes
WORD = r"\w+(?:[-.'’]\w+)*"
TERM_PATTERN = re.compile(rf'"([^"]+)"|({WORD})')

# The limit applies to all requests together, so every PubMedSource in the process shares it
_schedule_lock = threading.Lock()
_next_request = 0.0


def _wait_for_turn(interval: float) -> None:
    """Wait until a request may start, at least `interval` seconds after the previous one."""
    global _next_request
    with _schedule_lock:
        now = time.monotonic()
        start = max(now, _next_request)
        _next_request = start + interval
    if start > now:
        time.sleep(start - now)


def build_query(query: str) -> str:
    """Turn plain text into a PubMed search. "Quoted phrases" stay together, and PubMed looks for every other word.

    PubMed's own syntax, such as [field tags] and *, is removed. So are the words and, or and not: PubMed reads them
    as operators even in lower case, and "asthma in children or adults" would return every paper about adults.
    """
    terms = []
    for phrase, word in TERM_PATTERN.findall(query):
        if phrase:
            phrase = " ".join(re.findall(WORD, phrase))
            if phrase:
                terms.append(f'"{phrase}"')
        elif word.lower() not in {"and", "or", "not"}:
            terms.append(word)
    return " ".join(terms)


def _text(element: ET.Element | None, path: str = ".") -> str | None:
    """Return the text of an element on one line, with the text inside tags such as <i> and <sub>, or None."""
    found = element.find(path) if element is not None else None
    return " ".join("".join(found.itertext()).split()) or None if found is not None else None


def _title(article: ET.Element) -> str | None:
    """Return the title without PubMed's final period, and without the [brackets] around a translated title."""
    title = _text(article, "ArticleTitle")
    if title is None or title.strip("[].") == "Not Available":
        title = _text(article, "VernacularTitle") or _text(article, "Book/BookTitle")
    if title is None:
        return None
    if title.endswith(".") and not title.endswith(".."):
        title = title[:-1]
    translated = re.fullmatch(r"\[([^\[\]]+)\]", title)
    return translated.group(1).rstrip(".") if translated else title


def _authors(article: ET.Element) -> tuple[str, ...]:
    """Return the authors, people or groups. The editors of a book are not authors."""
    names = []
    for authors in article.findall("AuthorList"):
        if authors.get("Type") == "editors":
            continue
        for author in authors.findall("Author"):
            parts = [_text(author, "ForeName") or _text(author, "Initials"), _text(author, "LastName"),
                     _text(author, "Suffix")]
            names.append(" ".join(part for part in parts if part) or _text(author, "CollectiveName") or "")
    return tuple(names)


def _abstract(article: ET.Element) -> str | None:
    """Return the abstract. The sections of a structured abstract keep their labels: "METHODS: ..."."""
    sections = []
    for section in article.findall("Abstract/AbstractText"):
        text, label = _text(section), section.get("Label")
        if text:
            sections.append(f"{label}: {text}" if label and label != "UNLABELLED" else text)
    return " ".join(sections) or None


def _year(article: ET.Element) -> int | None:
    """Return the year of the issue, or of the online version when the issue has none. MedlineDate is free text."""
    for path in ("Journal/JournalIssue/PubDate/Year", "Journal/JournalIssue/PubDate/MedlineDate", "ArticleDate/Year",
                 "ContributionDate/Year", "Book/PubDate/Year"):  # the last two are for books
        match = re.search(r"\b(1[5-9]|20)\d{2}\b", _text(article, path) or "")
        if match:
            return int(match.group())
    return None


def _doi(record: ET.Element, article: ET.Element) -> str | None:
    # The full paths matter: the DOIs of the paper's references are in the same record
    ids = [item for path in ("PubmedData/ArticleIdList/ArticleId", "BookDocument/ArticleIdList/ArticleId")
           for item in record.findall(path) if item.get("IdType") == "doi"]
    ids += [item for item in article.findall("ELocationID") if item.get("EIdType") == "doi"]
    for item in ids:
        try:
            doi = normalize_doi(_text(item))
        except ValueError:
            continue
        if doi:
            return doi
    return None


def paper_from_record(record: ET.Element, retrieved_at: datetime) -> tuple[str, Paper] | None:
    """Turn a PubmedArticle or a PubmedBookArticle into its PubMed ID and a Paper. None without an ID or a title."""
    book = record.find("BookDocument")
    article = book if book is not None else record.find("MedlineCitation/Article")
    pmid = _text(record, "MedlineCitation/PMID") or _text(book, "PMID")
    title = _title(article) if article is not None else None
    if pmid is None or title is None:
        return None
    return pmid, Paper(
        title=title,
        authors=_authors(article),
        year=_year(article),
        abstract=_abstract(article),
        doi=_doi(record, article),
        url=PAPER_URL.format(pmid),
        source=NAME,
        retrieved_at=retrieved_at,
    )


def _malformed(reason: str) -> SearchError:
    return SearchError(f"PubMed returned a malformed response: {reason}", user_message=UNAVAILABLE_MESSAGE)


def parse_ids(response: requests.Response) -> list[str]:
    """Return the PubMed IDs of an ESearch response, best match first."""
    try:
        result = response.json()["esearchresult"]
        if "ERROR" in result:
            raise SearchError(f"PubMed rejected the search: {result['ERROR']}", user_message=UNAVAILABLE_MESSAGE)
        count, ids = int(result["count"]), result["idlist"]
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        raise _malformed("the search step") from exc
    if not isinstance(ids, list) or not all(isinstance(pmid, str) and pmid.isdecimal() for pmid in ids):
        raise _malformed("the IDs")
    if count > 0 and not ids:
        raise _malformed(f"{count} results without IDs")
    return ids


def parse_records(response: requests.Response, ids: list[str], retrieved_at: datetime) -> list[Paper]:
    """Return the papers of an EFetch response, in the order of `ids`."""
    try:
        root = ET.fromstring(response.content)
    except (ET.ParseError, LookupError, ValueError) as exc:  # the last two: an unknown or unsupported encoding
        raise _malformed("the records are not valid XML") from exc
    if root.tag != "PubmedArticleSet":
        raise _malformed("the records")
    papers = dict(found for record in root if (found := paper_from_record(record, retrieved_at)) is not None)
    found = [papers[pmid] for pmid in ids if pmid in papers]
    if not found:
        raise _malformed("no records for the IDs")
    if len(found) < len(ids):
        logger.warning("PubMed returned %d of %d records", len(found), len(ids))
    return found


class PubMedSource:
    name = NAME

    def __init__(self, api_key: str | None = None, email: str | None = None) -> None:
        self.api_key = api_key
        self.email = email

    def _identification(self) -> dict:
        data = {"api_key": self.api_key} if self.api_key else {}
        if self.email:
            data |= {"tool": TOOL, "email": self.email}
        return data

    def _is_key_error(self, response: requests.Response) -> bool:
        """NCBI answers HTTP 400 to an invalid key. The body has the key, so it must not reach errors or logs."""
        return bool(self.api_key) and response.status_code == 400 and "api key" in response.text.lower()

    def _post(self, url: str, params: dict, deadline: float) -> requests.Response:
        """Send one step and return its response, retrying transient failures while there is time."""
        interval = REQUEST_INTERVAL_WITH_KEY_SECONDS if self.api_key else REQUEST_INTERVAL_SECONDS
        error_type, reason = SearchError, "no time left"
        for backoff in (*BACKOFF_SECONDS, None):
            _wait_for_turn(interval)
            timeout = min(TIMEOUT_SECONDS, deadline - time.monotonic())
            if timeout <= 0:
                break
            try:
                # POST keeps the key and the email out of the URL, which libraries log
                response = requests.post(url, data={"db": "pubmed", **params, **self._identification()},
                                         timeout=timeout)
                if response.status_code == 200:
                    return response
                reason = f"HTTP {response.status_code}"
                error_type = STATUS_ERRORS.get(response.status_code, SearchError)
                if self._is_key_error(response):
                    error_type = SearchAuthError
                transient = response.status_code in TRANSIENT_STATUS
            except requests.RequestException as exc:
                reason = type(exc).__name__
                transient = isinstance(exc, (requests.ConnectionError, requests.Timeout))
                error_type = SearchNetworkError if transient else SearchError

            logger.warning("PubMed request failed: %s", reason)
            if not transient or backoff is None or deadline - time.monotonic() - backoff < MIN_ATTEMPT_SECONDS:
                break
            time.sleep(backoff)
        rejected_key = error_type is SearchAuthError and self.api_key
        raise error_type(f"PubMed request failed: {reason}",
                         user_message=AUTH_MESSAGE if rejected_key else UNAVAILABLE_MESSAGE)

    def search(self, query: str, limit: int) -> list[Paper]:
        """Return up to `limit` papers (at most MAX_PAPERS), best match first."""
        term = build_query(check_search_args(query, limit))
        if not term:
            return []  # only punctuation or connecting words: nothing to search for
        deadline = time.monotonic() + SEARCH_SECONDS
        found = self._post(SEARCH_URL, {
            "term": term, "retmax": min(limit, MAX_PAPERS), "retmode": "json", "sort": "relevance",
        }, deadline)
        ids = parse_ids(found)[:limit]
        if not ids:
            return []
        records = self._post(FETCH_URL, {"id": ",".join(ids), "retmode": "xml"}, deadline)
        return parse_records(records, ids, datetime.now(UTC))


def from_config(config: Mapping[str, str]) -> PubMedSource | None:
    """Enable the source only when SEARCH_SOURCES names it, with the API key and the contact email if there are any.

    The agent has no tool for it yet: on by default, it would break every question.
    """
    if NAME not in enabled_names(config):
        return None
    api_key, email = ((config.get(key) or "").strip() or None for key in (CONFIG_KEY, EMAIL_CONFIG_KEY))
    return PubMedSource(api_key, email)


registry.register(NAME, from_config)
