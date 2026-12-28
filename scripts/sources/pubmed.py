"""PubMed, biomedical literature, through the NCBI E-utilities, behind the SearchSource interface.

A search takes two requests: ESearch returns the IDs of the best matches, and EFetch returns their records.

E-utilities manual: https://www.ncbi.nlm.nih.gov/books/NBK25497/
Usage policy: https://www.ncbi.nlm.nih.gov/home/about/policies/ (section "Guidelines for Scripting Calls")
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import UTC, datetime

import requests

from scripts.errors import SearchAuthError, SearchError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.http_client import HttpClient, Policy
from scripts.sources.registry import registry

logger = logging.getLogger(__name__)

NAME = "pubmed"
CONFIG_KEY = "NCBI_API_KEY"
EMAIL_CONFIG_KEY = "NCBI_EMAIL"
TOOL = "ResearchBuddy"  # sent with the email, so that NCBI can contact whoever runs the app
SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PAPER_URL = "https://pubmed.ncbi.nlm.nih.gov/{}/"
MAX_PAPERS = 100  # full records are large: 100 take about 1 MB and 4 seconds
INTERVAL_WITH_KEY_SECONDS = 0.11  # 10 requests per second

AUTH_MESSAGE = f"PubMed rejected the API key. Check the {CONFIG_KEY} setting."

# NCBI allows 3 requests per second without a key. The total covers both steps
client = HttpClient(Policy(label="PubMed", interval=0.35))

# A "quoted phrase", or a word that may have inner hyphens, dots or apostrophes
WORD = r"\w+(?:[-.'’]\w+)*"
TERM_PATTERN = re.compile(rf'"([^"]+)"|({WORD})')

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
    return client.error(f"PubMed returned a malformed response: {reason}")


def parse_ids(response: requests.Response) -> list[str]:
    """Return the PubMed IDs of an ESearch response, best match first."""
    try:
        result = response.json()["esearchresult"]
        if "ERROR" in result:
            raise client.error(f"PubMed rejected the search: {result['ERROR']}")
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
    label = "PubMed"
    good_for = ("Biomedical and life sciences literature: medicine, public health, biology, pharmacology. Use it for any "
                "health question. It needs few and precise keywords.")

    def __init__(self, api_key: str | None = None, email: str | None = None) -> None:
        self.api_key = api_key
        self.email = email

    def _identification(self) -> dict:
        data = {"api_key": self.api_key} if self.api_key else {}
        if self.email:
            data |= {"tool": TOOL, "email": self.email}
        return data

    def _rejected_key(self, response: requests.Response) -> SearchAuthError | None:
        """NCBI answers HTTP 400 to an invalid key. The body has the key, so it must not reach errors or logs."""
        if self.api_key and (response.status_code in {401, 403}
                             or response.status_code == 400 and "api key" in response.text.lower()):
            return SearchAuthError("PubMed rejected the API key", user_message=AUTH_MESSAGE)
        return None

    def _post(self, url: str, params: dict, deadline: float) -> requests.Response:
        # POST keeps the key and the email out of the URL, which libraries log
        return client.request("post", url, data={"db": "pubmed", **params, **self._identification()},
                              deadline=deadline, interval=INTERVAL_WITH_KEY_SECONDS if self.api_key else None,
                              classify=self._rejected_key)

    def search(self, query: str, limit: int, year_from: int | None = None,
               year_to: int | None = None) -> list[Paper]:
        """Return up to `limit` papers (at most MAX_PAPERS), best match first."""
        term = build_query(check_search_args(query, limit))
        if not term:
            return []  # only punctuation or connecting words: nothing to search for
        limit = min(limit, MAX_PAPERS)
        params = {"term": term, "retmax": limit, "retmode": "json", "sort": "relevance"}
        if year_from or year_to:  # the date in print or online: the two can be in different years
            params |= {"datetype": "pdat", "mindate": year_from or 1500, "maxdate": year_to or 3000}

        def load() -> tuple[Paper, ...]:
            deadline = client.deadline()
            found = self._post(SEARCH_URL, params, deadline)
            ids = parse_ids(found)[:limit]
            if not ids:
                return ()
            records = self._post(FETCH_URL, {"id": ",".join(ids), "retmode": "xml"}, deadline)
            return tuple(parse_records(records, ids, datetime.now(UTC)))

        return list(client.cached((term, limit, year_from, year_to), load))


def from_config(config: Mapping[str, str]) -> PubMedSource:
    """The source works without settings, so it is always enabled. It uses the API key and the email if there are any."""
    api_key, email = ((config.get(key) or "").strip() or None for key in (CONFIG_KEY, EMAIL_CONFIG_KEY))
    return PubMedSource(api_key, email)


registry.register(NAME, from_config)
