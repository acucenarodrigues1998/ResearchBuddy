"""arXiv preprints, through the arXiv API, behind the SearchSource interface. It needs no API key.

API manual: https://info.arxiv.org/help/api/user-manual.html
Terms of use: https://info.arxiv.org/help/api/tou.html (one request every three seconds, one connection at a time)
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from datetime import UTC, datetime

from scripts.errors import SearchError
from scripts.sources.base import Paper, check_search_args, normalize_doi
from scripts.sources.http_client import HttpClient, Policy
from scripts.sources.registry import registry

NAME = "arxiv"
API_URL = "https://export.arxiv.org/api/query"
MAX_PAPERS = 100  # one request per search. The API allows up to 2000 results per request

# One request every three seconds and one connection at a time: the terms of use require it.
# Once arXiv answers HTTP 429, more requests do not help. It does not document how long a block lasts.
# The manual asks clients to cache: results change only when new papers are added, at most once a day
client = HttpClient(Policy(label="arXiv", timeout=30, total=45, backoff=(3, 10), interval=3, one_at_a_time=True,
                           retry_429=False, block_seconds=5 * 60))

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
ERROR_ID = "/api/errors"  # the API reports an error as an entry with this in its id

# A "quoted phrase", or a word that may have inner hyphens, dots or apostrophes
TERM_PATTERN = re.compile(r'"([^"]+)"|(\w+(?:[-.\'’]\w+)*)')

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
        raise client.error("arXiv returned a response that is not valid XML") from exc
    total = _text(feed, f"{OPENSEARCH}totalResults")
    if feed.tag != f"{ATOM}feed" or total is None or not total.isdecimal():
        raise client.error("arXiv returned a response that is not a search feed")

    entries = feed.findall(f"{ATOM}entry")
    for entry in entries:
        if ERROR_ID in (_text(entry, f"{ATOM}id") or ""):
            reason = _text(entry, f"{ATOM}summary") or "no reason given"
            raise SearchError(f"arXiv rejected the search: {reason}",
                              user_message="arXiv could not understand this search. Try writing it in a different way.")
    papers = [paper for entry in entries if (paper := paper_from_entry(entry, retrieved_at)) is not None]
    if not papers and int(total) > 0:
        raise client.error(f"arXiv reported {total} results but returned no papers")
    return papers


class ArxivSource:
    name = NAME
    label = "arXiv"
    good_for = ("Preprints in physics, mathematics, computer science, statistics, quantitative biology, economics and "
                "engineering. Use it for the newest work, often not peer reviewed yet.")

    def search(self, query: str, limit: int, year_from: int | None = None,
               year_to: int | None = None) -> list[Paper]:
        """Return up to `limit` preprints (at most MAX_PAPERS) that contain every word of the query."""
        query = check_search_args(query, limit)
        limit = min(limit, MAX_PAPERS)
        search_query = build_query(query)
        if not search_query:
            return []  # only punctuation: nothing to search for
        if year_from or year_to:  # the date of the first version
            search_query += f" AND submittedDate:[{year_from or 1991}01010000 TO {year_to or 9999}12312359]"

        def load() -> tuple[Paper, ...]:
            response = client.request("get", API_URL, params={
                "search_query": search_query,
                "start": 0,
                "max_results": limit,
                "sortBy": "relevance",
                "sortOrder": "descending",
            })
            return tuple(parse_feed(response.content, datetime.now(UTC))[:limit])

        return list(client.cached((search_query, limit), load))


def from_config(config: Mapping[str, str]) -> ArxivSource:
    """The source needs no settings, so it is always enabled."""
    return ArxivSource()


registry.register(NAME, from_config)
