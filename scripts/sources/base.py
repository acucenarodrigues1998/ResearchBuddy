"""The contract that every research source follows: the Paper schema and the SearchSource interface.

See scripts/sources/README.md for the rules an adapter must follow.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")


def normalize_doi(doi: str | None) -> str | None:
    """Return the DOI in its bare, lowercase form (10.1234/abc), or None. DOIs are case-insensitive."""
    if doi is None:
        return None
    doi = doi.strip()
    for prefix in DOI_PREFIXES:
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break
    doi = doi.strip().lower()
    if not doi:
        return None
    if not doi.startswith("10."):
        raise ValueError(f"Not a DOI: {doi!r}")
    return doi


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, kw_only=True)
class Paper:
    """One paper, in the same shape whatever source it came from.

    title: the paper's title. Never empty.
    authors: author names, in the order the source gives them. Empty when the source does not list them.
    year: publication year, or None when the source does not give it.
    abstract: the abstract or the snippet the source returns, or None.
    doi: bare lowercase DOI (10.1234/abc), or None. A doi.org URL or a "doi:" prefix is stripped.
    url: link to the paper's page, or None.
    source: name of the source that returned the paper, the same as SearchSource.name.
    retrieved_at: when the source returned the paper, timezone-aware. Defaults to now, in UTC.
    """

    title: str
    authors: tuple[str, ...] = ()
    year: int | None = None
    abstract: str | None = None
    doi: str | None = None
    url: str | None = None
    source: str
    retrieved_at: datetime = field(default_factory=_now)

    def __post_init__(self) -> None:
        # The dataclass is frozen, so normalized values are set through object.__setattr__
        title = (self.title or "").strip()
        if not title:
            raise ValueError("A paper needs a title")
        object.__setattr__(self, "title", title)
        if not (self.source or "").strip():
            raise ValueError("A paper needs the name of its source")
        if isinstance(self.authors, str):
            raise TypeError("authors must be a sequence of names, not one string")
        object.__setattr__(self, "authors", tuple(name.strip() for name in self.authors if name and name.strip()))
        if self.year is not None and (isinstance(self.year, bool) or not isinstance(self.year, int)):
            raise TypeError(f"year must be an int or None, not {self.year!r}")
        object.__setattr__(self, "doi", normalize_doi(self.doi))
        if self.retrieved_at.tzinfo is None:
            raise ValueError("retrieved_at must be timezone-aware")

    def to_dict(self) -> dict:
        """Return a JSON-ready dict: authors as a list, retrieved_at as an ISO 8601 string."""
        data = asdict(self)
        data["authors"] = list(self.authors)
        data["retrieved_at"] = self.retrieved_at.isoformat()
        return data


@runtime_checkable
class SearchSource(Protocol):
    """A research source, such as Google Scholar or OpenAlex, behind one interface.

    name: a short identifier, such as "google_scholar". It is the name used in the registry and in Paper.source.
    label: the name that people read, such as "Google Scholar".
    good_for: one or two sentences that tell the agent what the source covers and when to use it.

    search(query, limit, year_from, year_to) returns at most `limit` papers for `query`, best match first, published
    between the two years, both included. Without a year, there is no limit on that side (Google Scholar has its own rule):
    - an empty list when nothing matches. No match is not an error;
    - ValueError when the query is blank or the limit is below 1;
    - a scripts.errors.SearchError (or a subclass) when the source fails. The message must never contain an API key.
    """

    name: str
    label: str
    good_for: str

    def search(self, query: str, limit: int, year_from: int | None = None,
               year_to: int | None = None) -> list[Paper]: ...


def check_search_args(query: str, limit: int) -> str:
    """Validate the arguments of SearchSource.search the same way in every adapter. Returns the stripped query."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("The query must not be empty")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"The limit must be a positive integer, not {limit!r}")
    return query.strip()


def resolve_years(year_from: int | None, year_to: int | None) -> tuple[int, int]:
    """Fill in the missing years of a search, which covers the last two years by default. Raises ValueError."""
    current_year = datetime.now().year
    year_to = min(year_to or current_year, current_year)  # no paper is published in the future
    year_from = year_from or year_to - 2
    if year_from > year_to:
        raise ValueError(f"year_from ({year_from}) must not be after year_to ({year_to})")
    return year_from, year_to
