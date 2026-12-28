"""An in-memory source for tests. It is not registered in the application's registry."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from scripts.errors import SearchError
from scripts.sources.base import Paper, check_search_args


class FakeSource:
    """Return the given papers whose title or abstract contains every word of the query.

    error: when given, every search raises it, to simulate a source that is down.
    """

    def __init__(self, papers: Iterable[Paper] = (), name: str = "fake", error: SearchError | None = None) -> None:
        self.name = name
        self.label = name.title()
        self.good_for = "Tests."
        self.papers = [replace(paper, source=name) for paper in papers]
        self.error = error
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, limit: int, year_from: int | None = None,
               year_to: int | None = None) -> list[Paper]:
        query = check_search_args(query, limit)
        self.queries.append((query, limit))
        if self.error is not None:
            raise self.error
        words = query.lower().split()
        first, last = year_from or 0, year_to or 9999
        matches = [paper for paper in self.papers
                   if all(word in f"{paper.title} {paper.abstract or ''}".lower() for word in words)
                   and (paper.year is None or first <= paper.year <= last)]
        return matches[:limit]
