"""Merge the results of several sources into one list, without repeated papers.

See "Merging results" in scripts/sources/README.md for the rules.
"""
from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import zip_longest

from scripts.sources.base import Paper

ARXIV_DOI = "10.48550/arxiv."
ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/((?:\d{4}\.\d{4,5})|(?:[a-z-]+(?:\.[a-z]{2})?/\d{7}))", re.IGNORECASE)
# DOIs of preprint servers. 10.1101 is also used by journals, so only the forms of bioRxiv and medRxiv count
PREPRINT_DOI = re.compile(
    r"10\.48550/arxiv\."  # arXiv
    r"|10\.1101/(?:\d{6}$|\d{4}\.\d{2}\.\d{2}\.)"  # bioRxiv and medRxiv
    r"|10\.64898/"  # bioRxiv and medRxiv, since they moved to openRxiv
    r"|10\.(?:2139/ssrn|21203/rs|20944/preprints|26434/chemrxiv|31234/osf|31235/osf|31219/osf|36227/techrxiv)")
PREPRINT_YEARS = 3  # how much later than its preprint a paper can be published, and still be matched by title
MARKUP = re.compile(r"</?[a-z][^<>]*>", re.IGNORECASE)


@dataclass(frozen=True)
class MergedPaper:
    """One paper, with everything that the sources returned about it.

    paper: the best value of each field. Its `source` is the one that gave the title, the year and the link.
    found: the original papers, in the order of the results.
    """

    paper: Paper
    found: tuple[Paper, ...]

    @property
    def sources(self) -> tuple[str, ...]:
        """Names of the sources that returned the paper, without repeats."""
        return tuple(dict.fromkeys(paper.source for paper in self.found))

    def to_dict(self) -> dict:
        """Return a JSON-ready dict: the fields of Paper, with the list `sources` in the place of `source`."""
        data = self.paper.to_dict()
        del data["source"]
        return {**data, "sources": list(self.sources)}


def normalize_title(title: str) -> str:
    """Return the letters and digits of the title, without case, accents, spaces, punctuation or markup.

    "COVID-19: a <i>review</i>" and "Covid 19 – A Review" become the same text.
    """
    text = unicodedata.normalize("NFKD", MARKUP.sub("", html.unescape(title))).casefold()
    # Accents have a combining class. The vowel signs of some scripts are marks without one, and they are kept
    return "".join(char for char in text
                   if char.isalnum() or unicodedata.category(char)[0] == "M" and not unicodedata.combining(char))


def _is_preprint(doi: str) -> bool:
    return PREPRINT_DOI.match(doi) is not None


def _dois(paper: Paper) -> set[str]:
    """Return the DOIs that identify the paper. An arXiv link counts as its DOI, which arXiv does not send."""
    dois = {paper.doi} if paper.doi else set()
    match = ARXIV_URL.search(paper.url or "")
    if match:
        dois.add(ARXIV_DOI + match.group(1).lower())
    return dois


def _names(paper: Paper) -> set[str]:
    """Return the parts of the authors' names, without initials: sources write "Ana Lima", "A Lima" or "Lima Ana"."""
    text = unicodedata.normalize("NFKD", " ".join(paper.authors)).casefold()
    text = "".join(char for char in text if not unicodedata.combining(char))
    return {name for name in re.findall(r"[^\W\d_]+", text) if len(name) > 1}


def _same_work(a: Paper, b: Paper, preprint: bool) -> bool:
    """Tell if two papers with the same title are the same work, by their year and authors.

    preprint: one of them is a preprint, so the other one can be its published version, from a later year.
    """
    names_a, names_b = _names(a), _names(b)
    shared = bool(names_a & names_b)
    if a.year is None or b.year is None:
        return shared  # without a year, the authors must confirm it
    if a.year != b.year:
        return preprint and shared and abs(a.year - b.year) <= PREPRINT_YEARS
    # Different authors: a common title, such as "Editorial"
    return shared or not names_a or not names_b


class _Group:
    def __init__(self, paper: Paper) -> None:
        self.papers = [paper]
        self.dois = _dois(paper)
        self.titles = {normalize_title(paper.title)} - {""}

    def add(self, other: _Group) -> None:
        self.papers += other.papers
        self.dois |= other.dois
        self.titles |= other.titles

    def is_preprint(self) -> bool:
        return bool(self.dois) and all(map(_is_preprint, self.dois))

    def matches_title(self, other: _Group) -> bool:
        """Two published DOIs are two works, even with the same title. A preprint can match its published version."""
        if not self.titles & other.titles:
            return False
        published, others = ({doi for doi in group.dois if not _is_preprint(doi)} for group in (self, other))
        if published and others:
            return False
        preprint = self.is_preprint() or other.is_preprint()
        return any(_same_work(a, b, preprint) for a in self.papers for b in other.papers
                   if normalize_title(a.title) == normalize_title(b.title))


def _collapse(groups: list[_Group], same: Callable[[_Group, _Group], bool]) -> list[_Group]:
    """Join each group to the first earlier one that is the same work, until nothing changes."""
    while True:
        kept: list[_Group] = []
        for group in groups:
            match = next((earlier for earlier in kept if same(earlier, group)), None)
            if match is None:
                kept.append(group)
            else:
                match.add(group)
        if len(kept) == len(groups):
            return kept
        groups = kept


def _rank(paper: Paper) -> int:
    """Put the published version first, then the preprint, then papers without a DOI."""
    if paper.doi is None:
        return 3
    if _is_preprint(paper.doi):
        return 2
    # arXiv can give the DOI of the published version, but its year and link are those of the preprint
    return 1 if ARXIV_URL.search(paper.url or "") else 0


def _combine(papers: Sequence[Paper]) -> Paper:
    """Return the best value of each field."""
    main = min(papers, key=_rank)
    return replace(
        main,
        # Some sources shorten the list, or the names
        authors=max((paper.authors for paper in papers), key=lambda names: (len(names), sum(map(len, names)))),
        year=main.year or next((paper.year for paper in papers if paper.year), None),
        abstract=max((paper.abstract for paper in papers if paper.abstract), key=len, default=None),  # or a snippet
        url=main.url or next((paper.url for paper in papers if paper.url), None),
    )


def merge_papers(results: Iterable[Sequence[Paper]]) -> list[MergedPaper]:
    """
    Merge the result lists of several sources. Papers with the same DOI are joined first, then those with the same
    title and year.

    The lists take turns: the first paper of each one, then the second of each one, and so on. A repeated paper
    takes its best position.
    """
    papers = [paper for turn in zip_longest(*results) for paper in turn if paper is not None]
    groups = _collapse([_Group(paper) for paper in papers], lambda a, b: bool(a.dois & b.dois))
    groups = _collapse(groups, _Group.matches_title)
    return [MergedPaper(_combine(group.papers), tuple(group.papers)) for group in groups]
