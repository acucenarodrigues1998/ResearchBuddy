"""The agent's search tool: one search over one or several sources, with the origin of each paper."""
from __future__ import annotations

import contextvars
import logging
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from llama_index.core.tools import FunctionTool

from scripts.errors import SearchError, user_message
from scripts.sources import MergedPaper, Paper, SearchSource, check_search_args, merge_papers, resolve_years

logger = logging.getLogger(__name__)

TOOL_NAME = "search_papers"
MAX_PAPERS = 20
MAX_AUTHORS = 10
MAX_ABSTRACT = 2000  # characters
# Once some source has found papers, how long after the start of the search to wait for the others
PATIENCE_SECONDS = 12

DESCRIPTION = """Search for research papers in one or several sources at once. Repeated papers are joined.

Sources:
{sources}

How to search:
- query: 2 to 6 keywords in English, not a full question. Several sources need every word to match.
- sources: the names of the sources that fit the topic, such as {example}. Leave it out to search all of them.
- Only papers published between year_from and year_to (both included) are returned. Without years, the search covers the last two years. Put the years in year_from and year_to, not in the query.
- num_papers: the maximum number of papers in total, from 1 to 20.

Example inputs:
    query="deep learning"
    query="quantum error correction", sources={example}, year_from=2020, year_to=2022
    query="soil carbon storage", year_from=<current year>, year_to=<current year> for this year's papers

Returns "papers", each with the "sources" that returned it, and "unavailable_sources", with the reason, for sources that could not be searched."""


class PaperSearchTool:
    def __init__(self, sources: Iterable[SearchSource], search_log: list | None = None) -> None:
        """
        sources: the enabled sources (see scripts.sources). The model reads what each one is good for.
        search_log: a list that receives the arguments and the number of papers of every search, for run records.
        """
        self.sources = {source.name: source for source in sources}
        self.search_log = search_log

    def to_tool_list(self) -> list[FunctionTool]:
        names = "\n".join(f"- {source.name} ({source.label}): {source.good_for}" for source in self.sources.values())
        description = DESCRIPTION.format(sources=names, example=str(list(self.sources)[:1]).replace("'", '"'))
        return [FunctionTool.from_defaults(fn=self.search_papers, name=TOOL_NAME, description=description)]

    def search_papers(
        self, query: str, sources: list[str] | None = None, num_papers: int = 5,
        year_from: int | None = None, year_to: int | None = None,
    ) -> dict:
        """Search the named sources, or all of them. See DESCRIPTION, which is what the model reads."""
        query = check_search_args(query, num_papers)
        num_papers = min(num_papers, MAX_PAPERS)
        chosen = self._choose(sources)
        year_from, year_to = resolve_years(year_from, year_to)
        entry = {"query": query, "sources": [source.name for source in chosen], "num_papers": num_papers,
                 "year_from": year_from, "year_to": year_to, "papers": None}
        if self.search_log is not None:
            self.search_log.append(entry)

        found, errors = self._search(chosen, query, num_papers, year_from, year_to)
        others = [source for source in self.sources.values() if source not in chosen]
        if not found and others:
            logger.warning("Every chosen source failed: searching the others")
            entry["sources"] += [source.name for source in others]
            found, more_errors = self._search(others, query, num_papers, year_from, year_to)
            errors |= more_errors
        if not found:
            raise self._failure(errors)

        papers = merge_papers(found)[:num_papers]
        entry["papers"] = len(papers)
        result = {"papers": [self._describe(paper) for paper in papers]}
        if errors:
            result["unavailable_sources"] = {self.sources[name].label: user_message(error)
                                             for name, error in errors.items()}
        return result

    def _choose(self, names: Sequence[str] | str | None) -> list[SearchSource]:
        """Return the named sources, without repeats. The model may also write a label, or one name alone."""
        if not names:
            return list(self.sources.values())
        names = names.split(",") if isinstance(names, str) else names
        known = {source.label.lower(): name for name, source in self.sources.items()} | {n: n for n in self.sources}
        unknown = [name for name in names if name.strip().lower() not in known]
        if unknown:
            raise ValueError(f"Unknown sources: {', '.join(unknown)}. Available: {', '.join(self.sources)}")
        return [self.sources[name] for name in dict.fromkeys(known[name.strip().lower()] for name in names)]

    def _search(self, sources: Sequence[SearchSource], query: str, limit: int, year_from: int, year_to: int
                ) -> tuple[list[list[Paper]], dict[str, SearchError]]:
        """
        Search the sources at the same time. Return the results of those that answered, and the errors of the others.

        A slow source is left behind when others have already found papers. Its search goes on in the background, and
        fills its cache for the next time.
        """
        started = time.monotonic()
        pool = ThreadPoolExecutor(len(sources), thread_name_prefix="search")
        # Each copy of the context has the secrets that the logs must hide (see scripts.logs)
        pending = {pool.submit(contextvars.copy_context().run, source.search, query, limit,
                               year_from=year_from, year_to=year_to): source.name for source in sources}
        pool.shutdown(wait=False)
        results: dict[str, list[Paper]] = {}
        errors: dict[str, SearchError] = {}
        while pending:
            patience = max(0, started + PATIENCE_SECONDS - time.monotonic()) if any(results.values()) else None
            done, _ = wait(pending, timeout=patience, return_when=FIRST_COMPLETED)
            if not done:
                break
            for future in done:
                name = pending.pop(future)
                try:
                    results[name] = future.result()
                except SearchError as error:
                    logger.warning("The search in %s failed: %s", name, error)
                    errors[name] = error
        for name in pending.values():
            logger.warning("The search in %s was left behind: it is too slow", name)
            errors[name] = SearchError("too slow", user_message=f"{self.sources[name].label} did not answer in time.")
        return [results[source.name] for source in sources if source.name in results], errors

    def _failure(self, errors: dict[str, SearchError]) -> SearchError:
        """Return the error of a search in which every source failed."""
        if len(errors) == 1:
            return next(iter(errors.values()))
        labels = ", ".join(self.sources[name].label for name in errors)
        return SearchError("; ".join(f"{name}: {error}" for name, error in errors.items()), user_message=(
            f"None of the search sources is returning results right now ({labels}). Try again in a few minutes."))

    def _describe(self, merged: MergedPaper) -> dict:
        """Return what the agent reads of a paper."""
        paper = merged.paper
        authors = list(paper.authors[:MAX_AUTHORS])
        if len(paper.authors) > MAX_AUTHORS:
            authors.append(f"and {len(paper.authors) - MAX_AUTHORS} more")
        abstract = paper.abstract
        if abstract and len(abstract) > MAX_ABSTRACT:
            abstract = abstract[:MAX_ABSTRACT].rsplit(" ", 1)[0] + " …"
        return {"title": paper.title, "authors": authors, "year": paper.year, "abstract": abstract,
                "doi": paper.doi, "url": paper.url, "sources": [self.sources[name].label for name in merged.sources]}


# Example usage: python -m scripts.paper_search_tool "soil carbon storage" openalex,arxiv
if __name__ == "__main__":
    import json
    import os
    import sys

    from dotenv import load_dotenv

    from scripts.sources import registry

    load_dotenv()
    tool = PaperSearchTool(registry.from_config(os.environ))
    print(json.dumps(tool.search_papers(sys.argv[1], *sys.argv[2:3]), indent=2, ensure_ascii=False))
