"""Make sure that every reference in an answer shows the source that returned it.

The prompt asks the model to write the sources. This module adds the ones that it leaves out.
"""
import re
from collections.abc import Iterable

MIN_TITLE = 15  # a shorter title could be a common word of the answer
URL = re.compile(r"https?://\S+")
LIST_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s")


def add_missing_sources(answer: str, papers: Iterable[dict]) -> str:
    """
    Return the answer with "(Source: ...)" after each cited paper that does not show where it came from.

    papers: the papers that the searches of the conversation returned, as the search tool describes them. A paper is
    cited when the answer has its link, its DOI or its title.
    """
    lines = answer.split("\n")
    # A paper found by two searches can have other sources in each one
    known: dict[str, dict] = {}
    for paper in papers:
        entry = known.setdefault(paper["url"] or paper["title"], {"paper": paper, "sources": []})
        entry["sources"] += [source for source in paper["sources"] if source not in entry["sources"]]

    cited = {key: [number for number, line in enumerate(lines) if _cites(line, entry["paper"])]
             for key, entry in known.items()}
    missing: dict[int, list[str]] = {}
    for key, entry in known.items():
        others = {number for other, numbers in cited.items() if other != key for number in numbers}
        numbers = cited[key]
        if numbers and not any(_shows_source(lines, number, others, entry["sources"]) for number in numbers):
            note = f"(Source: {', '.join(entry['sources'])})"
            missing.setdefault(numbers[-1], []).append(note)
    for number, notes in missing.items():
        line = lines[number].rstrip()
        table_row = line.endswith("|")
        line = line[:-1].rstrip() if table_row else line
        lines[number] = " ".join([line, *dict.fromkeys(notes)]) + (" |" if table_row else "")
    return "\n".join(lines)


def _cites(line: str, paper: dict) -> bool:
    """Tell if the line has the link, the DOI or the title of the paper, and not just the start of a longer link."""
    line = line.casefold()
    for link in (paper["url"], paper["doi"]):
        if link and re.search(re.escape(link.casefold()) + r"(?![\w/-]|\.\w)", line):
            return True
    title = paper["title"].casefold()
    return len(title) >= MIN_TITLE and title in line


def _shows_source(lines: list[str], number: int, others: set[int], sources: list[str]) -> bool:
    """Look for a source in the reference around the line: up to a blank line, another item or another paper."""
    start = end = number
    while not LIST_ITEM.match(lines[start]) and start > 0 and lines[start - 1].strip() and start - 1 not in others:
        start -= 1
    indent = _indent(lines[start])
    while (end + 1 < len(lines) and lines[end + 1].strip() and end + 1 not in others
           and not (LIST_ITEM.match(lines[end + 1]) and _indent(lines[end + 1]) < indent)):
        end += 1
    text = URL.sub("", "\n".join(lines[start:end + 1]))
    return any(re.search(rf"\b{re.escape(source)}\b", text) for source in sources)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())
