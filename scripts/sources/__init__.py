"""Research sources behind one contract. See scripts/sources/README.md."""
# Importing an adapter registers it in `registry`
from scripts.sources import arxiv, google_scholar, openalex, pubmed, semantic_scholar
from scripts.sources.base import Paper, SearchSource, check_search_args, normalize_doi, resolve_years
from scripts.sources.merge import MergedPaper, merge_papers
from scripts.sources.registry import CONFIG_KEY, SourceRegistry, enabled_names, registry

__all__ = [
    "CONFIG_KEY",
    "MergedPaper",
    "Paper",
    "SearchSource",
    "SourceRegistry",
    "arxiv",
    "check_search_args",
    "enabled_names",
    "google_scholar",
    "merge_papers",
    "normalize_doi",
    "openalex",
    "pubmed",
    "registry",
    "resolve_years",
    "semantic_scholar",
]
