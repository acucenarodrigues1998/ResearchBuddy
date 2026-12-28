"""Research sources behind one contract. See scripts/sources/README.md."""
from scripts.sources import arxiv, google_scholar, openalex, semantic_scholar  # importing an adapter registers it
from scripts.sources.base import Paper, SearchSource, check_search_args, normalize_doi
from scripts.sources.registry import CONFIG_KEY, SourceRegistry, enabled_names, registry

__all__ = [
    "CONFIG_KEY",
    "Paper",
    "SearchSource",
    "SourceRegistry",
    "arxiv",
    "check_search_args",
    "enabled_names",
    "google_scholar",
    "normalize_doi",
    "openalex",
    "registry",
    "semantic_scholar",
]
