"""Research sources behind one contract. See scripts/sources/README.md."""
from scripts.sources.base import Paper, SearchSource, check_search_args, normalize_doi
from scripts.sources.registry import CONFIG_KEY, SourceRegistry, enabled_names, registry

__all__ = [
    "CONFIG_KEY",
    "Paper",
    "SearchSource",
    "SourceRegistry",
    "check_search_args",
    "enabled_names",
    "normalize_doi",
    "registry",
]
