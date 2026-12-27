"""Adapter registry: each source registers a factory under its name, and configuration chooses which ones run."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from scripts.sources.base import SearchSource

CONFIG_KEY = "SEARCH_SOURCES"

# A factory receives the configuration (os.environ or a dict like it) and reads its own settings, such as an API key
SourceFactory = Callable[[Mapping[str, str]], SearchSource]


class SourceRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, SourceFactory] = {}

    def register(self, name: str, factory: SourceFactory) -> None:
        """Make a source available under `name`. Raises ValueError if the name is taken."""
        name = name.strip()
        if not name:
            raise ValueError("A source needs a name")
        if name in self._factories:
            raise ValueError(f"A source named {name!r} is already registered")
        self._factories[name] = factory

    def available(self) -> list[str]:
        """Names of the registered sources, sorted."""
        return sorted(self._factories)

    def build(self, names: Iterable[str], config: Mapping[str, str]) -> list[SearchSource]:
        """Create the named sources, in order. Raises ValueError for a name that is not registered."""
        sources = []
        for name in names:
            factory = self._factories.get(name)
            if factory is None:
                raise ValueError(f"Unknown search source {name!r}. Available: {', '.join(self.available()) or 'none'}")
            source = factory(config)
            if not isinstance(source, SearchSource):
                raise TypeError(f"The factory for {name!r} did not return a SearchSource")
            if source.name != name:
                raise ValueError(f"The factory for {name!r} returned a source named {source.name!r}")
            sources.append(source)
        return sources

    def from_config(self, config: Mapping[str, str]) -> list[SearchSource]:
        """Create the sources listed in config["SEARCH_SOURCES"], a comma-separated list such as "openalex,crossref"."""
        return self.build(enabled_names(config), config)


def enabled_names(config: Mapping[str, str]) -> list[str]:
    """Parse SEARCH_SOURCES: names separated by commas, without blanks or repeats. Raises ValueError when it is empty."""
    names = list(dict.fromkeys(name.strip() for name in config.get(CONFIG_KEY, "").split(",") if name.strip()))
    if not names:
        raise ValueError(f"{CONFIG_KEY} is not set. List the search sources to use, separated by commas.")
    return names


# The application's registry. Adapters register themselves here when they are added.
registry = SourceRegistry()
