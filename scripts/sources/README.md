# Research sources

Every research source, such as Google Scholar, OpenAlex or Crossref, follows the same contract. The agent then works with any of them, and no part of it depends on one provider.

| File | Contents |
|---|---|
| [base.py](base.py) | The `Paper` schema and the `SearchSource` interface |
| [registry.py](registry.py) | The adapter registry and the `SEARCH_SOURCES` setting |
| [google_scholar.py](google_scholar.py) | `GoogleScholarSource`: Google Scholar through SerpApi |
| [fake.py](fake.py) | `FakeSource`, an in-memory source for tests |
| [../../tests/source_contract.py](../../tests/source_contract.py) | The contract test that every adapter must pass |

## The `Paper` schema

A frozen dataclass. Each adapter turns its provider's results into `Paper` objects.

| Field | Type | Rule |
|---|---|---|
| `title` | `str` | Required, never empty. Spaces at the ends are removed |
| `authors` | `tuple[str, ...]` | In the order the source gives them. Empty when the source does not list them |
| `year` | `int \| None` | Publication year |
| `abstract` | `str \| None` | The abstract, or the snippet the source returns |
| `doi` | `str \| None` | Bare and lowercase: `10.1234/abc`. A `https://doi.org/` or `doi:` prefix is removed. A value that is not a DOI raises `ValueError` |
| `url` | `str \| None` | Link to the paper's page |
| `source` | `str` | Required. The name of the source that returned the paper, equal to `SearchSource.name` |
| `retrieved_at` | `datetime` | When the source returned the paper. Must be timezone-aware. Defaults to now, in UTC |

`Paper.to_dict()` returns a dict ready for JSON: `authors` as a list and `retrieved_at` as an ISO 8601 string.

## The `SearchSource` interface

```python
class SearchSource(Protocol):
    name: str
    def search(self, query: str, limit: int) -> list[Paper]: ...
```

It is a `typing.Protocol`: an adapter does not inherit from it, it only needs the same attribute and method. `isinstance(obj, SearchSource)` works.

`search(query, limit)`:

- returns at most `limit` papers, best match first, each with `source == name`;
- returns an empty list when nothing matches. No match is not an error;
- raises `ValueError` when the query is blank or the limit is below 1. Call `check_search_args(query, limit)` to apply this rule the same way in every adapter;
- raises `scripts.errors.SearchError`, or a subclass, when the source fails. The message must never contain an API key or a request URL that holds one. The app turns these errors into messages for the user.

## Sources

| Name | Enabled when | Notes |
|---|---|---|
| `google_scholar` | `SERPAPI_API_KEY` is set (or typed in the sidebar) | Retries transient failures (timeouts, HTTP 5xx) with backoff, keeps the papers of earlier pages when a later page fails, and never puts the key in errors or logs. Authors and year are parsed from Scholar's summary line, which shortens long author lists; the DOI is filled in only when the link shows it. `search()` also takes `year_from` and `year_to` (default: the last two years) |

## The registry

Each adapter registers a factory under its name. A factory receives the configuration (`os.environ`, or a dict like it), reads its own settings, such as its API key, and returns `None` when they are missing:

```python
from scripts.sources import registry

registry.register("openalex", lambda config: OpenAlexSource(email=config.get("OPENALEX_EMAIL")))
registry.register("needs_key", lambda config: NeedsKeySource(config["KEY"]) if config.get("KEY") else None)
```

`registry.from_config(config)` returns the enabled sources:

- `SEARCH_SOURCES`, a comma-separated list such as `openalex,crossref`, chooses the candidates and their order. When it is not set, every registered source is a candidate.
- A candidate whose factory returns `None` is left out. So a source that needs a key is enabled only when the key is set.
- A name that is not registered raises `ValueError`. Repeated names are used once.

The result can be an empty list. The app then opens, shows "Search sources: none" in the sidebar, and answers each question with a notice instead of calling the model.

```python
import os
sources = registry.from_config(os.environ)  # e.g. [GoogleScholarSource] when SERPAPI_API_KEY is set, else []
```

The agent has a tool for Google Scholar only (`google_scholar_query`). A new source needs its own tool in `scripts/utils.py:get_tools_list` until the agent gets a tool that works with any source.

## Adding a source

1. Write the adapter in `scripts/sources/<name>.py`, with `name` and `search(query, limit)`.
2. Register it in the application's `registry`, and import the module in `scripts/sources/__init__.py` so the registration runs.
3. In `tests/test_<name>_source.py`, subclass `SearchSourceContract` and define three fixtures, with the HTTP calls mocked:

```python
from tests.source_contract import SearchSourceContract

class TestOpenAlexContract(SearchSourceContract):
    @pytest.fixture
    def source(self):          # returns at least 3 papers for SearchSourceContract.query
        ...

    @pytest.fixture
    def empty_source(self):    # returns no papers
        ...

    @pytest.fixture
    def failing_source(self):  # its backend fails, for example with HTTP 500
        ...
```

See `TestFakeSourceContract` in [tests/test_sources.py](../../tests/test_sources.py) and `TestGoogleScholarContract` in [tests/test_google_scholar_source.py](../../tests/test_google_scholar_source.py) for complete examples.
