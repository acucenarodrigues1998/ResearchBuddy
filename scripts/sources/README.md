# Research sources

Every research source, such as Google Scholar, OpenAlex or Crossref, follows the same contract. The agent then works with any of them, and no part of it depends on one provider.

| File | Contents |
|---|---|
| [base.py](base.py) | The `Paper` schema and the `SearchSource` interface |
| [registry.py](registry.py) | The adapter registry and the `SEARCH_SOURCES` setting |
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

## The registry

Each adapter registers a factory under its name. A factory receives the configuration (`os.environ`, or a dict like it) and reads its own settings, such as its API key:

```python
from scripts.sources import registry

registry.register("openalex", lambda config: OpenAlexSource(email=config.get("OPENALEX_EMAIL")))
```

The `SEARCH_SOURCES` setting lists the sources to use, separated by commas:

```bash
SEARCH_SOURCES=openalex,crossref
```

```python
import os
sources = registry.from_config(os.environ)  # [OpenAlexSource, CrossrefSource], in the listed order
```

`from_config` raises `ValueError` when `SEARCH_SOURCES` is empty or names a source that is not registered. Repeated names are used once.

No source is registered in the application yet, and the app does not read `SEARCH_SOURCES` yet. The Google Scholar tool still works on its own, as before.

## Adding a source

1. Write the adapter in `scripts/sources/<name>.py`, with `name` and `search(query, limit)`.
2. Register it in the application's `registry`.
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

See `TestFakeSourceContract` in [tests/test_sources.py](../../tests/test_sources.py) for a complete example.
