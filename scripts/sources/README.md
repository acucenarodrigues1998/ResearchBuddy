# Research sources

Every research source, such as Google Scholar, OpenAlex or Crossref, follows the same contract. The agent then works with any of them, and no part of it depends on one provider.

| File | Contents |
|---|---|
| [base.py](base.py) | The `Paper` schema and the `SearchSource` interface |
| [registry.py](registry.py) | The adapter registry and the `SEARCH_SOURCES` setting |
| [google_scholar.py](google_scholar.py) | `GoogleScholarSource`: Google Scholar through SerpApi |
| [arxiv.py](arxiv.py) | `ArxivSource`: preprints from the arXiv API |
| [semantic_scholar.py](semantic_scholar.py) | `SemanticScholarSource`: papers from the Semantic Scholar API |
| [openalex.py](openalex.py) | `OpenAlexSource`: works from the OpenAlex catalog |
| [pubmed.py](pubmed.py) | `PubMedSource`: biomedical papers through the NCBI E-utilities |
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
- raises `scripts.errors.SearchError`, or a subclass, when the source fails. The message must never contain an API key or a request URL that holds one. The app turns these errors into messages for the user. The default messages are about SerpAPI, so other sources pass their own: `SearchError(reason, user_message=...)`.

## Sources

| Name | Enabled when | Notes |
|---|---|---|
| `google_scholar` | `SERPAPI_API_KEY` is set (or typed in the sidebar) | Retries transient failures (timeouts, HTTP 5xx) with backoff, keeps the papers of earlier pages when a later page fails, and never puts the key in errors or logs. Authors and year are parsed from Scholar's summary line, which shortens long author lists; the DOI is filled in only when the link shows it. `search()` also takes `year_from` and `year_to` (default: the last two years) |
| `arxiv` | `SEARCH_SOURCES` names it. No key needed | Not on by default, because the agent has no tool for it yet. Returns preprints that contain every word of the query; `"quoted phrases"` stay together, and arXiv's own query syntax is not passed through. At most 100 papers per search. `year` is the year of the first version; `doi` is the DOI of the published version, when the authors gave one |
| `semantic_scholar` | `SEARCH_SOURCES` names it. `SEMANTIC_SCHOLAR_API_KEY` is optional | Not on by default, because the agent has no tool for it yet. At most 100 papers per search. Hyphens in the query become spaces, because the API finds nothing for terms with a hyphen. `abstract` is often empty, for legal reasons |
| `openalex` | `SEARCH_SOURCES` names it. `OPENALEX_API_KEY` is optional | Not on by default, because the agent has no tool for it yet. At most 100 papers per search, and at most 100 authors per paper. Searches titles, abstracts, keywords and some full texts; `"quoted phrases"` stay together, and other search syntax is removed. OpenAlex returns each abstract as an index of words and positions, and the adapter puts the words back in order. `abstract` is empty when OpenAlex has none, which is common |
| `pubmed` | `SEARCH_SOURCES` names it. `NCBI_API_KEY` and `NCBI_EMAIL` are optional | Not on by default, because the agent has no tool for it yet. Each search takes two requests: one for the IDs, one for the records. At most 100 papers per search. `"quoted phrases"` stay together; other search syntax and the words and, or and not are removed, because PubMed reads them as operators. Structured abstracts keep their section labels. Results can include book chapters |

arXiv's [terms of use](https://info.arxiv.org/help/api/tou.html) allow one request every three seconds and one connection at a time, for all your machines together. The adapter enforces this inside one process only.

arXiv is often slow or unavailable, so the adapter:

- keeps results in memory for 24 hours, and uses expired ones when arXiv fails (`retrieved_at` shows their real date);
- retries timeouts, connection errors and HTTP 5xx after 3 and 10 seconds, within 45 seconds for the whole search;
- after HTTP 429, fails at once for 5 minutes without calling arXiv;
- tells the user to use another source or try again in 5 minutes, through `SearchError(..., user_message=...)`.

Metadata is CC0; link to the abstract page instead of serving the PDFs.

Semantic Scholar works without a key, but all anonymous users share one limit, so HTTP 429 is common. A [free key](https://www.semanticscholar.org/product/api#api-key-form) has its own limit, which starts at one request per second. The adapter starts at most one request per second in each process, and retries 429, 5xx, timeouts and connection errors with growing waits, within 30 seconds for the whole search. The [license](https://www.semanticscholar.org/product/api/license) asks you to credit "Semantic Scholar" where you publish its results, and not to share the key.

OpenAlex gives each [free key](https://help.openalex.org/api/authentication/) $1 of use per day. Without a key, everyone on the same network shares $0.10 per day. One search costs $0.001, so that is about 1,000 or 100 searches. When the daily limit is reached, the adapter fails at once and tells the user to try again tomorrow. It retries other 429s, 5xx, timeouts and connection errors, within 30 seconds for the whole search. The data is CC0: attribution is welcome, but not required.

NCBI allows 3 requests per second without a key, and 10 with a [free key](https://support.nlm.nih.gov/kbArticle/?pn=KA-05317). The adapter respects this inside one process, and retries 429, 5xx, timeouts and connection errors, within about 30 seconds for the whole search. The [usage policy](https://www.ncbi.nlm.nih.gov/home/about/policies/) asks distributed software to send a tool name and a contact email: set `NCBI_EMAIL` to send yours. It also asks you to show NCBI's disclaimer and copyright notice to your users, and says that publishers or authors may hold the copyright of the abstracts.

## The registry

Each adapter registers a factory under its name. A factory receives the configuration (`os.environ`, or a dict like it), reads its own settings, such as its API key, and returns `None` when they are missing:

```python
from scripts.sources import registry

registry.register("no_key", lambda config: NoKeySource())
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
