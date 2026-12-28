# Research sources

Every research source, such as Google Scholar, OpenAlex or Crossref, follows the same contract. The agent then works with any of them, and no part of it depends on one provider.

| File | Contents |
|---|---|
| [base.py](base.py) | The `Paper` schema and the `SearchSource` interface |
| [registry.py](registry.py) | The adapter registry and the `SEARCH_SOURCES` setting |
| [merge.py](merge.py) | `merge_papers`: joins the results of several sources, without repeated papers |
| [http_client.py](http_client.py) | `HttpClient`: time limits, retries, request limits and cache, shared by every source |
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
    name: str      # "openalex": used in the registry and in Paper.source
    label: str     # "OpenAlex": what people read
    good_for: str  # one or two sentences that tell the agent when to use the source
    def search(self, query: str, limit: int, year_from: int | None = None,
               year_to: int | None = None) -> list[Paper]: ...
```

It is a `typing.Protocol`: an adapter does not inherit from it, it only needs the same attributes and method. `isinstance(obj, SearchSource)` works.

`search(query, limit, year_from, year_to)`:

- returns at most `limit` papers, best match first, each with `source == name`;
- returns only papers published between the two years, both included. Without a year, there is no limit on that side, except in `google_scholar`, which then uses the last two years;
- returns an empty list when nothing matches. No match is not an error;
- raises `ValueError` when the query is blank or the limit is below 1. Call `check_search_args(query, limit)` to apply this rule the same way in every adapter;
- raises `scripts.errors.SearchError`, or a subclass, when the source fails. The message must never contain an API key or a request URL that holds one. The app turns these errors into messages for the user. The default messages are about SerpAPI, so other sources pass their own: `SearchError(reason, user_message=...)`.

## Sources

| Name | Enabled when | Notes |
|---|---|---|
| `google_scholar` | `SERPAPI_API_KEY` is set (or typed in the sidebar) | Reads at most 4 pages per search, because each one is billed, keeps the papers of earlier pages when a later page fails, and never puts the key in errors or logs. Authors and year are parsed from Scholar's summary line, which shortens long author lists; the DOI is filled in only when the link shows it. |
| `arxiv` | Always. No key needed | Returns preprints that contain every word of the query; `"quoted phrases"` stay together, and arXiv's own query syntax is not passed through. At most 100 papers per search. `year` is the year of the first version; `doi` is the DOI of the published version, when the authors gave one |
| `semantic_scholar` | `SEMANTIC_SCHOLAR_API_KEY` is set, or `SEARCH_SOURCES` names it | Off by default without a key, because the anonymous limit is often exhausted. At most 100 papers per search. Hyphens in the query become spaces, because the API finds nothing for terms with a hyphen. `abstract` is often empty, for legal reasons |
| `openalex` | Always. `OPENALEX_API_KEY` is optional | At most 100 papers per search, and at most 100 authors per paper. Searches titles, abstracts, keywords and some full texts; `"quoted phrases"` stay together, and other search syntax is removed. OpenAlex returns each abstract as an index of words and positions, and the adapter puts the words back in order. `abstract` is empty when OpenAlex has none, which is common |
| `pubmed` | Always. `NCBI_API_KEY` and `NCBI_EMAIL` are optional | Each search takes two requests: one for the IDs, one for the records. At most 100 papers per search. `"quoted phrases"` stay together; other search syntax and the words and, or and not are removed, because PubMed reads them as operators. Structured abstracts keep their section labels. Results can include book chapters. The year filter matches the online or the print date, so a paper can show the year after `year_to` |

Notes on the providers' rules:

- **arXiv**: the [terms of use](https://info.arxiv.org/help/api/tou.html) allow one request every three seconds and one connection at a time, for all your machines together. Metadata is CC0; link to the abstract page instead of serving the PDFs.
- **Semantic Scholar**: without a key, all anonymous users share one limit, so HTTP 429 is common. A [free key](https://www.semanticscholar.org/product/api#api-key-form) has its own limit, which starts at one request per second. The [license](https://www.semanticscholar.org/product/api/license) asks you to credit "Semantic Scholar" where you publish its results, which the source shown in each reference does, and not to share the key.
- **OpenAlex**: each [free key](https://help.openalex.org/api/authentication/) has $1 of use per day. Without a key, everyone on the same network shares $0.10 per day. One search costs $0.001, so that is about 1,000 or 100 searches. The data is CC0: attribution is welcome, but not required.
- **PubMed**: NCBI allows 3 requests per second without a key, and 10 with a [free key](https://support.nlm.nih.gov/kbArticle/?pn=KA-05317). The [usage policy](https://www.ncbi.nlm.nih.gov/home/about/policies/) asks distributed software to send a tool name and a contact email: set `NCBI_EMAIL` to send yours. It also asks you to show NCBI's disclaimer and copyright notice to your users, which the app's sidebar links to, and says that publishers or authors may hold the copyright of the abstracts.

## The HTTP layer

Adapters never call `requests` themselves. Each one creates an `HttpClient` with the `Policy` of its provider:

| Source | One attempt | Whole search | Waits between attempts | Interval between requests | After HTTP 429 |
|---|---|---|---|---|---|
| `google_scholar` | 30 s | 45 s | 1, 2 s | none | Fails at once: the quota is spent |
| `arxiv` | 30 s | 45 s | 3, 10 s | 3 s, one connection at a time | Fails at once, and for the next 5 minutes |
| `semantic_scholar` | 15 s | 30 s | 1, 2, 4, 8 s | 1 s | Retries |
| `openalex` | 15 s | 30 s | 1, 2, 4 s | 0.1 s | Retries, unless the daily limit was reached |
| `pubmed` | 15 s | 30 s, for both steps | 1, 2, 4 s | 0.35 s, or 0.11 s with a key | Retries |

- **Time limits**: "one attempt" is how long the server may stay silent. "Whole search" covers every request, wait and retry, and holds even when a server sends its answer one byte at a time.
- **Retries**: only timeouts, connection errors, HTTP 429 and HTTP 500, 502, 503 and 504. A longer `Retry-After` is respected when there is time for it.
- **Cache**: in memory, for 24 hours and up to 128 entries per source. It is lost when the app restarts. Expired results are used when the provider fails, and `retrieved_at` shows their real date. Failures are not saved. API keys are not part of the cache keys, so sessions share the results.
- **Errors**: each one tells the user to try another source, or this one again later. The Google Scholar errors use the app's default messages.
- The intervals and the cache belong to one process. Two copies of the app do not know about each other.

## Merging results

`merge_papers(results)` receives one list of papers per source and returns a list of `MergedPaper`:

```python
from scripts.sources import merge_papers

merged = merge_papers([source.search(query, 20) for source in sources])
merged[0].paper      # a Paper with the best value of each field
merged[0].sources    # ("openalex", "pubmed"): every source that returned it
merged[0].to_dict()  # the fields of Paper, with the list "sources" in the place of "source"
```

Two results are the same paper when:

1. They have the same DOI. An arXiv link counts as its DOI (`10.48550/arxiv.<id>`), whatever the version.
2. Or they have the same title and year. Case, accents, spaces, punctuation and markup in titles are ignored. Also:
   - Two different DOIs of published versions are never joined by title: they are treated as two works, such as two letters with the same title.
   - When both results list authors, they must have a name in common. This keeps apart works with common titles, such as "Editorial".
   - When a year is missing, a name in common is required.
   - A preprint and its published version can be up to 3 years apart, if they have a name in common.

A preprint whose title changed when it was published is joined only when a source links the two DOIs.

The merged paper takes the title, year, DOI and link from the published version when there is one, and the longest list of authors and the longest abstract. The lists take turns: the first result of each source, then the second of each one. A repeated paper takes its best position.

## The agent's search tool

The agent has one tool for every source: `search_papers`, in [../paper_search_tool.py](../paper_search_tool.py). Its description lists the enabled sources with their `good_for`, so the model knows which ones to choose.

| Argument | Default | Meaning |
|---|---|---|
| `query` | | Keywords, in English |
| `sources` | every enabled source | Names of the sources to search |
| `num_papers` | 5 | Maximum number of papers in total, up to 20 |
| `year_from`, `year_to` | the last two years | Publication years, both included |

It returns `papers`, merged as above and each with the labels of its `sources`, and `unavailable_sources` when a source could not be searched:

- The sources are searched at the same time. Once one has found papers, the others have until 12 seconds after the start of the search; later ones are reported as unavailable.
- When every chosen source fails, the tool searches the other enabled ones. It raises `SearchError` only when all of them fail.

The prompt asks the model to write the sources of each reference. [../provenance.py](../provenance.py) then checks the answer, and adds `(Source: ...)` to a cited paper that does not show them. It recognizes a paper by its link, DOI or exact title, so a paper mentioned only by its authors or by a shortened title is not completed.

## The registry

Each adapter registers a factory under its name. A factory receives the configuration (`os.environ`, or a dict like it), reads its own settings, such as its API key, and returns `None` when they are missing:

```python
from scripts.sources import registry

registry.register("no_key", lambda config: NoKeySource())
registry.register("needs_key", lambda config: NeedsKeySource(config["KEY"]) if config.get("KEY") else None)
```

`registry.from_config(config)` returns the enabled sources:

- `SEARCH_SOURCES`, a comma-separated list such as `openalex,pubmed`, chooses the candidates and their order. When it is not set, every registered source is a candidate.
- A candidate whose factory returns `None` is left out. So a source that needs a key is enabled only when the key is set.
- A name that is not registered raises `ValueError`. Repeated names are used once.

The result can be an empty list. The app then opens, shows "Search sources: none" in the sidebar, and answers each question with a notice instead of calling the model.

```python
import os
sources = registry.from_config(os.environ)  # without any setting: arXiv, OpenAlex and PubMed
```

The agent can search every enabled source: a new one needs no tool of its own.

## Adding a source

1. Write the adapter in `scripts/sources/<name>.py`, with `name`, `label`, `good_for` and `search(query, limit, year_from, year_to)`. Send its requests through an `HttpClient` named `client`, so that the tests can reset it.
2. Register it in the application's `registry`, and import the module in `scripts/sources/__init__.py` so the registration runs. Add it to the list in `scripts/prompts.py:prompt_parts` too, and bump `PROMPT_VERSION`: the model reads its `good_for`.
3. Record real responses in `tests/fixtures/<name>/`: see [tests/fixtures/README.md](../../tests/fixtures/README.md).
4. In `tests/test_<name>_source.py`, subclass `SearchSourceContract`, set `source_name`, and define three fixtures, with the HTTP calls mocked:

```python
from tests.source_contract import SearchSourceContract

class TestOpenAlexContract(SearchSourceContract):
    source_name = "openalex"   # the name in the registry

    @pytest.fixture
    def source(self):          # a recorded response with at least 3 papers
        ...

    @pytest.fixture
    def empty_source(self):    # returns no papers
        ...

    @pytest.fixture
    def failing_source(self):  # its backend fails, for example with HTTP 500
        ...
```

[tests/test_contract_coverage.py](../../tests/test_contract_coverage.py) fails when an adapter is not registered, or when a registered source has no contract test.

The contract covers what is common to every source. In the same file, test what is particular to the new one: how each field is read, malformed responses, its error codes, and that its API key never appears in errors or logs. See [tests/test_openalex_source.py](../../tests/test_openalex_source.py) for a complete example.
