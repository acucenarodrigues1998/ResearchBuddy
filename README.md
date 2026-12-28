# ResearchBuddy

[![Tests](https://github.com/acucenarodrigues1998/ResearchBuddy/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/acucenarodrigues1998/ResearchBuddy/actions/workflows/tests.yml)

ResearchBuddy is a powerful research assistant tool designed to streamline the process of finding and summarizing academic literature. Utilizing Anthropic's Claude models and open research catalogs, such as OpenAlex, arXiv and PubMed, ResearchBuddy provides an efficient interface for researchers to access scholarly articles and extract meaningful insights.

## Features

- **Intelligent Query Processing**: Enter research topics to retrieve pertinent scholarly articles from one or several sources. Name the sources in your question, or let the agent choose.
- **Visible Sources**: Every reference shows which sources returned it.
- **Automatic Summarization**: Summarize the main points of research papers using Anthropic's Claude models.
- **Reference Management**: Extract and format citations automatically.
- **Flexible Web Interface**: An easy-to-use Streamlit-based web interface for seamless interaction with the tool.

## Installation

### Prerequisites

To use ResearchBuddy, you need an API key for [Anthropic](https://platform.claude.com/). The search sources OpenAlex, arXiv and PubMed work without a key. Keys for the other sources are optional: see [Search sources](#search-sources).

You will add the keys in the [Configuration](#configuration) step.

### Setting up the Environment

You can set up the project using either `venv` or `conda` as your Python environment manager.

#### Using venv:

```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

#### Using conda:

```bash
conda create --name myenv python=3.15
conda activate myenv
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configuration

The model and the API keys are read from environment variables. For local use, copy the example file:

```bash
cp .env.example .env
```

| Variable | Required | Description |
|---|---|---|
| `LLM_MODEL` | Yes | ID of the Claude model to use |
| `ANTHROPIC_API_KEY` | No | Used when the key is not typed in the sidebar |
| `SERPAPI_API_KEY` | No | Enables the Google Scholar source. Used when the key is not typed in the sidebar |
| `SEMANTIC_SCHOLAR_API_KEY` | No | Enables the Semantic Scholar source, with its own request limit |
| `OPENALEX_API_KEY` | No | Raises the daily limit of the OpenAlex source. The source also works without it |
| `NCBI_API_KEY` | No | Raises the request limit of the PubMed source. The source also works without it |
| `NCBI_EMAIL` | No | Contact email that the PubMed source sends to NCBI, with the name of the app. Nothing is sent when it is not set |
| `SEARCH_SOURCES` | No | Comma-separated list of the search sources to use, such as `openalex,pubmed`. See [Search sources](#search-sources) for the default |
| `AGENT_VERBOSE` | No | Set to `true` to log the agent's steps and tool inputs, which include the users' questions. Off by default |

You can type the Anthropic and SerpAPI keys in the app's sidebar or set them in `.env`. A key typed in the sidebar takes priority. The other settings are read only from the environment. Restart the app after you change `.env`. The `.env` file is ignored by Git. Never commit your keys.

#### Search sources

The agent chooses one or several of the enabled sources for each question. You can also name them, as in "Search only arXiv for...". The sidebar shows the enabled sources.

| Source | Good for | Key | Enabled |
|---|---|---|---|
| [OpenAlex](#openalex) | Every field, including the humanities and social sciences | Optional, free | By default |
| [arXiv](#arxiv) | Preprints in physics, mathematics, computer science and related fields | None | By default |
| [PubMed](#pubmed) | Medicine and life sciences | Optional, free | By default |
| [Google Scholar](#google-scholar) | The widest coverage, with books, theses and reports | Required, with a free plan | When you add the key |
| [Semantic Scholar](#semantic-scholar) | Every field, strongest in computer science and biomedicine | Recommended, free | When you add the key |

**Choosing the sources.** To use only some sources, list their names in `.env`:

```bash
SEARCH_SOURCES=openalex,arxiv,pubmed,google_scholar,semantic_scholar
```

This list replaces the default: a source that is not in it stays off, even when its key is set. Google Scholar also needs its key. Leave `SEARCH_SOURCES` empty to go back to the default.

**Checking the setup.** Start the app and look at "Search sources" in the sidebar. The app does not test the keys at startup: if a provider rejects one, the answer says that the source is unavailable.

**Common limits.** An answer uses up to 20 papers per search, and covers the last two years unless the question asks for other years. ResearchBuddy reads titles and abstracts, not the full papers. When a source fails or takes too long, the agent answers with the papers of the others and says which one is missing. If no source is enabled, the app shows a notice instead of answering.

The providers' limits below were checked on 2026-12-28. They can change: the linked pages have the current ones.

##### OpenAlex

- **Enable**: nothing to do.
- **Optional key**: create an account at [openalex.org/signup](https://openalex.org/signup), copy the key from [Settings → API key](https://openalex.org/settings/api-key), and set `OPENALEX_API_KEY` in `.env`.
- **Contact email**: not used.
- **Limits**: a free key gives $1 of use per day, about 1,000 searches. Without a key, everyone on your network shares $0.10 per day, about 100 searches. Many records have no abstract.
- **Terms**: [terms of service](https://openalex.org/OpenAlex_termsofservice.pdf) and [API limits](https://help.openalex.org/api/authentication/).

##### arXiv

- **Enable**: nothing to do. There is no key.
- **Contact email**: not used.
- **Limits**: one request every three seconds, for all your machines together, so searches made at the same time wait for each other. When arXiv refuses requests, the app stops asking for 5 minutes. Most papers are preprints, not peer reviewed yet.
- **Terms**: [API terms of use](https://info.arxiv.org/help/api/tou.html).

##### PubMed

- **Enable**: nothing to do.
- **Optional key**: sign in to [NCBI](https://www.ncbi.nlm.nih.gov/), click your username, then "Account settings", and create a key under "API Key Management" ([instructions](https://support.nlm.nih.gov/kbArticle/?pn=KA-05317)). Set `NCBI_API_KEY` in `.env`.
- **Contact email**: NCBI asks for one, to contact you if the app causes a problem. Set `NCBI_EMAIL` in `.env`: it is sent to NCBI with every request, together with the name of the app. The source also works without it, and nothing is sent then.
- **Limits**: 3 requests per second, or 10 with a key. Each search takes two requests.
- **Terms**: [NCBI policies and disclaimer](https://www.ncbi.nlm.nih.gov/home/about/policies/). Publishers or authors may hold the copyright of the abstracts.

##### Google Scholar

Google Scholar has no public API, so this source uses [SerpAPI](https://serpapi.com/), a paid service with a free plan.

- **Enable**: [create an account](https://serpapi.com/users/sign_up), copy the key from [your account](https://serpapi.com/manage-api-key), and set `SERPAPI_API_KEY` in `.env` or type it in the sidebar.
- **Contact email**: not used.
- **Limits**: the [free plan](https://serpapi.com/pricing) has 250 searches per month. SerpAPI counts each page of 10 results as a search, so one question can use several. Abstracts are only short snippets, and long author lists are cut.
- **Terms**: [SerpAPI terms of service](https://serpapi.com/legal).

##### Semantic Scholar

- **Enable**: fill in the [request form](https://www.semanticscholar.org/product/api#api-key-form). The key arrives by email. Set `SEMANTIC_SCHOLAR_API_KEY` in `.env`.
- **Without a key**: add `semantic_scholar` to `SEARCH_SOURCES`. All users without a key share one limit, so the source is often unavailable.
- **Contact email**: not used by the app.
- **Limits**: one request per second with a new key. Many records have no abstract, for legal reasons.
- **Terms**: [API license](https://www.semanticscholar.org/product/api/license). It asks you to credit "Semantic Scholar" where you publish its results, and not to share your key.

For how the sources work inside the app, and how to add one, see [scripts/sources/README.md](scripts/sources/README.md).

#### Switching models

Change `LLM_MODEL` in `.env` and restart the app. No code change is needed.

| Model | `LLM_MODEL` |
|---|---|
| Claude Haiku 5.5 (default in `.env.example`) | `claude-haiku-5-5` |
| Claude Sonnet 5.5 (more capable, more expensive) | `claude-sonnet-5-5` |

You can also switch for a single run (Linux and macOS):

```bash
LLM_MODEL=claude-sonnet-5-5 streamlit run app.py
```

See the [Anthropic documentation](https://platform.claude.com/docs/en/about-claude/models/overview) for the current model IDs.

On Streamlit Community Cloud, there is no `.env` file: set `LLM_MODEL` and the settings of the [search sources](#search-sources) in the app's secrets, as in `LLM_MODEL = "claude-haiku-5-5"`. If you also set the API keys there, every visitor will use your credits.

### Run the Application

```bash
streamlit run app.py
```

The app writes its logs to stderr, one JSON object per line. API keys are replaced with `***`.

### Run the Lint and the Tests

The tests use a mocked model and [recorded responses](tests/fixtures/README.md) from the search sources, so they need no API keys and no network. On GitHub, they run with the network turned off:

```bash
pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest
```

### Replay a Golden-Set Question

The golden set holds reference questions with their saved Google Scholar results. In replay mode, the agent reads those results instead of calling SerpAPI, so the same question always gets the same search results:

```bash
python -m scripts.golden_set replay cancer_nodules_ct
```

See [golden_set/README.md](golden_set/README.md) for recording new questions and for the fixture format.

### Run the Test Set on Haiku or Sonnet

One command runs the regression transcripts and the prompt-injection cases on a chosen model, in replay mode, several times per case:

```bash
python -m scripts.model_runs --model haiku              # each case 3 times on claude-haiku-5-5
python -m scripts.model_runs --model sonnet --runs 5    # each case 5 times on claude-sonnet-5-5
python -m scripts.model_runs --model sonnet --set injection
```

| Option | Description |
|---|---|
| `--model` | `haiku`, `sonnet`, or a full model ID. It replaces `LLM_MODEL` for this command only |
| `--runs` | How many times each case runs. Default: 3 |
| `--set` | `all` (default), `regression` or `injection` |

It needs `ANTHROPIC_API_KEY` and makes no SerpAPI calls. Each case calls the model several times per run, so the cost grows with `--runs`, and Sonnet costs more than Haiku.

The results go to `transcript_runs/<date>-models-<model>/`: a folder per run with the reports and [run records](transcripts/README.md#run-records) of every case, and `summary.md` with the variation of each case across the runs. The summary shows, per case, how many runs completed, failed or were flagged, how many searches the model made, whether the search arguments changed, and the range of answer lengths. It also confirms that the model, prompt, settings and fixtures were the same in every run.

The answers of a model vary from one run to the next, even with identical inputs. Compare the summaries of two models, and treat a difference as real only when it falls outside the range each model shows on its own. This set detects regressions; it does not decide which model is better.

The fixtures were recorded with Haiku. If another model asks for a search that a fixture does not hold, the run stops and the summary reports "more searches than recorded": a change of behaviour, not necessarily a regression.

## Usage

Launch the application through your terminal using the command above, and input your query into the web interface. The tool processes your query using Anthropic's Claude and the enabled search sources to provide a list of relevant articles, their summaries, and formatted references.

You can access and test the tool from the link: 

- [ResearchBuddy](https://airesearchbuddy.streamlit.app/)

## Contributing

Contributions to ResearchBuddy are welcomed! Here’s how you can contribute:

- Report bugs and request features.
- Review and propose improvements to the code.
- Contribute directly by submitting bug fixes or new features via pull requests.

## License

ResearchBuddy is distributed under the MIT License. See the LICENSE file for more details.

## Acknowledgments

- Python community for the robust libraries.
- Anthropic for the Claude AI models.
- arXiv, OpenAlex, PubMed (NCBI) and Semantic Scholar for their open research data. Thank you to arXiv for use of its open access interoperability.
- SerpAPI for their search API services.
- All contributors to the ResearchBuddy project.
