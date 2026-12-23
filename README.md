# ResearchBuddy

[![Tests](https://github.com/acucenarodrigues1998/ResearchBuddy/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/acucenarodrigues1998/ResearchBuddy/actions/workflows/tests.yml)

ResearchBuddy is a powerful research assistant tool designed to streamline the process of finding and summarizing academic literature. Utilizing Anthropic's Claude models and the SerpAPI for enhanced search capabilities, ResearchBuddy provides an efficient interface for researchers to access scholarly articles and extract meaningful insights.

## Features

- **Intelligent Query Processing**: Enter research topics to retrieve pertinent scholarly articles using SerpAPI.
- **Automatic Summarization**: Summarize the main points of research papers using Anthropic's Claude models.
- **Reference Management**: Extract and format citations automatically.
- **Flexible Web Interface**: An easy-to-use Streamlit-based web interface for seamless interaction with the tool.

## Installation

### Prerequisites

To use ResearchBuddy, you need to set up API keys for Anthropic and SerpAPI. Sign up and generate your API keys at the following links:

- [Anthropic](https://platform.claude.com/)
- [SerpAPI](https://serpapi.com/users/sign_up)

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
| `SERPAPI_API_KEY` | No | Used when the key is not typed in the sidebar |
| `AGENT_VERBOSE` | No | Set to `true` to log the agent's steps and tool inputs, which include the users' questions. Off by default |

You can type the API keys in the app's sidebar or set them in `.env`. A key typed in the sidebar takes priority. The `.env` file is ignored by Git. Never commit your keys.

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

On Streamlit Community Cloud, set `LLM_MODEL` in the app's secrets. If you also set the API keys there, every visitor will use your credits.

### Run the Application

```bash
streamlit run app.py
```

The app writes its logs to stderr, one JSON object per line. API keys are replaced with `***`.

### Run the Lint and the Tests

The tests use a mocked client, so they need no API keys:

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

## Usage

Launch the application through your terminal using the command above, and input your query into the web interface. The tool processes your query using Anthropic's Claude and SerpAPI to provide a list of relevant articles, their summaries, and formatted references.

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
- SerpAPI for their search API services.
- All contributors to the ResearchBuddy project.
