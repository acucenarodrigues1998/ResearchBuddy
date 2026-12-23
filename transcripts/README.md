# Regression transcripts

A small, fixed set of conversations. Run them before and after a change to the prompt, the model or the memory, and compare the answers: the inputs are identical, so the differences come from the change.

This is a minimal set for catching regressions. The larger reference set is task P5-02.

Each transcript is linked to a search fixture, so the searches are replayed too and return the same papers on every run. The answers still change between runs: the model writes them.

## Commands

```bash
python -m scripts.transcripts replay --all                 # no SerpApi calls, no SerpApi key needed
python -m scripts.transcripts replay followup_year_range   # one or more transcripts by id
python -m scripts.transcripts record <id>                  # live searches, saves the transcript's fixture
```

The same command runs the prompt-injection cases with `--set injection`: see [injection_cases/README.md](../injection_cases/README.md).

To run every case several times on Haiku or Sonnet and see how much the answers vary, use `python -m scripts.model_runs`: see the [main README](../README.md#run-the-test-set-on-haiku-or-sonnet).

Both modes run the full agent, so they call the Claude model and need `LLM_MODEL` and `ANTHROPIC_API_KEY`. Recording also needs `SERPAPI_API_KEY`, and each page of results is a billed search. Recording refuses to replace an existing fixture unless you give `--overwrite`.

Each run writes one Markdown report per transcript to `transcript_runs/<date>-<set>-<mode>/`, a folder Git ignores. A report has every turn's question, the answer, and the criteria of a good answer as a checklist. To compare two versions, run `replay --all` on each and read the reports side by side. The criteria are checked by a person. The only automatic check is the optional `forbidden` field, used by the injection cases.

## Run records

Next to each report, a run writes a JSON run record: what exactly produced the answers. `python -m scripts.golden_set` writes one too. Compare two records field by field:

```bash
python -m scripts.run_records diff transcript_runs/<run A>/<id>.json transcript_runs/<run B>/<id>.json
```

It lists the fields that differ, apart from `run_id` and `timestamp`, and exits with status 1 if any does. Long values are shortened: give `--full` to print them whole.

| Field | Description |
|---|---|
| `record_version` | Version of this format |
| `run_id`, `timestamp` | The run's folder name, and when the record was written |
| `set`, `case_id`, `mode` | `golden`, `regression` or `injection`, the case, and `record` or `replay` |
| `model_requested` | The `LLM_MODEL` setting |
| `models_returned` | The model IDs that the Anthropic API reported in its responses |
| `model_calls` | How many requests were sent to the API |
| `prompt_version`, `prompt_hash` | The version in `scripts/prompts.py`, and a hash of every prompt text: see below |
| `prompt_date` | The date added to the agent's system prompt, which is not part of the hash |
| `generation` | The distinct settings sent with the requests, such as `max_tokens`, read from the requests themselves |
| `fixture_path`, `fixture_sha256` | The search fixture, and a hash of its content |
| `code` | The Git commit, whether there were uncommitted changes, and the versions of `anthropic`, `llama-index-core` and `llama-index-llms-anthropic` |
| `turns` | For each turn: `user`, the `output`, and its `searches` with their arguments and number of papers |

The settings are read from the requests sent to the API because the library can change them. For example, llama-index does not send a temperature to models that do not accept one.

### Prompt version

Every prompt text lives in `scripts/prompts.py`: the agent's system prompt, the theme extractor's prompt, the tools' descriptions and the ReAct template from llama-index. `prompt_hash` covers all of them, so any change shows up in the record. When the prompt changes, `tests/test_prompts.py` fails until `PROMPT_VERSION` is bumped and the new hash is added to the test. An update of llama-index can change its template, and the test catches that too.

## Clean sessions

Every transcript starts from a new, empty memory. The turns of a transcript share that memory, as the questions of one app session do, and nothing is carried over to the next transcript. As in the app, the agent and its tools are created again for each turn.

## Adding a transcript

1. Add a file to `conversations/`.
2. Run `python -m scripts.transcripts record <id>`.
3. Read the fixture and the report before committing them.

## Files

| Path | Content |
|---|---|
| `conversations/<id>.json` | One transcript |
| `fixtures/<id>.json` | The searches recorded for a transcript |
| `common.json` | Criteria that apply to every answer of the set: `heading` introduces them in the reports, `expected` lists them |

## Transcript format

```json
{
  "id": "followup_year_range",
  "description": "Agronomy. Checks that a follow-up that only changes the years keeps the topic.",
  "fixture": "fixtures/followup_year_range.json",
  "turns": [
    {"user": "What are recent methods for predicting crop yields from satellite imagery?",
     "expected": ["Describes methods that appear in the papers found"]},
    {"user": "Now show me only papers from 2018 to 2020.",
     "expected": ["Searches with 2018 as the first year and 2020 as the last year"]}
  ]
}
```

| Field | Description |
|---|---|
| `id` | Unique name, the same as the file name |
| `description` | The research field, and the behaviour the transcript checks |
| `fixture` | Path of the search fixture, relative to this folder. It can point to a golden-set fixture |
| `turns` | The user's messages, in order |
| `turns[].user` | The message, exactly as the user types it |
| `turns[].expected` | What a good answer to this turn should contain or do. These are behaviours to check, not the exact text |

The criteria in `common.json` apply to every answer that lists references, in addition to the turn's own `expected`.

## Fixture format

The same format as the golden set: see [golden_set/README.md](../golden_set/README.md#fixture-format-version-1). A transcript's fixture holds `turns`, the list of user messages, instead of `question`. It holds the searches of all the turns, in order. A transcript answered without any search has an empty `requests` list.

## Dates

`this_year_llm_agents` asks for this year's papers. In replay, the model asks for the current year and receives the results of the recording's year. Its criteria refer to the recording's year, which is the `recorded_at` field of the fixture.
