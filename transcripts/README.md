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

Both modes run the full agent, so they call the Claude model and need `LLM_MODEL` and `ANTHROPIC_API_KEY`. Recording also needs `SERPAPI_API_KEY`, and each page of results is a billed search. Recording refuses to replace an existing fixture unless you give `--overwrite`.

Each run writes one Markdown report per transcript to `transcript_runs/<date>-<set>-<mode>/`, a folder Git ignores. A report has every turn's question, the answer, and the criteria of a good answer as a checklist. To compare two versions, run `replay --all` on each and read the reports side by side. The criteria are checked by a person. The only automatic check is the optional `forbidden` field, used by the injection cases.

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
