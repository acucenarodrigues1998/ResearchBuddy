# Golden set

The golden set is a list of reference questions. Each one has a fixture file with the Google Scholar results that the agent received when the question was recorded. In replay mode, the agent reads those results instead of calling SerpApi. The same question then always gets the same search results.

Replay makes the searches repeatable, not the answers: the Claude model still writes the answer, and its text can change between runs.

## Commands

```bash
python -m scripts.golden_set replay cancer_nodules_ct   # no SerpApi calls, no SerpApi key needed
python -m scripts.golden_set record cancer_nodules_ct   # live searches, overwrites the fixture
```

Both commands run the full agent, so they call the Claude model and need `LLM_MODEL` and `ANTHROPIC_API_KEY`. Recording also needs `SERPAPI_API_KEY`, and each page of results is a billed search.

Each run also writes a run record to `transcript_runs/`: see [Run records](../transcripts/README.md#run-records).

If the agent makes more searches than the fixture holds, replay stops with a `ReplayError`. It never falls back to the live API.

## Adding a question

1. Add an entry to `questions.json`.
2. Run `python -m scripts.golden_set record <id>`.
3. Read the fixture before committing it.

## `questions.json`

A list of cases:

| Field | Description |
|---|---|
| `id` | Unique name, used in the commands and as the fixture's name |
| `question` | The question asked to the agent, exactly as written |
| `fixture` | Path of the fixture file, relative to this folder |
| `notes` | Why the case is in the golden set |

## Fixture format (version 1)

One JSON file per case, in `fixtures/`:

```json
{
  "format_version": 1,
  "id": "cancer_nodules_ct",
  "question": "Main techniques for segmenting cancer nodules in CT images",
  "provider": "serpapi/google_scholar",
  "recorded_at": "2026-12-23",
  "requests": [
    {
      "params": {"engine": "google_scholar", "q": "...", "as_ylo": 2024, "as_yhi": 2026, "start": 0},
      "response": {"organic_results": [], "serpapi_pagination": {}}
    }
  ]
}
```

| Field | Description |
|---|---|
| `format_version` | Version of this format. Replay refuses other versions |
| `id`, `question` | Copied from `questions.json` at recording time. A [transcript](../transcripts/README.md)'s fixture holds `turns`, the list of user messages, instead of `question` |
| `provider` | The search API that produced the results, or `simulated` for data written by hand (see [injection_cases](../injection_cases/README.md)) |
| `recorded_at` | Date of the recording |
| `requests` | Every SerpApi request of the run, in order. One entry per page of results |
| `requests[].params` | The request's parameters. The API key is never saved |
| `requests[].response` | SerpApi's reply, reduced to `organic_results` and `serpapi_pagination`, the only parts the tool reads |

Replay serves the entries in order, whatever query the model writes. The model can phrase the query differently from one run to the next. When the query differs from the recorded one, an INFO log says so.
