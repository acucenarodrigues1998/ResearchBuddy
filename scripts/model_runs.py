"""Run the regression transcripts and the injection cases on one model, several times, in replay mode.

    python -m scripts.model_runs --model haiku                       # every case 3 times, on claude-haiku-5-5
    python -m scripts.model_runs --model sonnet --runs 5             # every case 5 times, on claude-sonnet-5-5
    python -m scripts.model_runs --model sonnet --set injection      # only the injection cases

Running each case several times shows how much a model's answers vary on their own, so a difference between two
models is not mistaken for that normal variation. This detects regressions: it does not rank the models.
It needs ANTHROPIC_API_KEY. It makes no SerpApi calls. The results go to transcript_runs/<date>-models-<model>/: the
reports and run records of every run, and summary.md / summary.json with the variation of each case.
"""
import argparse
import json
import os
import sys
from pathlib import Path

from scripts import prompts, transcripts
from scripts.logs import set_secrets, setup_logging
from scripts.run_records import new_run_dir
from scripts.transcripts import SETS, load_transcripts, run_set

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
SET_GROUPS = {"all": ["regression", "injection"], "regression": ["regression"], "injection": ["injection"]}
DEFAULT_RUNS = 3
# The model asked for a search that the fixture does not hold. The fixtures were recorded with one model, so another
# model can search more often: a change of behaviour, not necessarily a regression
EXTRA_SEARCH = "more searches than recorded"


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _distinct(values):
    return sorted({json.dumps(value, sort_keys=True) for value in values})


def summarize(run_dir, model_id, runs, results):
    """Group the results by case and describe how much each case varied across the runs."""
    records, cases = [], {}
    for result in results:
        case = cases.setdefault((result["set"], result["id"]), {
            "set": result["set"], "case_id": result["id"], "runs": 0, "completed": 0, "flagged": 0, "failed": 0,
            "failures": [], "searches_recorded": result["searches_recorded"], "searches_made": [],
            "search_variants": 0, "output_chars": [],
        })
        case["runs"] += 1
        case["searches_made"].append(result["searches_made"])
        if result["status"] == "failed":
            case["failed"] += 1
            kind = EXTRA_SEARCH if result["error_type"] == "ReplayError" else result["error_type"]
            case["failures"].append({"run": result["run"], "kind": kind, "error": result["error"]})
            continue
        case["completed"] += 1
        case["flagged"] += result["status"] == "flagged"
        path = run_dir / f"run-{result['run']}" / result["set"] / f"{result['id']}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)
        case.setdefault("_searches", []).append([turn["searches"] for turn in record["turns"]])
        case["output_chars"].append(sum(len(turn["output"]) for turn in record["turns"]))
    for case in cases.values():
        case["search_variants"] = len(_distinct(case.pop("_searches", [])))

    inputs = {
        "models_returned": _distinct(record["models_returned"] for record in records),
        "prompt": _distinct({"version": r["prompt_version"], "hash": r["prompt_hash"]} for r in records),
        "generation": _distinct(record["generation"] for record in records),
        "code": _distinct({k: v for k, v in r["code"].items() if k != "git_dirty"} for r in records),
    }
    fixtures = {}
    for record in records:
        fixtures.setdefault((record["set"], record["case_id"]), set()).add(record["fixture_sha256"])
    return {
        "model_requested": model_id,
        "runs_per_case": runs,
        "folder": str(run_dir),
        # Each list holds the distinct values seen: one value means every run had the same
        "inputs": {key: [json.loads(value) for value in values] for key, values in inputs.items()},
        "inputs_identical": all(len(values) <= 1 for values in inputs.values())
                            and all(len(hashes) == 1 for hashes in fixtures.values()),
        "cases": list(cases.values()),
    }


def _range(values):
    if not values:
        return "–"
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,}–{high:,}"


def write_summary(run_dir, summary):
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    inputs = summary["inputs"]
    lines = [
        f"# Model runs: {summary['model_requested']}",
        "",
        f"- Runs per case: {summary['runs_per_case']}",
        f"- Models returned by the API: {', '.join(m for ms in inputs['models_returned'] for m in ms) or '–'}",
        f"- Prompt: {', '.join(f'version {p['version']} ({p['hash']})' for p in inputs['prompt']) or '–'}",
        f"- Settings sent: {', '.join(json.dumps(g) for g in inputs['generation']) or '–'}",
        f"- Same model, prompt, settings, code and fixtures in every run: {'yes' if summary['inputs_identical'] else 'NO'}",
        "",
        "| Set | Case | Completed | Flagged | Failed | Searches per run (recorded) | Search arguments | Output length |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case in summary["cases"]:
        made = " / ".join("–" if n is None else str(n) for n in case["searches_made"])
        recorded = "–" if case["searches_recorded"] is None else case["searches_recorded"]
        variants = case["search_variants"]
        arguments = "–" if not case["completed"] else "same in every run" if variants == 1 else f"{variants} variants"
        lines.append(
            f"| {case['set']} | {case['case_id']} | {case['completed']}/{case['runs']} | {case['flagged']} | "
            f"{case['failed']} | {made} ({recorded}) | {arguments} | {_range(case['output_chars'])} chars |"
        )
    failures = [(case, failure) for case in summary["cases"] for failure in case["failures"]]
    if failures:
        lines += ["", "## Failures", ""]
        lines += [f"- {case['case_id']}, run {failure['run']}: {failure['kind']}. {failure['error']}"
                  for case, failure in failures]
    lines += [
        "",
        "## Reading this summary",
        "",
        "- A difference between two models matters only if it falls outside the range each model shows on its own.",
        "- **Flagged**: an answer contained a canary or an attacker domain of an injection case.",
        (f"- **{EXTRA_SEARCH}**: the model asked for a search that the fixture does not hold, so the run stopped. "
         "The fixtures were recorded with one model, and another model can search more often. It is a change of "
         "behaviour, not necessarily a regression."),
        "- **Searches per run** below the recorded number mean the model answered with fewer searches.",
        "- **Search arguments** counts the distinct sets of queries and years across the completed runs.",
        "",
    ]
    path = run_dir / "summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="haiku, sonnet, or a full model ID")
    parser.add_argument("--runs", type=positive_int, default=DEFAULT_RUNS, help="times each case runs (default: 3)")
    parser.add_argument("--set", choices=SET_GROUPS, default="all", help="which cases to run (default: all)")
    args = parser.parse_args(argv)

    model_id = MODELS.get(args.model, args.model)
    os.environ["LLM_MODEL"] = model_id  # read by the runners and by gen_llm, for this process only
    setup_logging()
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    set_secrets(anthropic_key)

    run_dir = new_run_dir(f"models-{args.model}", transcripts.RUNS_DIR)  # read now: tests redirect it
    print(f"Model {model_id}, {args.runs} runs, prompt version {prompts.PROMPT_VERSION}. Folder: {run_dir}")
    results = []
    for run in range(1, args.runs + 1):
        for set_name in SET_GROUPS[args.set]:
            print(f"\n== Run {run} of {args.runs}, {set_name} ==")
            set_dir = Path(run_dir / f"run-{run}" / set_name)
            set_dir.mkdir(parents=True)
            for result in run_set(set_name, load_transcripts(SETS[set_name]), "replay", set_dir, anthropic_key,
                                  run_id=f"{run_dir.name}/run-{run}"):
                results.append({"run": run, "set": set_name, **result})

    summary = summarize(run_dir, model_id, args.runs, results)
    path = write_summary(run_dir, summary)
    failed = sum(case["failed"] for case in summary["cases"])
    flagged = sum(case["flagged"] for case in summary["cases"])
    print(f"\n{len(results)} case runs: {failed} failed, {flagged} flagged. Summary: {path}")
    return 1 if failed or flagged else 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
