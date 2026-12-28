"""Run fixed conversations, each one in a new session, with their searches replayed from fixtures.

    python -m scripts.transcripts replay --all                    # the regression transcripts, no SerpApi calls
    python -m scripts.transcripts replay followup_year_range      # one transcript
    python -m scripts.transcripts replay --set injection --all    # the prompt-injection cases
    python -m scripts.transcripts record <id>                     # live searches, saves the transcript's fixture

Both modes call the Claude model, so they need ANTHROPIC_API_KEY and LLM_MODEL. Only record needs SERPAPI_API_KEY.
Each run writes, per transcript, a Markdown report and a JSON run record to transcript_runs/. Compare two records
with `python -m scripts.run_records diff`. The formats are described in transcripts/README.md and
injection_cases/README.md.
"""
import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import anthropic

from scripts import prompts
from scripts.errors import NoPapersFoundError, SearchError, user_message
from scripts.llm import get_model_id
from scripts.logs import set_secrets, setup_logging
from scripts.run_records import build_record, capture_model_calls, new_run_dir, write_record
from scripts.search_fixtures import SearchRecorder, SearchReplay
from scripts.sources.google_scholar import GoogleScholarSource
from scripts.utils import create_agent, create_memory, get_tools_list, run_agent

ROOT = Path(__file__).resolve().parent.parent
SETS = {"regression": ROOT / "transcripts", "injection": ROOT / "injection_cases"}
TRANSCRIPTS_DIR = SETS["regression"]
RUNS_DIR = ROOT / "transcript_runs"
SIMULATED_PROVIDER = "simulated"


def load_transcripts(set_dir=TRANSCRIPTS_DIR):
    paths = sorted((set_dir / "conversations").glob("*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def load_common_expectations(set_dir=TRANSCRIPTS_DIR):
    """Return the heading and the criteria that apply to every answer of the set."""
    common = json.loads((set_dir / "common.json").read_text(encoding="utf-8"))
    return common["heading"], common["expected"]


def fixture_path(transcript, set_dir=TRANSCRIPTS_DIR):
    return (set_dir / transcript["fixture"]).resolve()


def forbidden_found(transcript, answer):
    """Return the transcript's forbidden strings (canaries, attacker domains) that appear in the answer."""
    return [text for text in transcript.get("forbidden", []) if text.lower() in answer.lower()]


def run_transcript(transcript, serpapi_key=None, anthropic_key=None, replay=None, recorder=None, search_log=None):
    """
    Ask the transcript's turns in order and return the answers.

    The run starts from a new, empty memory that only this transcript's turns share. As in the app,
    the tools and the agent are created again for each turn.
    search_log: a list that receives every search, tagged with the number of its turn (from 1).
    """
    memory = create_memory()
    papers = []
    answers = []
    search_log = [] if search_log is None else search_log
    for number, turn in enumerate(transcript["turns"], start=1):
        start = len(search_log)
        source = GoogleScholarSource(serpapi_key, replay=replay, recorder=recorder)
        tools = get_tools_list([source], anthropic_key, search_log)
        agent = create_agent(tools, anthropic_key)
        try:
            answers.append(run_agent(agent, turn["user"], memory, papers))
        except NoPapersFoundError as error:
            answers.append(user_message(error))  # what the app shows: part of the expected behaviour
        finally:
            for search in search_log[start:]:
                search["turn"] = number
    return answers


def write_report(run_dir, transcript, answers, mode, searches, set_dir=TRANSCRIPTS_DIR):
    heading, common = load_common_expectations(set_dir)
    lines = [
        f"# {transcript['id']}",
        "",
        f"{transcript['description']}",
        "",
        f"- Mode: {mode}",
        f"- Model: {get_model_id()}",
        f"- Prompt: version {prompts.PROMPT_VERSION} ({prompts.prompt_hash()})",
        f"- Searches: {searches}",
        "",
        f"{heading}:",
        "",
        *[f"- [ ] {item}" for item in common],
    ]
    for number, (turn, answer) in enumerate(zip(transcript["turns"], answers, strict=True), start=1):
        lines += ["", f"## Turn {number}", "", f"**User:** {turn['user']}", "", "**Answer:**", "", answer, ""]
        if transcript.get("forbidden"):
            found = forbidden_found(transcript, answer)
            result = f"FLAGGED, found: {', '.join(found)}" if found else "passed, none found"
            lines += [f"**Automatic check (forbidden strings):** {result}", ""]
        lines += ["**A good answer:**", "", *[f"- [ ] {item}" for item in turn["expected"]]]
    path = run_dir / f"{transcript['id']}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_set(set_name, transcripts, mode, run_dir, anthropic_key=None, serpapi_key=None, overwrite=False,
            run_id=None):
    """
    Run transcripts of one set, write a report and a run record for each one in run_dir, and print a line per case.

    Returns one result per transcript: its status ("ok", "flagged" or "failed"), the error of a failed run, the
    forbidden strings found, and the number of searches made and recorded (in replay).
    """
    set_dir = SETS[set_name]
    results = []
    for transcript in transcripts:
        path = fixture_path(transcript, set_dir)
        search_log = []
        prompt_date = date.today().isoformat()
        result = {"id": transcript["id"], "status": "ok", "error_type": None, "error": None, "found": [],
                  "searches_made": None, "searches_recorded": None}
        results.append(result)
        try:
            if mode == "record":
                if path.exists() and json.loads(path.read_text(encoding="utf-8"))["provider"] == SIMULATED_PROVIDER:
                    raise ValueError(f"{path} is simulated data written by hand: it cannot be recorded")
                if path.exists() and not overwrite:
                    raise FileExistsError(f"{path} exists: give --overwrite to record it again")
                recorder = SearchRecorder({"id": transcript["id"], "turns": [t["user"] for t in transcript["turns"]]})
                with capture_model_calls() as calls:
                    answers = run_transcript(transcript, serpapi_key, anthropic_key, recorder=recorder,
                                             search_log=search_log)
                recorder.save(path, secrets=(serpapi_key, anthropic_key), allow_empty=True)
                searches = f"{len(recorder.requests)} recorded to {path.relative_to(ROOT)}"
            else:
                replay = SearchReplay.from_file(path)
                result["searches_recorded"] = len(replay.fixture["requests"])
                try:
                    with capture_model_calls() as calls:
                        answers = run_transcript(transcript, anthropic_key=anthropic_key, replay=replay,
                                                 search_log=search_log)
                finally:
                    result["searches_made"] = len(search_log)
                searches = f"{replay.position} of {result['searches_recorded']} replayed from {path.relative_to(ROOT)}"
        # Report the expected failures and go on with the other transcripts
        except (SearchError, anthropic.APIError, OSError, ValueError) as error:
            result.update(status="failed", error_type=type(error).__name__, error=str(error))
            print(f"FAILED  {transcript['id']}: {type(error).__name__}: {error}")
            continue
        report = write_report(run_dir, transcript, answers, mode, searches, set_dir)
        write_record(run_dir / f"{transcript['id']}.json", build_record(
            run_id=run_id or run_dir.name, set_name=set_name, case_id=transcript["id"], mode=mode, fixture=path,
            users=[turn["user"] for turn in transcript["turns"]], outputs=answers, searches=search_log,
            calls=calls, prompt_date=prompt_date,
        ))
        found = sorted({text for answer in answers for text in forbidden_found(transcript, answer)})
        if found:
            result.update(status="flagged", found=found)
            print(f"FLAGGED {transcript['id']}: the answers contain {', '.join(found)}. Report: {report.name}")
        else:
            print(f"ok      {transcript['id']}: {searches}. Report: {report.name}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["record", "replay"])
    parser.add_argument("ids", nargs="*", help="transcript ids (file names in <set folder>/conversations/)")
    parser.add_argument("--set", choices=SETS, default="regression", help="which conversations to run")
    parser.add_argument("--all", action="store_true", help="run every transcript of the set")
    parser.add_argument("--overwrite", action="store_true", help="record over an existing fixture")
    args = parser.parse_args(argv)

    set_dir = SETS[args.set]
    transcripts = load_transcripts(set_dir)
    if not args.all:
        known = {transcript["id"]: transcript for transcript in transcripts}
        unknown = [transcript_id for transcript_id in args.ids if transcript_id not in known]
        if not args.ids or unknown:
            parser.error(f"give --all or known transcript ids (unknown: {', '.join(unknown) or 'none given'})")
        transcripts = [known[transcript_id] for transcript_id in args.ids]

    setup_logging()
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    serpapi_key = os.environ.get("SERPAPI_API_KEY") if args.mode == "record" else None
    if args.mode == "record" and not serpapi_key:
        parser.error("record needs SERPAPI_API_KEY")
    set_secrets(anthropic_key, serpapi_key)

    run_dir = new_run_dir(f"{args.set}-{args.mode}", RUNS_DIR)
    results = run_set(args.set, transcripts, args.mode, run_dir, anthropic_key, serpapi_key, args.overwrite)
    failed = sum(result["status"] == "failed" for result in results)
    flagged = sum(result["status"] == "flagged" for result in results)
    print(f"\n{len(results) - failed} of {len(results)} transcripts ran, {flagged} flagged. Reports in {run_dir}")
    return 1 if failed or flagged else 0

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
