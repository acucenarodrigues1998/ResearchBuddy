"""Run the regression transcripts: fixed conversations, each one in a new session.

    python -m scripts.transcripts replay --all                 # searches read from the fixtures, no SerpApi calls
    python -m scripts.transcripts replay followup_year_range   # one transcript
    python -m scripts.transcripts record <id>                  # live searches, saves the transcript's fixture

Both modes call the Claude model, so they need ANTHROPIC_API_KEY and LLM_MODEL. Only record needs SERPAPI_API_KEY.
Each run writes one Markdown report per transcript to transcript_runs/, to compare answers between versions.
The format of the transcripts is described in transcripts/README.md.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import anthropic

from scripts.errors import NoPapersFoundError, SearchError, user_message
from scripts.llm import get_model_id
from scripts.logs import set_secrets, setup_logging
from scripts.search_fixtures import SearchRecorder, SearchReplay
from scripts.utils import create_agent, create_memory, get_tools_list, run_agent

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = ROOT / "transcripts"
CONVERSATIONS_DIR = TRANSCRIPTS_DIR / "conversations"
COMMON_FILE = TRANSCRIPTS_DIR / "common.json"
RUNS_DIR = ROOT / "transcript_runs"


def load_transcripts():
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(CONVERSATIONS_DIR.glob("*.json"))]


def load_common_expectations():
    return json.loads(COMMON_FILE.read_text(encoding="utf-8"))["expected_in_every_answer_with_references"]


def fixture_path(transcript):
    return (TRANSCRIPTS_DIR / transcript["fixture"]).resolve()


def run_transcript(transcript, serpapi_key=None, anthropic_key=None, replay=None, recorder=None):
    """
    Ask the transcript's turns in order and return the answers.

    The run starts from a new, empty memory that only this transcript's turns share. As in the app,
    the tools and the agent are created again for each turn.
    """
    memory = create_memory()
    answers = []
    for turn in transcript["turns"]:
        tools = get_tools_list(serpapi_key, anthropic_key, replay=replay, recorder=recorder)
        agent = create_agent(tools, anthropic_key)
        try:
            answers.append(str(run_agent(agent, turn["user"], memory)))
        except NoPapersFoundError as error:
            answers.append(user_message(error))  # what the app shows: part of the expected behaviour
    return answers


def write_report(run_dir, transcript, answers, mode, searches):
    lines = [
        f"# {transcript['id']}",
        "",
        f"{transcript['description']}",
        "",
        f"- Mode: {mode}",
        f"- Model: {get_model_id()}",
        f"- Searches: {searches}",
        "",
        "Every answer with references should also meet:",
        "",
        *[f"- [ ] {item}" for item in load_common_expectations()],
    ]
    for number, (turn, answer) in enumerate(zip(transcript["turns"], answers, strict=True), start=1):
        lines += [
            "", f"## Turn {number}", "", f"**User:** {turn['user']}", "", "**Answer:**", "", answer, "",
            "**A good answer:**", "", *[f"- [ ] {item}" for item in turn["expected"]],
        ]
    path = run_dir / f"{transcript['id']}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["record", "replay"])
    parser.add_argument("ids", nargs="*", help="transcript ids (file names in transcripts/conversations/)")
    parser.add_argument("--all", action="store_true", help="run every transcript")
    parser.add_argument("--overwrite", action="store_true", help="record over an existing fixture")
    args = parser.parse_args(argv)

    transcripts = load_transcripts()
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

    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{args.mode}"
    run_dir.mkdir(parents=True)
    failures = []
    for transcript in transcripts:
        path = fixture_path(transcript)
        try:
            if args.mode == "record":
                if path.exists() and not args.overwrite:
                    raise FileExistsError(f"{path} exists: give --overwrite to record it again")
                recorder = SearchRecorder({"id": transcript["id"], "turns": [t["user"] for t in transcript["turns"]]})
                answers = run_transcript(transcript, serpapi_key, anthropic_key, recorder=recorder)
                recorder.save(path, secrets=(serpapi_key, anthropic_key), allow_empty=True)
                searches = f"{len(recorder.requests)} recorded to {path.relative_to(ROOT)}"
            else:
                replay = SearchReplay.from_file(path)
                answers = run_transcript(transcript, anthropic_key=anthropic_key, replay=replay)
                recorded = len(replay.fixture["requests"])
                searches = f"{replay.position} of {recorded} replayed from {path.relative_to(ROOT)}"
        # Report the expected failures and go on with the other transcripts
        except (SearchError, anthropic.APIError, OSError, ValueError) as error:
            failures.append(transcript["id"])
            print(f"FAILED {transcript['id']}: {type(error).__name__}: {error}")
            continue
        report = write_report(run_dir, transcript, answers, args.mode, searches)
        print(f"ok     {transcript['id']}: {searches}. Report: {report.name}")

    print(f"\n{len(transcripts) - len(failures)} of {len(transcripts)} transcripts ran. Reports in {run_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
