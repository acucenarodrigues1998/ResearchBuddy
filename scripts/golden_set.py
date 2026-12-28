"""Record or replay a golden-set question with the full agent.

    python -m scripts.golden_set record cancer_nodules_ct   # live searches, saves the fixture
    python -m scripts.golden_set replay cancer_nodules_ct   # searches read from the fixture, no SerpApi calls

Both modes call the Claude model, so they need ANTHROPIC_API_KEY and LLM_MODEL. Only record needs SERPAPI_API_KEY.
Each run writes a JSON run record to transcript_runs/. Compare two with `python -m scripts.run_records diff`.
"""
import argparse
import os
from datetime import date

from scripts import run_records
from scripts.logs import set_secrets, setup_logging
from scripts.search_fixtures import SearchRecorder, SearchReplay, fixture_path, get_case
from scripts.sources.google_scholar import GoogleScholarSource
from scripts.utils import create_agent, create_memory, get_tools_list, run_agent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["record", "replay"])
    parser.add_argument("case_id", help="id of the question in golden_set/questions.json")
    args = parser.parse_args(argv)

    setup_logging()
    case = get_case(args.case_id)
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    replay = recorder = serpapi_key = None
    if args.mode == "record":
        serpapi_key = os.environ.get("SERPAPI_API_KEY")
        if not serpapi_key:
            parser.error("record needs SERPAPI_API_KEY")
        recorder = SearchRecorder(case)
    else:
        replay = SearchReplay.from_file(fixture_path(case))
    set_secrets(anthropic_key, serpapi_key)

    search_log = []
    prompt_date = date.today().isoformat()
    source = GoogleScholarSource(serpapi_key, replay=replay, recorder=recorder, search_log=search_log)
    tools = get_tools_list([source], anthropic_key)
    agent = create_agent(tools, anthropic_key)
    with run_records.capture_model_calls() as calls:
        response = run_agent(agent, case["question"], create_memory())

    print(f"Question: {case['question']}\n")
    print(f"{response}\n")
    if recorder is not None:
        path = recorder.save(secrets=(serpapi_key, anthropic_key))
        print(f"Saved {len(recorder.requests)} search(es) to {path}")
    else:
        print(f"Replayed {replay.position} search(es) from {fixture_path(case)}, no SerpApi calls")

    run_dir = run_records.new_run_dir(f"golden-{args.mode}")
    record = run_records.write_record(run_dir / f"{case['id']}.json", run_records.build_record(
        run_id=run_dir.name, set_name="golden", case_id=case["id"], mode=args.mode, fixture=fixture_path(case),
        users=[case["question"]], outputs=[str(response)], searches=[{**s, "turn": 1} for s in search_log],
        calls=calls, prompt_date=prompt_date,
    ))
    print(f"Run record: {record}")
    return response


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    main()
