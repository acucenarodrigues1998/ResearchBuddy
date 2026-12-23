"""Record or replay a golden-set question with the full agent.

    python -m scripts.golden_set record cancer_nodules_ct   # live searches, saves the fixture
    python -m scripts.golden_set replay cancer_nodules_ct   # searches read from the fixture, no SerpApi calls

Both modes call the Claude model, so they need ANTHROPIC_API_KEY and LLM_MODEL. Only record needs SERPAPI_API_KEY.
"""
import argparse
import os

from scripts.logs import set_secrets, setup_logging
from scripts.search_fixtures import SearchRecorder, SearchReplay, fixture_path, get_case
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

    tools = get_tools_list(serpapi_key, anthropic_key, replay=replay, recorder=recorder)
    agent = create_agent(tools, anthropic_key)
    response = run_agent(agent, case["question"], create_memory())

    print(f"Question: {case['question']}\n")
    print(f"{response}\n")
    if recorder is not None:
        path = recorder.save(secrets=(serpapi_key, anthropic_key))
        print(f"Saved {len(recorder.requests)} search(es) to {path}")
    else:
        print(f"Replayed {replay.position} search(es) from {fixture_path(case)}, no SerpApi calls")
    return response


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    main()
