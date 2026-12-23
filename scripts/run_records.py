"""Run records: what exactly produced each output of a golden-set, transcript or injection-case run.

    python -m scripts.run_records diff <record A>.json <record B>.json   # the fields that differ
    python -m scripts.run_records diff A.json B.json --full              # print long values in full

The runners write one record per case next to its report, in transcript_runs/. The format is described in
transcripts/README.md.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from anthropic.resources.messages import AsyncMessages, Messages
from anthropic.types import RawMessageStartEvent

from scripts import prompts
from scripts.llm import get_model_id

RECORD_VERSION = 1
ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "transcript_runs"
PACKAGES = ("anthropic", "llama-index-core", "llama-index-llms-anthropic")
# Sent with every request but not generation settings: the conversation and the stream flag
NOT_GENERATION = {"messages", "system", "stream"}
SHORT = 120


class ModelCalls:
    """Every request sent to the Anthropic API while capturing: its settings and the model that answered."""

    def __init__(self):
        self.calls = []

    def add(self, kwargs):
        call = {"sent": {key: value for key, value in kwargs.items() if key not in NOT_GENERATION},
                "model_returned": None}
        self.calls.append(call)
        return call

    @property
    def models_returned(self):
        return sorted({call["model_returned"] for call in self.calls if call["model_returned"]})

    @property
    def generation(self):
        """The distinct settings sent, usually one: the agent and the theme extractor use the same client."""
        distinct = {json.dumps(call["sent"], sort_keys=True, default=str) for call in self.calls}
        return [json.loads(settings) for settings in sorted(distinct)]


class _StreamTap:
    """Pass the stream's events on unchanged, and note the model ID from the message_start event."""

    def __init__(self, stream, call):
        self._stream = stream
        self._call = call

    def __aiter__(self):
        return self._events()

    async def _events(self):
        async for event in self._stream:
            if isinstance(event, RawMessageStartEvent):
                self._call["model_returned"] = event.message.model
            yield event

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextmanager
def capture_model_calls():
    """
    Record the requests sent through the Anthropic SDK while the block runs.

    llama-index does not pass on the model ID that the API returns, so it is read here, from the SDK's own
    responses. The SDK's methods are restored when the block ends.
    """
    captured = ModelCalls()
    original_sync, original_async = Messages.create, AsyncMessages.create

    def sync_create(self, *args, **kwargs):
        call = captured.add(kwargs)
        response = original_sync(self, *args, **kwargs)
        call["model_returned"] = getattr(response, "model", None)
        return response

    async def async_create(self, *args, **kwargs):
        call = captured.add(kwargs)
        response = await original_async(self, *args, **kwargs)
        if kwargs.get("stream"):
            return _StreamTap(response, call)
        call["model_returned"] = getattr(response, "model", None)
        return response

    Messages.create, AsyncMessages.create = sync_create, async_create
    try:
        yield captured
    finally:
        Messages.create, AsyncMessages.create = original_sync, original_async


def new_run_dir(label, runs_dir=None):
    """Create the folder of a new run, named after the time and the label, and unique even within a second."""
    base = Path(runs_dir or RUNS_DIR) / f"{datetime.now():%Y%m%d-%H%M%S}-{label}"
    path, number = base, 1
    while path.exists():
        number += 1
        path = base.with_name(f"{base.name}-{number}")
    path.mkdir(parents=True)
    return path


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_versions():
    def git(*args):
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None

    def package_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    status = git("status", "--porcelain")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        **{name: package_version(name) for name in PACKAGES},
    }


def build_record(*, run_id, set_name, case_id, mode, fixture, users, outputs, searches, calls, prompt_date):
    """
    Return the record of one case.

    searches: the search log of the run, each entry tagged with the number of its turn (from 1).
    """
    fixture = Path(fixture)
    return {
        "record_version": RECORD_VERSION,
        "run_id": run_id,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "set": set_name,
        "case_id": case_id,
        "mode": mode,
        "model_requested": get_model_id(),
        "models_returned": calls.models_returned,
        "model_calls": len(calls.calls),
        "prompt_version": prompts.PROMPT_VERSION,
        "prompt_hash": prompts.prompt_hash(),
        "prompt_date": prompt_date,
        "generation": calls.generation,
        "fixture_path": str(fixture.relative_to(ROOT)) if fixture.is_relative_to(ROOT) else str(fixture),
        "fixture_sha256": file_sha256(fixture),
        "code": code_versions(),
        "turns": [
            {"user": user, "output": output,
             "searches": [{k: v for k, v in s.items() if k != "turn"} for s in searches if s["turn"] == number]}
            for number, (user, output) in enumerate(zip(users, outputs, strict=True), start=1)
        ],
    }


def write_record(path, record):
    Path(path).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def flatten(value, prefix=""):
    """Turn a record into {"turns.0.output": ...} pairs, one per leaf value."""
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return {prefix: value}
    flat = {}
    for key, item in items:
        flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    if not flat:
        flat[prefix] = value  # keep empty lists and dicts as values
    return flat


# Always differ between two runs, so they are listed apart
RUN_FIELDS = {"run_id", "timestamp"}
MISSING = object()  # a field that only one of the two records has


def diff(first, second):
    """Return (field, first value, second value) for every field that differs, the run's own fields apart."""
    a, b = flatten(first), flatten(second)
    return [(key, a.get(key, MISSING), b.get(key, MISSING)) for key in sorted(a.keys() | b.keys())
            if key not in RUN_FIELDS and a.get(key, MISSING) != b.get(key, MISSING)]


def _show(value, full):
    if value is MISSING:
        return "(absent)"
    text = json.dumps(value, ensure_ascii=False)
    return text if full or len(text) <= SHORT else f"{text[:SHORT]}… ({len(text)} chars)"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    diff_parser = subparsers.add_parser("diff", help="compare two records field by field")
    diff_parser.add_argument("first", type=Path)
    diff_parser.add_argument("second", type=Path)
    diff_parser.add_argument("--full", action="store_true", help="print long values in full")
    args = parser.parse_args(argv)

    first, second = (json.loads(path.read_text(encoding="utf-8")) for path in (args.first, args.second))
    differences = diff(first, second)
    same = len((flatten(first).keys() | flatten(second).keys()) - RUN_FIELDS) - len(differences)
    print(f"A: {args.first}  ({first.get('run_id')})")
    print(f"B: {args.second}  ({second.get('run_id')})")
    print(f"{same} fields are the same, {len(differences)} differ.\n")
    for key, a, b in differences:
        print(f"{key}\n  A: {_show(a, args.full)}\n  B: {_show(b, args.full)}")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
