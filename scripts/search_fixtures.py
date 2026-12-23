"""Save Google Scholar searches to fixture files and read them back, so that agent runs can be replayed.

The format of the fixture files is described in golden_set/README.md.
"""
import json
import logging
from datetime import date
from pathlib import Path

from scripts.errors import SearchError

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
PROVIDER = "serpapi/google_scholar"
GOLDEN_SET_DIR = Path(__file__).resolve().parent.parent / "golden_set"
GOLDEN_SET_FILE = GOLDEN_SET_DIR / "questions.json"
# Only what is needed to replay a search: the API key is never among them
KEPT_PARAMS = ("engine", "q", "as_ylo", "as_yhi", "start")
KEPT_RESPONSE_KEYS = ("organic_results", "serpapi_pagination")
# What the recording was made from: one golden-set question, or the user turns of a transcript
HEADER_KEYS = ("id", "question", "turns")


class ReplayError(SearchError):
    """Replay mode has no saved result for a search. It never falls back to the live API."""


def load_golden_set(path=GOLDEN_SET_FILE):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_case(case_id, path=GOLDEN_SET_FILE):
    for case in load_golden_set(path):
        if case["id"] == case_id:
            return case
    raise KeyError(f"The golden set has no case with id {case_id!r}")


def fixture_path(case):
    return GOLDEN_SET_DIR / case["fixture"]


class SearchRecorder:
    """Collect the live searches of one run, in order, and save them as a fixture."""

    def __init__(self, case):
        """case: a golden-set case, or {"id": ..., "turns": [user messages]} for a transcript."""
        self.case = case
        self.requests = []

    def add(self, params, response):
        self.requests.append({
            "params": {key: params[key] for key in KEPT_PARAMS if key in params},
            "response": {key: response[key] for key in KEPT_RESPONSE_KEYS if key in response},
        })

    def save(self, path=None, secrets=(), allow_empty=False):
        """
        Write the fixture. Refuses to write a file that would contain an API key.

        allow_empty: save a run that made no searches. A transcript can be answered from memory alone.
        """
        if not self.requests and not allow_empty:
            raise ValueError("The run made no searches, so there is nothing to save")
        fixture = {
            "format_version": FORMAT_VERSION,
            **{key: self.case[key] for key in HEADER_KEYS if key in self.case},
            "provider": PROVIDER,
            "recorded_at": date.today().isoformat(),
            "requests": self.requests,
        }
        text = json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"
        if "api_key" in text or any(secret and secret in text for secret in secrets):
            raise ValueError("The fixture would contain an API key, so it was not saved")
        path = Path(path or fixture_path(self.case))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class SearchReplay:
    """Serve the saved searches of a fixture, in the order they were recorded."""

    def __init__(self, fixture):
        if fixture.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported fixture format: {fixture.get('format_version')!r}")
        self.fixture = fixture
        self.position = 0

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def next_response(self, params):
        recorded = self.fixture["requests"]
        if self.position >= len(recorded):
            raise ReplayError(f"The fixture has only {len(recorded)} recorded searches")
        entry = recorded[self.position]
        self.position += 1
        # The model writes the query and the years, so they can change between runs: the recorded results are used anyway
        for key, label in (("q", "query"), ("as_ylo", "first year"), ("as_yhi", "last year")):
            if entry["params"].get(key) != params.get(key):
                logger.info("Replayed search %d: the %s differs from the recorded one", self.position, label)
        return entry["response"]
