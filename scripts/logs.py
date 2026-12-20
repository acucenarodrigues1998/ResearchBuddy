import json
import logging
import re
from contextvars import ContextVar

REDACTED = "***"

# Keys in use by the current session. A context variable does not mix or retain visitors' keys.
_secrets = ContextVar("secrets", default=())

# Safety net for code that runs outside the session's context
_KEY_PATTERNS = [
    (re.compile(r"(api_key=)[^&\s\"']+"), rf"\1{REDACTED}"),
    (re.compile(r"sk-ant-[\w-]+"), REDACTED),
    (re.compile(r"\b[0-9a-f]{64}\b"), REDACTED),  # SerpAPI key format
]
_STANDARD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


def set_secrets(*secrets):
    """Set the exact values to hide from the logs of the current session."""
    _secrets.set(tuple(secret for secret in secrets if secret))


def redact(text):
    for secret in _secrets.get():
        text = text.replace(secret, REDACTED)
    for pattern, replacement in _KEY_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class JsonFormatter(logging.Formatter):
    """Write each record as one JSON line, without API keys (tracebacks included)."""

    def format(self, record):
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update((key, value) for key, value in vars(record).items() if key not in _STANDARD_FIELDS)
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            entry["stack"] = record.stack_info
        return json.dumps({
            key: value if value is None or isinstance(value, (bool, int, float)) else redact(str(value))
            for key, value in entry.items()
        }, ensure_ascii=False)


def setup_logging():
    """Send all logs to stderr as redacted JSON. Safe to call on every Streamlit rerun."""
    root = logging.getLogger()
    if any(isinstance(handler.formatter, JsonFormatter) for handler in root.handlers):
        return
    # Libraries may have added a plain handler (ANTHROPIC_LOG does): it would not redact
    for handler in root.handlers[:]:
        if type(handler) is logging.StreamHandler:
            root.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    # With this level, the agent's verbose output goes through the log instead of print()
    logging.getLogger("workflows.verbose").setLevel(logging.INFO)
