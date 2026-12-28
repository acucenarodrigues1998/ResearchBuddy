from datetime import date
from unittest.mock import MagicMock

from llama_index.core.llms import MockLLM

from scripts import prompts, utils
from scripts.main_theme_extractor_tool import ThemeExtractorTool

# One entry per prompt version. When the prompt changes, this test fails: bump PROMPT_VERSION in
# scripts/prompts.py and add the new version with the hash that the failure shows. Never change an old entry.
KNOWN_HASHES = {
    "1": "ce2f9c91e8cf198f",
    "2": "3c11f7afb99b1ba9",
    "3": "dc7155d39ea3efee",
}


def test_the_prompt_version_matches_the_prompt():
    current = prompts.prompt_hash()
    assert prompts.PROMPT_VERSION in KNOWN_HASHES, (
        f"Add version {prompts.PROMPT_VERSION!r} with hash {current!r} to KNOWN_HASHES")
    assert current == KNOWN_HASHES[prompts.PROMPT_VERSION], (
        f"The prompt changed: bump PROMPT_VERSION and add the new version with hash {current!r} to KNOWN_HASHES")


def test_every_part_of_the_prompt_changes_the_hash(monkeypatch):
    original = prompts.prompt_hash()
    parts = prompts.prompt_parts()

    def changed(key, value):
        monkeypatch.setattr(prompts, "prompt_parts", lambda: {**parts, key: value})
        return prompts.prompt_hash()

    assert changed("agent_system_prompt", parts["agent_system_prompt"] + " ") != original
    assert changed("theme_extractor_prompt", parts["theme_extractor_prompt"].replace("useful", "helpful")) != original
    assert changed("react_system_header", parts["react_system_header"] + "\n") != original
    tools = [dict(tool) for tool in parts["tools"]]
    tools[0]["description"] += " Prefer reviews."
    assert changed("tools", tools) != original


def test_the_agent_uses_the_versioned_prompt(monkeypatch):
    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: MockLLM())
    expected = prompts.AGENT_SYSTEM_PROMPT + prompts.DATE_LINE.format(date=date.today().isoformat())
    assert utils.create_agent([]).system_prompt == expected


def test_the_theme_extractor_uses_the_versioned_prompt():
    llm = MagicMock()
    llm.complete.return_value.text = " theme "
    assert ThemeExtractorTool(llm).extract_theme("What limits LLMs?") == "theme"
    assert llm.complete.call_args.args[0] == prompts.THEME_EXTRACTOR_PROMPT.format(query="What limits LLMs?")
