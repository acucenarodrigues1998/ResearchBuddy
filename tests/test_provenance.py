"""Every reference in an answer shows its source, even when the model forgets it."""
import json

import pytest
from llama_index.core.llms import MockLLM

from scripts import utils
from scripts.provenance import add_missing_sources
from scripts.sources import Paper
from scripts.sources.fake import FakeSource

SOIL = {"title": "Soil carbon in tropical forests", "url": "https://doi.org/10.1/soil", "doi": "10.1/soil",
        "sources": ["OpenAlex", "PubMed"]}
REEF = {"title": "Coral reef bleaching events", "url": "https://arxiv.org/abs/2101.00001v1", "doi": None,
        "sources": ["arXiv"]}


@pytest.mark.parametrize("answer", [
    "1. Soil carbon in tropical forests. https://doi.org/10.1/soil. Source: OpenAlex, PubMed",
    "- **Soil carbon in tropical forests**\n  - Link: https://doi.org/10.1/soil\n  - Source: PubMed",
    "**Soil carbon in tropical forests**\nhttps://doi.org/10.1/soil\nSource: OpenAlex",
    "| Soil carbon in tropical forests | [link](https://doi.org/10.1/soil) | OpenAlex |",
    "Soil carbon in tropical forests grows.\n\n1. Soil carbon in tropical forests (OpenAlex)",
    "No paper is cited here.",
    "See https://doi.org/10.1/soil-other and https://doi.org/10.1/soil.2",
])
def test_answers_that_show_the_source_do_not_change(answer):
    assert add_missing_sources(answer, [SOIL, REEF]) == answer


@pytest.mark.parametrize("answer, expected", [
    ("1. Soil study. [Link](https://doi.org/10.1/soil).",
     "1. Soil study. [Link](https://doi.org/10.1/soil). (Source: OpenAlex, PubMed)"),
    ("- *Soil Carbon in Tropical Forests*, Lima (2021)",
     "- *Soil Carbon in Tropical Forests*, Lima (2021) (Source: OpenAlex, PubMed)"),
    ("| Soil | https://doi.org/10.1/soil |", "| Soil | https://doi.org/10.1/soil (Source: OpenAlex, PubMed) |"),
    # A link to arxiv.org is not the name of the source
    ("1. Bleaching: https://arxiv.org/abs/2101.00001v1", "1. Bleaching: https://arxiv.org/abs/2101.00001v1 (Source: arXiv)"),
    # The wrong source
    ("1. Soil: https://doi.org/10.1/soil. Source: arXiv",
     "1. Soil: https://doi.org/10.1/soil. Source: arXiv (Source: OpenAlex, PubMed)"),
])
def test_a_missing_source_is_added(answer, expected):
    assert add_missing_sources(answer, [SOIL, REEF]) == expected


def test_the_source_of_a_neighbour_does_not_count():
    answer = ("1. Soil: https://doi.org/10.1/soil\n   Authors: Lima\n"
              "2. Reef: https://arxiv.org/abs/2101.00001v1\n   Source: arXiv")
    lines = add_missing_sources(answer, [SOIL, REEF]).split("\n")
    assert lines[0].endswith("(Source: OpenAlex, PubMed)")
    assert lines[1:] == answer.split("\n")[1:]


def test_the_sources_of_repeated_searches_are_joined():
    again = {**SOIL, "sources": ["Google Scholar"]}
    assert add_missing_sources("https://doi.org/10.1/soil", [SOIL, again]).endswith(
        "(Source: OpenAlex, PubMed, Google Scholar)")


def test_the_agent_shows_the_sources_also_in_a_later_question(monkeypatch):
    """The model of this test never writes the source. The second answer cites a paper without a new search."""
    title, url = "Soil carbon in tropical forests", "https://example.org/soil"
    search = f"Thought: Search.\nAction: search_papers\nAction Input: {json.dumps({'query': 'soil'})}"
    steps = iter([search, f"Thought: I can answer.\nAnswer: 1. {title}: {url}",
                  f"Thought: I can answer.\nAnswer: As before, see {url}"])
    current = []

    class ScriptedLLM(MockLLM):
        def _generate_text(self, length):
            return current[-1]

        async def astream_chat(self, messages, **kwargs):
            current.append(next(steps))
            return await super().astream_chat(messages, **kwargs)

    monkeypatch.setattr(utils, "gen_llm", lambda api_key=None: ScriptedLLM(max_tokens=200))
    source = FakeSource([Paper(title=title, url=url, source="x")], name="fake")
    memory, papers = utils.create_memory(), []
    answers = [utils.run_agent(utils.create_agent(utils.get_tools_list([source])), question, memory, papers)
               for question in ("First?", "Second?")]
    assert answers == [f"1. {title}: {url} (Source: Fake)", f"As before, see {url} (Source: Fake)"]
