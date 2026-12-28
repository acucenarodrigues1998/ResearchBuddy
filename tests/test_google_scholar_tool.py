"""The agent's tool. The SerpApi behaviour (retries, pages, errors) is tested in test_google_scholar_source.py."""
from datetime import UTC, datetime
from unittest.mock import MagicMock

from scripts.google_scholar_tool import AGENT_FIELDS, GoogleScholarToolSpec
from scripts.sources import Paper
from scripts.sources.google_scholar import GoogleScholarSource


def test_the_agent_reads_the_paper_fields_without_the_app_metadata():
    source = MagicMock(spec=GoogleScholarSource)
    source.search.return_value = [Paper(
        title="Lung nodule segmentation", authors=("A Silva",), year=2025, abstract="s", doi="10.1000/x",
        url="https://doi.org/10.1000/x", source="google_scholar", retrieved_at=datetime(2026, 1, 1, tzinfo=UTC),
    )]
    papers = GoogleScholarToolSpec(source=source).google_scholar_query("q", num_papers=3, year_from=2024)
    assert papers == [{"title": "Lung nodule segmentation", "authors": ["A Silva"], "year": 2025, "abstract": "s",
                       "doi": "10.1000/x", "url": "https://doi.org/10.1000/x"}]
    assert set(papers[0]) == set(AGENT_FIELDS)
    source.search.assert_called_once_with("q", 3, year_from=2024, year_to=None)


def test_the_tool_builds_its_source_from_the_old_arguments():
    replay, recorder, search_log = object(), object(), []
    source = GoogleScholarToolSpec("key", replay=replay, recorder=recorder, search_log=search_log).source
    assert (source.api_key, source.replay, source.recorder, source.search_log) == ("key", replay, recorder, search_log)


def test_the_tool_tells_the_agent_about_the_years():
    schema = GoogleScholarToolSpec().to_tool_list()[0].metadata.get_parameters_dict()
    assert {"year_from", "year_to"} <= set(schema["properties"])
    assert schema["required"] == ["query"]
