"""The shared contract test that every SearchSource adapter must pass.

To test an adapter, subclass SearchSourceContract in tests/test_<name>_source.py, set `source_name` to the name it is
registered under, and define three fixtures:

    source         -- the adapter, with a backend that returns at least 3 papers for `query`
    empty_source   -- the adapter, with a backend that returns no papers
    failing_source -- the adapter, with a backend that fails (for example, a mocked HTTP 500)

Real adapters mock their HTTP calls with responses recorded from the provider (tests/fixtures/<name>): the tests never
reach the network. tests/test_contract_coverage.py fails when a registered source has no contract test.
"""
from datetime import datetime

import pytest

from scripts.errors import SearchError
from scripts.sources import Paper, SearchSource


class SearchSourceContract:
    source_name: str
    query = "graph neural networks"

    def test_is_a_search_source(self, source):
        assert isinstance(source, SearchSource)
        assert source.name == self.source_name
        assert source.label.strip() and source.good_for.strip()  # the agent and the users read them

    def test_returns_papers(self, source):
        papers = source.search(self.query, 3)
        assert isinstance(papers, list)
        assert papers, "the source fixture must return papers for the contract query"
        assert all(isinstance(paper, Paper) for paper in papers)

    @pytest.mark.parametrize("limit", [1, 2, 3])
    def test_respects_the_limit(self, source, limit):
        assert len(source.search(self.query, limit)) == limit

    def test_papers_carry_the_source_name_and_retrieval_time(self, source):
        for paper in source.search(self.query, 3):
            assert paper.source == source.name
            assert paper.retrieved_at.tzinfo is not None
            assert paper.retrieved_at <= datetime.now().astimezone()

    def test_papers_follow_the_schema(self, source):
        for paper in source.search(self.query, 3):
            assert paper.title.strip()
            assert isinstance(paper.authors, tuple)
            assert all(isinstance(name, str) and name for name in paper.authors)
            assert paper.year is None or isinstance(paper.year, int)
            assert paper.doi is None or (paper.doi.startswith("10.") and paper.doi == paper.doi.lower())
            assert isinstance(paper.to_dict()["retrieved_at"], str)

    @pytest.mark.parametrize("field", ["authors", "year", "abstract", "url"])
    def test_keeps_the_main_fields(self, source, field):
        """A field that is empty in every paper means that the adapter no longer finds it in the response."""
        assert any(getattr(paper, field) for paper in source.search(self.query, 3))

    def test_accepts_the_years(self, source):
        assert isinstance(source.search(self.query, 3, year_from=2000, year_to=2030), list)

    def test_no_match_is_an_empty_list(self, empty_source):
        assert empty_source.search(self.query, 5) == []

    @pytest.mark.parametrize("query", ["", "   "])
    def test_rejects_a_blank_query(self, source, query):
        with pytest.raises(ValueError):
            source.search(query, 5)

    @pytest.mark.parametrize("limit", [0, -1])
    def test_rejects_a_limit_below_one(self, source, limit):
        with pytest.raises(ValueError):
            source.search(self.query, limit)

    def test_failures_raise_a_search_error(self, failing_source):
        with pytest.raises(SearchError):
            failing_source.search(self.query, 5)
