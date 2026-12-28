"""The shared contract test that every SearchSource adapter must pass.

To test an adapter, subclass SearchSourceContract in a test_*.py file and define three fixtures:

    source         -- the adapter, with a backend that returns at least 3 papers for `query`
    empty_source   -- the adapter, with a backend that returns no papers
    failing_source -- the adapter, with a backend that fails (for example, a mocked HTTP 500)

Real adapters mock their HTTP calls: the tests never reach the network.
"""
from datetime import datetime

import pytest

from scripts.errors import SearchError
from scripts.sources import Paper, SearchSource


class SearchSourceContract:
    query = "graph neural networks"

    def test_is_a_search_source(self, source):
        assert isinstance(source, SearchSource)
        assert isinstance(source.name, str)
        assert source.name.strip() == source.name != ""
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
