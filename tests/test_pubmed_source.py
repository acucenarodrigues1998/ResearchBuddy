"""The PubMed adapter, against responses recorded from the live E-utilities (tests/fixtures/pubmed)."""
import json
import logging
import traceback
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from scripts.errors import SearchAuthError, SearchError, SearchNetworkError, SearchRateLimitError, user_message
from scripts.sources import pubmed, registry
from tests.source_contract import SearchSourceContract

FIXTURES = Path(__file__).parent / "fixtures" / "pubmed"
UNAVAILABLE = ("PubMed is not returning results right now. Use anot"
               "her search source, or try again in a few minutes.")
API_KEY = "secret-ncbi-key"


def reply(content=b"", status=200):
    """A real Response, so that decoding and its errors are the real ones."""
    response = requests.Response()
    response.status_code = status
    response._content = content
    return response


def recorded(name, status=200):
    return reply((FIXTURES / name).read_bytes(), status)


def found(*ids):
    return reply(json.dumps({"esearchresult": {"count": str(len(ids)), "idlist": list(ids)}}).encode())


def article(content, pmid="1"):
    return reply(f"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>{pmid}</PMID>
        <Article>{content}</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>""".encode())


def answer(post, search, fetch):
    """Answer each step with its own response."""
    post.side_effect = lambda url, **kwargs: {pubmed.SEARCH_URL: search, pubmed.FETCH_URL: fetch}[url]


@pytest.fixture
def post(monkeypatch, clock):
    mock = MagicMock()
    monkeypatch.setattr(requests, "post", mock)
    return mock


@pytest.fixture
def source():
    return pubmed.PubMedSource()


class TestPubMedContract(SearchSourceContract):
    source_name = "pubmed"

    @pytest.fixture
    def source(self, post):
        answer(post, recorded("search.json"), recorded("fetch.xml"))
        return pubmed.PubMedSource()

    @pytest.fixture
    def empty_source(self, post):
        answer(post, recorded("search_empty.json"), None)
        return pubmed.PubMedSource()

    @pytest.fixture
    def failing_source(self, post):
        post.return_value = reply(status=500)
        return pubmed.PubMedSource()


# The two steps

def test_the_ids_of_the_search_are_fetched(post, source):
    answer(post, recorded("search.json"), recorded("fetch.xml"))
    papers = source.search("graph neural networks", 1000)
    search, fetch = post.call_args_list
    assert search.args == (pubmed.SEARCH_URL,)
    assert search.kwargs["data"] == {"db": "pubmed", "term": "graph neural networks", "retmax": 100,
                                     "retmode": "json", "sort": "relevance"}
    assert fetch.args == (pubmed.FETCH_URL,)
    assert fetch.kwargs["data"] == {"db": "pubmed", "id": "40959983,39793218,42567948", "retmode": "xml"}
    assert [paper.url for paper in papers] == [
        f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" for pmid in ("40959983", "39793218", "42567948")]


def test_papers_keep_the_order_of_the_search(post, source):
    answer(post, found("29763062", "12205814"), recorded("fetch_varied.xml"))
    assert [paper.url.split("/")[-2] for paper in source.search("q", 5)] == ["29763062", "12205814"]


def test_no_match_sends_only_the_search(post, source):
    answer(post, recorded("search_empty.json"), None)
    assert source.search("q", 5) == []
    assert post.call_count == 1


def test_a_missing_record_does_not_lose_the_others(post, source):
    answer(post, found("999", "40959983"), recorded("fetch.xml"))
    assert len(source.search("q", 5)) == 1


# Mapping

def test_recorded_papers_are_normalized(post, source):
    answer(post, recorded("search.json"), recorded("fetch.xml"))
    paper = source.search("graph neural networks", 3)[0]
    assert paper.title == "Graph Neural Networks in Modern AI-Aided Drug Discovery"
    assert paper.authors[:2] == ("Odin Zhang", "Haitao Lin")
    assert (paper.year, paper.doi, paper.source) == (2025, "10.1021/acs.chemrev.5c00461", "pubmed")
    assert paper.abstract.startswith("Graph neural networks (GNNs), as topology/structure-aware models")


def test_recorded_records_of_other_kinds(post, source):
    ids = ("27421902", "12205814", "20301295", "29763062")
    answer(post, found(*ids), recorded("fetch_varied.xml"))
    structured, translated, book, chapter = source.search("q", 5)
    assert structured.abstract.startswith("BACKGROUND: Adding a long-acting β2-agonist (LABA)")
    assert "METHODS: " in structured.abstract
    assert structured.authors[-1] == "Respiratory Effectiveness Group"
    assert translated.title == "Inhaled corticosteroids in asthma in infants and young children"
    assert (book.title, book.authors) == ("GeneReviews®", ())  # it has only editors
    assert (chapter.title, chapter.year) == ("Diabetic Foot Ulceration and Complications", 2026)
    assert chapter.authors[0] == "Upendram Srinivas-Shankar"


@pytest.mark.parametrize("xml, title", [
    ("<ArticleTitle>CO<sub>2</sub> and <i>E. coli</i>.</ArticleTitle>", "CO2 and E. coli"),
    ("<ArticleTitle>[<sup>18</sup>F]FDG uptake [review].</ArticleTitle>", "[18F]FDG uptake [review]"),
    ("<ArticleTitle>[Not Available].</ArticleTitle><VernacularTitle>Le titre.</VernacularTitle>", "Le titre"),
    ("<ArticleTitle/><VernacularTitle>Le titre.</VernacularTitle>", "Le titre"),
])
def test_titles(post, source, xml, title):
    answer(post, found("1"), article(xml))
    assert source.search("q", 5)[0].title == title


@pytest.mark.parametrize("xml, year", [
    ("<PubDate><Year>2024</Year></PubDate>", 2024),
    ("<PubDate><MedlineDate>1998 Dec-1999 Jan</MedlineDate></PubDate>", 1998),
    ("<PubDate><MedlineDate>Winter</MedlineDate></PubDate>", 2020),
])
def test_years(post, source, xml, year):
    answer(post, found("1"), article(f"<Journal><JournalIssue>{xml}</JournalIssue></Journal>"
                                     "<ArticleTitle>Paper</ArticleTitle><ArticleDate><Year>2020</Year></ArticleDate>"))
    assert source.search("q", 5)[0].year == year


def test_missing_fields_become_empty(post, source):
    answer(post, found("1"), article("<ArticleTitle>Paper</ArticleTitle>"))
    [paper] = source.search("q", 5)
    assert (paper.title, paper.authors, paper.year, paper.abstract, paper.doi) == ("Paper", (), None, None, None)


def test_the_doi_of_a_reference_is_not_the_doi_of_the_paper(post, source):
    answer(post, found("1"), reply(b"""<PubmedArticleSet><PubmedArticle>
        <MedlineCitation><PMID>1</PMID><Article><ArticleTitle>Paper</ArticleTitle></Article></MedlineCitation>
        <PubmedData><ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.1/other</ArticleId>
        </ArticleIdList></Reference></ReferenceList></PubmedData></PubmedArticle></PubmedArticleSet>"""))
    assert source.search("q", 5)[0].doi is None


# Query

@pytest.mark.parametrize("query, expected", [
    ("What helps with asthma?", "What helps with asthma"),
    ("asthma in children or adults", "asthma in children adults"),
    ("scurvy AND NOT rickets", "scurvy rickets"),
    ('"vitamin D and calcium" covid-19', '"vitamin D and calcium" covid-19'),
    ("cancer[ti] thera*", "cancer ti thera"),
    ('unclosed "quote', "unclosed quote"),
    ('?! " " or', ""),
])
def test_build_query(query, expected):
    assert pubmed.build_query(query) == expected


def test_a_query_without_terms_sends_no_request(post, source):
    assert source.search("?!", 5) == []
    assert not post.called


# Settings

@pytest.mark.parametrize("config, sent", [
    ({}, {}),
    ({"NCBI_API_KEY": "  ", "NCBI_EMAIL": " "}, {}),
    ({"NCBI_API_KEY": f" {API_KEY} "}, {"api_key": API_KEY}),
    ({"NCBI_EMAIL": "team@example.org"}, {"tool": "ResearchBuddy", "email": "team@example.org"}),
])
def test_the_key_and_the_email_are_sent_only_when_they_are_set(post, config, sent):
    answer(post, recorded("search.json"), recorded("fetch.xml"))
    [source] = registry.from_config({"SEARCH_SOURCES": "pubmed", **config})
    assert source.search("asthma", 3)
    assert post.call_count == 2
    for call in post.call_args_list:
        assert {k: v for k, v in call.kwargs["data"].items() if k in {"api_key", "tool", "email"}} == sent


def test_the_source_needs_no_settings():
    assert pubmed.from_config({}).api_key is None


def test_the_dates_of_the_search(post, source):
    answer(post, recorded("search_empty.json"), None)
    source.search("soil", 5, year_from=2018, year_to=2020)
    source.search("soil", 5)
    with_years, without_years = [call.kwargs["data"] for call in post.call_args_list]
    assert (with_years["datetype"], with_years["mindate"], with_years["maxdate"]) == ("pdat", 2018, 2020)
    assert "datetype" not in without_years


def test_a_rejected_key_is_reported_without_retries_or_leaks(post, caplog):
    caplog.set_level(logging.DEBUG)
    post.return_value = reply((FIXTURES / "invalid_key.json").read_bytes().replace(b"invalid-key", API_KEY.encode()),
                              400)
    with pytest.raises(SearchAuthError) as raised:
        pubmed.PubMedSource(API_KEY).search("asthma", 3)
    assert post.call_count == 1
    assert user_message(raised.value) == pubmed.AUTH_MESSAGE
    assert API_KEY not in caplog.text + "".join(traceback.format_exception(raised.value))


@pytest.mark.parametrize("api_key, interval", [(None, 0.35), (API_KEY, 0.11)])
def test_requests_respect_the_rate_limit_across_sources(post, clock, api_key, interval):
    times = []
    responses = {pubmed.SEARCH_URL: recorded("search.json"), pubmed.FETCH_URL: recorded("fetch.xml")}
    post.side_effect = lambda url, **kwargs: times.append(clock.now) or responses[url]
    for query in ["asthma", "rickets"]:
        pubmed.PubMedSource(api_key).search(query, 3)
    assert times == pytest.approx([100 + interval * i for i in range(4)])


# Errors

@pytest.mark.parametrize("search", [
    reply(b""), reply(b"<html>Down</html>"), reply(b"[]"), reply(b"{}"), reply(b'{"esearchresult": {}}'),
    reply(b'{"esearchresult": {"count": "7", "idlist": []}}'),
    reply(b'{"esearchresult": {"count": "1", "idlist": ["1&db=x"]}}'), recorded("search_error.json"),
])
def test_malformed_search_responses_raise_a_search_error(post, source, search):
    answer(post, search, None)
    with pytest.raises(SearchError) as raised:
        source.search("q", 5)
    assert post.call_count == 1
    assert user_message(raised.value) == UNAVAILABLE


@pytest.mark.parametrize("fetch", [
    reply(b""), reply(b"<html>Down</html>"), reply((FIXTURES / "fetch.xml").read_bytes()[:5000]),
    recorded("fetch_missing.xml"), recorded("fetch_bad.xml"),
], ids=["empty", "html", "truncated", "no-records", "error"])
def test_malformed_records_raise_a_search_error(post, source, fetch):
    answer(post, recorded("search.json"), fetch)
    with pytest.raises(SearchError) as raised:
        source.search("q", 5)
    assert user_message(raised.value) == UNAVAILABLE


@pytest.mark.parametrize("failure, error", [
    (reply(status=429), SearchRateLimitError), (reply(status=502), SearchError),
    (requests.Timeout(), SearchNetworkError), (requests.ConnectionError(), SearchNetworkError),
], ids=["429", "502", "timeout", "connection"])
def test_transient_failures_are_retried_in_both_steps(post, source, clock, failure, error):
    post.side_effect = [failure, recorded("search.json"), failure, recorded("fetch.xml")]
    assert len(source.search("q", 3)) == 3

    clock.now += 60
    clock.sleep.reset_mock()
    post.reset_mock()
    post.side_effect = [failure] * 4
    with pytest.raises(error) as raised:
        source.search("another query", 3)
    assert post.call_count == 4
    assert [call.args[0] for call in clock.sleep.call_args_list] == [1, 2, 4]
    assert user_message(raised.value) == UNAVAILABLE


def test_a_bad_request_is_not_retried(post, source):
    post.return_value = recorded("fetch_bad.xml", 400)
    with pytest.raises(SearchError, match="HTTP 400") as raised:
        source.search("q", 3)
    assert raised.type is SearchError
    assert post.call_count == 1


def test_both_steps_share_one_time_limit(post, source, clock):
    timeouts = []

    def slow(url, timeout, **kwargs):
        timeouts.append(timeout)
        if url == pubmed.SEARCH_URL:
            clock.now += 10
            return recorded("search.json")
        clock.now += timeout
        raise requests.Timeout

    post.side_effect = slow
    with pytest.raises(SearchNetworkError):
        source.search("q", 5)
    assert timeouts == [15, 15, 4]
    assert clock.now == 100 + 30
