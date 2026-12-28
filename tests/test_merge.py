"""Merging the results of several sources. The cases marked as real come from live results."""
import json
import random

import pytest

from scripts.sources import Paper, merge_papers
from scripts.sources.merge import normalize_title


def paper(title="Soil carbon in tropical forests", source="openalex", **fields):
    return Paper(**{"title": title, "source": source, "year": 2021, "authors": ("Ana Lima",), **fields})


def merged_count(*papers):
    """Merge papers from different sources, in both orders, and return how many are left."""
    [count] = {len(merge_papers([[item] for item in order])) for order in (papers, papers[::-1])}
    return count


# Duplicates collapsed

def test_the_same_doi_is_one_paper_whatever_the_title_and_year():
    [merged] = merge_papers([
        [paper("Soil carbon", doi="10.1000/ABC", year=2021)],
        [paper("Soil carbon: a study", source="pubmed", doi="https://doi.org/10.1000/abc", year=2022)],
    ])
    assert merged.sources == ("openalex", "pubmed")


@pytest.mark.parametrize("title", [
    "SOIL CARBON IN TROPICAL FORESTS", "Soil carbon in tropical forests.", "Soil  carbon in <i>tropical</i> forests",
    "Soil-carbon in “tropical” forests", "Sóil carbon in tropical forests",
])
def test_the_same_title_and_year_is_one_paper(title):
    assert merged_count(paper(), paper(title, source="arxiv")) == 1
    assert merged_count(paper(doi="10.1/a"), paper(title, source="arxiv")) == 1


@pytest.mark.parametrize("authors", [("A Lima",), ("Lima Ana", "Bo Chen"), ("A. LIMÁ",), ()])
def test_the_authors_can_be_written_in_other_ways(authors):
    assert merged_count(paper(), paper(source="google_scholar", authors=authors)) == 1


def test_an_arxiv_link_is_the_same_as_its_doi():
    assert merged_count(
        paper("How powerful are GNNs?", source="arxiv", url="https://arxiv.org/abs/1810.00826v3", year=2018),
        paper("Other title", source="semantic_scholar", doi="10.48550/arXiv.1810.00826", year=2019)) == 1


def test_a_preprint_and_its_published_version_are_one_paper():
    """Real: a preprint from 2021 and its journal version from 2023."""
    title = "Graph Neural Networks for Natural Language Processing: A Survey"
    preprint = paper(title, source="arxiv", authors=("Lingfei Wu",), year=2021, url="https://arxiv.org/abs/2106.06090v2")
    published = paper(title, authors=("Lingfei Wu", "Yu Chen"), year=2023, doi="10.1561/2200000096",
                      url="https://doi.org/10.1561/2200000096")
    assert merged_count(preprint, published) == 1
    merged = merge_papers([[preprint], [published]])[0]
    assert (merged.paper.year, merged.paper.doi) == (2023, "10.1561/2200000096")
    assert merged.paper.url == "https://doi.org/10.1561/2200000096"


def test_two_preprint_servers_with_the_same_work():
    """Real: the same work in medRxiv and Research Square."""
    title = "High coverage COVID-19 mRNA vaccination rapidly controls SARS-CoV-2 transmission"
    assert merged_count(paper(title, doi="10.1101/2021.04.08.21255108"),
                        paper(title, doi="10.21203/rs.3.rs-355257/v1")) == 1


def test_a_third_result_can_connect_two_others():
    """arXiv gives the DOI of the journal, which connects the DOI of the preprint to it."""
    assert merged_count(
        paper("First title", doi="10.48550/arxiv.2101.00001", year=2020),
        paper("Final title", source="pubmed", doi="10.1000/x", year=2022),
        paper("First title", source="arxiv", doi="10.1000/x", url="https://arxiv.org/abs/2101.00001v2", year=2020)) == 1


def test_a_missing_year_needs_a_common_author():
    assert merged_count(paper(), paper(year=None)) == 1
    assert merged_count(paper(), paper(year=None, authors=("Bo Chen",))) == 2
    assert merged_count(paper(), paper(year=None, authors=())) == 2


# Distinct papers kept

@pytest.mark.parametrize("other", [
    {"title": "Soil carbon in temperate forests"},
    {"year": 2022},
    {"authors": ("Bo Chen",)},
    {"title": "Soil carbon in tropical forests: a reply"},
])
def test_distinct_papers_are_kept(other):
    assert merged_count(paper(), paper(**other)) == 2


def test_two_published_dois_are_two_papers():
    """Real: two publications in the BMJ, with the same title, year and authors."""
    title = "Effectiveness of public health measures in reducing the incidence of covid-19"
    first = paper(title, doi="10.1136/bmj-2021-068302")
    second = paper(title, doi="10.1136/bmj.n2997")
    assert merged_count(first, second) == 2
    # A result without a DOI joins one of them, and does not connect the two
    assert merged_count(first, second, paper(title, source="google_scholar")) == 2


def test_journal_dois_with_the_prefix_of_biorxiv_are_not_preprints():
    assert merged_count(paper(doi="10.1101/gr.275744.121"), paper(doi="10.1101/gad.348000.121")) == 2


@pytest.mark.parametrize("other", [
    {"authors": ("Bo Chen",), "year": 2022}, {"authors": (), "year": 2022}, {"year": 2025},
])
def test_a_preprint_needs_a_common_author_and_a_near_year(other):
    preprint = paper(source="arxiv", url="https://arxiv.org/abs/2101.00001v1")
    assert merged_count(preprint, paper(doi="10.1000/x", **other)) == 2


def test_titles_without_letters_are_never_the_same():
    assert merged_count(paper("???"), paper("!!!")) == 2


@pytest.mark.parametrize("a, b, same", [
    ("COVID-19: a <i>review</i>", "Covid 19 – A Review", True), ("CO<sub>2</sub> &amp; soil", "CO₂ & soil", True),
    ("if x < 3 and y > 2", "if x  2", False), ("土壤碳", "土壤氮", False), ("किताब", "कुताब", False),
])
def test_normalize_title(a, b, same):
    assert (normalize_title(a) == normalize_title(b)) is same


# The merged paper

def test_each_result_lists_the_sources_that_returned_it():
    results = merge_papers([
        [paper(doi="10.1/a"), paper("Only here", doi="10.1/b")],
        [paper(source="pubmed", doi="10.1/a"), paper(source="pubmed", doi="10.1/a")],
        [paper(source="arxiv")],
    ])
    assert [merged.sources for merged in results] == [("openalex", "pubmed", "arxiv"), ("openalex",)]
    data = results[0].to_dict()
    assert data["sources"] == ["openalex", "pubmed", "arxiv"]
    assert "source" not in data
    json.dumps(data)


def test_the_best_value_of_each_field_is_used():
    [merged] = merge_papers([
        [paper(source="google_scholar", authors=("A Lima", "B Chen"), abstract="We measure …", url="https://x.org")],
        [paper(source="arxiv", doi="10.1/a", year=2020, authors=("Ana Lima", "Bo Chen"),
               url="https://arxiv.org/abs/2001.00001v1", abstract="We measure soil carbon in forests.")],
        [paper(source="pubmed", doi="10.1/a", year=2021, authors=("Ana Lima",), url="https://pubmed.example/1")],
    ])
    best = merged.paper
    assert (best.doi, best.year, best.url, best.source) == ("10.1/a", 2021, "https://pubmed.example/1", "pubmed")
    assert best.authors == ("Ana Lima", "Bo Chen")
    assert best.abstract == "We measure soil carbon in forests."


def test_missing_values_come_from_the_other_sources():
    [merged] = merge_papers([[paper(doi="10.1/a", year=None, url=None, authors=())],
                             [paper(source="pubmed", doi="10.1/a", url="https://pubmed.example/1")]])
    assert (merged.paper.year, merged.paper.url, merged.paper.authors) == (
        2021, "https://pubmed.example/1", ("Ana Lima",))
    assert merged.paper.abstract is None


def test_the_lists_take_turns_and_a_repeated_paper_takes_its_best_position():
    def titles(*names, source):
        return [paper(name, source=source) for name in names]

    results = merge_papers([titles("A", "B", "C", source="openalex"), titles("D", "C", source="pubmed"), []])
    assert [merged.paper.title for merged in results] == ["A", "D", "B", "C"]
    assert results[3].sources == ("pubmed", "openalex")


@pytest.mark.parametrize("results", [[], [[]], [[], []]])
def test_no_results(results):
    assert merge_papers(results) == []


def test_nothing_is_lost_or_invented():
    choose = random.Random(0).choice
    results = [[paper(choose("ABCDEF"), source=source, year=choose([2020, 2021, None]), authors=(choose(["Ana", "Bo"]),),
                      doi=choose([None, "10.1/a", "10.1/b", "10.48550/arxiv.1", "10.48550/arxiv.2"]))
                for _ in range(40)] for source in ("openalex", "pubmed", "arxiv")]
    merged = merge_papers(results)
    found = [id(item) for group in merged for item in group.found]
    assert sorted(found) == sorted(id(item) for items in results for item in items)
    dois = [{item.doi for item in group.found if item.doi} for group in merged]
    assert sum(map(len, dois)) == len(set().union(*dois))  # no DOI is in two results
