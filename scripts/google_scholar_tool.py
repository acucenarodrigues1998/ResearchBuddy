from llama_index.core.tools.tool_spec.base import BaseToolSpec

from scripts.sources.google_scholar import GoogleScholarSource

# What the agent reads of each paper. retrieved_at and source are for the app, not for the model
AGENT_FIELDS = ("title", "authors", "year", "abstract", "doi", "url")


class GoogleScholarToolSpec(BaseToolSpec):
    """The agent's tool for the Google Scholar source. The search itself is done by GoogleScholarSource."""

    spec_functions = ["google_scholar_query"]

    def __init__(self, api_key: str | None = None, replay=None, recorder=None, search_log=None,
                 source: GoogleScholarSource | None = None) -> None:
        """Give a GoogleScholarSource, or the arguments to create one (see GoogleScholarSource)."""
        self.source = source or GoogleScholarSource(api_key, replay=replay, recorder=recorder, search_log=search_log)

    def google_scholar_query(
        self, query: str, num_papers: int = 5, year_from: int | None = None, year_to: int | None = None
    ) -> list[dict]:
        """
        Make a query to Google Scholar to find papers with their titles, authors, publication year, abstract, link and, when the link shows it, DOI.
        Only papers published between year_from and year_to (both included) are returned.
        Without years, the search covers the last two years. Put the years in year_from and year_to, not in the query.

        Example inputs:
            query="deep learning"
            query="quantum mechanics applications", year_from=2020, year_to=2022
            query="lung nodule segmentation", year_from=<current year>, year_to=<current year> for this year's papers

        Args:
            query (str): The query to be passed to Google Scholar.
            num_papers (int): The maximum number of papers to retrieve, from 1 to 20.
            year_from (int | None): First publication year. Defaults to two years before year_to.
            year_to (int | None): Last publication year. Defaults to the current year.
        """
        papers = self.source.search(query, num_papers, year_from=year_from, year_to=year_to)
        return [{field: paper.to_dict()[field] for field in AGENT_FIELDS} for paper in papers]


# Example usage: python -m scripts.google_scholar_tool
if __name__ == "__main__":
    import os

    from dotenv import load_dotenv

    load_dotenv()
    scholar_tool = GoogleScholarToolSpec(api_key=os.environ["SERPAPI_API_KEY"])
    for paper in scholar_tool.google_scholar_query("classification of lung diseases on CT images", num_papers=10):
        print(f"Title: {paper['title']}")
        print(f"Authors: {', '.join(paper['authors'])} ({paper['year']})")
        print(f"Abstract: {paper['abstract']}")
        print(f"Link: {paper['url']}\n")
