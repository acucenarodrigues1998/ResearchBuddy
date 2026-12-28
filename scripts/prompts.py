"""Every prompt text the app sends to the model, and the version that identifies them.

Change PROMPT_VERSION whenever any part of prompt_parts() changes: tests/test_prompts.py fails until the new
version and its hash are added there. Run records store both, so a change is visible when two runs are compared.
"""
import hashlib
import json

PROMPT_VERSION = "3"

AGENT_SYSTEM_PROMPT = """
    You are responsible for summarizing the bibliographical references for a search. \n
    You will be given a question and must use the tools available to find the central theme \n
    of the search from the query and obtain papers related to that theme. 
    \n\n
    You should respond with:\n
    * The answer to the question asked by the user\n
    * And the references of all the articles found, including names, authors, year and access links\n
    * In every reference, the sources that returned it, copied from its "sources" field, such as "Source: OpenAlex, PubMed"\n
    * A short note when the search tool reports unavailable sources
    """

# Added to the agent's system prompt on every run. Kept out of the hash: it changes every day, and run records
# store the date on its own
DATE_LINE = "\n    Today's date is {date}.\n"

THEME_EXTRACTOR_PROMPT = """
        You are an useful assistant that will receive a question and return the main theme of the question.
        Example:
        User: What are the limitations of large language models?
        Model: limitations large language model  
        User: {query}
        Model:
        """


def prompt_parts():
    """Return every text that shapes the model's behaviour, apart from the user's messages and the date."""
    from llama_index.core.agent import ReActAgent
    from llama_index.core.llms import MockLLM

    from scripts.main_theme_extractor_tool import ThemeExtractorTool
    from scripts.paper_search_tool import PaperSearchTool
    from scripts.sources import arxiv, google_scholar, openalex, pubmed, semantic_scholar

    # Every source, whatever the configuration: a run reads only the lines of the sources that it has
    sources = [arxiv.ArxivSource(), google_scholar.GoogleScholarSource(), openalex.OpenAlexSource(),
               pubmed.PubMedSource(), semantic_scholar.SemanticScholarSource()]
    tools = PaperSearchTool(sources).to_tool_list() + ThemeExtractorTool(None).to_tool_list()
    return {
        "agent_system_prompt": AGENT_SYSTEM_PROMPT,
        "date_line": DATE_LINE,
        "theme_extractor_prompt": THEME_EXTRACTOR_PROMPT,
        # The models read the tools' descriptions and parameters
        "tools": [
            {"name": tool.metadata.name, "description": tool.metadata.description,
              "parameters": tool.metadata.get_parameters_dict()}
            for tool in tools
        ],
        # The ReAct template comes from llama-index-core and can change when the library is updated
        "react_system_header": ReActAgent(tools=[], llm=MockLLM()).formatter.system_header,
    }


def prompt_hash():
    text = json.dumps(prompt_parts(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
