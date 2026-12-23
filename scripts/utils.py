import asyncio
import os
from datetime import date

import anthropic
from llama_index.core.agent import ReActAgent
from llama_index.core.agent.workflow import ToolCallResult
from llama_index.core.memory import Memory
from workflows.errors import WorkflowCancelledByUser

from scripts.errors import NoPapersFoundError, SearchError
from scripts.google_scholar_tool import GoogleScholarToolSpec
from scripts.llm import gen_llm
from scripts.main_theme_extractor_tool import ThemeExtractorTool


def is_verbose():
    """Read AGENT_VERBOSE. Off by default: the output has the agent's steps and tool inputs."""
    return os.environ.get("AGENT_VERBOSE", "").strip().lower() in {"1", "true", "yes", "on"}

def create_memory():
    return Memory.from_defaults(token_limit=3900)

def get_tools_list(serpapi_api_key, llm_api_key=None, replay=None, recorder=None):
    """With `replay`, the searches come from a fixture file. `recorder` saves the live searches."""
    scholar_tool = GoogleScholarToolSpec(serpapi_api_key, replay=replay, recorder=recorder).to_tool_list()
    llm = gen_llm(llm_api_key)
    query_key = ThemeExtractorTool(llm).to_tool_list()

    tools = scholar_tool + query_key
    return tools

def create_agent(tools, llm_api_key=None):
    context = """
    You are responsible for summarizing the bibliographical references for a search. \n
    You will be given a question and must use the tools available to find the central theme \n
    of the search from the query and obtain papers related to that theme. 
    \n\n
    You should respond with:\n
    * The answer to the question asked by the user\n
    * And the references of all the articles found, including names, authors and access links
    """
    # The model does not know today's date: it needs it to search for "this year's" papers
    context += f"\n    Today's date is {date.today().isoformat()}.\n"

    llm = gen_llm(llm_api_key)

    agent = ReActAgent(
        tools=tools,
        llm=llm,
        verbose=is_verbose(),
        system_prompt=context
    )

    return agent

def run_agent(agent, query, memory):
    """
    Run the agent and return its response.

    The agent hides tool exceptions from the caller, so they are read from its events.
    A failure stops the run, unless an earlier search already found papers to answer with.
    """
    async def _run():
        searched = found = False
        handler = agent.run(user_msg=query, memory=memory)
        async for event in handler.stream_events():
            if not isinstance(event, ToolCallResult):
                continue
            output = event.tool_output
            if isinstance(output.exception, (SearchError, anthropic.APIError)) and not found:
                await handler.cancel_run()
                try:
                    await handler
                except WorkflowCancelledByUser:
                    pass
                raise output.exception
            if event.tool_name == "google_scholar_query" and not output.is_error:
                searched = True
                found = found or bool(output.raw_output)

        response = await handler
        if searched and not found:
            raise NoPapersFoundError("The searches returned no papers")
        return response

    return asyncio.run(_run())
