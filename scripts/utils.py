import asyncio
import os
from datetime import date

import anthropic
from llama_index.core.agent import ReActAgent
from llama_index.core.agent.workflow import ToolCallResult
from llama_index.core.memory import Memory
from workflows.errors import WorkflowCancelledByUser

from scripts import prompts
from scripts.errors import NoPapersFoundError, SearchError
from scripts.google_scholar_tool import GoogleScholarToolSpec
from scripts.llm import gen_llm
from scripts.main_theme_extractor_tool import ThemeExtractorTool
from scripts.sources.google_scholar import GoogleScholarSource


def is_verbose():
    """Read AGENT_VERBOSE. Off by default: the output has the agent's steps and tool inputs."""
    return os.environ.get("AGENT_VERBOSE", "").strip().lower() in {"1", "true", "yes", "on"}

def create_memory():
    return Memory.from_defaults(token_limit=3900)

def get_tools_list(sources, llm_api_key=None):
    """Return the agent's tools: one search tool per enabled source (see scripts.sources), and the theme extractor."""
    tools = []
    for source in sources:
        if not isinstance(source, GoogleScholarSource):
            raise TypeError(f"The agent has no tool for the search source {source.name!r} yet")
        tools += GoogleScholarToolSpec(source=source).to_tool_list()
    llm = gen_llm(llm_api_key)
    return tools + ThemeExtractorTool(llm).to_tool_list()

def create_agent(tools, llm_api_key=None):
    context = prompts.AGENT_SYSTEM_PROMPT
    # The model does not know today's date: it needs it to search for "this year's" papers
    context += prompts.DATE_LINE.format(date=date.today().isoformat())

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
