import asyncio
from scripts.llm import gen_llm
from scripts.google_scholar_tool import GoogleScholarToolSpec
from scripts.main_theme_extractor_tool import ThemeExtractorTool
from llama_index.core.agent import ReActAgent
from llama_index.core.memory import Memory

def create_memory():
    return Memory.from_defaults(token_limit=3900)

def get_tools_list(serpapi_api_key, llm_api_key=None):
    scholar_tool = GoogleScholarToolSpec(serpapi_api_key).to_tool_list()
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

    llm = gen_llm(llm_api_key)

    agent = ReActAgent(
        tools=tools,
        llm=llm,
        verbose=True,
        system_prompt=context
    )

    return agent

def run_agent(agent, query, memory):
    """Run the agent and return its response."""
    async def _run():
        return await agent.run(user_msg=query, memory=memory)

    return asyncio.run(_run())
