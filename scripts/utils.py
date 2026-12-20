import asyncio
from llama_index.llms.anthropic import Anthropic
from scripts.google_scholar_tool import GoogleScholarToolSpec
from scripts.main_theme_extractor_tool import ThemeExtractorTool
from llama_index.core.agent import ReActAgent
from llama_index.core.memory import Memory

# Sidebar options, in order of preference: name -> model
LLM_MODELS = {
    "Claude Sonnet 5.5": "claude-sonnet-5-5",
    "Claude Haiku 5.5": "claude-haiku-5-5",
}

def create_memory():
    return Memory.from_defaults(token_limit=3900)

def gen_llm(model_name, llm_api_key):
    # The integration's default (512 tokens) would truncate the answers
    return Anthropic(model=LLM_MODELS[model_name], api_key=llm_api_key, max_tokens=8192)

def get_tools_list(serpapi_api_key, model_name, llm_api_key):
    scholar_tool = GoogleScholarToolSpec(serpapi_api_key).to_tool_list()
    llm = gen_llm(model_name, llm_api_key)
    query_key = ThemeExtractorTool(llm).to_tool_list()

    tools = scholar_tool + query_key
    return tools

def create_agent(tools, model_name, llm_api_key):
    context = """
    You are responsible for summarizing the bibliographical references for a search. \n
    You will be given a question and must use the tools available to find the central theme \n
    of the search from the query and obtain papers related to that theme. 
    \n\n
    You should respond with:\n
    * The answer to the question asked by the user\n
    * And the references of all the articles found, including names, authors and access links
    """

    llm = gen_llm(model_name, llm_api_key)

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
