import logging
import os

import anthropic
import streamlit as st
from dotenv import load_dotenv

from scripts.errors import NoPapersFoundError, SearchError, user_message
from scripts.llm import get_model_id
from scripts.logs import set_secrets, setup_logging
from scripts.utils import create_agent, create_memory, get_tools_list, run_agent

load_dotenv()
setup_logging()
logger = logging.getLogger('researchbuddy.app')

st.title('ResearchBuddy')

try:
    st.sidebar.caption(f'Model: {get_model_id()}')
except ValueError as error:
    st.error(str(error))
    st.stop()

# A key typed in the sidebar takes priority over the environment variable
anthropic_api_key = st.sidebar.text_input('Anthropic API Key', type='password') or os.environ.get('ANTHROPIC_API_KEY')
serpapi_api_key = st.sidebar.text_input('SerpAPI API Key', type='password') or os.environ.get('SERPAPI_API_KEY')
set_secrets(anthropic_api_key, serpapi_api_key)

start_message = """
Hi, I'm ResearchBuddy! I use Anthropic's Claude models to help you with your literature search.

To work, I need you to add the API keys requested in the sidebar.

I use these APIs to:
* Collect article data directly from Google Scholar to answer your questions.
* Formulate a user-friendly answer to your question.

To obtain the API keys, go to the following links:

[Anthropic](https://platform.claude.com/)

[SerpAPI](https://serpapi.com/users/sign_up)

"""

with st.chat_message("assistant"):
    st.markdown(start_message)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize the agent memory for this session
if "memory" not in st.session_state:
    st.session_state.memory = create_memory()

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

query = st.chat_input("Ask your question here...")

if anthropic_api_key and serpapi_api_key:

    if query:
        with st.chat_message("user"):
            st.markdown(query)

        try:
            st.session_state.messages.append({"role": "user", "content": query})
            
            tools = get_tools_list(serpapi_api_key, anthropic_api_key)
            agent = create_agent(tools, anthropic_api_key)
            response = run_agent(agent, query, st.session_state.memory)

            with st.chat_message("assistant"):
                st.markdown(str(response))
            st.session_state.messages.append({"role": "assistant", "content": str(response)})
        except (NoPapersFoundError, SearchError, anthropic.APIError) as error:
            logger.warning("Question not answered", extra={
                "error_type": type(error).__name__,
                "status_code": getattr(error, "status_code", None),
                "detail": str(error),
            })
            with st.chat_message("assistant"):
                st.markdown(user_message(error))
        except Exception as error:
            logger.exception("Unexpected error", extra={"error_type": type(error).__name__})
            with st.chat_message("assistant"):
                st.markdown(user_message(error))

else:
    with st.chat_message("assistant"):
        st.markdown("Please add the requested API keys to the sidebar.")