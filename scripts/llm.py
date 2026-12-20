import os

from llama_index.llms.anthropic import Anthropic


def get_model_id():
    """Return the model ID set in the LLM_MODEL environment variable."""
    model_id = os.environ.get("LLM_MODEL", "").strip()
    if not model_id:
        raise ValueError("LLM_MODEL is not set. See the README for how to choose a model.")
    return model_id


def gen_llm(api_key=None):
    """Create the LLM client. This is the only place where the client is built."""
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set. See the README for how to set it.")
    # The integration's default (512 tokens) would truncate the answers
    return Anthropic(model=get_model_id(), api_key=api_key, max_tokens=8192)
