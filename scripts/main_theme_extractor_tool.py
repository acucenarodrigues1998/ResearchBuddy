from llama_index.core.tools.tool_spec.base import BaseToolSpec
import yaml
from llama_index.llms.anthropic import Anthropic

class ThemeExtractorTool(BaseToolSpec):
    spec_functions = ["extract_theme"]

    def __init__(self, llm) -> None:
        """Initialize with parameters."""
        self.llm = llm

    def extract_theme(self, query: str) -> str:
        """
        Uses a large language model to identify the main theme of a query.

        Args:
            query (str): The question for which the main theme is to be identified.

        Returns:
            str: The main theme extracted from the query.
        """
        prompt = f"""
        You are an useful assistant that will receive a question and return the main theme of the question.
        Example:
        User: What are the limitations of large language models?
        Model: limitations large language model  
        User: {query}
        Model:
        """
        query_space = self.llm.complete(prompt).text.strip()
        return query_space

# Example usage
if __name__ == "__main__":
    # Replace 'llm' with your own language model object if needed.
    # Load the YAML file
    with open('credentials.yaml', 'r') as file:
        credentials = yaml.safe_load(file)
    # Access the credentials
    anthropic_api_key = credentials['anthropic_api_key']
    llm=Anthropic(model="claude-sonnet-5-5", api_key=anthropic_api_key, max_tokens=8192)
    theme_extractor = ThemeExtractorTool(llm)
    query = "What are the main techniques for segmenting cancer nodules in lung images?"
    theme = theme_extractor.extract_theme(query)
    print(f"The main theme of the query is: '{theme}'")
