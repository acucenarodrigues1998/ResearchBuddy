import anthropic


class SearchError(Exception):
    """A search failed. The message must never contain the request URL or the key.

    user_message: what the app shows instead of the default message, which is about SerpAPI. Safe to show to the user.
    """

    def __init__(self, *args, user_message=None):
        super().__init__(*args)
        self.user_message = user_message


class SearchAuthError(SearchError):
    pass


class SearchRateLimitError(SearchError):
    pass


class SearchNetworkError(SearchError):
    pass


class NoPapersFoundError(Exception):
    """The searches worked, but returned no papers."""


UNEXPECTED_MESSAGE = "Something went wrong while answering your question. Please try again."

# The first match wins, so subclasses come before their base class
_USER_MESSAGES = [
    (NoPapersFoundError, "I couldn't find any papers related to your question. Try writing it in a different way."),
    (SearchAuthError, "SerpAPI rejected the API key. Check the SerpAPI key in the sidebar."),
    (SearchRateLimitError, "The SerpAPI search limit was reached. Wait a while or check your SerpAPI plan."),
    (SearchNetworkError, "I couldn't connect to SerpAPI. Check the internet connection and try again."),
    (SearchError, "SerpAPI could not complete the search. Please try again in a few minutes."),
    ((anthropic.AuthenticationError, anthropic.PermissionDeniedError),
     "Anthropic rejected the API key. Check the Anthropic key in the sidebar."),
    (anthropic.RateLimitError, "The Anthropic usage limit was reached. Wait a while or check your Anthropic plan."),
    (anthropic.APIConnectionError, "I couldn't connect to Anthropic. Check the internet connection and try again."),
    (anthropic.NotFoundError, "Anthropic did not find the configured model. Check the LLM_MODEL setting."),
    (anthropic.APIError, "Anthropic could not complete the request. Please try again in a few minutes."),
]


def user_message(error):
    """Return a message that is safe to show to the user."""
    if isinstance(error, SearchError) and error.user_message:
        return error.user_message
    for error_type, message in _USER_MESSAGES:
        if isinstance(error, error_type):
            return message
    return UNEXPECTED_MESSAGE
