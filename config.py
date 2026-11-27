"""Central configuration: loads environment variables and builds the shared LLM client."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")

RECURSION_LIMIT = int(os.getenv("AGENT_RECURSION_LIMIT", "50"))


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    """Return a chat model client routed through OpenRouter (OpenAI-compatible API)."""
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your-openrouter-api-key-here":
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatOpenAI(
        model=OPENROUTER_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
        default_headers={
            "HTTP-Referer": "https://github.com/local/agentic-profile-matching",
            "X-Title": "Agentic Profile Matching",
        },
    )
