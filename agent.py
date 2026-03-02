import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

load_dotenv()

logger = logging.getLogger(__name__)

NOTES_DIR = Path(os.getenv("NOTES_DIR", "/tmp/notes")).resolve()
NOTES_DIR.mkdir(parents=True, exist_ok=True)


def _safe_path(filepath: str) -> Path:
    """Resolve a filepath and ensure it stays within NOTES_DIR."""
    resolved = (NOTES_DIR / filepath).resolve()
    if not resolved.is_relative_to(NOTES_DIR):
        raise ValueError(f"Access denied: path escapes notes directory")
    return resolved


@tool
def read_note(filepath: str) -> str:
    """Read the contents of a text file from the notes directory."""
    try:
        path = _safe_path(filepath)
        content = path.read_text(encoding="utf-8")
        return f"Contents of '{filepath}':\n{content}"
    except ValueError as e:
        return f"Error: {e}"
    except FileNotFoundError:
        return f"Error: File '{filepath}' not found."
    except Exception as e:
        logger.exception("Failed to read %s", filepath)
        return f"Error reading file: {e}"


@tool
def write_note(filepath: str, content: str) -> str:
    """Write content to a text file in the notes directory. This will overwrite the file if it exists."""
    try:
        path = _safe_path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} characters to '{filepath}'."
    except ValueError as e:
        return f"Error: {e}"
    except Exception as e:
        logger.exception("Failed to write %s", filepath)
        return f"Error writing file: {e}"


TOOLS = [read_note, write_note]

SYSTEM_MESSAGE = (
    "You are a helpful note-taking assistant. "
    "You can read and write text files to help users manage their notes. "
    "Be concise and helpful."
)

_model = os.getenv("OPENAI_MODEL", "gpt-4")

_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY environment variable is not set")
        llm = ChatOpenAI(model=_model, temperature=0)
        _agent = create_react_agent(llm, TOOLS, prompt=SYSTEM_MESSAGE)
    return _agent


def run_agent(user_input: str) -> str:
    """Run the agent with a user query and return the response."""
    try:
        agent = _get_agent()
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={"recursion_limit": 15},
        )
        return result["messages"][-1].content
    except Exception as e:
        logger.exception("Agent invocation failed")
        return f"Error: {e}"
