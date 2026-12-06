import os
import sys
import shutil
from pathlib import Path
from typing import Any

import certifi
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
BHARATSTOCK_API_KEY = os.getenv("BHARATSTOCK_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

MARKET_SERVER_PATH = BASE_DIR / "custom_market_mcp_server.py"
UVX_COMMAND = shutil.which("uvx") or "uvx"


def _require_env(name: str, value: str | None) -> str:
    if not value:
        raise RuntimeError(
            f"{name} is missing. Add {name}=your_key to the project .env file."
        )
    return value


def _subprocess_env(**updates: str | None) -> dict[str, str]:
    env = os.environ.copy()
    for key, value in updates.items():
        if value:
            env[key] = value
    return env


llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.2,
    api_key=_require_env("GROQ_API_KEY", GROQ_API_KEY),
)

servers = {
    "market": {
        "transport": "stdio",
        "command": sys.executable,
        "args": [str(MARKET_SERVER_PATH)],
        "env": _subprocess_env(
            BHARATSTOCK_API_KEY=BHARATSTOCK_API_KEY,
            BHARATSTOCK_BASE_URL=os.getenv("BHARATSTOCK_BASE_URL"),
            ANGEL_API_KEY=os.getenv("ANGEL_API_KEY"),
            ANGEL_CLIENT_ID=os.getenv("ANGEL_CLIENT_ID"),
            ANGEL_PASSWORD=os.getenv("ANGEL_PASSWORD"),
            ANGEL_TOTP_KEY=os.getenv("ANGEL_TOTP_KEY"),
        ),
    },
}

if TAVILY_API_KEY:
    servers["tavily"] = {
        "transport": "streamable_http",
        "url": (
            "https://mcp.tavily.com/mcp/"
            f"?tavilyApiKey={TAVILY_API_KEY}"
        ),
    }

client = MultiServerMCPClient(servers)


async def _get_server_tool(server_name: str, tool_name: str):
    if server_name == "market":
        angel_tools = {"angel_search_stock", "angel_quote"}
        if tool_name in angel_tools:
            required = {
                "ANGEL_API_KEY": os.getenv("ANGEL_API_KEY"),
                "ANGEL_CLIENT_ID": os.getenv("ANGEL_CLIENT_ID"),
                "ANGEL_PASSWORD": os.getenv("ANGEL_PASSWORD"),
                "ANGEL_TOTP_KEY": os.getenv("ANGEL_TOTP_KEY"),
            }
            missing = [name for name, value in required.items() if not value]
            if missing:
                raise RuntimeError(
                    "Angel One credentials missing: " + ", ".join(missing)
                )
        else:
            _require_env("BHARATSTOCK_API_KEY", BHARATSTOCK_API_KEY)
    elif server_name == "tavily":
        _require_env("TAVILY_API_KEY", TAVILY_API_KEY)

    tools = await client.get_tools(server_name=server_name)
    tool = next(
        (item for item in tools if item.name == tool_name),
        None,
    )

    if tool is None:
        available = ", ".join(sorted(item.name for item in tools)) or "none"
        raise RuntimeError(
            f"MCP tool '{tool_name}' was not found on server "
            f"'{server_name}'. Available tools: {available}"
        )

    return tool


async def market_mcp_call(
    tool_name: str,
    tool_args: dict[str, Any] | None = None,
):
    tool = await _get_server_tool("market", tool_name)
    return await tool.ainvoke(tool_args or {})


async def tavily_mcp_search(query: str):
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is missing.")
    tool = await _get_server_tool("tavily", "tavily_search")
    return await tool.ainvoke({"query": query})


async def get_all_tools() -> None:
    for server_name in servers:
        try:
            tools = await client.get_tools(server_name=server_name)
            names = ", ".join(tool.name for tool in tools) or "no tools"
            print(f"{server_name}: OK -> {names}")
        except Exception as exc:
            print(f"{server_name}: FAILED -> {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(get_all_tools())
