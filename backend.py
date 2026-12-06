import os
import json
import operator
import re
import asyncio
from typing import Any, Annotated, TypedDict

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import interrupt
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage

from mcp_client import llm, market_mcp_call, tavily_mcp_search


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL", "").strip()

    if not database_url:
        raise ValueError("DATABASE_URL is missing. Add it to .env.")

    # Local PostgreSQL normally does not use SSL.
    # Render/cloud PostgreSQL generally requires SSL.
    local_database = (
        "localhost" in database_url.lower()
        or "127.0.0.1" in database_url.lower()
        or "[::1]" in database_url.lower()
    )

    if local_database:
        # Remove sslmode=require if it was copied from a cloud database URL.
        if "?" in database_url:
            base, query = database_url.split("?", 1)
            params = [
                item
                for item in query.split("&")
                if not item.lower().startswith("sslmode=")
            ]
            database_url = base + (("?" + "&".join(params)) if params else "")
    elif "sslmode=" not in database_url.lower():
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


DATABASE_URL = get_database_url()
INITIAL_VIRTUAL_CASH = float(os.getenv("VIRTUAL_INITIAL_CASH", "1000000"))


# =========================================================
# State
# =========================================================

class MarketMindState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    guardrail_allowed: bool
    guardrail_reason: str
    selected_agents: list[str]
    intent_type: str
    target_symbol: str
    target_symbol_2: str
    trade_action: str
    trade_quantity: int
    trade_price: float
    trade_source: str
    trade_trading_symbol: str
    supervisor_reasoning: str
    market_results: str
    fundamental_results: str
    technical_results: str
    news_results: str
    financial_research_results: str
    comparison_results: str
    risk_results: str
    trade_preview: str
    approval_request: str
    approved: bool
    human_feedback: str
    trade_execution: str
    final_response: str
    llm_calls: int


KNOWN_AGENTS = {
    "market_agent", "fundamental_agent", "technical_agent",
    "news_agent", "financial_research_agent", "comparison_agent", "risk_agent", "trade_agent",
}

AGENT_ORDER = [
    "market_agent", "fundamental_agent", "technical_agent",
    "news_agent", "financial_research_agent", "comparison_agent", "risk_agent", "trade_agent",
]


# =========================================================
# Helpers
# =========================================================

def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ])
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")
    return json.loads(text[start:end + 1])


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _mcp(tool_name: str, args: dict[str, Any]) -> Any:
    return asyncio.run(market_mcp_call(tool_name, args))


def _extract_close(data: Any, symbol: str = "") -> float | None:
    """Extract a real market close/price from BharatStock responses."""

    preferred_keys = ("close", "ltp", "last_price", "price", "last")

    def to_number(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value) if value > 0 else None
        if isinstance(value, str):
            value = value.replace(",", "").replace("₹", "").strip()
            try:
                number = float(value)
                return number if number > 0 else None
            except ValueError:
                return None
        return None

    def walk(obj: Any) -> float | None:
        if isinstance(obj, dict):
            # Prefer explicit price fields first.
            for key in preferred_keys:
                if key in obj:
                    number = to_number(obj[key])
                    if number is not None:
                        return number

            # BharatStock single-stock response.
            latest = obj.get("latest_price")
            if isinstance(latest, dict):
                number = walk(latest)
                if number is not None:
                    return number

            # Quote/list responses can be nested under data/results.
            for key in ("data", "results", "stocks", "quotes", "result"):
                value = obj.get(key)
                number = walk(value)
                if number is not None:
                    return number

            for value in obj.values():
                number = walk(value)
                if number is not None:
                    return number

        elif isinstance(obj, list):
            # If this is a quote list, prefer the requested symbol.
            requested = symbol.strip().upper()
            if requested:
                for item in obj:
                    if isinstance(item, dict) and str(item.get("symbol", "")).upper() == requested:
                        number = walk(item)
                        if number is not None:
                            return number
            for item in obj:
                number = walk(item)
                if number is not None:
                    return number

        return None

    return walk(data)


def _resolve_symbol(query: str) -> str:
    """Resolve a company name using the live BharatStock search endpoint."""
    # Prefer Angel One's instrument master/search when credentials are configured.
    # This is read-only market data; it cannot place a broker order.
    try:
        results = _mcp("angel_search_stock", {"query": query})
    except Exception:
        results = _mcp("search_stocks", {"query": query})

    if isinstance(results, dict):
        candidates = results.get("results") or results.get("data") or results.get("stocks") or []
    elif isinstance(results, list):
        candidates = results
    else:
        candidates = []

    if candidates and isinstance(candidates[0], dict):
        for key in ("symbol", "ticker", "tradingsymbol", "tradingSymbol"):
            value = candidates[0].get(key)
            if value:
                return str(value).upper().replace("-EQ", "")

    match = re.search(r"\b[A-Z]{2,20}\b", query)
    return match.group(0) if match else ""


# =========================================================
# PostgreSQL application tables
# =========================================================

def _db_connection(autocommit: bool = True):
    return psycopg.connect(
        DATABASE_URL,
        autocommit=autocommit,
        row_factory=dict_row,
    )


def _backup_and_create(cur, table_name: str, create_sql: str, required_columns: set[str]) -> None:
    """Ensure an application table has the required schema.

    Existing incompatible tables are renamed instead of deleted.
    """
    cur.execute("""
        SELECT EXISTS (
            SELECT 1 FROM information_schema.tables
            WHERE table_schema = current_schema() AND table_name = %s
        ) AS exists
    """, (table_name,))
    exists = bool(cur.fetchone()["exists"])

    if not exists:
        cur.execute(create_sql)
        return

    cur.execute("""
        SELECT column_name FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = %s
    """, (table_name,))
    columns = {row["column_name"] for row in cur.fetchall()}

    if required_columns.issubset(columns):
        return

    cur.execute(f'SELECT COUNT(*) AS count FROM "{table_name}"')
    old_count = int(cur.fetchone()["count"] or 0)

    if old_count > 0:
        cur.execute("""
            SELECT %s || '_legacy_' ||
                   to_char(clock_timestamp(), 'YYYYMMDD_HH24MISS_MS') AS backup_name
        """, (table_name,))
        backup_name = cur.fetchone()["backup_name"]
        safe_name = backup_name.replace('"', '""')
        safe_table = table_name.replace('"', '""')
        cur.execute(f'ALTER TABLE "{safe_table}" RENAME TO "{safe_name}"')
        print(f"Legacy {table_name} backed up as {backup_name}.")
    else:
        safe_table = table_name.replace('"', '""')
        cur.execute(f'DROP TABLE "{safe_table}"')

    cur.execute(create_sql)


def init_app_tables() -> None:
    """Create MarketMind tables and automatically isolate incompatible legacy schemas."""
    conn = _db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS virtual_cash (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    cash NUMERIC(20, 4) NOT NULL CHECK (cash >= 0),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("""
                INSERT INTO virtual_cash (id, cash)
                VALUES (1, %s)
                ON CONFLICT (id) DO NOTHING
            """, (INITIAL_VIRTUAL_CASH,))

            _backup_and_create(
                cur,
                "virtual_portfolio",
                """
                CREATE TABLE virtual_portfolio (
                    symbol TEXT PRIMARY KEY,
                    quantity INTEGER NOT NULL DEFAULT 0,
                    average_price NUMERIC(18, 4) NOT NULL DEFAULT 0,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """,
                {"symbol", "quantity", "average_price"},
            )

            # IMPORTANT: also validate old trades_history schemas.
            _backup_and_create(
                cur,
                "trades_history",
                """
                CREATE TABLE trades_history (
                    id BIGSERIAL PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL CHECK (action IN ('BUY', 'SELL')),
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    price NUMERIC(18, 4) NOT NULL CHECK (price >= 0),
                    total_value NUMERIC(18, 4) NOT NULL CHECK (total_value >= 0),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """,
                {"id", "symbol", "action", "quantity", "price", "total_value", "created_at"},
            )
            cur.execute("""
                ALTER TABLE trades_history
                ADD COLUMN IF NOT EXISTS realized_pnl NUMERIC(18, 4) NOT NULL DEFAULT 0
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS marketmind_threads (
                    id BIGSERIAL PRIMARY KEY,
                    thread_id TEXT UNIQUE NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
    finally:
        conn.close()


def create_new_thread() -> str:
    conn = _db_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS total FROM marketmind_threads")
        count = int(cur.fetchone()["total"]) + 1
        thread_id = f"priyanshu_id{count}"
        while True:
            cur.execute(
                "SELECT 1 FROM marketmind_threads WHERE thread_id = %s",
                (thread_id,),
            )
            if cur.fetchone() is None:
                break
            count += 1
            thread_id = f"priyanshu_id{count}"
        cur.execute(
            "INSERT INTO marketmind_threads (thread_id) VALUES (%s)",
            (thread_id,),
        )
    conn.close()
    return thread_id


def get_threads() -> list[dict[str, Any]]:
    conn = _db_connection()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT thread_id, created_at FROM marketmind_threads ORDER BY id DESC"
        )
        rows = cur.fetchall()
    conn.close()
    return rows


def load_thread_messages(thread_id: str) -> list[dict[str, str]]:
    state = marketmind_graph.get_state(_config(thread_id))
    values = getattr(state, "values", {}) or {}
    messages = values.get("messages", [])
    loaded = []
    for message in messages:
        content = getattr(message, "content", "")
        if not content:
            continue
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        if role == "assistant" and str(content).startswith("MarketMind supervisor"):
            continue
        loaded.append({"role": role, "content": str(content)})
    return loaded


def get_portfolio() -> list[dict[str, Any]]:
    conn = _db_connection()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT symbol, quantity, average_price FROM virtual_portfolio ORDER BY symbol"
        )
        rows = cur.fetchall()
    conn.close()
    return rows


def get_virtual_cash() -> float:
    conn = _db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT cash FROM virtual_cash WHERE id = 1")
            row = cur.fetchone()
            return float(row["cash"]) if row else 0.0
    finally:
        conn.close()


def get_trade_history(limit: int = 50) -> list[dict[str, Any]]:
    conn = _db_connection()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, symbol, action, quantity, price, total_value, created_at
            FROM trades_history
            ORDER BY id DESC
            LIMIT %s
            """,
            (limit,),
        )
        rows = cur.fetchall()
    conn.close()
    return rows


init_app_tables()



def _parse_trade_request(query: str) -> dict[str, Any] | None:
    """Deterministically parse BUY/SELL requests before relying on the LLM.

    Accepts examples such as:
      Buy 10 INFY
      buy 5 shares of TCS
      sell 20 RELIANCE
      Purchase 10 shares of Infosys
    """
    text = query.strip()
    lowered = text.lower()

    buy_match = re.search(r"\b(?:buy|purchase)\b", lowered)
    sell_match = re.search(r"\b(?:sell|exit)\b", lowered)

    if buy_match:
        action = "BUY"
    elif sell_match:
        action = "SELL"
    else:
        return None

    qty_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(?:shares?|stocks?|units?)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if not qty_match:
        return {
            "intent_type": "trade",
            "trade_action": action,
            "trade_quantity": 0,
            "target_symbol": "",
        }

    try:
        quantity_float = float(qty_match.group(1))
        quantity = int(quantity_float)
        if quantity_float != quantity or quantity <= 0:
            quantity = 0
    except ValueError:
        quantity = 0

    # Remove the action and quantity portion, then clean filler words.
    remaining = text
    remaining = re.sub(
        r"\b(?:buy|purchase|sell|exit)\b",
        " ",
        remaining,
        flags=re.IGNORECASE,
    )
    remaining = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:shares?|stocks?|units?)?\b",
        " ",
        remaining,
        flags=re.IGNORECASE,
    )
    remaining = re.sub(
        r"\b(?:of|for|the|stock|shares|share|please|now|at|price)\b",
        " ",
        remaining,
        flags=re.IGNORECASE,
    )
    remaining = re.sub(r"[^A-Za-z0-9&.\- ]+", " ", remaining)
    remaining = re.sub(r"\s+", " ", remaining).strip()

    # Prefer a clear ticker token such as INFY/TCS/RELIANCE.
    ticker_candidates = re.findall(r"\b[A-Za-z][A-Za-z0-9&.\-]{1,19}\b", remaining)
    target_symbol = ""

    for candidate in ticker_candidates:
        c = candidate.upper()
        if c not in {"AND", "OR", "THE", "OF", "FOR", "SHARES", "STOCK"}:
            target_symbol = candidate
            break

    return {
        "intent_type": "trade",
        "trade_action": action,
        "trade_quantity": quantity,
        "target_symbol": target_symbol,
        "trade_query": remaining,
    }


def _parse_comparison_request(query: str) -> tuple[str, str] | None:
    """Extract two company/ticker references from common comparison requests."""
    text = query.strip()
    if not re.search(r"\b(compare|comparison|vs\.?|versus)\b", text, re.I):
        return None

    # Prefer the explicit A vs B form.
    m = re.search(r"\b([A-Za-z][A-Za-z0-9&.\-]{1,19})\s+(?:vs\.?|versus)\s+([A-Za-z][A-Za-z0-9&.\-]{1,19})\b", text, re.I)
    if m:
        return m.group(1).upper(), m.group(2).upper()

    # Fallback: split around 'and' after removing common filler.
    cleaned = re.sub(r"\b(compare|comparison|companies|company|stocks?|shares?|between|the)\b", " ", text, flags=re.I)
    parts = re.split(r"\s+and\s+|\s*&\s*", cleaned, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        left = re.sub(r"[^A-Za-z0-9&.\- ]", " ", parts[0]).strip()
        right = re.sub(r"[^A-Za-z0-9&.\- ]", " ", parts[1]).strip()
        if left and right:
            return left.upper(), right.upper()
    return None


def _resolve_company_reference(value: str) -> str:
    """Resolve a ticker/company reference using BharatStock search."""
    value = value.strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9&.\-]{1,19}", value) and value.upper() == value:
        return value
    try:
        result = _mcp("search_stocks", {"query": value})
        candidates = result.get("results") or result.get("data") or result.get("stocks") or [] if isinstance(result, dict) else result
        if isinstance(candidates, list):
            for item in candidates:
                if isinstance(item, dict):
                    for key in ("symbol", "ticker", "tradingsymbol", "tradingSymbol"):
                        symbol = item.get(key)
                        if symbol:
                            return str(symbol).upper().replace("-EQ", "")
    except Exception as exc:
        print(f"Company resolution failed for {value}: {exc}")
    return value.upper()


def _resolve_trade_symbol(parsed: dict[str, Any], original_query: str) -> str:
    """Resolve a ticker directly, or resolve a company name through MCP search."""
    raw_symbol = str(parsed.get("target_symbol", "")).strip()
    search_query = str(parsed.get("trade_query", "")).strip()

    # Preserve the user's casing: an all-uppercase token is normally a ticker.
    if raw_symbol and raw_symbol == raw_symbol.upper():
        return raw_symbol

    # Company names such as "Reliance" or "Infosys" must go through search.
    if search_query:
        try:
            resolved = _resolve_symbol(search_query)
            if resolved:
                return resolved
        except Exception as exc:
            print(f"Trade symbol search failed: {exc}")

    # Final fallback for a ticker-like token.
    if raw_symbol and re.fullmatch(r"[A-Za-z][A-Za-z0-9&.\-]{1,19}", raw_symbol):
        return raw_symbol.upper()

    return ""


# =========================================================
# Supervisor + guardrail
# =========================================================

def supervisor_agent(state: MarketMindState):
    query = state["user_query"]
    llm_calls = state.get("llm_calls", 0)

    guardrail_prompt = f"""
Determine whether this request belongs to Indian stock-market research,
financial analysis, portfolio management or virtual/paper trading.
Allow stock prices, financials, ratios, technicals, news, comparisons,
market data, portfolio and BUY/SELL paper trades. Block clearly unrelated
or harmful requests.

Return strict JSON only:
{{"allowed": true, "reason": ""}}

User request:
{query}
"""

    try:
        guardrail = _json_from_llm(_llm_text(
            "You are the MarketMind input guardrail. Return strict JSON only.",
            guardrail_prompt,
        ))
        allowed = bool(guardrail.get("allowed", True))
        reason = str(guardrail.get("reason", "")).strip()
        llm_calls += 1
    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")
        allowed, reason = True, ""

    if not allowed:
        reason = reason or "MarketMind AI only handles financial-market requests."
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "final_response": reason,
            "messages": [AIMessage(content=reason)],
            "llm_calls": llm_calls,
        }

    supervisor_prompt = f"""
You are the supervisor of MarketMind AI.
Choose only the agents needed for this request.

Agents:
- market_agent: latest quote, company information
- fundamental_agent: P&L, balance sheet, cash flow and ratios
- technical_agent: prices, SMA, EMA, RSI, MACD
- news_agent: latest public news/web research
- financial_research_agent: company/industry financial research using web sources
- comparison_agent: compare two companies/stocks
- risk_agent: evidence-based risk analysis
- trade_agent: BUY/SELL virtual portfolio preparation

Use uppercase NSE/BSE ticker symbols when known. If the user gives a
company name instead of a ticker, set target_symbol to an empty string;
the system will resolve it with the live stock-search tool.
For BUY/SELL, extract a positive integer quantity and never invent price.

Return strict JSON only:
{{
  "selected_agents": [],
  "intent_type": "chat|analysis|comparison|trade",
  "target_symbol": "",
  "target_symbol_2": "",
  "trade_action": "",
  "trade_quantity": 0,
  "reasoning": ""
}}

User request:
{query}
"""

    try:
        parsed = _json_from_llm(_llm_text(
            "You route financial work to specialist agents. Return strict JSON only.",
            supervisor_prompt,
        ))
        requested = parsed.get("selected_agents", [])
        selected = [a for a in AGENT_ORDER if a in requested and a in KNOWN_AGENTS]
        intent = str(parsed.get("intent_type", "chat")).strip().lower()
        target_symbol = str(parsed.get("target_symbol", "")).strip().upper()
        target_symbol_2 = str(parsed.get("target_symbol_2", "")).strip().upper()
        action = str(parsed.get("trade_action", "")).strip().upper()
        quantity = _safe_int(parsed.get("trade_quantity", 0))
        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_calls += 1

        # IMPORTANT: deterministic parsing always wins for BUY/SELL.
        # This prevents the LLM from turning a valid trade request into
        # an empty action/quantity and causing "Invalid trade request".
        deterministic_trade = _parse_trade_request(query)

        if deterministic_trade is not None:
            intent = "trade"
            action = deterministic_trade["trade_action"]
            quantity = deterministic_trade["trade_quantity"]

            if deterministic_trade.get("target_symbol"):
                target_symbol = deterministic_trade["target_symbol"]
            else:
                target_symbol = ""

            target_symbol = _resolve_trade_symbol(
                deterministic_trade,
                query,
            )

            selected = ["market_agent", "trade_agent"]

        else:
            comparison = _parse_comparison_request(query)
            if comparison:
                intent = "comparison"
                target_symbol = _resolve_company_reference(comparison[0])
                target_symbol_2 = _resolve_company_reference(comparison[1])
                selected = ["comparison_agent", "news_agent"]

        if intent != "comparison" and not target_symbol:
            try:
                target_symbol = _resolve_symbol(query)
            except Exception as exc:
                print(f"Symbol resolution failed: {exc}")

        lower_query = query.lower()
        if intent != "trade":
            if any(term in lower_query for term in (
                "latest price", "current price", "share price", "stock price", "ltp", "cmp", "quote"
            )):
                if "market_agent" not in selected:
                    selected.insert(0, "market_agent")
            if any(term in lower_query for term in (
                "fundamental", "fundamentals", "financials", "financial ratios", "pe ratio", "roe", "roce", "balance sheet", "cash flow", "profit", "revenue"
            )):
                if "fundamental_agent" not in selected:
                    selected.append("fundamental_agent")
            if any(term in lower_query for term in (
                "latest news", "news", "headlines", "recent announcement", "recent news"
            )):
                if "news_agent" not in selected:
                    selected.append("news_agent")
            if any(term in lower_query for term in (
                "financial research", "company research", "business model", "industry outlook", "valuation research", "company analysis"
            )):
                if "financial_research_agent" not in selected:
                    selected.append("financial_research_agent")

        if intent == "trade":
            if "market_agent" not in selected:
                selected.insert(0, "market_agent")
            if "trade_agent" not in selected:
                selected.append("trade_agent")
        elif intent == "comparison":
            if "comparison_agent" not in selected:
                selected.append("comparison_agent")
        else:
            # Make Tavily research available for explicit research requests even
            # when the LLM supervisor does not select the specialist.
            lower_query = query.lower()
            research_terms = ("research", "financial research", "business model",
                              "industry", "management", "valuation", "outlook",
                              "fundamental research", "company analysis")
            news_terms = ("latest news", "news", "headlines", "recent news",
                          "breaking", "announcement", "announcements")
            if any(term in lower_query for term in news_terms):
                if "news_agent" not in selected:
                    selected.append("news_agent")
            if any(term in lower_query for term in research_terms):
                if "financial_research_agent" not in selected:
                    selected.append("financial_research_agent")
            if not selected:
                selected = ["market_agent"]

    except Exception as exc:
        print(f"Supervisor fallback used: {exc}")
        selected = ["market_agent"]
        intent, target_symbol, target_symbol_2 = "chat", "", ""
        action, quantity = "", 0
        reasoning = "Supervisor parsing failed; market lookup will be used."

    return {
        "guardrail_allowed": True,
        "guardrail_reason": reason,
        "selected_agents": selected,
        "intent_type": intent,
        "target_symbol": target_symbol,
        "target_symbol_2": target_symbol_2,
        "trade_action": action,
        "trade_quantity": quantity,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="MarketMind supervisor created the agent plan.")],
        "llm_calls": llm_calls,
    }


def guardrail_blocked_agent(state: MarketMindState):
    reason = state.get("final_response") or state.get("guardrail_reason", "Request blocked.")
    return {"final_response": reason, "messages": [AIMessage(content=reason)]}


# =========================================================
# Specialist agents
# =========================================================

def market_agent(state: MarketMindState):
    symbol = state.get("target_symbol", "").strip().upper()
    if not symbol:
        return {"market_results": "No valid stock symbol was identified."}
    try:
        data = _mcp("get_stock", {"symbol": symbol})
        return {
            "market_results": json.dumps(data, ensure_ascii=False, indent=2),
            "messages": [AIMessage(content=f"Live market data retrieved for {symbol}.")],
        }
    except Exception as exc:
        return {"market_results": f"Live market data unavailable for {symbol}: {exc}"}


def fundamental_agent(state: MarketMindState):
    symbol = state.get("target_symbol", "").strip().upper()
    if not symbol:
        return {"fundamental_results": "No valid stock symbol was identified."}
    try:
        result = {
            "financials": _mcp("get_financials", {"symbol": symbol, "period_type": "annual"}),
            "ratios": _mcp("get_ratios", {"symbol": symbol}),
        }
        return {
            "fundamental_results": json.dumps(result, ensure_ascii=False, indent=2),
            "messages": [AIMessage(content=f"Fundamentals retrieved for {symbol}.")],
        }
    except Exception as exc:
        return {"fundamental_results": f"Fundamental data unavailable for {symbol}: {exc}"}


def technical_agent(state: MarketMindState):
    symbol = state.get("target_symbol", "").strip().upper()
    if not symbol:
        return {"technical_results": "No valid stock symbol was identified."}
    try:
        result = {
            "technical_indicators": _mcp("get_technical_indicators", {"symbol": symbol}),
            "recent_prices": _mcp("get_prices", {"symbol": symbol}),
        }
        return {
            "technical_results": json.dumps(result, ensure_ascii=False, indent=2),
            "messages": [AIMessage(content=f"Technical data retrieved for {symbol}.")],
        }
    except Exception as exc:
        return {"technical_results": f"Technical data unavailable for {symbol}: {exc}"}


def news_agent(state: MarketMindState):
    symbol = state.get("target_symbol", "").strip().upper()
    query = state["user_query"]
    try:
        result = asyncio.run(tavily_mcp_search(
            f"Latest news from the last 7 days about {symbol} India stock/company, "
            f"including exchange/company announcements, earnings, contracts, regulatory events, "
            f"management updates and other material developments. User request: {query}. "
            "Prefer recent reliable sources and include publication dates when available."
        ))
        return {
            "news_results": str(result),
            "messages": [AIMessage(content=f"Latest web/news context retrieved for {symbol}.")],
        }
    except Exception as exc:
        return {"news_results": f"Live news retrieval unavailable: {exc}"}


def financial_research_agent(state: MarketMindState):
    """Use Tavily for web-based financial/company research.

    This is research-only: it never places trades and does not modify the
    virtual portfolio.
    """
    symbol = state.get("target_symbol", "").strip().upper()
    query = state["user_query"]
    if not symbol:
        return {
            "financial_research_results":
                "No valid stock symbol was identified for financial research."
        }

    research_query = (
        f"{symbol} India company financial research: business model, revenue and earnings trends, "
        f"profitability, valuation, debt, cash flow, competitive position, management, risks, "
        f"industry outlook and recent material developments. User request: {query}. "
        "Use reliable recent sources and distinguish reported facts from analysis."
    )
    try:
        result = asyncio.run(tavily_mcp_search(research_query))
        return {
            "financial_research_results": str(result),
            "messages": [AIMessage(
                content=f"Tavily financial research retrieved for {symbol}."
            )],
        }
    except Exception as exc:
        return {
            "financial_research_results":
                f"Financial research unavailable for {symbol}: {exc}"
        }


def comparison_agent(state: MarketMindState):
    symbol_1 = state.get("target_symbol", "").strip().upper()
    symbol_2 = state.get("target_symbol_2", "").strip().upper()
    if not symbol_1 or not symbol_2:
        return {"comparison_results": "Two valid stock symbols are required for comparison."}
    try:
        result = {
            "quotes": _mcp("get_quote", {"symbols": f"{symbol_1},{symbol_2}"}),
            "fundamentals_1": _mcp("get_ratios", {"symbol": symbol_1}),
            "fundamentals_2": _mcp("get_ratios", {"symbol": symbol_2}),
        }
        return {
            "comparison_results": json.dumps(result, ensure_ascii=False, indent=2),
            "messages": [AIMessage(content=f"Comparison data retrieved for {symbol_1} and {symbol_2}.")],
        }
    except Exception as exc:
        return {"comparison_results": f"Comparison data unavailable: {exc}"}


def risk_agent(state: MarketMindState):
    prompt = f"""
Assess risks using only the retrieved evidence below.
User request: {state['user_query']}
Market: {state.get('market_results', '')}
Fundamentals: {state.get('fundamental_results', '')}
Technical: {state.get('technical_results', '')}
News: {state.get('news_results', '')}
Financial research: {state.get('financial_research_results', '')}
Comparison: {state.get('comparison_results', '')}

Do not guarantee returns or future prices. State uncertainty when data is missing.
"""
    try:
        response = llm.invoke([
            SystemMessage(content="You are a cautious financial risk analyst."),
            HumanMessage(content=prompt),
        ])
        return {
            "risk_results": str(response.content),
            "messages": [AIMessage(content="Risk analysis generated.")],
        }
    except Exception as exc:
        return {"risk_results": f"Risk analysis unavailable: {exc}"}


# =========================================================
# Trade + HITL
# =========================================================

def trade_agent(state: MarketMindState):
    """Create a virtual trade preview using Angel One market data only.

    IMPORTANT: this node only reads market data. It never places a broker order.
    """
    symbol = state.get("target_symbol", "").strip().upper()
    action = state.get("trade_action", "").strip().upper()
    quantity = _safe_int(state.get("trade_quantity", 0))

    if action not in {"BUY", "SELL"}:
        message = "Trade action must be BUY or SELL."
        return {
            "trade_preview": message,
            "approval_request": "Trade cannot be prepared.",
            "trade_execution": "",
            "messages": [AIMessage(content=message)],
        }

    if quantity <= 0:
        message = "Quantity must be a positive whole number."
        return {
            "trade_preview": message,
            "approval_request": "Trade cannot be prepared.",
            "trade_execution": "",
            "messages": [AIMessage(content=message)],
        }

    if not symbol:
        message = (
            "I could not identify the stock symbol. "
            "Try for example: Buy 10 INFY."
        )
        return {
            "trade_preview": message,
            "approval_request": "Trade cannot be prepared.",
            "trade_execution": "",
            "messages": [AIMessage(content=message)],
        }

    try:
        # Angel One is READ-ONLY here: search + LTP only.
        quote_data = _mcp("angel_quote", {"symbol_or_company": symbol})
        price = _extract_close(quote_data, symbol)

        if price is None:
            raise RuntimeError(
                f"Angel One returned no usable LTP for {symbol}. "
                "Virtual trade was not prepared."
            )

        resolved_symbol = str(
            quote_data.get("symbol") if isinstance(quote_data, dict) else symbol
        ).upper().replace("-EQ", "")
        trading_symbol = str(
            quote_data.get("trading_symbol") if isinstance(quote_data, dict) else resolved_symbol
        )
        source = str(
            quote_data.get("source") if isinstance(quote_data, dict) else "Angel One SmartAPI"
        )

        total_value = float(price) * quantity

        preview = (
            f"### Virtual Trade Preview\n\n"
            f"- **Action:** {action}\n"
            f"- **Symbol:** {resolved_symbol}\n"
            f"- **Quantity:** {quantity}\n"
            f"- **Market price:** ₹{float(price):,.2f}\n"
            f"- **Estimated value:** ₹{total_value:,.2f}\n"
            f"- **Price source:** {source}\n\n"
            f"**Paper trading only:** approval will update the PostgreSQL "
            f"virtual portfolio. No Angel One order will be placed."
        )

        return {
            "target_symbol": resolved_symbol,
            "trade_price": float(price),
            "trade_source": source,
            "trade_trading_symbol": trading_symbol,
            "trade_preview": preview,
            "approval_request": (
                "Review the virtual trade above. Approve to update the "
                "PostgreSQL virtual portfolio. This does not place a real order."
            ),
            "messages": [AIMessage(content="Virtual trade preview created.")],
        }

    except Exception as exc:
        message = f"Could not prepare the virtual trade: {exc}"
        return {
            "trade_preview": message,
            "approval_request": "Trade cannot be prepared.",
            "trade_execution": message,
            "final_response": message,
            "messages": [AIMessage(content=message)],
        }

def human_approval_agent(state: MarketMindState):
    review = interrupt({
        "question": "Do you approve this virtual trade?",
        "trade_preview": state.get("trade_preview", ""),
        "symbol": state.get("target_symbol", ""),
        "action": state.get("trade_action", ""),
        "quantity": state.get("trade_quantity", 0),
        "approval_request": state.get("approval_request", ""),
        "expected_response": {"approved": True, "feedback": "Optional feedback"},
    })
    return {
        "approved": bool(review.get("approved", False)),
        "human_feedback": str(review.get("feedback", "")).strip(),
        "messages": [AIMessage(content="Human approval step completed.")],
    }


def execute_trade(state: MarketMindState):
    """Commit a paper trade to PostgreSQL. Never sends a broker order."""
    symbol = state.get("target_symbol", "").strip().upper()
    action = state.get("trade_action", "").strip().upper()
    quantity = _safe_int(state.get("trade_quantity", 0))
    preview_price = state.get("trade_price")

    if not state.get("approved", False):
        message = "Virtual trade rejected. No portfolio changes were made."
        return {
            "trade_execution": message,
            "final_response": message,
            "messages": [AIMessage(content=message)],
        }

    if not symbol or action not in {"BUY", "SELL"} or quantity <= 0:
        message = (
            "Invalid virtual trade request. "
            f"Action={action or 'missing'}, "
            f"Symbol={symbol or 'missing'}, "
            f"Quantity={quantity}. No portfolio changes were made."
        )
        return {
            "trade_execution": message,
            "final_response": message,
            "messages": [AIMessage(content=message)],
        }

    try:
        price = float(preview_price)
    except (TypeError, ValueError):
        price = 0.0

    if price <= 0:
        message = (
            "The approved virtual trade has no valid market price. "
            "No portfolio changes were made."
        )
        return {
            "trade_execution": message,
            "final_response": message,
            "messages": [AIMessage(content=message)],
        }

    total_value = price * quantity

    # Use a real DB transaction so cash, holdings and trade history either
    # all change together or none of them change.
    conn = _db_connection(autocommit=False)

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT cash FROM virtual_cash WHERE id=1 FOR UPDATE")
            cash_row = cur.fetchone()
            if cash_row is None:
                raise RuntimeError("Virtual cash account is not initialized.")

            virtual_cash = float(cash_row["cash"])

            cur.execute(
                """
                SELECT quantity, average_price
                FROM virtual_portfolio
                WHERE symbol=%s
                FOR UPDATE
                """,
                (symbol,),
            )
            holding = cur.fetchone()

            current_quantity = int(holding["quantity"]) if holding else 0
            current_average = float(holding["average_price"]) if holding else 0.0

            if action == "BUY":
                if virtual_cash < total_value:
                    message = (
                        f"Insufficient virtual cash. Available: ₹{virtual_cash:,.2f}; "
                        f"required: ₹{total_value:,.2f}. No portfolio changes were made."
                    )
                    conn.rollback()
                    return {
                        "trade_execution": message,
                        "final_response": message,
                        "messages": [AIMessage(content=message)],
                    }

                new_quantity = current_quantity + quantity
                new_average = (
                    price if current_quantity == 0
                    else ((current_quantity * current_average) + (quantity * price)) / new_quantity
                )

                cur.execute(
                    """
                    INSERT INTO virtual_portfolio (symbol, quantity, average_price)
                    VALUES (%s, %s, %s)
                    ON CONFLICT(symbol) DO UPDATE SET
                        quantity=EXCLUDED.quantity,
                        average_price=EXCLUDED.average_price,
                        updated_at=NOW()
                    """,
                    (symbol, new_quantity, new_average),
                )

                cur.execute(
                    """
                    UPDATE virtual_cash
                    SET cash=cash-%s, updated_at=NOW()
                    WHERE id=1
                    """,
                    (total_value,),
                )
                realized_pnl = 0.0

            else:
                if current_quantity < quantity:
                    message = (
                        f"Insufficient virtual holdings: you have {current_quantity} "
                        f"share(s) of {symbol}, but requested to sell {quantity}. "
                        "No portfolio changes were made."
                    )
                    conn.rollback()
                    return {
                        "trade_execution": message,
                        "final_response": message,
                        "messages": [AIMessage(content=message)],
                    }

                new_quantity = current_quantity - quantity
                realized_pnl = (price - current_average) * quantity

                if new_quantity == 0:
                    cur.execute("DELETE FROM virtual_portfolio WHERE symbol=%s", (symbol,))
                else:
                    cur.execute(
                        """
                        UPDATE virtual_portfolio
                        SET quantity=%s, updated_at=NOW()
                        WHERE symbol=%s
                        """,
                        (new_quantity, symbol),
                    )

                cur.execute(
                    """
                    UPDATE virtual_cash
                    SET cash=cash+%s, updated_at=NOW()
                    WHERE id=1
                    """,
                    (total_value,),
                )

            cur.execute(
                """
                INSERT INTO trades_history
                    (symbol, action, quantity, price, total_value, realized_pnl)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (symbol, action, quantity, price, total_value, realized_pnl),
            )
            trade_row = cur.fetchone()
            trade_id = int(trade_row["id"])

            cur.execute("SELECT cash FROM virtual_cash WHERE id=1")
            new_cash = float(cur.fetchone()["cash"])

        conn.commit()

        message = (
            f"✅ Virtual {action} executed: {quantity} {symbol} share(s) "
            f"at ₹{price:,.2f}. Virtual value: ₹{total_value:,.2f}. "
            f"Trade ID: #{trade_id}. Remaining virtual cash: ₹{new_cash:,.2f}."
        )
        if action == "SELL":
            message += f" Realized virtual P&L: ₹{realized_pnl:,.2f}."
        message += " No real-money order was placed."

        return {
            "trade_execution": message,
            "final_response": message,
            "virtual_cash": new_cash,
            "messages": [AIMessage(content=message)],
        }

    except Exception as exc:
        conn.rollback()
        message = f"Virtual trade was not executed: {exc}"
        return {
            "trade_execution": message,
            "final_response": message,
            "messages": [AIMessage(content=message)],
        }
    finally:
        conn.close()


# =========================================================
# Final response
# =========================================================

def final_agent(state: MarketMindState):
    if state.get("intent_type") == "trade" and state.get("trade_execution"):
        return {"final_response": state["trade_execution"]}

    prompt = f"""
Answer the user's MarketMind AI request concisely.

User: {state['user_query']}
Market: {state.get('market_results', '')}
Fundamentals: {state.get('fundamental_results', '')}
Technical: {state.get('technical_results', '')}
News: {state.get('news_results', '')}
Financial research: {state.get('financial_research_results', '')}
Comparison: {state.get('comparison_results', '')}
Risk: {state.get('risk_results', '')}

Rules:
- Never invent current prices or financial metrics.
- If live data is unavailable, say so.
- Keep the answer preferably under 10 lines.
- Do not guarantee returns or future prices.
- Distinguish retrieved facts from interpretation.
"""
    response = llm.invoke([
        SystemMessage(content="You are the final MarketMind financial assistant."),
        HumanMessage(content=prompt),
    ])
    return {"final_response": str(response.content), "messages": [response]}


# =========================================================
# Routing + graph
# =========================================================

ROUTE_MAP = {
    "guardrail_blocked": "guardrail_blocked",
    "market_agent": "market_agent",
    "fundamental_agent": "fundamental_agent",
    "technical_agent": "technical_agent",
    "news_agent": "news_agent",
    "comparison_agent": "comparison_agent",
    "risk_agent": "risk_agent",
    "trade_agent": "trade_agent",
    "final_agent": "final_agent",
    "human_approval": "human_approval",
}


def _selected_agents(state: MarketMindState) -> list[str]:
    selected = state.get("selected_agents", [])
    return [a for a in AGENT_ORDER if a in selected]


def route_from_supervisor(state: MarketMindState) -> str:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"
    selected = _selected_agents(state)
    return selected[0] if selected else "market_agent"


def route_after_agent(current_agent: str):
    def route(state: MarketMindState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)
        for next_agent in AGENT_ORDER[current_index + 1:]:
            if next_agent in selected:
                return next_agent
        if state.get("intent_type") == "trade":
            return "human_approval"
        return "final_agent"
    return route


graph = StateGraph(MarketMindState)
graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node("market_agent", market_agent)
graph.add_node("fundamental_agent", fundamental_agent)
graph.add_node("technical_agent", technical_agent)
graph.add_node("news_agent", news_agent)
graph.add_node("financial_research_agent", financial_research_agent)
graph.add_node("comparison_agent", comparison_agent)
graph.add_node("risk_agent", risk_agent)
graph.add_node("trade_agent", trade_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node("execute_trade", execute_trade)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor, ROUTE_MAP)

for agent in [
    "market_agent", "fundamental_agent", "technical_agent",
    "news_agent", "financial_research_agent", "comparison_agent", "risk_agent",
]:
    graph.add_conditional_edges(
        agent,
        route_after_agent(agent),
        ROUTE_MAP,
    )

graph.add_edge("trade_agent", "human_approval")
graph.add_edge("human_approval", "execute_trade")
graph.add_edge("execute_trade", END)
graph.add_edge("final_agent", END)
graph.add_edge("guardrail_blocked", END)

_conn = _db_connection()
checkpointer = PostgresSaver(_conn)
checkpointer.setup()
marketmind_graph = graph.compile(checkpointer=checkpointer)


# =========================================================
# Streamlit helpers
# =========================================================

def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None
    first = interrupts[0]
    payload = getattr(first, "value", first)
    return payload if isinstance(payload, dict) else {"value": payload}


def invoke_marketmind(query: str, thread_id: str) -> dict[str, Any]:
    result = marketmind_graph.invoke(
        {
            "user_query": query,
            "messages": [HumanMessage(content=query)],
        },
        config=_config(thread_id),
    )
    return _serialize_result(result, thread_id)


def resume_marketmind(thread_id: str, approved: bool, feedback: str = "") -> dict[str, Any]:
    result = marketmind_graph.invoke(
        interrupt_resume(approved, feedback),
        config=_config(thread_id),
    )
    return _serialize_result(result, thread_id)


def interrupt_resume(approved: bool, feedback: str):
    from langgraph.types import Command
    return Command(resume={"approved": approved, "feedback": feedback})


def _serialize_result(result: dict[str, Any], thread_id: str) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    payload = _interrupt_payload(result)
    if payload:
        answer = payload.get("trade_preview") or "Human approval required."

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": payload is not None,
        "approval_request": payload.get("approval_request", "") if payload else result.get("approval_request", ""),
        "trade_preview": payload.get("trade_preview", "") if payload else result.get("trade_preview", ""),
        "trade_execution": result.get("trade_execution", ""),
        "trade_price": result.get("trade_price"),
        "virtual_cash": result.get("virtual_cash", get_virtual_cash()),
        "market_results": result.get("market_results", ""),
        "fundamental_results": result.get("fundamental_results", ""),
        "technical_results": result.get("technical_results", ""),
        "news_results": result.get("news_results", ""),
        "financial_research_results": result.get("financial_research_results", ""),
        "comparison_results": result.get("comparison_results", ""),
        "risk_results": result.get("risk_results", ""),
    }
