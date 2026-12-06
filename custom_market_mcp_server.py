import os
from pathlib import Path
from typing import Any

import requests
import time
import pyotp
from SmartApi import SmartConnect
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

mcp = FastMCP("MarketMind Stock MCP Server")

BHARATSTOCK_API_KEY = os.getenv("BHARATSTOCK_API_KEY")
BHARATSTOCK_BASE_URL = os.getenv(
    "BHARATSTOCK_BASE_URL",
    "https://bharatstockapi.com",
).rstrip("/")

# Angel One is used ONLY for market-data lookup/price discovery.
# This project deliberately does NOT call placeOrder(), modifyOrder(),
# cancelOrder(), or any other broker order endpoint.
ANGEL_API_KEY = os.getenv("ANGEL_API_KEY", "").strip()
ANGEL_CLIENT_ID = os.getenv("ANGEL_CLIENT_ID", "").strip()
ANGEL_PASSWORD = os.getenv("ANGEL_PASSWORD", "").strip()
ANGEL_TOTP_KEY = os.getenv("ANGEL_TOTP_KEY", "").strip()

_angel_client = None
_angel_session_at = 0.0

REQUEST_TIMEOUT_SECONDS = 20


def _get_api_key() -> str:
    if not BHARATSTOCK_API_KEY:
        raise RuntimeError(
            "BHARATSTOCK_API_KEY is missing from the project .env file."
        )
    return BHARATSTOCK_API_KEY


def _request_json(
    path: str,
    params: dict[str, Any] | None = None,
    requires_key: bool = True,
) -> Any:
    headers = {"X-API-Key": _get_api_key()} if requires_key else {}

    try:
        response = requests.get(
            f"{BHARATSTOCK_BASE_URL}{path}",
            params=params or {},
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        details = ""
        failed_response = getattr(exc, "response", None)
        if failed_response is not None:
            details = f" Response: {failed_response.text[:500]}"
        raise RuntimeError(
            f"BharatStock request failed: {exc}.{details}"
        ) from exc




def _angel_login() -> SmartConnect:
    """Create/reuse an Angel One session for read-only market-data calls."""
    global _angel_client, _angel_session_at

    if not all([ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PASSWORD, ANGEL_TOTP_KEY]):
        raise RuntimeError(
            "Angel One market-data credentials are missing. Set "
            "ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PASSWORD and ANGEL_TOTP_KEY."
        )

    # Re-authenticate periodically instead of logging in for every quote.
    if _angel_client is not None and (time.time() - _angel_session_at) < 20 * 60:
        return _angel_client

    client = SmartConnect(api_key=ANGEL_API_KEY)
    totp = pyotp.TOTP(ANGEL_TOTP_KEY).now()
    session = client.generateSession(ANGEL_CLIENT_ID, ANGEL_PASSWORD, totp)

    if not isinstance(session, dict) or not session.get("status"):
        message = session.get("message", "Unknown Angel One login error") if isinstance(session, dict) else str(session)
        raise RuntimeError(f"Angel One login failed: {message}")

    _angel_client = client
    _angel_session_at = time.time()
    return client


def _angel_search(query: str) -> list[dict[str, Any]]:
    client = _angel_login()
    response = client.searchScrip("NSE", query.strip())
    if not isinstance(response, dict) or not response.get("status"):
        return []
    data = response.get("data") or []
    return data if isinstance(data, list) else []


def _angel_resolve_equity(query: str) -> dict[str, Any]:
    candidates = _angel_search(query)
    if not candidates:
        raise RuntimeError(f"Angel One could not find an NSE equity for '{query}'.")

    # Prefer the normal cash-equity instrument (e.g. INFY-EQ).
    for item in candidates:
        trading_symbol = str(item.get("tradingsymbol", ""))
        if trading_symbol.upper().endswith("-EQ"):
            return item

    return candidates[0]


def _angel_quote(query: str) -> dict[str, Any]:
    instrument = _angel_resolve_equity(query)
    trading_symbol = str(
        instrument.get("tradingsymbol") or instrument.get("tradingSymbol") or ""
    )
    token = str(instrument.get("symboltoken") or instrument.get("symbolToken") or "")
    exchange = str(instrument.get("exchange") or "NSE")

    if not trading_symbol or not token:
        raise RuntimeError(f"Angel One returned an incomplete instrument for '{query}'.")

    client = _angel_login()
    response = client.ltpData(exchange, trading_symbol, token)

    if not isinstance(response, dict) or not response.get("status"):
        message = response.get("message", "No quote returned") if isinstance(response, dict) else str(response)
        raise RuntimeError(f"Angel One quote failed for {query}: {message}")

    data = response.get("data") or {}
    ltp = data.get("ltp")
    if ltp is None:
        raise RuntimeError(f"Angel One returned no LTP for {trading_symbol}.")

    return {
        "source": "Angel One SmartAPI",
        "exchange": exchange,
        "symbol": trading_symbol.replace("-EQ", ""),
        "trading_symbol": trading_symbol,
        "symboltoken": token,
        "ltp": float(ltp),
        "open": data.get("open"),
        "high": data.get("high"),
        "low": data.get("low"),
        "close": data.get("close"),
    }

def _clean_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not symbol:
        raise ValueError("symbol cannot be empty")
    return symbol


@mcp.tool()
def angel_search_stock(query: str) -> list[dict[str, Any]]:
    """Resolve a company/ticker using Angel One's NSE instrument search."""
    return _angel_search(query)


@mcp.tool()
def angel_quote(symbol_or_company: str) -> dict[str, Any]:
    """Return Angel One LTP for an NSE equity. Read-only; never places an order."""
    return _angel_quote(symbol_or_company)


@mcp.tool()
def get_stock(symbol: str) -> dict[str, Any]:
    """Return company information and latest available EOD price."""
    return _request_json(f"/v1/stocks/{_clean_symbol(symbol)}")


@mcp.tool()
def get_quote(symbols: str) -> Any:
    """Return latest price snapshots for comma-separated NSE/BSE symbols."""
    cleaned = ",".join(
        _clean_symbol(item)
        for item in symbols.split(",")
        if item.strip()
    )
    if not cleaned:
        raise ValueError("At least one symbol is required.")
    return _request_json("/v1/stocks/quotes", {"symbols": cleaned})


@mcp.tool()
def get_financials(symbol: str, period_type: str = "annual") -> Any:
    """Return annual or quarterly P&L, balance-sheet and cash-flow data."""
    symbol = _clean_symbol(symbol)
    period_type = period_type.strip().lower()
    if period_type not in {"annual", "quarterly"}:
        raise ValueError("period_type must be annual or quarterly.")
    return _request_json(
        f"/v1/stocks/{symbol}/financials",
        {"period_type": period_type, "page": 1, "page_size": 10},
    )


@mcp.tool()
def get_ratios(symbol: str) -> dict[str, Any]:
    """Return current valuation and profitability ratios."""
    return _request_json(f"/v1/stocks/{_clean_symbol(symbol)}/ratios")


@mcp.tool()
def get_prices(
    symbol: str,
    from_date: str = "",
    to_date: str = "",
) -> Any:
    """Return historical daily prices."""
    symbol = _clean_symbol(symbol)
    params: dict[str, Any] = {"page": 1, "page_size": 100}
    if from_date.strip():
        params["from"] = from_date.strip()
    if to_date.strip():
        params["to"] = to_date.strip()
    return _request_json(f"/v1/stocks/{symbol}/prices", params)


@mcp.tool()
def get_technical_indicators(symbol: str) -> Any:
    """Return SMA, EMA, RSI and MACD indicators."""
    return _request_json(
        f"/v1/stocks/{_clean_symbol(symbol)}/technical-indicators",
        {"sma_period": 20, "ema_period": 20, "rsi_period": 14},
    )


@mcp.tool()
def search_stocks(query: str) -> Any:
    """Search stock symbols and company names."""
    query = query.strip()
    if not query:
        raise ValueError("query cannot be empty")
    return _request_json("/v1/search", {"q": query, "limit": 10})


@mcp.tool()
def get_movers(category: str = "gainers", limit: int = 10) -> Any:
    """Return top gainers, losers or active stocks."""
    category = category.strip().lower()
    if category not in {"gainers", "losers", "active"}:
        raise ValueError("category must be gainers, losers or active.")
    return _request_json(
        "/v1/movers",
        {"category": category, "limit": max(1, min(limit, 100))},
    )


@mcp.tool()
def get_fii_dii(latest: bool = True) -> Any:
    """Return latest or recent FII/DII market activity."""
    return _request_json(
        "/v1/market/fii-dii",
        {"latest": latest, "limit": 30},
    )


@mcp.tool()
def get_data_status() -> dict[str, Any]:
    """Return BharatStock public data freshness/correctness status."""
    return _request_json("/v1/status", requires_key=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
