"""FastMCP server exposing the Bitext data-analyst tools.

Run with:

    python mcp_server.py            # stdio transport (default)

Or with the fastmcp CLI:

    fastmcp run mcp_server.py

The four tools below wrap the same dataset helpers used by the LangGraph
agent, so any MCP client (Claude Desktop, custom Python client, etc.) can
call them directly without going through the agent. They share the same
input validation as the agent tools (unknown / mismatched category and
intent names raise informative errors).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastmcp import FastMCP

from src.dataset import get_dataframe, unique_categories
from src.tools import _validate_category, _validate_intent

mcp = FastMCP("Bitext Customer Service Data Analyst")


@mcp.tool
def list_categories() -> List[str]:
    """List all unique top-level categories in the Bitext customer-service dataset.

    Returns the canonical (uppercase) category names — call this first when
    you don't know the valid set.
    """
    return unique_categories()


@mcp.tool
def count_rows(
    category: Optional[str] = None, intent: Optional[str] = None
) -> int:
    """Count how many rows match the given filters.

    Pass neither argument for the total. Pass ``category`` and/or ``intent``
    to count a subset (e.g. category='REFUND', intent='get_refund').
    """
    cat = _validate_category(category)
    itn = _validate_intent(intent, category=cat)
    df = get_dataframe()
    if cat:
        df = df[df["category"] == cat]
    if itn:
        df = df[df["intent"] == itn]
    return int(len(df))


@mcp.tool
def get_examples(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    n: int = 3,
    offset: int = 0,
) -> List[Dict[str, str]]:
    """Return up to ``n`` example rows from the dataset, optionally filtered.

    Each example is a dict with keys: instruction, response, category, intent.
    Use ``offset`` to paginate ("show me 3 more" → offset += previous n).
    """
    cat = _validate_category(category)
    itn = _validate_intent(intent, category=cat)
    df = get_dataframe()
    if cat:
        df = df[df["category"] == cat]
    if itn:
        df = df[df["intent"] == itn]
    if df.empty:
        return []
    sample = df.iloc[offset : offset + n]
    return [
        {
            "instruction": str(row["instruction"]),
            "response": str(row["response"]),
            "category": str(row["category"]),
            "intent": str(row["intent"]),
        }
        for _, row in sample.iterrows()
    ]


@mcp.tool
def intent_distribution(category: str) -> Dict[str, int]:
    """Return a mapping of intent -> row count within a given category."""
    cat = _validate_category(category)
    df = get_dataframe()
    df = df[df["category"] == cat]
    counts = df["intent"].value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


if __name__ == "__main__":
    mcp.run()
