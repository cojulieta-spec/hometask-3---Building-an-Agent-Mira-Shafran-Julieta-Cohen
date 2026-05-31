"""Tools exposed to the data-analyst agent.

Each tool has:
- a clear, unique name,
- a docstring (used by the LLM as the tool description),
- an explicit Pydantic ``args_schema`` declaring its input parameters,
- a typed return value.

A few well-designed tools beat many poorly described ones.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.dataset import get_dataframe, unique_categories, unique_intents


_NULLISH = {"", "null", "none"}


def _is_nullish(value: str | None) -> bool:
    """True if ``value`` is Python None or the literal strings 'null' / 'none' / ''.

    LLMs (Llama-3.3 in particular) sometimes serialise an absent Optional
    field as the string ``"null"`` instead of omitting it. Treat those as
    'no filter' to keep the agent fluent across turns.
    """
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in _NULLISH


def _validate_category(category: str | None) -> str | None:
    """Normalise + validate a category name. Raises ValueError on mismatch."""
    if _is_nullish(category):
        return None
    norm = category.strip().upper()
    valid = set(unique_categories())
    if norm not in valid:
        raise ValueError(
            f"Unknown category {category!r}. Valid categories are: "
            f"{sorted(valid)}. Call list_categories first if unsure."
        )
    return norm


def _validate_intent(intent: str | None, category: str | None = None) -> str | None:
    """Normalise + validate an intent name. Raises ValueError on mismatch.

    If ``category`` is also given, the intent must exist *within* that
    category — otherwise filtering by both yields an empty result, which is
    almost always a sign that the caller has the wrong mental model.
    """
    if _is_nullish(intent):
        return None
    norm = intent.strip().lower()
    # First check the category-scoped validity, since that's the most
    # specific (and therefore most useful) error.
    if category is not None:
        valid_in_cat = set(unique_intents(category))
        if norm not in valid_in_cat:
            raise ValueError(
                f"Intent {intent!r} does not exist within category {category!r}. "
                f"Intents available in {category!r}: {sorted(valid_in_cat)}. "
                f"Either drop the category filter or pick a matching intent."
            )
        return norm
    # No category given — check global validity.
    valid = set(unique_intents())
    if norm not in valid:
        raise ValueError(
            f"Unknown intent {intent!r}. Call list_intents (optionally with a "
            f"category) to see the valid intent names."
        )
    return norm


# ---------------------------------------------------------------------------
# Pydantic input schemas
# ---------------------------------------------------------------------------


class _NoArgs(BaseModel):
    """No arguments."""


class ListIntentsArgs(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description=(
            "Optional category name (case-insensitive, e.g. 'REFUND', 'ACCOUNT'). "
            "If omitted, returns intents across the whole dataset."
        ),
    )


class CountRowsArgs(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter, e.g. 'REFUND' (case-insensitive).",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Optional intent filter, e.g. 'get_refund' (case-insensitive).",
    )


class IntentDistributionArgs(BaseModel):
    category: str = Field(
        ...,
        description="Category whose intent distribution to compute, e.g. 'ACCOUNT'.",
    )


class GetExamplesArgs(BaseModel):
    category: Optional[str] = Field(
        default=None, description="Optional category filter, e.g. 'SHIPPING'."
    )
    intent: Optional[str] = Field(
        default=None, description="Optional intent filter, e.g. 'get_refund'."
    )
    n: int = Field(
        default=3,
        ge=1,
        le=20,
        description="How many example rows to return (1-20). Default 3.",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of rows to skip before returning. Use this for follow-up "
            "queries like 'show me N more' — e.g. if you previously returned "
            "n=3 with offset=0, call again with the same filters and "
            "offset=3 to get the next 3 rows."
        ),
    )


class SearchInstructionsArgs(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Free-text query to search for in customer instructions. Case-insensitive "
            "substring match. Use this for semantic-ish lookups like 'money back' or "
            "'late delivery' when the user describes intent in their own words."
        ),
    )
    n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Max number of matching example rows to return (1-20). Default 5.",
    )


class SampleResponsesArgs(BaseModel):
    category: Optional[str] = Field(
        default=None, description="Optional category filter."
    )
    intent: Optional[str] = Field(default=None, description="Optional intent filter.")
    n: int = Field(
        default=10,
        ge=1,
        le=50,
        description=(
            "Number of agent responses to sample (1-50). Use a larger sample when "
            "summarising how agents respond, smaller when you just need flavour."
        ),
    )


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


@tool("list_categories", args_schema=_NoArgs)
def list_categories_tool() -> List[str]:
    """List all unique top-level categories in the Bitext customer-service dataset.

    Use this first whenever the user asks "what categories exist" or you need to
    know the valid set of categories before filtering.
    """
    return unique_categories()


@tool("list_intents", args_schema=ListIntentsArgs)
def list_intents_tool(category: Optional[str] = None) -> List[str]:
    """List unique intents in the dataset, optionally filtered to one category.

    Useful for "what intents are in CATEGORY X" or to discover valid intent
    names before calling count_rows / get_examples.
    """
    cat = _validate_category(category)
    return unique_intents(cat)


@tool("count_rows", args_schema=CountRowsArgs)
def count_rows_tool(
    category: Optional[str] = None, intent: Optional[str] = None
) -> int:
    """Count how many rows in the dataset match the given category and/or intent filter.

    Pass neither argument to get the total row count. Pass one or both to count
    a subset (e.g. category='REFUND' to count refund-related rows, or
    intent='get_refund' for the specific 'get_refund' intent).
    """
    cat = _validate_category(category)
    itn = _validate_intent(intent, category=cat)
    df = get_dataframe()
    if cat:
        df = df[df["category"] == cat]
    if itn:
        df = df[df["intent"] == itn]
    return int(len(df))


@tool("category_distribution", args_schema=_NoArgs)
def category_distribution_tool() -> Dict[str, int]:
    """Return a mapping of category -> number of rows for every category in the dataset.

    Use this to answer "what's the distribution of categories" or to compare
    category sizes.
    """
    df = get_dataframe()
    counts = df["category"].value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


@tool("intent_distribution", args_schema=IntentDistributionArgs)
def intent_distribution_tool(category: str) -> Dict[str, int]:
    """Return a mapping of intent -> row count *within a given category*.

    Use this for "what's the distribution of intents in the ACCOUNT category".
    The category argument is required.
    """
    cat = _validate_category(category)
    df = get_dataframe()
    df = df[df["category"] == cat]
    counts = df["intent"].value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


@tool("get_examples", args_schema=GetExamplesArgs)
def get_examples_tool(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    n: int = 3,
    offset: int = 0,
) -> List[Dict[str, str]]:
    """Return up to ``n`` example rows from the dataset, optionally filtered.

    Each example is a dict with keys: instruction, response, category, intent.
    Use this for "show me N examples of CATEGORY/INTENT" queries, or to pull
    raw rows for downstream summarisation. For "show me N more" follow-ups,
    keep the same filters and bump ``offset`` by the previous ``n``.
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


@tool("search_instructions", args_schema=SearchInstructionsArgs)
def search_instructions_tool(query: str, n: int = 5) -> List[Dict[str, str]]:
    """Case-insensitive substring search over the customer ``instruction`` column.

    Use this when the user describes intent in their own words ("people wanting
    their money back", "complaints about late delivery") rather than using
    canonical intent / category names. Returns up to ``n`` matching rows, each
    with instruction, response, category, intent.
    """
    df = get_dataframe()
    mask = df["instruction"].str.contains(query, case=False, na=False, regex=False)
    matches = df[mask].head(n)
    return [
        {
            "instruction": str(row["instruction"]),
            "response": str(row["response"]),
            "category": str(row["category"]),
            "intent": str(row["intent"]),
        }
        for _, row in matches.iterrows()
    ]


@tool("sample_responses", args_schema=SampleResponsesArgs)
def sample_responses_tool(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    n: int = 10,
) -> List[str]:
    """Return up to ``n`` agent responses (no instructions), optionally filtered.

    Optimised for summarisation queries like "how do agents typically respond
    to cancellation requests" — strips out customer instructions so the LLM
    can focus on response patterns.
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
    return [str(r) for r in df["response"].head(n).tolist()]


ALL_TOOLS = [
    list_categories_tool,
    list_intents_tool,
    count_rows_tool,
    category_distribution_tool,
    intent_distribution_tool,
    get_examples_tool,
    search_instructions_tool,
    sample_responses_tool,
]
