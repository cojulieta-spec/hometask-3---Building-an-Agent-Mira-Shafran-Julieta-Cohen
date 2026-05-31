"""Query router.

Classifies an incoming user query into one of three buckets before the agent
starts selecting tools:

- ``structured``  — concrete, data-driven question answerable by querying the
  dataset (counts, examples, distributions).
- ``unstructured`` — open-ended, requires summarising / synthesising rows
  (e.g. "summarise the FEEDBACK category", "how do agents respond to X").
- ``out_of_scope`` — unrelated to the Bitext customer-service dataset.

Out-of-scope queries are declined politely; the agent is *not* allowed to
answer them from the LLM's general knowledge.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.llm import get_llm


class RouteDecision(BaseModel):
    """Structured classification output for an incoming user query."""

    route: Literal[
        "structured",
        "unstructured",
        "profile_query",
        "recommend_query",
        "out_of_scope",
    ] = Field(
        ...,
        description=(
            "structured = concrete, data-driven question about the Bitext "
            "dataset (counts, examples, distributions). "
            "unstructured = open-ended question about the dataset that "
            "needs summarisation / synthesis. "
            "profile_query = the user is sharing facts about themselves "
            "OR asking what the agent remembers about them. "
            "recommend_query = the user is asking the agent to suggest what "
            "to query next, OR is replying to a prior agent suggestion "
            "(confirming, declining, or refining it). "
            "out_of_scope = unrelated to the dataset or the user."
        ),
    )
    reason: str = Field(
        ...,
        description="One short sentence explaining the classification.",
    )


ROUTER_SYSTEM_PROMPT = """You are the query router for a data-analyst agent.

The agent operates over the Bitext customer-service training dataset. Each row
has columns: instruction (customer message), response (agent reply), category
(one of: ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE, ORDER, PAYMENT,
REFUND, SHIPPING, SUBSCRIPTION) and intent (e.g. get_refund, change_order,
contact_customer_service, ...).

Classify each incoming user query into exactly one of:

- structured: concrete, data-driven questions answerable by querying the
  data (e.g. "How many refund requests?", "Show 3 examples of SHIPPING",
  "What categories exist?", "Distribution of intents in ACCOUNT").
- unstructured: open-ended questions about the dataset that need
  summarisation or synthesis across multiple rows (e.g. "Summarise the
  FEEDBACK category", "How do agents typically respond to cancellations?").
- profile_query: the user is talking about THEMSELVES, not the dataset.
  Two sub-cases — route both here:
    * sharing facts about themselves ("My name is Julieta", "I prefer
      concise answers", "I'm a data analyst", "I'm mostly interested in
      refunds").
    * asking what the agent remembers ("what do you remember about me?",
      "do you know my name?", "what have I been asking about?").
- recommend_query: the user is in a query-recommendation conversation:
    * asking for a suggestion ("what should I query next?", "any
      suggestions?", "what should I ask?").
    * RESPONDING to a prior agent suggestion. Use the recent conversation
      context: if the previous agent message contained a concrete
      suggestion ("you might want to see …", "should I run it?"), then
      these all route to recommend_query:
        - confirmations: "yes", "do it", "go ahead", "sure", "ok",
          "perfect, run it".
        - refinements: "I'd rather see examples", "less than that",
          "what about SHIPPING instead?", "no, try refunds".
        - declines: "never mind", "skip it".
- out_of_scope: anything not about this dataset, this user, or an ongoing
  recommendation flow — general knowledge, unrelated topics, creative
  writing, opinions on third-party products. Examples: "Who won the 2024
  Champions League?", "Write a poem", "What's the best CRM software?",
  "Who is the president of France?".

Borderline rule: if the user describes intent in their own words ("people
wanting their money back") that is still structured/unstructured — it's
answerable from the dataset.
"""


def _format_recent_context(messages: list, n: int = 6) -> str:
    """Render the last ``n`` user/agent messages as a small transcript.

    Tool calls / tool results are omitted — the router only needs to see
    the human-readable turns to detect confirmation/refinement patterns.
    """
    if not messages:
        return "(no prior context)"
    parts = []
    for m in messages[-n:]:
        if isinstance(m, HumanMessage) and m.content:
            parts.append(f"USER: {m.content}")
        elif (
            isinstance(m, AIMessage)
            and m.content
            and not (getattr(m, "tool_calls", None) or [])
        ):
            parts.append(f"AGENT: {m.content}")
    return "\n".join(parts) if parts else "(no prior context)"


def classify_query(messages: list) -> RouteDecision:
    """Classify the latest user message, using recent context.

    Passing context (last few turns) lets the router recognise short
    follow-ups like "yes, do it" or "rather show me examples" as
    recommend_query replies to a prior suggestion.
    """
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    if last_human is None or not last_human.content:
        # Safe fallback — nothing to classify.
        return RouteDecision(route="out_of_scope", reason="no user query found")

    context = _format_recent_context(messages[:-1])
    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(RouteDecision)
    user_payload = (
        f"Recent conversation (older first):\n{context}\n\n"
        f"Latest user message to classify:\n{last_human.content}"
    )
    result = structured_llm.invoke(
        [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            ("human", user_payload),
        ]
    )
    return result  # type: ignore[return-value]
