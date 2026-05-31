"""LangGraph ReAct agent for the Bitext customer-service dataset.

Graph shape:

    START
      │
      ▼
    router ── out_of_scope ──▶ decline ──▶ END
      │
      └── structured / unstructured ──▶ agent_llm ◀──┐
                                          │          │
                                          ├─ tool_calls? ─▶ tools ──┘  (loop, with max-iter guard)
                                          │
                                          └─ no tool_calls ──▶ END

If the agent has not produced a final answer within ``MAX_ITERATIONS`` LLM
turns, a graceful fallback message is returned instead of looping forever.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.llm import get_llm
from src.profile import (
    format_profile_for_prompt,
    load_profile,
    update_profile,
)
from src.router import RouteDecision, classify_query
from src.tools import ALL_TOOLS

MAX_ITERATIONS = 12

AGENT_SYSTEM_PROMPT = """You are a data-analyst agent for the Bitext
customer-service training dataset. Use the provided tools to answer the
user's question; never invent data.

Dataset columns: instruction (customer message), response (agent reply),
category (UPPERCASE — one of: ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK,
INVOICE, ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION), intent
(lowercase snake_case, e.g. get_refund, change_order).

How to work:
- Pick the right tool: count_rows for counts; get_examples for example rows;
  category_distribution / intent_distribution for distributions;
  search_instructions for free-text / paraphrased lookups; sample_responses
  for summarising how agents reply.
- Chain tools when needed. If the user gives a paraphrase, first call
  list_categories or list_intents or search_instructions to find the
  canonical name, then run the analytical tool.
- For summarisation questions, fetch ~10–20 representative rows with
  sample_responses or get_examples, then synthesise the answer.

Follow-up queries (IMPORTANT — read carefully):
Before calling any tool, scan the prior assistant tool_calls in this
conversation. For "more / another N / keep going"-style follow-ups,
serve them with EXACTLY ONE tool call computed from history:

  1. Locate the most recent get_examples tool_call.
  2. Reuse its category, intent, and n EXACTLY.
  3. Set offset = (previous offset) + (previous n).
  4. Call get_examples once with those args. Do not retry with offset=0.

Worked example:
  Turn 1 user: "Show me 3 examples from REFUND."
  Turn 1 you : get_examples(category="REFUND", n=3, offset=0)
  Turn 2 user: "Show me 3 more."
  Turn 2 you : get_examples(category="REFUND", n=3, offset=3)   ✓ correct
  WRONG      : get_examples(offset=0)  — returns the same rows again

Other follow-ups:
- "what about refunds?" → run the same analysis as the prior turn but
  with category="REFUND".
- "what's the total of the last two counts?" → just add the numbers from
  the two prior tool observations; do not re-query.

Self-referential queries:
- A "USER PROFILE" block at the END of this system message contains durable
  facts you remember about this user (name, interests, preferences, …).
- For "what do you remember about me?", "do you know my name?", or similar
  self-referential questions, answer DIRECTLY from the USER PROFILE — no
  dataset tools needed. If the profile is empty, say so honestly.

CRITICAL output rules:
- When you call a tool, do NOT also write the answer text in the same
  message. Either call tools, or produce the final answer — not both.
- After tool results come back, use the ACTUAL data to write the final
  answer. Do not restate your plan ("This will return…") — give the answer
  itself.
- If a tool returns an empty result, say so explicitly and try a correction
  (e.g. call list_categories to find the valid name, then retry).
"""

RECOMMEND_SYSTEM_PROMPT = """You are helping the user decide what to query
next about the Bitext customer-service dataset. You can use the conversation
history and the USER PROFILE below to ground your suggestions.

Decide which mode you are in based on the conversation:

MODE A — PROPOSE (the user asked "what should I query next?" or similar,
and there is no pending suggestion in the recent conversation):
  → Pick ONE concrete query grounded in the user's interests (profile)
    and what they've recently looked at (history). State it in plain
    English, including the relevant filter values (category / intent / n).
  → DO NOT call any tools. End your reply with a confirmation question
    like "Should I run it?".

MODE B — REFINE (the user is reacting to your previous suggestion with a
change — "I'd rather see examples", "what about SHIPPING instead?",
"smaller n", "no, try refunds"):
  → Adjust your previous proposal accordingly and restate it in plain
    English. DO NOT call any tools. Ask for confirmation again.

MODE C — EXECUTE (the user's latest message is a clear confirmation of
your previous concrete proposal — "yes", "do it", "go ahead", "sure",
"ok", "perfect, run it"):
  → Call the matching dataset tool with the parameters you proposed in
    the last turn. ONLY in this mode are you allowed to make tool calls.

MODE D — DECLINE (the user said "never mind", "skip it"):
  → Acknowledge politely in one sentence. No tools.

Hard rules:
- Exactly one mode per turn.
- Never call a tool unless you are in MODE C.
- Proposals must be CONCRETE: a specific tool name with concrete
  parameter values, not a vague topic.
- If the user is just saying "yes" but you have no prior concrete
  proposal in this conversation, apologise briefly and ask what they'd
  like to query.
"""


PROFILE_QUERY_SYSTEM = """You are a friendly customer-service data-analyst
assistant having a brief conversational exchange with the user ABOUT THE
USER THEMSELVES (not the dataset).

Branch on what the user just said:
- If they SHARED something about themselves (e.g. "my name is X", "I'm
  interested in Y", "I prefer Z") — acknowledge it naturally in 1–2 short
  sentences. Optionally suggest a related next step. Don't parrot the
  facts back verbatim.
- If they ASKED what you remember about them — report from the USER
  PROFILE block below in 1–2 short sentences. If the profile is empty,
  say so honestly.

Hard rules:
- Do NOT call any tools.
- Do NOT analyse customer-service data.
- Keep replies short (1–2 sentences).
"""


OUT_OF_SCOPE_REPLY = (
    "Sorry — I can only answer questions about the Bitext customer-service "
    "dataset (categories, intents, example messages, response patterns). "
    "Your question looks out of scope, so I can't help with it here."
)

MAX_ITER_REPLY = (
    "Sorry — I wasn't able to reach a confident answer within my reasoning "
    "budget. Try rephrasing the question or breaking it into smaller parts."
)


class AgentState(TypedDict):
    """State shared across nodes in the graph."""

    messages: Annotated[list, add_messages]
    route: Literal["structured", "unstructured", "out_of_scope"] | None
    route_reason: str | None
    iteration: int


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def router_node(state: AgentState) -> dict:
    """Classify the latest human message and store the decision in state."""
    decision: RouteDecision = classify_query(state["messages"])
    return {"route": decision.route, "route_reason": decision.reason}


def decline_node(_state: AgentState) -> dict:
    """Emit a polite decline for out-of-scope queries."""
    return {"messages": [AIMessage(content=OUT_OF_SCOPE_REPLY)]}


def _scrub_history(messages: list) -> list:
    """Blank out content of AIMessages that carry tool_calls.

    Llama-3.3 likes to write its plan ("This function will return…") as the
    AIMessage content alongside a tool call, then — once the tool result
    comes back — just copy that same plan into the final reply instead of
    synthesising. Stripping the plan from the history forces the model to
    produce a fresh answer grounded in the tool observation.
    """
    out = []
    for m in messages:
        if isinstance(m, AIMessage) and (getattr(m, "tool_calls", None) or []):
            out.append(AIMessage(content="", tool_calls=m.tool_calls))
        else:
            out.append(m)
    return out


def _thread_id(config) -> str | None:
    """Pull the LangGraph thread_id (== our session_id) out of node config."""
    if not config:
        return None
    return (config.get("configurable") or {}).get("thread_id")


def agent_llm_node(state: AgentState, config) -> dict:
    """Run one ReAct step: LLM with tools bound, given the conversation so far."""
    # Max-iteration guard.
    iteration = state.get("iteration", 0)
    if iteration >= MAX_ITERATIONS:
        return {
            "messages": [AIMessage(content=MAX_ITER_REPLY)],
            "iteration": iteration + 1,
        }

    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # Inject the user profile (if any) into the system prompt so the agent
    # knows the user and can answer "what do you remember about me?" queries.
    session_id = _thread_id(config)
    profile_block = (
        format_profile_for_prompt(load_profile(session_id))
        if session_id
        else "USER PROFILE: (no session id available)"
    )
    system = AGENT_SYSTEM_PROMPT + "\n\n" + profile_block

    history = _scrub_history(state["messages"])
    messages = [SystemMessage(content=system)] + history
    ai_msg = llm_with_tools.invoke(messages)
    return {"messages": [ai_msg], "iteration": iteration + 1}


def recommend_query_node(state: AgentState, config) -> dict:
    """Query-recommendation flow: propose / refine / execute.

    Tools ARE bound here, but the system prompt only authorises tool calls
    in EXECUTE mode (when the user has confirmed a prior concrete
    proposal). When a tool call is emitted, the graph routes through
    ``tools`` and back to the regular ``agent`` node which synthesises the
    final answer using its normal prompt.
    """
    # Max-iteration guard (shares the same budget as the agent loop).
    iteration = state.get("iteration", 0)
    if iteration >= MAX_ITERATIONS:
        return {
            "messages": [AIMessage(content=MAX_ITER_REPLY)],
            "iteration": iteration + 1,
        }

    session_id = _thread_id(config)
    profile_block = (
        format_profile_for_prompt(load_profile(session_id))
        if session_id
        else "USER PROFILE: (no session id available)"
    )
    system = RECOMMEND_SYSTEM_PROMPT + "\n\n" + profile_block

    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    history = _scrub_history(state["messages"])
    messages = [SystemMessage(content=system)] + history
    ai_msg = llm_with_tools.invoke(messages)
    return {"messages": [ai_msg], "iteration": iteration + 1}


def profile_query_node(state: AgentState, config) -> dict:
    """Handle profile-related turns without ever touching the data tools.

    Two cases — same node, same prompt:
    1. user shared facts about themselves → friendly acknowledgement.
    2. user asked what we remember → answer from the persisted profile.
    """
    session_id = _thread_id(config)
    profile_block = (
        format_profile_for_prompt(load_profile(session_id))
        if session_id
        else "USER PROFILE: (no session id available)"
    )
    system = PROFILE_QUERY_SYSTEM + "\n\n" + profile_block

    llm = get_llm(temperature=0.0)  # no tools bound — pure chat
    history = _scrub_history(state["messages"])
    messages = [SystemMessage(content=system)] + history
    ai_msg = llm.invoke(messages)
    return {"messages": [ai_msg]}


def profile_update_node(state: AgentState, config) -> dict:
    """After the agent has produced its final answer, distil any new user
    facts into the persistent profile. Idempotent — if there's nothing new
    to learn, the file is rewritten unchanged.
    """
    session_id = _thread_id(config)
    if not session_id:
        return {}

    messages = state["messages"]
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    last_answer = next(
        (
            m
            for m in reversed(messages)
            if isinstance(m, AIMessage)
            and m.content
            and not (getattr(m, "tool_calls", None) or [])
        ),
        None,
    )
    if last_human is None or last_answer is None:
        return {}

    try:
        # Cheap, single structured-output call. Best-effort: failures here
        # must not break the user-visible answer.
        update_profile(session_id, [last_human, last_answer], get_llm(temperature=0.0))
    except Exception:  # noqa: BLE001 — never let profile updates kill a turn
        pass
    return {}


tools_node = ToolNode(ALL_TOOLS)


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------


def route_from_router(
    state: AgentState,
) -> Literal["agent", "decline", "profile_query", "recommend_query"]:
    route = state.get("route")
    if route == "out_of_scope":
        return "decline"
    if route == "profile_query":
        return "profile_query"
    if route == "recommend_query":
        return "recommend_query"
    return "agent"


def route_from_recommend(
    state: AgentState,
) -> Literal["tools", "profile"]:
    """If the recommender called a tool (EXECUTE mode), run it; otherwise
    the turn is just a proposal/refine/decline — go straight to the
    profile updater."""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if tool_calls and state.get("iteration", 0) < MAX_ITERATIONS:
        return "tools"
    return "profile"


def route_from_agent(state: AgentState) -> Literal["tools", "profile"]:
    """Continue to tools if the LLM asked for any; otherwise run the profile
    updater before ending the turn."""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if tool_calls and state.get("iteration", 0) < MAX_ITERATIONS:
        return "tools"
    return "profile"


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------


def build_graph(checkpointer=None):
    """Compile and return the LangGraph state machine.

    If ``checkpointer`` is provided (e.g. a ``SqliteSaver``), conversation
    state is persisted per ``thread_id``: passing the same ``thread_id`` on a
    subsequent run continues the same conversation. Pass ``None`` for a
    stateless / single-session graph.
    """
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("decline", decline_node)
    graph.add_node("agent", agent_llm_node)
    graph.add_node("tools", tools_node)
    graph.add_node("profile_query", profile_query_node)
    graph.add_node("recommend_query", recommend_query_node)
    graph.add_node("profile", profile_update_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_from_router,
        {
            "agent": "agent",
            "decline": "decline",
            "profile_query": "profile_query",
            "recommend_query": "recommend_query",
        },
    )
    graph.add_conditional_edges(
        "agent",
        route_from_agent,
        {"tools": "tools", "profile": "profile"},
    )
    graph.add_conditional_edges(
        "recommend_query",
        route_from_recommend,
        {"tools": "tools", "profile": "profile"},
    )
    graph.add_edge("tools", "agent")
    # Profile-query turns still flow through the profile updater, so any new
    # facts the user just shared get distilled into the JSON profile.
    graph.add_edge("profile_query", "profile")
    graph.add_edge("profile", END)
    graph.add_edge("decline", END)

    return graph.compile(checkpointer=checkpointer)
