"""Streamlit chat app for the Customer-Service Data Analyst Agent.

Run with:

    streamlit run app.py

The UI wraps the same LangGraph agent used by the CLI, so:
- Conversation memory persists in ./checkpoints.sqlite (per session id).
- User profiles persist in ./profiles/<session>.json.
- A given session is shared between the CLI and the Streamlit app — if you
  ran `python main.py --session demo` earlier, opening the app with
  session "demo" continues the same conversation.

The chat shows the agent's reasoning steps (router decision, tool calls,
observations) inside expandable blocks above the final answer.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from src.agent import build_graph

load_dotenv()

CHECKPOINT_DB = Path(__file__).resolve().parent / "checkpoints.sqlite"


# ---------------------------------------------------------------------------
# Cached resources — built once per Streamlit process.
# ---------------------------------------------------------------------------


@st.cache_resource
def get_graph():
    """Build the LangGraph state machine with a shared SqliteSaver."""
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    return build_graph(checkpointer=SqliteSaver(conn))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _truncate(s: str, limit: int = 1500) -> str:
    return s if len(s) <= limit else s[:limit] + " …"


def _render_step(step: dict) -> None:
    """Render one reasoning step inline."""
    kind = step["type"]
    if kind == "router":
        st.markdown(
            f"🧭 **router** → `{step['route']}` — _{step.get('reason', '')}_"
        )
    elif kind == "tool_call":
        with st.expander(f"🔧 tool call · `{step['name']}`"):
            st.code(step["args"], language="json")
    elif kind == "tool_result":
        with st.expander(f"📥 observation · `{step['name']}`"):
            st.code(step["content"], language="json")


def _render_history(entries: list[dict]) -> None:
    """Replay the per-session display history."""
    for entry in entries:
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.write(entry["content"])
            else:
                for step in entry.get("steps", []):
                    _render_step(step)
                st.write(entry["answer"])


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Bitext Data Analyst Agent",
    page_icon="🤖",
    layout="centered",
)

# Per-session display history: {session_id: [entry, ...]}.
if "display_history" not in st.session_state:
    st.session_state.display_history = {}

if "session_id" not in st.session_state:
    st.session_state.session_id = "default"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Session")
    new_session = st.text_input(
        "Session ID",
        value=st.session_state.session_id,
        help=(
            "Conversations are persisted per session id. Reuse the same id to "
            "resume; switch ids to start a new thread."
        ),
    )
    if new_session != st.session_state.session_id:
        st.session_state.session_id = new_session
        st.rerun()

    if st.button("Clear displayed history (memory kept)"):
        st.session_state.display_history[st.session_state.session_id] = []
        st.rerun()

    st.divider()
    st.caption("**Tools available**")
    for t in [
        "list_categories",
        "list_intents",
        "count_rows",
        "category_distribution",
        "intent_distribution",
        "get_examples",
        "search_instructions",
        "sample_responses",
    ]:
        st.markdown(f"- `{t}`")

    st.divider()
    st.caption(
        "Memory is shared with the CLI (`python main.py --session <id>`). "
        f"Checkpoints: `{CHECKPOINT_DB.name}`."
    )


# ---------------------------------------------------------------------------
# Main pane
# ---------------------------------------------------------------------------

st.title("Customer-Service Data Analyst Agent")
st.caption(
    f"Bitext customer-service dataset · session **{st.session_state.session_id}**"
)

session_id = st.session_state.session_id
st.session_state.display_history.setdefault(session_id, [])

# Replay this session's display history.
_render_history(st.session_state.display_history[session_id])

graph = get_graph()


# ---------------------------------------------------------------------------
# Chat input handler
# ---------------------------------------------------------------------------


if user_input := st.chat_input("Ask about the dataset…"):
    with st.chat_message("user"):
        st.write(user_input)

    state_in = {
        "messages": [HumanMessage(content=user_input)],
        "route": None,
        "route_reason": None,
        "iteration": 0,
    }
    config = {"configurable": {"thread_id": session_id}}

    steps: list[dict] = []
    final_answer: str | None = None

    with st.chat_message("assistant"):
        # stream_mode="updates" yields only the deltas each node writes, so we
        # don't replay historical messages from the checkpointer.
        for chunk in graph.stream(state_in, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                if not isinstance(update, dict):
                    continue

                # Router decision.
                if node_name == "router" and update.get("route"):
                    step = {
                        "type": "router",
                        "route": update["route"],
                        "reason": update.get("route_reason") or "",
                    }
                    steps.append(step)
                    _render_step(step)

                # New messages produced by this node.
                for m in update.get("messages") or []:
                    if isinstance(m, AIMessage):
                        for call in getattr(m, "tool_calls", None) or []:
                            step = {
                                "type": "tool_call",
                                "name": call.get("name", "?"),
                                "args": json.dumps(
                                    call.get("args", {}),
                                    indent=2,
                                    ensure_ascii=False,
                                ),
                            }
                            steps.append(step)
                            _render_step(step)
                        if m.content and not (
                            getattr(m, "tool_calls", None) or []
                        ):
                            final_answer = str(m.content)
                    elif isinstance(m, ToolMessage):
                        body = (
                            m.content
                            if isinstance(m.content, str)
                            else json.dumps(m.content, ensure_ascii=False)
                        )
                        step = {
                            "type": "tool_result",
                            "name": m.name or "?",
                            "content": _truncate(body),
                        }
                        steps.append(step)
                        _render_step(step)

        if final_answer:
            st.write(final_answer)
        else:
            st.error("Agent produced no final answer.")

    # Persist this turn into the session's display history.
    st.session_state.display_history[session_id].append(
        {"role": "user", "content": user_input}
    )
    st.session_state.display_history[session_id].append(
        {
            "role": "assistant",
            "steps": steps,
            "answer": final_answer or "(no answer)",
        }
    )
