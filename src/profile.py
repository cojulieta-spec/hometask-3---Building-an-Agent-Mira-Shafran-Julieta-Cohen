"""Per-session user profile: long-term, distilled facts about the user.

The profile is stored separately from the conversation history (which lives
in the LangGraph checkpointer) — one JSON file per session, written under
``./profiles/<session_id>.json``. After each turn, an LLM-backed updater
reads the latest user↔agent exchange and rewrites the profile with any new
facts. The profile is injected into the agent's system prompt so the agent
can answer self-referential questions like "what do you remember about me?".
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class UserProfile(BaseModel):
    """Distilled, durable facts about the user. NOT a replay of past messages."""

    name: Optional[str] = Field(
        default=None,
        description="The user's name, only if they have explicitly stated it.",
    )
    interests: List[str] = Field(
        default_factory=list,
        description=(
            "Topics or dataset categories the user has shown repeated interest "
            "in (e.g. 'refund analysis', 'cancellation responses'). Deduped, "
            "short phrases."
        ),
    )
    preferences: List[str] = Field(
        default_factory=list,
        description=(
            "Explicit stated preferences ('I prefer concise answers', 'always "
            "show 5 examples')."
        ),
    )
    facts: List[str] = Field(
        default_factory=list,
        description="Any other distilled, durable facts about the user.",
    )


# ---------------------------------------------------------------------------
# Disk I/O
# ---------------------------------------------------------------------------


def _safe_session_id(session_id: str) -> str:
    """Sanitise a session id for filesystem use."""
    safe = "".join(c for c in session_id if c.isalnum() or c in "-_")
    return safe or "default"


def profile_path(session_id: str) -> Path:
    """Return the JSON path for this session's profile (creating the dir)."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    return PROFILES_DIR / f"{_safe_session_id(session_id)}.json"


def load_profile(session_id: str) -> UserProfile:
    """Load the user's profile from disk, or return an empty profile."""
    p = profile_path(session_id)
    if not p.exists():
        return UserProfile()
    try:
        return UserProfile.model_validate_json(p.read_text())
    except Exception:
        # Corrupt file — start fresh rather than crash the agent.
        return UserProfile()


def save_profile(session_id: str, profile: UserProfile) -> None:
    """Persist the profile JSON to disk."""
    profile_path(session_id).write_text(profile.model_dump_json(indent=2))


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------


def format_profile_for_prompt(profile: UserProfile) -> str:
    """Render the profile as a compact block to inject into the system prompt."""
    if not (
        profile.name or profile.interests or profile.preferences or profile.facts
    ):
        return "USER PROFILE: (empty — no durable facts known yet)"
    lines = ["USER PROFILE (what you remember about this user):"]
    if profile.name:
        lines.append(f"- name: {profile.name}")
    if profile.interests:
        lines.append(f"- interests: {', '.join(profile.interests)}")
    if profile.preferences:
        lines.append(f"- preferences: {', '.join(profile.preferences)}")
    if profile.facts:
        lines.append(f"- facts: {'; '.join(profile.facts)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Update step
# ---------------------------------------------------------------------------


PROFILE_UPDATE_SYSTEM = """You maintain a long-term user profile for a
customer-service data-analyst chat.

You will be given:
- the current profile (JSON),
- the latest single-turn exchange (one user message + the agent's reply).

Return the UPDATED profile.

Rules:
- ONLY add facts that are clearly evidenced in the exchange. Never invent
  or assume.
- name: set only if the user explicitly states their name. Otherwise keep
  the prior value.
- interests: add topics / dataset categories the user has asked about.
  Deduplicate; keep entries to short phrases (<= 6 words).
- preferences: add only explicit stated preferences ("I prefer X",
  "always show me Y").
- facts: any other distilled, durable facts (e.g. "is a student",
  "working on assignment 3"). Short phrases only.
- If nothing new is learned, return the profile UNCHANGED.
- Never remove an existing field unless the user has clearly retracted it.
"""


def _exchange_transcript(messages: list) -> str:
    """Format the latest user→agent exchange as a small transcript."""
    parts = []
    for m in messages:
        if isinstance(m, HumanMessage) and m.content:
            parts.append(f"User: {m.content}")
        elif (
            isinstance(m, AIMessage)
            and m.content
            and not (getattr(m, "tool_calls", None) or [])
        ):
            parts.append(f"Agent: {m.content}")
    return "\n".join(parts)


def update_profile(session_id: str, exchange: list, llm) -> UserProfile:
    """Distil any new facts from the latest exchange into the profile.

    ``exchange`` is a small list of messages (typically the latest
    HumanMessage and the final AIMessage). ``llm`` is the same ChatOpenAI
    instance the rest of the agent uses.
    """
    current = load_profile(session_id)
    transcript = _exchange_transcript(exchange)
    if not transcript.strip():
        return current

    structured = llm.with_structured_output(UserProfile)
    user_msg = (
        f"Current profile:\n{current.model_dump_json(indent=2)}\n\n"
        f"Latest exchange:\n{transcript}\n\n"
        "Return the updated profile."
    )
    updated: UserProfile = structured.invoke(
        [
            SystemMessage(content=PROFILE_UPDATE_SYSTEM),
            HumanMessage(content=user_msg),
        ]
    )  # type: ignore[assignment]
    save_profile(session_id, updated)
    return updated
