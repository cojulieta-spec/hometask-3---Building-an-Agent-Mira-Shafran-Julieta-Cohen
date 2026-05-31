"""CLI entrypoint for the Customer-Service Data Analyst Agent.

Usage::

    python main.py

Drops into an interactive REPL. Each turn prints the router's decision,
every tool call + observation, then the agent's final answer.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.panel import Panel

from src.agent import build_graph

console = Console()

CHECKPOINT_DB = Path(__file__).resolve().parent / "checkpoints.sqlite"


def _truncate(text: str, limit: int = 500) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + " …"


def _print_router(route: str | None, reason: str | None) -> None:
    if not route:
        return
    color = {
        "structured": "cyan",
        "unstructured": "magenta",
        "out_of_scope": "yellow",
    }.get(route, "white")
    console.print(
        f"[bold {color}]router[/] → [{color}]{route}[/]  "
        f"[dim]({reason or ''})[/]"
    )


def _print_tool_calls(msg: AIMessage) -> None:
    for call in msg.tool_calls or []:
        name = call.get("name", "?")
        args = call.get("args", {}) or {}
        console.print(
            f"[bold green]tool call[/] [green]{name}[/]"
            f"[dim]({json.dumps(args, ensure_ascii=False)})[/]"
        )


def _print_tool_result(msg: ToolMessage) -> None:
    body = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
    console.print(
        f"[bold blue]observation[/] [blue]{msg.name}[/] → "
        f"[dim]{_truncate(body)}[/]"
    )


def _print_ai_thought(msg: AIMessage) -> None:
    # Only show intermediate "thinking" content — i.e. content emitted
    # *alongside* tool calls. Standalone content (the final answer) is shown
    # in the bordered answer panel at the end.
    if msg.content and (msg.tool_calls or []):
        console.print(f"[italic]reasoning:[/] {_truncate(str(msg.content))}")


def stream_turn(graph: Any, user_input: str, config: dict | None = None) -> None:
    """Run a single turn and stream reasoning to stdout.

    Uses ``stream_mode="updates"`` so we only see node-by-node deltas; this
    keeps us from re-printing historical messages restored by the
    checkpointer.
    """
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "route": None,
        "route_reason": None,
        "iteration": 0,
    }

    final_answer: str | None = None
    saw_any_output = False

    for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue
            saw_any_output = True

            # Router decision.
            if node_name == "router" and update.get("route"):
                _print_router(update["route"], update.get("route_reason"))

            # New messages produced by this node.
            for m in update.get("messages") or []:
                if isinstance(m, AIMessage):
                    _print_ai_thought(m)
                    _print_tool_calls(m)
                    if m.content and not (getattr(m, "tool_calls", None) or []):
                        final_answer = str(m.content)
                elif isinstance(m, ToolMessage):
                    _print_tool_result(m)

    if final_answer:
        console.print(Panel.fit(final_answer, title="answer", border_style="bold"))
    elif saw_any_output:
        console.print("[red]Agent produced no final answer.[/]")
    else:
        console.print("[red]No response.[/]")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Customer-Service Data Analyst Agent (interactive CLI)."
    )
    parser.add_argument(
        "--session",
        default="default",
        help=(
            "Session ID for persistent conversation memory. The same value "
            "across restarts resumes the same conversation. Default: 'default'."
        ),
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = _parse_args()
    session_id: str = args.session

    # SqliteSaver checkpointer — persistent across restarts.
    # check_same_thread=False because the rich console may dispatch from a
    # different thread when handling streams.
    conn = sqlite3.connect(str(CHECKPOINT_DB), check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    try:
        graph = build_graph(checkpointer=checkpointer)
    except RuntimeError as exc:
        console.print(f"[red]Startup error:[/] {exc}")
        sys.exit(1)

    config = {"configurable": {"thread_id": session_id}}

    console.print(
        Panel.fit(
            "[bold]Customer-Service Data Analyst Agent[/]\n"
            "Ask questions about the Bitext customer-service dataset.\n"
            f"[dim]session=[bold]{session_id}[/]  ·  "
            f"checkpoint={CHECKPOINT_DB.name}[/]\n"
            "[dim]Type 'exit' or Ctrl-D to quit.[/]",
            border_style="bold",
        )
    )

    while True:
        try:
            user_input = console.input("[bold]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", ":q"}:
            break

        try:
            stream_turn(graph, user_input, config=config)
        except Exception as exc:  # noqa: BLE001 — surface any runtime error to the user
            console.print(f"[red]Error:[/] {exc}")

    conn.close()


if __name__ == "__main__":
    main()
