# Customer-Service Data Analyst Agent — Assignment 3, Task 1

A LangGraph ReAct agent that answers questions about the
[Bitext customer-support training dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).

The agent handles three kinds of queries:

- **Structured** — concrete data lookups ("How many refund requests?",
  "Show 3 examples from SHIPPING", "Distribution of intents in ACCOUNT").
- **Unstructured** — open-ended summarisation ("Summarise the FEEDBACK
  category", "How do agents respond to cancellation requests?").
- **Out-of-scope** — politely declined ("Who won the 2024 Champions League?").

## Setup

```bash
# 1. clone, cd into the repo
cd assignment-6

# 2. create a venv and install deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. configure your Nebius Token Factory key
cp .env.example .env
# then edit .env and paste your key into NEBIUS_API_KEY
```

The first time you run the agent it will download the Bitext dataset from
HuggingFace (~30 MB) and cache it under `~/.cache/huggingface`. No manual
data download is required.

## Run

```bash
python main.py                       # uses session id "default"
python main.py --session my_session  # named session — resumes on restart
```

You'll drop into an interactive REPL. Each turn prints:

1. The **router decision** (`structured` / `unstructured` / `out_of_scope`).
2. Every **tool call** with its arguments.
3. Every **observation** (truncated for readability).
4. The agent's **final answer** in a bordered panel.

Type `exit` (or Ctrl-D) to quit.

### Conversation memory (episodic)

Each `--session` value is a separate thread, persisted via LangGraph's
`SqliteSaver` to `./checkpoints.sqlite`. The same session ID across runs
restores the same conversation, so follow-ups work:

```
$ python main.py --session demo
you › Show me 3 examples from the REFUND category.
…
you › Show me 3 more.                              # references prior turn
…
$ # exit, restart later
$ python main.py --session demo                    # same session resumes
you › What was the first thing I asked you?
```

To wipe all sessions: delete `checkpoints.sqlite`. To list / inspect
sessions, query the sqlite file directly (`sqlite3 checkpoints.sqlite
"SELECT DISTINCT thread_id FROM checkpoints;"`).

### User profile (long-term memory)

Each session also has a long-term **user profile** stored separately from
the conversation history in `./profiles/<session>.json`. The profile
captures distilled, durable facts (name, repeated interests, stated
preferences) — not a replay of past messages.

How it works:
- After every turn, a small structured-output LLM call reads the latest
  user→agent exchange and rewrites the profile JSON with any new facts.
- At the start of each turn, the profile is injected into the agent's
  system prompt, so it can answer questions like "what do you remember
  about me?" directly.
- The profile persists across restarts via the JSON file.

Example:

```
$ python main.py --session julieta
you › My name is Julieta and I'm mostly interested in refund data.
…
you › What do you remember about me?
answer: Your name is Julieta and you're focused on refund analysis.
$ cat profiles/julieta.json
{
  "name": "Julieta",
  "interests": ["refund analysis"],
  …
}
```

To wipe a profile: delete the matching file under `./profiles/`.

## MCP server

The same data-analyst tools are also exposed via a [FastMCP](https://github.com/jlowin/fastmcp)
server in `mcp_server.py`. Any MCP client (Claude Desktop, a custom Python
client, etc.) can call them directly without going through the LangGraph
agent.

Exposed tools:

| Tool | What it does |
| --- | --- |
| `list_categories` | All canonical category names. |
| `count_rows` | Row count with optional `category` / `intent` filters. |
| `get_examples` | N example rows with `category` / `intent` / `offset` paging. |
| `intent_distribution` | `{intent: count}` within a given category. |

### Start the server

```bash
# stdio transport — most common, used by Claude Desktop and similar clients
python mcp_server.py

# or via the fastmcp CLI (same result):
fastmcp run mcp_server.py
```

### Call a tool from a client

A minimal programmatic client using FastMCP's built-in client:

```python
# client_example.py
import asyncio
from fastmcp import Client

async def main():
    # Point the client at the server script — it will spawn it over stdio.
    async with Client("mcp_server.py") as client:
        tools = await client.list_tools()
        print("available tools:", [t.name for t in tools])

        result = await client.call_tool("list_categories", {})
        print("categories:", result.data)

        count = await client.call_tool(
            "count_rows",
            {"category": "REFUND", "intent": "get_refund"},
        )
        print("get_refund count:", count.data)

asyncio.run(main())
```

Run it:

```bash
python client_example.py
```

You should see the list of categories printed, followed by the count of
`get_refund` rows.

## Streamlit UI (bonus A)

A chat web UI on top of the same agent lives in `app.py`. Launch it:

```bash
streamlit run app.py
```

Streamlit will open a browser at `http://localhost:8501`. Features:

- Chat-style interface for typing questions and seeing the agent's replies.
- **Reasoning steps inline**: each turn shows the router decision and
  expandable blocks for every tool call and observation, above the final
  answer.
- **Session ID** input in the sidebar — switch between or resume
  conversations. Memory is shared with the CLI: a session started with
  `python main.py --session demo` resumes in the UI when you set the
  sidebar session to `demo` (and vice versa). User profiles in
  `./profiles/<session>.json` are also shared.

There's also a "Clear displayed history (memory kept)" button that wipes
just the on-screen replay without touching the underlying conversation
state.

## Query recommender (bonus B)

The agent can suggest your next query, then wait for confirmation before
running it. It uses the conversation history (episodic memory) and the
user profile to ground the suggestion.

Trigger it with phrases like "what should I query next?" or "any
suggestions?". The router picks up the flow and a dedicated
`recommend_query` node manages three modes:

- **propose** — suggests one concrete query, no tools called.
- **refine** — adjusts the proposal in response to user feedback, no
  tools called.
- **execute** — runs the proposed tool only after explicit confirmation
  ("yes", "do it", "go ahead").

Example session:

```
you › My name is Julieta, I'm interested in refund data.
agent: Nice to meet you, Julieta. I'll keep refund data in mind.

you › What should I query next?
router → recommend_query
agent: Based on your interest in refunds, you might want to see the
       distribution of intents in the REFUND category. Should I run it?

you › I'd rather see examples instead.
router → recommend_query
agent: Then I'd suggest: show 5 examples from the REFUND category.
       Should I go ahead?

you › Yes, do it.
router → recommend_query
tool call get_examples({"category": "REFUND", "n": 5})
observation get_examples → [{…}, {…}, …]
answer: Here are 5 examples from the REFUND category: …
```

### Example queries

```
What categories exist in the dataset?
How many refund requests did we get?
Show me 5 examples of the SHIPPING category.
What is the distribution of intents in the ACCOUNT category?
Show me examples of people wanting their money back.
Summarise how agents respond to complaint intents.
Who is the president of France?           # → declined as out-of-scope
What's the best CRM software?              # → declined as out-of-scope
```

## Architecture

### Model choice

All LLM calls go to **Nebius Token Factory** using
`meta-llama/Llama-3.3-70B-Instruct` via the OpenAI-compatible Chat
Completions endpoint (`https://api.studio.nebius.com/v1/`).

Why this model:
- Reliable **tool calling** (required for the ReAct loop).
- Reliable **structured outputs** (required for the router's Pydantic
  classification).
- Strong instruction-following at low cost on Nebius.
- A single model handles both routing and the agent — simpler to reason
  about; temperature is pinned to 0 for determinism.

To switch model, edit `DEFAULT_MODEL` in `src/llm.py` or pass `model=...`
to `get_llm()`.

### Graph

```
START → router ──┬── out_of_scope ──▶ decline ──▶ END
                 │
                 └── structured / unstructured ──▶ agent_llm ◀──┐
                                                    │           │
                                                    ├ tool_calls? ─▶ tools ─┘
                                                    │
                                                    └ no tool_calls ─▶ END
```

- **router** (`src/router.py`) — uses `with_structured_output(RouteDecision)`
  to classify the query before any tools are considered. Out-of-scope
  queries skip the agent entirely.
- **agent_llm** (`src/agent.py`) — Llama-3.3 with all tools bound, system
  prompt explains the dataset and ReAct strategy.
- **tools** — `langgraph.prebuilt.ToolNode` dispatches tool calls in
  parallel where possible.
- **max iterations** — pinned to **12** in `src/agent.py::MAX_ITERATIONS`.
  When exceeded, the agent returns a graceful fallback message instead of
  spinning.

### Tools

Defined in `src/tools.py`. Every tool has an explicit Pydantic
`args_schema` and a docstring that doubles as its description for the LLM.

| Tool | Purpose |
| --- | --- |
| `list_categories` | All unique top-level categories. |
| `list_intents` | Unique intents, optionally filtered to a category. |
| `count_rows` | Row count with optional category / intent filters. |
| `category_distribution` | `{category: count}` across the dataset. |
| `intent_distribution` | `{intent: count}` within a given category. |
| `get_examples` | Up to N example rows (instruction + response + labels). |
| `search_instructions` | Free-text substring search over customer messages. |
| `sample_responses` | N agent responses (no instructions) for summarisation. |

Multi-step reasoning falls out naturally — e.g. "How many refund requests?"
chains `list_intents(category='REFUND')` → `count_rows(intent='get_refund')`.

## Project layout

```
.
├── main.py                # CLI entrypoint + reasoning-stream printer
├── requirements.txt
├── .env.example
├── README.md
└── src/
    ├── dataset.py         # HF download + cached pandas DataFrame
    ├── llm.py             # Nebius ChatOpenAI factory
    ├── tools.py           # 8 tools + Pydantic schemas
    ├── router.py          # query classifier (structured/unstructured/oos)
    └── agent.py           # LangGraph state machine + max-iter guard
```
