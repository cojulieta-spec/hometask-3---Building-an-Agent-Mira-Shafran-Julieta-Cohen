# LangGraph: `add_node` vs `add_edge`

La idea base de LangGraph se reduce a dos conceptos:

```python
graph.add_node("nombre", funcion)     # registra un nodo
graph.add_edge("A", "B")              # define que después de A va B
```

Con un par de matices que conviene tener claros.

---

## `add_node(nombre, funcion)`

- Registra un nodo con un **nombre** (string) y una **función handler**.
- La función recibe `state` (y opcionalmente `config`) y devuelve un dict que
  se mergea al state.
- El nombre es lo que después usás en las edges.

```python
graph.add_node("router", router_node)
graph.add_node("agent", agent_llm_node)
graph.add_node("tools", tools_node)
```

---

## Hay DOS formas de definir las transiciones, no una

### `add_edge(A, B)` — transición incondicional

Después de A **siempre** va B. Sin decisión:

```python
graph.add_edge(START, "router")        # arrancar = ir al router, siempre
graph.add_edge("tools", "agent")       # post-tool = vuelve al agent, siempre
graph.add_edge("profile", END)         # después de profile, terminar
```

### `add_conditional_edges(A, fn, mapping)` — transición ramificada

Después de A se llama `fn(state)`, que devuelve un string. Ese string se
traduce a un nodo via `mapping`:

```python
graph.add_conditional_edges("router", route_from_router, {
    "agent": "agent",
    "decline": "decline",
    "profile_query": "profile_query",
    "recommend_query": "recommend_query",
})
```

Esto es lo que te permite **ramificar** (decline vs agent vs profile_query…)
y también **ciclar** (la edge condicional `agent → "tools"` combinada con la
edge regular `tools → agent` forma el loop ReAct).

---

## Pseudo-nodos: `START` y `END`

Son constantes que importás de LangGraph:

```python
from langgraph.graph import START, END
```

**No los registrás con `add_node`** — ya existen. Sirven como marcadores: una
edge desde `START` define por dónde arranca el grafo, y una edge hacia `END`
define dónde termina un camino.

---

## El flujo total de armado

Mirá `build_graph` con esta lente:

```python
graph = StateGraph(AgentState)

# Paso 1: definir QUÉ nodos existen
graph.add_node("router", router_node)
graph.add_node("decline", decline_node)
graph.add_node("agent", agent_llm_node)
graph.add_node("tools", tools_node)
graph.add_node("profile_query", profile_query_node)
graph.add_node("recommend_query", recommend_query_node)
graph.add_node("profile", profile_update_node)

# Paso 2: definir CÓMO se conectan
graph.add_edge(START, "router")
graph.add_conditional_edges("router", route_from_router, {...})              # ramifica
graph.add_conditional_edges("agent", route_from_agent, {...})                # ramifica
graph.add_conditional_edges("recommend_query", route_from_recommend, {...})  # ramifica
graph.add_edge("tools", "agent")                                              # fija
graph.add_edge("profile_query", "profile")                                    # fija
graph.add_edge("profile", END)                                                # fija
graph.add_edge("decline", END)                                                # fija

# Paso 3: compilar (con el checkpointer opcional para persistencia)
return graph.compile(checkpointer=checkpointer)
```

---

## Resumen

| concepto                  | rol                                            |
|---------------------------|------------------------------------------------|
| `add_node`                | **vocabulario** — qué nodos existen           |
| `add_edge`                | **gramática fija** — A siempre va a B         |
| `add_conditional_edges`   | **gramática ramificada** — A va a X o Y según `fn(state)` |
| `START` / `END`           | marcadores especiales, no se registran        |
| `.compile(checkpointer=)` | devuelve el grafo ejecutable                  |

Compilás y obtenés un grafo que `graph.stream(...)` puede correr turno por turno.
