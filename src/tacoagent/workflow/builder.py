"""Graph assembly.

Two shapes are supported. Single-agent and react are declarative DAGs: their
nodes and edges live here as data, and ``build_graph`` wires them. The
multi-agent profile is a dynamic graph: it declares only its node set and
``START`` edge, and each node returns ``Command(goto=...)`` so the successor is
chosen at runtime by the workflow's decision table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from tacoagent.graph.approval_node import approval_node
from tacoagent.graph.routing import ROUTERS
from tacoagent.graph.state import TacoGraphState, node_view, pack_context
from tacoagent.workflow.graph_failure import handle_node_error, workflow_failure_node
from tacoagent.workflow.node_observer import observed_node

NodeCallable = Callable[[TacoGraphState], dict]
Decision = Callable[[dict[str, Any]], str]
APPROVAL_NODE = "approval"


@dataclass(frozen=True, slots=True)
class DynamicTopology:
    """Node set for a graph with no declared transitions.

    Only ``START -> entry`` is wired. Every node returns a ``Command`` whose
    ``goto`` comes from the workflow's decision table, so adding or reordering
    a hop never touches this declaration.
    """

    nodes: tuple[str, ...]
    entry: str
    failure_node: str | None = None
    node_defaults: bool = True


@dataclass(frozen=True, slots=True)
class WorkflowTopology:
    """Node set plus the edges that connect it."""

    nodes: tuple[str, ...]
    observed: frozenset[str]
    entry: str
    edges: tuple[tuple[str, str], ...]
    conditional: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...]
    failure_node: str | None = None
    node_defaults: bool = True
    # Edge that the approval node splits when approval is suspending.
    approval_hop: tuple[str, str] | None = None


SINGLE_AGENT_TOPOLOGY = WorkflowTopology(
    nodes=(
        "workflow_failure",
        "intent_router",
        "chat_responder",
        "single_agent_planner",
        "actor",
        "context_monitor",
        "context_compressor",
        "verifier",
        "final",
    ),
    observed=frozenset(
        {
            "intent_router",
            "chat_responder",
            "single_agent_planner",
            "actor",
            "context_monitor",
            "context_compressor",
            "verifier",
            "final",
        }
    ),
    entry="intent_router",
    edges=(
        ("workflow_failure", END),
        ("chat_responder", END),
        ("single_agent_planner", "context_monitor"),
        ("final", END),
    ),
    conditional=(
        ("intent_router", "intent", (("chat", "chat_responder"), ("workflow", "single_agent_planner"))),
        (
            "context_monitor",
            "context_monitor",
            (
                ("context_compressor", "context_compressor"),
                ("actor", "actor"),
                ("verifier", "verifier"),
                ("final", "final"),
            ),
        ),
        (
            "context_compressor",
            "context_compressor",
            (("actor", "actor"), ("verifier", "verifier"), ("final", "final")),
        ),
        ("actor", "actor", (("replan", "single_agent_planner"), ("verify", "verifier"))),
        ("verifier", "verifier", (("actor", "actor"), ("final", "final"))),
    ),
    failure_node="workflow_failure",
    approval_hop=("single_agent_planner", "context_monitor"),
)

MULTI_AGENT_DYNAMIC = DynamicTopology(
    nodes=(
        "workflow_failure",
        "intent_router",
        "chat_responder",
        "multi_agent_supervisor",
        "verifier",
        "context_monitor",
        "context_compressor",
        "final",
    ),
    entry="intent_router",
    failure_node="workflow_failure",
)

REACT_TOPOLOGY = WorkflowTopology(
    nodes=("intent_router", "chat_responder", "react"),
    observed=frozenset({"intent_router", "chat_responder"}),
    entry="intent_router",
    edges=(("chat_responder", END), ("react", END)),
    conditional=(
        ("intent_router", "intent", (("chat", "chat_responder"), ("workflow", "react"))),
    ),
    node_defaults=False,
)


def build_graph(
    topology: WorkflowTopology,
    nodes: Mapping[str, NodeCallable],
    *,
    checkpointer: Any = None,
    include_approval: bool = False,
) -> CompiledStateGraph:
    """Register ``nodes`` per ``topology`` and compile the graph.

    ``include_approval`` inserts the suspending approval node into the declared
    hop; it is only enabled when the run uses ``approval_mode="interrupt"``, so
    the default topology stays exactly as before.
    """
    implementations: dict[str, NodeCallable] = dict(nodes)
    edges = list(topology.edges)
    observed = set(topology.observed)
    if include_approval and topology.approval_hop is not None:
        source, target = topology.approval_hop
        implementations[APPROVAL_NODE] = approval_node
        observed.add(APPROVAL_NODE)
        edges = [
            (source, APPROVAL_NODE) if (item_from, item_to) == (source, target) else (item_from, item_to)
            for item_from, item_to in edges
        ]
        edges.append((APPROVAL_NODE, target))

    missing = [
        name
        for name in topology.nodes
        if name not in implementations and name != topology.failure_node
    ]
    if missing:
        raise ValueError(f"Missing node implementations: {', '.join(missing)}")

    graph = StateGraph(TacoGraphState)
    if topology.node_defaults:
        graph.set_node_defaults(error_handler=handle_node_error)
    for name in topology.nodes:
        if name == topology.failure_node:
            graph.add_node(name, workflow_failure_node, error_handler=None)
            continue
        node = implementations[name]
        graph.add_node(name, observed_node(name, node) if name in observed else node)
    if include_approval and topology.approval_hop is not None:
        graph.add_node(APPROVAL_NODE, observed_node(APPROVAL_NODE, approval_node))

    graph.add_edge(START, topology.entry)
    for source, target in edges:
        graph.add_edge(source, target)
    for source, router, branches in topology.conditional:
        graph.add_conditional_edges(source, ROUTERS[router], dict(branches))
    return graph.compile(checkpointer=checkpointer)


def build_dynamic_graph(
    topology: DynamicTopology,
    nodes: Mapping[str, NodeCallable],
    *,
    decisions: Mapping[str, Decision],
    checkpointer: Any = None,
) -> CompiledStateGraph:
    """Compile a graph whose next node is chosen by each node at runtime.

    ``decisions`` maps a node to the callable that inspects its merged state and
    returns the successor (a node name or ``END``). Every implementation is
    observed automatically; ``topology.failure_node`` stays terminal and keeps
    the shared error handler as its only inbound transition.
    """
    implementations: dict[str, NodeCallable] = dict(nodes)
    missing = [
        name
        for name in [*topology.nodes, *decisions]
        if name not in implementations and name != topology.failure_node
    ]
    if missing:
        raise ValueError(f"Missing node implementations: {', '.join(sorted(set(missing)))}")
    orphaned = sorted(set(implementations) - set(topology.nodes) - set(decisions))
    if orphaned:
        raise ValueError(f"Nodes without a transition decision: {', '.join(orphaned)}")

    def routed(name: str, node: NodeCallable) -> NodeCallable:
        def run(state: TacoGraphState) -> Command:
            output = node(state)
            merged = {**node_view(state), **node_view(output)}
            return Command(update=pack_context(output), goto=decisions[name](merged))

        return run

    graph = StateGraph(TacoGraphState)
    if topology.node_defaults:
        graph.set_node_defaults(error_handler=handle_node_error)
    for name in topology.nodes:
        if name == topology.failure_node:
            graph.add_node(name, workflow_failure_node, error_handler=None)
            continue
        graph.add_node(name, observed_node(name, routed(name, implementations[name])))
    for name in implementations:
        if name not in topology.nodes:
            graph.add_node(name, observed_node(name, routed(name, implementations[name])))

    graph.add_edge(START, topology.entry)
    return graph.compile(checkpointer=checkpointer)
