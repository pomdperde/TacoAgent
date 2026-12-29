from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class TodoItem(TypedDict):
    id: str
    content: str
    status: str  # "pending" | "in_progress" | "completed" | "blocked"
    note: str


class VerificationResult(TypedDict):
    command: str
    ok: bool
    status: str  # "passed" | "failed" | "blocked" | "timed_out" | "not_verified"
    category: str
    exit_code: int | None
    stdout: str
    stderr: str


class SourceItem(TypedDict):
    title: str
    url: str


class HandoffScope(TypedDict, total=False):
    task_subset: str
    focus: list[str]
    todos_relevant: list[TodoItem]
    acceptance_criteria: list[str]
    verification_commands: list[str]
    verification_feedback: dict[str, Any]
    research_notes: str
    sources: list[SourceItem]
    prior_handoff_summaries: list[str]
    last_error: str
    workspace_paths: list[str]
    # 协调工件（裁剪版）：专家据此看到当前契约/计划/步骤，而不是自行重推目标
    task_contract: dict[str, Any]
    plan: dict[str, Any]
    current_step: dict[str, Any]


class HandoffCost(TypedDict, total=False):
    turns: int
    tokens: int
    elapsed_ms: int


class HandoffDeliverable(TypedDict, total=False):
    files_changed: list[str]
    tests_run: list[dict[str, Any]]
    notes: str
    blockers: list[str]


class AgentHandoff(TypedDict, total=False):
    from_agent: str
    to_agent: str
    instruction: str
    result: str
    # 结构化扩展字段（阈值触发自动 handoff 依赖）
    status: str                       # "success" | "partial" | "failed" | "blocked"
    summary: str                      # 一句话结果摘要
    deliverables: HandoffDeliverable
    cost: HandoffCost
    scope: HandoffScope               # 传给 specialist 的完整 scope
    session_turn: int                 # supervisor session 序号
    turn_index: int                   # 本 supervisor 循环内的序号
    triggered_auto_handoff: bool      # 本次 handoff 是否触发了自动 handoff 检查


class CompressionEvent(TypedDict, total=False):
    timestamp: str
    node: str
    reason: str
    before_tokens: int
    after_tokens: int
    summary: str


class RulesLayer(TypedDict):
    scope: str
    storage: str
    rules: list[str]


class LayeredMemory(TypedDict):
    rules: RulesLayer
    working_memory: dict[str, Any]
    history_summary_store: dict[str, Any]


class CoreState(TypedDict, total=False):
    """Task identity, messages, and loop outcome."""

    task: str
    messages: Annotated[list[BaseMessage], add_messages]
    plan_summary: str
    todos: list[TodoItem]
    acceptance_criteria: list[str]
    final_answer: str
    last_actor_summary: str
    # Typed stop reason from graph.actor_exit.ActorExitReason.
    actor_exit_reason: str
    attempts: int
    max_attempts: int
    last_error: str
    workflow_error: dict[str, str]
    patch_status: dict[str, Any]
    plan_superseded: bool
    user_channel: Any


class VerificationState(TypedDict, total=False):
    """Command evidence and the final verifier verdict."""

    verification_commands: list[str]
    # SWE-bench 等基准注入的 FAIL_TO_PASS 目标测试命令；存在时是唯一权威判据
    target_test_commands: list[str]
    verification_results: list[VerificationResult]
    actor_verification_results: list[VerificationResult]
    verification_docker_image: str
    verification_checks: list[dict[str, object]]
    verification_status: str
    verification_feedback: dict[str, Any]
    require_production_patch: bool
    passed: bool
    # Verdict published by the graph approval node when a run suspends for it.
    approval_decision: dict[str, Any]


class ContextState(TypedDict, total=False):
    """memory_snapshot holds retrieved layers. context_summary compresses the
    current conversation. research_notes holds specialist findings only."""

    research_notes: str
    sources: list[SourceItem]
    session_context: str
    memory_semantic_recall: bool
    memory_profile_mode: str
    context_summary: str
    context_token_count: int
    context_token_count_source: str
    context_token_limit: int
    context_reserve_tokens: int
    context_compression_ratio: float
    context_keep_recent_tokens: int
    context_compression_threshold: int
    context_soft_threshold: int
    context_hard_threshold: int
    context_should_elide: bool
    context_should_compress: bool
    context_next_node: str
    compression_events: list[CompressionEvent]


class HandoffState(TypedDict, total=False):
    """Cross-agent session state and threshold-triggered handoff bookkeeping."""

    agent_handoffs: list[AgentHandoff]
    code_agent_summary: str
    supervisor_summary: str
    verifier_summary: str
    session_id: str
    session_turn: int
    handoff_token_threshold: int           # 累计 tokens 触发自动 handoff，默认 2500
    handoff_turn_threshold: int            # 累计 turns 触发自动 handoff，默认 6
    handoff_count_threshold: int           # handoff 次数触发自动 handoff，默认 4
    handoff_auto_session: bool             # 是否开启自动 handoff，默认 True
    handoff_cost_accum: dict[str, int]     # 当前 session 内累计 {"tokens": n, "turns": n}
    handoff_auto_trigger_count: int        # 历史自动 handoff 次数（决定 session_turn 序号）
    handoff_session_snapshot: str          # 上一次自动触发后压缩的 JSON snapshot


class ReactState(TypedDict, total=False):
    """ReAct loop accounting for the multi-agent web-research path."""

    react_token_usage: dict[str, int]
    react_max_loops: int


class BudgetState(TypedDict, total=False):
    """Shared instance deadline plus soft per-node allocations."""

    actor_time_budget_seconds: int
    actor_provider_timeout_seconds: float
    actor_token_budget: int
    actor_max_turns: int
    actor_usage: dict[str, int]
    actor_finalize_reserve_seconds: int
    actor_convergence_limit: int
    actor_no_progress_turn_limit: int
    planner_time_budget_seconds: int
    verifier_time_budget_seconds: int
    verifier_reserve_seconds: int
    run_deadline_monotonic: float


class Artifact(TypedDict, total=False):
    """Versioned handoff payload; agents exchange these instead of prose."""

    kind: str
    version: int
    hash: str
    payload: dict[str, Any]


class CoordinationState(TypedDict, total=False):
    """Artifact handshake, evidence gate, and failure routing."""

    coordination_phase: str  # "planning" | "implementing" | "verifying" | "done" | "stopped"
    task_contract: Artifact
    plan_artifact: Artifact
    current_step: Artifact
    verdict: Artifact
    failure_class: str
    failure_signature: str
    failure_repeats: int
    escalation_level: int
    retry_decision: dict[str, Any]
    step_budget: dict[str, int]


class IntentState(TypedDict, total=False):
    """Entry-router decision and direct-chat result."""

    intent_route: str
    intent_reason: str
    intent_confidence: float
    chat_response: str
    force_workflow: bool
    disable_web_search: bool


def merge_context(previous: ContextState, patch: ContextState) -> ContextState:
    return {**previous, **patch}


class TacoGraphState(
    CoreState,
    VerificationState,
    HandoffState,
    ReactState,
    BudgetState,
    IntentState,
    CoordinationState,
):
    """Persist context in one channel. Nodes receive a flat compatibility view."""

    context: Annotated[ContextState, merge_context]


def pack_context(values: dict[str, Any]) -> dict[str, Any]:
    result = dict(values)
    context = dict(result.pop("context", {}))
    legacy = result.pop("history_summary", None)
    if legacy is not None:
        context.setdefault("context_summary", legacy)
    for key in ContextState.__annotations__:
        if key in result:
            context[key] = result.pop(key)
    if context:
        result["context"] = context
    return result


def node_view(values: dict[str, Any]) -> dict[str, Any]:
    result = dict(values)
    result.update(result.pop("context", {}))
    return result
