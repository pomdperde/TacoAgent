# Spec: Actor 去阶段机 + Explorer/TestRunner 子 agent 工具

## 1. 目标

1. 删除 Actor 中硬编码的阶段机与调用次数限制（诊断 5 次、first\_edit 仅 1 次、correction 仅 2 次等），改为**预算内自主循环**。
2. 保留并新增**硬性 policy 拦截**：禁改测试/测试配置、禁绝对路径、时间预算、token 预算、无进展终止。
3. 新增两个子 agent 工具：
   * `explorer`：只读代码探索，返回结构化 findings + `file:line` 证据 + confidence，不回传原始文件正文。
   * `test_runner`：运行测试命令，只返回失败用例、错误摘要、疑似根因，不回传整段 stdout/stderr。
4. 只读工具可并行、写操作串行（Actor 当前逐条执行工具调用，保持写操作串行；探索类工具本身只读）。
5. 不破坏 SWE-bench 评测主链路，现有非 SWE-bench 测试全绿。

## 2. 非目标

* 不引入新的 LLM 子 agent 进程；Explorer/TestRunner 为**确定性工具**（无模型调用），避免额外 token 与不确定行为。
* 不改动 Verifier 的通过判定逻辑。
* 不改动多 agent supervisor 的委派模型（仍复用 `run_code_agent`）。
* 不改 CLI 交互协议。

## 3. 现状关键事实

| 事实                                                    | 位置                                                                               |
| ----------------------------------------------------- | -------------------------------------------------------------------------------- |
| 阶段机常量、`_phase_tool_rejection`、每阶段预算                   | `src/tacoagent/graph/actor_node.py`                                              |
| 工具注册入口 `_default_registry` / `build_structured_tools` | `src/tacoagent/tools/factory.py`                                                 |
| 工具名精确断言                                               | `tests/test_tool_factory.py`                                                     |
| 绝对路径拒绝                                                | `src/tacoagent/core/workspace.py#resolve`                                        |
| Verifier 按 `command` 去重复用 Actor 结果                    | `src/tacoagent/graph/verifier_node.py#_run_verification_commands`                |
| `phase` 状态仅 Actor 与 workflow 透传使用                     | `src/tacoagent/graph/state.py`、`src/tacoagent/workflow/single_agent_workflow.py` |

结论：改造范围可控，`phase` 可整体移除。

## 4. 设计决策

### 4.1 子 agent 工具（新文件 `src/tacoagent/tools/subagent.py`）

#### ExplorerTool

```python
@dataclass(slots=True)
class ExplorerTool:
    workspace: WorkspaceSandbox
    name: str = "explorer"
    description: str = "Read-only code exploration that returns file:line evidence and confidence without dumping file contents."
```

`invoke(**kwargs)` 入参：

* `query: str`（正则；非法正则时按字面量转义）
* `path: str = "."`（workspace 相对路径）
* `max_results: int = 40`（1..100）
* `context_chars: int = 160`（每条证据行截断长度，40..400）

行为：

1. 复用 `WorkspaceSandbox.resolve` / `iter_files` / `is_ignored` 边界与忽略规则。
2. 按行匹配，收集 `findings: [{file, line, column, excerpt}]`，`excerpt` 为该行去空白后截断到 `context_chars`。
3. 聚合 `files: [{file, match_count}]`。
4. `confidence` 启发式：无命中 0.0；否则 `min(1.0, 0.35 + 0.15 * 命中文件数 + 0.02 * 命中行数)`，保留两位小数。
5. 返回：

```json
{
  "ok": true,
  "query": "...",
  "path": ".",
  "findings": [{"file": "src/x.py", "line": 12, "column": 5, "excerpt": "..."}],
  "files": [{"file": "src/x.py", "match_count": 2}],
  "match_count": 2,
  "searched_files": 10,
  "truncated": false,
  "confidence": 0.69,
  "summary": "2 match(es) in 1 file(s)"
}
```

约束：**绝不返回整份文件内容**。

#### TestRunnerTool

```python
@dataclass(slots=True)
class TestRunnerTool:
    workspace: WorkspaceSandbox
    command_tool: CommandRunTool
    name: str = "test_runner"
    description: str = "Run a focused test command and return only failed cases, an error summary, and a suspected root cause."
```

`invoke(**kwargs)` 入参：`command: str`、`timeout_seconds: float = 120`（1..300）。

行为：

1. 委托 `command_tool.invoke(command=..., timeout_seconds=...)`，继承审批与安全策略。
2. 状态映射：`timed_out → timed_out`；审批拒绝/`ok=False` 且无退出码 → `blocked`；`ok=True → passed`；否则 `failed`。
3. 解析 pytest（`FAILED path::test - msg`、`ERROR ...`、`E   AssertionError...`）与 unittest（`FAIL: test_x (...)`、`ERROR: ...`）失败用例，最多 10 条。
4. `error_summary`：从 stderr/stdout 中提取最后 1..3 条错误行，总长 ≤ 2000 字符。
5. `suspected_root_cause`：首个匹配 `AssertionError|Error:|Exception|assert ` 的行，≤ 500 字符。
6. `evidence`：包含 `FAILED/ERROR/Traceback/assert/E   ` 的行，最多 20 条、每条 ≤ 300 字符。
7. 返回：

```json
{
  "ok": false,
  "command": "python -m pytest tests/test_x.py",
  "status": "failed",
  "exit_code": 1,
  "failed_tests": [{"name": "tests/test_x.py::test_a", "message": "assert 1 == 2"}],
  "error_summary": "...",
  "suspected_root_cause": "...",
  "evidence": ["..."],
  "truncated": true,
  "output_chars": 12034
}
```

约束：**不返回完整 stdout/stderr**；`command` 字段保留原始命令，供 Verifier 复用匹配。

### 4.2 Factory 注册

`src/tacoagent/tools/factory.py`：

* 先构造 `command_run_tool = CommandRunTool(sandbox, approval_mode=..., approval_handler=...)`，再注册为 `command_run`。
* `_default_registry` 追加 `ExplorerTool(sandbox)` 与 `TestRunnerTool(sandbox, command_run_tool)`。
* 新增 `ExplorerInput`（query/path/max\_results）与 `TestRunnerInput`（command/timeout\_seconds）Pydantic 模型。
* `build_structured_tools` 增加 `explorer` / `test_runner` 包装函数，并通过 `tool_registry.invoke(...)` 调用，保留审计日志。
* 描述需明确“只读、返回紧凑证据”。

`src/tacoagent/tools/__init__.py` 导出 `ExplorerTool`、`TestRunnerTool`。

### 4.3 Actor 去阶段机（`src/tacoagent/graph/actor_node.py`）

**删除**：

* `ACTOR_PHASES`、`PHASE_TURN_LIMITS`、`DEFAULT_PHASE_TIME_BUDGETS`、`DEFAULT_PHASE_TOKEN_BUDGETS`、`DIAGNOSIS_TOOL_CALL_LIMIT`、`FIRST_EDIT_READ_LIMIT`、`CORRECTION_EDIT_LIMIT`、`VERIFICATION_CALL_LIMITS`、`PHASE_INSTRUCTIONS`
* `_phase_tool_rejection`、`_phase_budgets`、`_actor_phases_for_attempt`、`_allowed_tools_prompt`、`_restrict_first_edit_read`、`_restrict_diagnosis_tool`、`_should_defer_edit`、`_phase_context`、`_blocked_tool_reason`

**保留**：

* `_response_stop_reason`、`_tool_calls_are_truncated`
* `_provider_call_timeout`、`_dynamic_actor_window`、`_extend_soft_deadline`
* `_verification_succeeded`、`_compact_text`、`_prompt_tool_result`、`_take_steer`

**新增常量**：

```python
DEFAULT_ACTOR_TOKEN_BUDGET = 200_000
DEFAULT_ACTOR_MAX_TURNS = 30
NO_PROGRESS_TURN_LIMIT = 3
PROGRESS_EXTENSION_SECONDS = 45
PROMPT_TOOL_RESULT_CHARS = 6_000
```

**新增函数**：

* `_protected_path_reason(file_path) -> str`
  * 保护路径段：`tests`、`test`、`testing`、`__tests__`、`spec`、`specs`、`fixtures`、`snapshots`、`testdata`、`__snapshots__`
  * 保护文件名：`test_*.py`、`*_test.py`、`conftest.py`、`pytest.ini`、`tox.ini`、`noxfile.py`、`setup.cfg`、`.coveragerc`、`*.spec.ts/js`、`*.test.ts/js`
  * 保护目录前缀：`.github/`
* `_tool_policy_rejection(name, args) -> str`
  * 非编辑工具 → `""`
  * `file_path` 为空 → 拒绝
  * 绝对路径 → 拒绝（给出相对路径提示）
  * 受保护路径 → 拒绝（提示测试不可改，应改生产代码）
* `_bound_tool_args(name, args, *, maximum_deadline) -> dict`
  * `file_read.max_chars ≤ 20_000`
  * `code_outline.max_items ≤ 120`
  * `regex_search.max_results ≤ 60`
  * `explorer.max_results ≤ 60`
  * `command_run` / `test_runner` 的 `timeout_seconds ≤ min(remaining, 180)`
* `_initial_context(payload) -> list[BaseMessage]`
  * `SystemMessage(ACTOR_PROMPT)` + `HumanMessage(compact_payload JSON)` + `HumanMessage(LOOP_POLICY_PROMPT)`
* `_compact_reprompt_messages(payload, reason) -> list[BaseMessage]`
  * 3 条消息：System + 紧凑 payload + `reason + LOOP_POLICY_PROMPT`；不含 `layered_memory`

**主循环**：

```text
for turn in range(max_turns):
    1. 处理 user steer：若存在，追加消息、plan_superseded=True、exit_reason=user_steer，跳出。
    2. 预算检查：instance_time / tokens；soft_deadline 且已有无进展轮次 → soft_budget_without_progress。
    3. 需要 compact 复原时，用 _compact_reprompt_messages 重置上下文。
    4. 调模型（stream_model，node="actor"，不再传 phase）。
    5. 累计 token；写入 model_usage 事件。
    6. 无 tool_calls → natural_completion，结束。
    7. 逐条执行 tool_calls：
       - response 被截断 → policy_blocked
       - _tool_policy_rejection 命中 → policy_blocked，连续 2 次触发 compact reprompt
       - _bound_tool_args 收敛参数后 invoke_tool
       - command_run / test_runner → 记录 actor_verification_results
       - 编辑失败 → 追加一次重试提示
       - ToolMessage 经 _prompt_tool_result 外置大结果
    8. 进展判定：有效新结果 → 重置 no_progress、延长 soft_deadline；否则 no_progress_turns += 1
    9. no_progress_turns ≥ 上限 → exit_reason=no_progress，结束
```

**输出 state**：

```python
{
  "messages": emitted,
  "todos": todos,
  "last_actor_summary": summary,
  "patch_status": patch_status,
  "actor_usage": {"tokens": tokens_used, "turns": turn_count, "elapsed_ms": ...},
  "actor_verification_results": actor_verification_results,
  "plan_superseded": plan_superseded,
}
```

不再输出 `actor_phase_usage`。

### 4.4 State 与 workflow 清理

`src/tacoagent/graph/state.py`：

* 删除 `actor_phase_time_budgets`、`actor_phase_token_budgets`、`actor_phase_usage`、`actor_investigation_limit`
* 新增 `actor_token_budget: int`、`actor_max_turns: int`

`src/tacoagent/workflow/single_agent_workflow.py`：

* `stream_workflow_events` 删除 `actor_phase_time_budgets` / `actor_phase_token_budgets` 形参
* 新增可选形参 `actor_token_budget: int = 200_000`、`actor_max_turns: int = 30`
* `inputs` 写入上述两项，删除 `actor_investigation_limit` 与 phase 字典
* 保留 `actor_convergence_limit`（`code_agent` 使用）与 `actor_no_progress_turn_limit`

### 4.5 Prompt 更新

`src/tacoagent/prompt/graph_prompt.py` 的 `ACTOR_PROMPT`：

* 说明无固定阶段、预算内自主循环。
* 优先使用 `explorer` 做定向探索，`test_runner` 做聚焦验证；需要精确内容再用 `file_read`/`file_edit`。
* 强调禁止修改测试、fixtures、测试配置；禁止绝对路径。
* 结束输出变更文件与已运行命令。

新增 `LOOP_POLICY_PROMPT`（可放同文件），描述工具集与预算纪律。

### 4.6 测试

`tests/test_graph_nodes.py`：

* 删除依赖已移除常量和函数的测试：
  `test_actor_edit_budget_can_complete_recovery_sequence`、
  `test_actor_retry_skips_repeated_full_diagnosis`、
  `test_actor_hard_phase_tool_permissions`、
  `test_first_edit_read_is_bounded`、
  `test_diagnosis_tools_are_tightly_bounded`、
  `test_phase_context_drops_full_prior_transcript`、
  `test_minimal_verification_edit_is_deferred_to_correction`、
  `test_actor_loop_policy_*`
* 保留并适配：`_provider_call_timeout`、`_dynamic_actor_window`、`_extend_soft_deadline`、`_verification_succeeded`、`_prompt_tool_result`、`_compact_reprompt_messages`、截断检测、模型失败、TodoUpdateTool ReAct 流程。
* 新增：
  * Actor 在无阶段限制下连续执行多次工具调用（至少 6 次读/搜）仍能继续到编辑与结束。
  * Actor 编辑测试文件被 `policy_blocked` 拦截。
  * Actor 编辑绝对路径被拦截。
  * Actor token/时间预算触发时正常返回而非异常。

新增 `tests/test_subagent_tools.py`：

* `ExplorerTool` 命中文件行、confidence 范围、`findings` 不含全文、无命中 confidence=0。
* `TestRunnerTool` 解析 pytest/unittest 失败输出、超时状态、审批拒绝状态、不返回完整 stdout。
* Factory 暴露 `explorer` / `test_runner`。

`tests/test_tool_factory.py`：

* 更新期望工具名集合，加入 `explorer`、`test_runner`。

## 5. 验证步骤

```powershell
cd c:\Users\caiqiang\Desktop\hello_agents\TacoAgent
python -m pytest tests -q -p no:cacheprovider --basetemp=C:\Users\caiqiang\AppData\Local\Temp\t0 --ignore=tests/test_swebench_smoke.py --ignore=tests/test_swebench_run_evaluation.py --ignore=tests/test_swebench_harness_compat.py
```

可选冒烟：构造临时 workspace，让 Actor 用 `explorer` 定位、`file_edit` 修复、`test_runner` 验证。

## 6. 风险与假设

1. 删除 `actor_phase_*` 形参会改变 `stream_workflow_events` 签名；已确认 `evals/swebench/runner.py`、CLI、测试均未传这些参数。
2. `test_runner` 若替代 `command_run` 运行验证命令，Verifier 依赖 `command` 去重，因此必须保留原始命令字符串。
3. 保护路径采用保守清单，可能阻止极少数合法的测试辅助文件修改；这是 benchmark 安全性的有意取舍。
4. 移除阶段后单轮上下文可能变长，依赖既有 `_prompt_tool_result` 外置与 context monitor 兜底。
5. 默认 token 预算 200k、最大 30 轮为初始值，可按 SWE-bench 实测调整。
