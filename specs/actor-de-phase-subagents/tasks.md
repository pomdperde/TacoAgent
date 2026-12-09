# Tasks: Actor 去阶段机 + Explorer/TestRunner 子 agent 工具

> 依赖顺序执行。每个任务完成后勾选，并在“验证”列执行对应检查。

## 进度

* [x] T1. 新增 `ExplorerTool`
* [x] T2. 新增 `TestRunnerTool`
* [x] T3. Factory 注册两个子 agent 工具
* [x] T4. 更新 `ACTOR_PROMPT` 与新增 `LOOP_POLICY_PROMPT`
* [x] T5. 重构 `actor_node.py` 为预算内自主循环
* [x] T6. 清理 State 与 workflow 透传
* [x] T7. 更新与新增测试
* [x] T8. 全量非 SWE-bench 测试（230 passed, 1 skipped）
* [x] T9. 冒烟验证：Actor 经 `explorer → file_edit → test_runner` 完成任务（由单测覆盖）

## T1. 新增 `ExplorerTool`

* 文件：`src/tacoagent/tools/subagent.py`（新建）
* 内容：
  * `dataclass ExplorerTool(workspace: WorkspaceSandbox, name="explorer", description=...)`
  * `invoke(query, path=".", max_results=40, context_chars=160)`
  * 复用 `resolve` / `iter_files` / `is_ignored`
  * 返回 `findings`、`files`、`match_count`、`confidence`、`summary`
  * 不返回整份文件内容
* 验证：`tests/test_subagent_tools.py::ExplorerToolTests`

## T2. 新增 `TestRunnerTool`

* 文件：`src/tacoagent/tools/subagent.py`
* 内容：
  * `dataclass TestRunnerTool(workspace, command_tool: CommandRunTool, name="test_runner", description=...)`
  * `invoke(command, timeout_seconds=120)` 委托 `command_tool.invoke`
  * 状态映射：`passed/failed/timed_out/blocked`
  * 解析 pytest/unittest 失败用例
  * 产出 `failed_tests`、`error_summary`、`suspected_root_cause`、`evidence`
  * 不返回完整 stdout/stderr；保留原始 `command`
* 验证：`tests/test_subagent_tools.py::TestRunnerToolTests`

## T3. Factory 注册两个子 agent 工具

* 文件：`src/tacoagent/tools/factory.py`
* 内容：
  * 构造 `command_run_tool` 复用给 `TestRunnerTool`
  * `_default_registry` 注册 `ExplorerTool`、`TestRunnerTool`
  * 新增 `ExplorerInput`、`TestRunnerInput`
  * `build_structured_tools` 增加 `explorer`、`test_runner` 规格
  * 描述强调“只读/紧凑证据”
* 文件：`src/tacoagent/tools/__init__.py`
  * 导出 `ExplorerTool`、`TestRunnerTool`
* 验证：`tests/test_tool_factory.py`

## T4. 更新 `ACTOR_PROMPT` 与新增 `LOOP_POLICY_PROMPT`

* 文件：`src/tacoagent/prompt/graph_prompt.py`
* 内容：
  * 去掉阶段化措辞
  * 说明预算内自主循环
  * 引导优先使用 `explorer` / `test_runner`
  * 强调禁改测试/fixtures/测试配置、禁绝对路径
* 验证：`grep` 关键词 + Actor 相关单测

## T5. 重构 `actor_node.py` 为预算内自主循环

* 文件：`src/tacoagent/graph/actor_node.py`
* 删除：阶段常量、`_phase_tool_rejection`、`_phase_budgets`、`_actor_phases_for_attempt`、`_allowed_tools_prompt`、`_restrict_*`、`_should_defer_edit`、`_phase_context`、`_blocked_tool_reason`
* 保留：`_provider_call_timeout`、`_dynamic_actor_window`、`_extend_soft_deadline`、`_verification_succeeded`、`_compact_text`、`_prompt_tool_result`、`_take_steer`
* 新增：`_protected_path_reason`、`_tool_policy_rejection`、`_bound_tool_args`、`_initial_context`、`_compact_reprompt_messages`
* 常量：`DEFAULT_ACTOR_TOKEN_BUDGET=200_000`、`DEFAULT_ACTOR_MAX_TURNS=30`、`NO_PROGRESS_TURN_LIMIT=3`、`PROGRESS_EXTENSION_SECONDS=45`
* 主循环：steer → 预算 → 模型 → 工具（policy 拦截、参数收敛、验证结果捕获、大结果外置）→ 进展判定 → 退出
* 输出：`actor_usage` 取代 `actor_phase_usage`
* 验证：`tests/test_graph_nodes.py` 中 Actor 用例

## T6. 清理 State 与 workflow 透传

* 文件：`src/tacoagent/graph/state.py`
  * 删除 `actor_phase_time_budgets`、`actor_phase_token_budgets`、`actor_phase_usage`、`actor_investigation_limit`
  * 新增 `actor_token_budget: int`、`actor_max_turns: int`
* 文件：`src/tacoagent/workflow/single_agent_workflow.py`
  * 删除 phase 形参与 inputs 键
  * 新增 `actor_token_budget`、`actor_max_turns` 形参及 inputs
* 验证：`python -c "from tacoagent.workflow.single_agent_workflow import stream_workflow_events"`

## T7. 更新与新增测试

* 文件：`tests/test_graph_nodes.py`
  * 删除依赖已移除 API 的用例
  * 适配 `_compact_reprompt_messages` 新签名
  * 新增：多轮工具无阶段阻塞、测试文件编辑被拦截、绝对路径被拦截、预算触发安全返回
* 文件：`tests/test_subagent_tools.py`（新建）
  * Explorer / TestRunner 结构与边界
* 文件：`tests/test_tool_factory.py`
  * 期望工具名加入 `explorer`、`test_runner`
* 验证：见 T8

## T8. 全量非 SWE-bench 测试

```powershell
cd c:\Users\caiqiang\Desktop\hello_agents\TacoAgent
python -m pytest tests -q -p no:cacheprovider --basetemp=C:\Users\caiqiang\AppData\Local\Temp\t0 --ignore=tests/test_swebench_smoke.py --ignore=tests/test_swebench_run_evaluation.py --ignore=tests/test_swebench_harness_compat.py
```

* 通过标准：0 failed。
* 若失败，仅修复本次改动引入的问题，不做无关重构。

## T9. 可选冒烟验证

* 临时 workspace 写入一个故意失败的函数与对应测试。
* 验证 Actor 能：`explorer` 定位 → `file_edit` 修复 → `test_runner` 通过。
* 仅在 T8 全绿后执行，不写入交付目录。
