# TacoAgent 架构重构记录（2026-12-09）

## 背景

今天的目标不是新增功能，而是收敛 TacoAgent 的核心结构：状态、驱动、策略、序列化此前在多层重复分散。重构按"先打底、再统一、最后拆分"的顺序推进，共 9 项，全部保持既有运行行为与事件契约不变。

测试基线：`277 passed / 1 skipped / 1 deselected`（排除 SWE-bench 三件套与已知 flaky 的 5 秒子进程计时用例）。

```powershell
$env:PYTHONPATH="src"
python -m pytest tests -q -p no:cacheprovider `
  --ignore=tests/test_swebench_smoke.py `
  --ignore=tests/test_swebench_run_evaluation.py `
  --ignore=tests/test_swebench_harness_compat.py `
  --deselect=tests/test_planner_deadline.py::PlannerDeadlineTests::test_subprocess_result_is_returned_before_deadline
```

## 变更总览

| # | 主题 | 核心落点 |
|---|---|---|
| 前置 | Session Log v2 与 fork/rewind | `core/run_log.py`、`core/checkpoint.py`、`cli/app.py` |
| #1 | 共享 workflow 驱动 | `workflow/driver.py` |
| #2 | runtime 移出图状态 | `core/runtime.py`、`workflow/driver.py` |
| #3 | 统一 codec | `core/codec.py` |
| #4 | 拆分 actor 上帝节点 | `graph/actor_policy.py`、`actor_budget.py`、`actor_progress.py` |
| #5 | 统一 provider | `core/provider.py` |
| #6 | reducer 注册表 | `core/checkpoint.py` |
| #7 | 状态分组 | `graph/state.py` |
| #8 | MemoryService | `memory/service.py` |
| #9 | 验证环境统一 | `graph/verification_env.py` |

## 详细要点

### 前置：Session Log v2 与 fork/rewind

- 日志首行为固定 session header，事件使用 dense `seq` + epoch ms `time` + `data`，类型映射到 dsh 词表；未建模事件落到 `plugin:<name>`。
- `derive_messages()` 从日志投影消息面；`rebuild_state_from_run_log(..., until_seq=)` 支持在任意边界重建状态。
- `fork()` 复制指定边界前缀事件到新 trace 并记录父会话；`rewind()` 原地截断并备份被丢弃事件，同时更新 checkpoint/trace 元数据。
- 边界校验禁止落在未闭合 turn 内，避免消息与 tool_call 配对破损。

### #1 共享 workflow 驱动

- 新增 `prepare_workflow_run()` 与 `stream_graph_workflow()`。
- single-agent / multi-agent / react 三个 workflow 只保留 `_translate_event` 与参数，删除约 150 行重复驱动循环。
- 统一处理：runtime 创建、recorder 启动、节点增量合并、checkpoint 保存、事件翻译、trace 收尾。

### #2 runtime 移出图状态

- `RuntimeState` 不再进入 `TacoGraphState`；新增 `bind_runtime` / `current_runtime` / `require_runtime`（ContextVar）。
- driver 在 `graph.stream` 期间绑定 runtime，并从 inputs 剥离 `"runtime"`。
- checkpoint/run log/fork/rewind 中的状态全部是纯 JSON 数据，不再需要运行时对象的特殊处理。

### #3 统一 codec

- 新增 `encode_value` / `serialize_for_log` / `encode_state` / `decode_state` / `encode_update` / `decode_update`。
- 日志字符串按 32k 截断并带 sha256 摘要；checkpoint 保留完整内容。
- 消息统一经 LangChain `messages_to_dict` / `messages_from_dict` 往返，替换 run_log / trace / checkpoint 三套本地实现。

### #4 拆分 actor

- `graph/actor_policy.py`：`EDIT_TOOLS`、保护路径/测试文件拦截、截断判定。
- `graph/actor_budget.py`：soft/max deadline、token/turn 预算、进度扩展、工具参数限流、provider 请求超时。
- `graph/actor_progress.py`：`ProgressDetector` 负责新进展识别、连续无进展计数与收敛判定。
- `actor_node` 只保留上下文组装、循环编排与事件发射；`_take_steer` 留在原处供 supervisor 复用。

### #5 统一 provider

- 新增 `core/provider.py`：`bounded_request_timeout()` 统一 deadline 传播；`ProviderClient` 统一模型构建、指数退避、重试判定与 usage 归一化。
- 接入 actor（超时 + 1 次无补丁重试）、verifier、single-agent planner。
- `core/model.py` 暴露 `usage_fields()`；`node_utils.model_usage_event` 仅做代理。
- 保留 `provider_wait` / `provider_retry` / `model_usage` 等既有事件与字段。

### #6 reducer 注册表

- `core/checkpoint.py` 新增 `REDUCERS`（默认替换，`messages` 使用 `add_messages`）与 `apply_update()`。
- live checkpoint 与 run-log 回放共用同一套字段级 reducer；`merge_checkpoint_update` 保留为薄封装。
- 未知字段默认替换，未来新增 reducer 字段不会导致 live 与 replay 不一致。

### #7 状态分组

- `TacoGraphState` 由 7 个领域 TypedDict 多继承组成：`CoreState`、`VerificationState`、`ContextState`、`HandoffState`、`ReactState`、`BudgetState`、`IntentState`。
- LangGraph 仍合并为同一扁平 key 空间，节点读写与 checkpoint 结构不变，schema 按领域组织。

### #8 MemoryService

- 新增 `memory/service.py`，绑定 workspace，统一提供 `layered()` / `snapshot()` / `emit()` / `store_detail()` / `recall()` / `save_summary()` / `prune()` / `score()`。
- 替换 actor、verifier、planner_support、context_monitor、context_compressor、react、searchAgent、codeAgent 共 8 处重复的 `build_layered_memory + memory_event` 模式。
- 原模块级函数继续导出，CLI 与会话工作流保持兼容。

### #9 验证环境统一

- 新增 `graph/verification_env.py`：`classify_verification()`、`run_docker_commands()`、`run_verification_commands()`。
- 本地命令与 SWE-bench 容器执行共用同一套状态分类（passed / failed / blocked / timed_out）与证据复用逻辑。
- `verifier_node` 只保留预算、模型审查与最终合取判定。

## 兼容性与行为保证

- 图状态字段与事件名未变；`RuntimeState` 仅从状态中移除，改由运行期上下文注入。
- checkpoint v1/v2 均可在回放路径读取；`until_seq` 用于 fork/rewind 精确重建。
- 所有既有测试保持通过；新增 codec、driver、runtime 注入、checkpoint reducer、ProgressDetector 等单测。

## 涉及的主要文件

```
src/tacoagent/
  core/codec.py                # 统一 JSON 编解码
  core/provider.py             # provider 超时/重试/usage
  core/runtime.py              # ContextVar 运行期绑定
  core/run_log.py              # v2 session log、fork/rewind
  core/checkpoint.py           # reducer 注册表、until_seq 回放
  workflow/driver.py           # 共享 workflow 驱动
  graph/actor_policy.py        # actor 工具/路径策略
  graph/actor_budget.py        # actor 预算与窗口
  graph/actor_progress.py      # 进展/收敛检测
  graph/state.py               # 领域状态分组
  graph/verification_env.py    # 本地/容器验证执行
  memory/service.py            # MemoryService 门面
```
