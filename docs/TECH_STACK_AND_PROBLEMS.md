# TacoAgent 技术栈、底层机制与架构详解（2026-12-27 复核版）

> 复核口径：以当前工作区源码 `src/tacoagent/` 为唯一事实来源，逐文件核对常量、分支与数据结构；不再沿用历史文档中的估算值。
> 代码规模：**102 个 Python 文件、14,966 行**（`src/tacoagent/`）；测试 **51 个测试文件、353 项用例**（`pytest --collect-only`）。
> 关联文档：`docs/WORKFLOWS.md`（编排选型）、`docs/SANDBOX.md`（六层沙箱）、`docs/LANGGRAPH_1_2.md`（图 API 对齐）、`docs/FILE_ROLLBACK.md`、`docs/MULTI_USER_SESSIONS.md`。
> 数值标注均来自代码常量；标注「实验值」的来自 `docs/SWE_BENCH_*` 与 `.swe-official/*`。

---

## 0. 复核结论摘要

本次比对发现旧版文档有 7 处与代码不一致（已在第 5 节修正），并识别出 3 个安全/正确性级（P0-1 已修复）、8 个一致性/质量级、13 个可观测性/性能级改进点（第 8 节）。

最需要优先处理的三件事：

1. **`auto` 沙箱模式静默降级为本地执行**：容器不可用时只在结果里带 `sandbox=local_fallback`，不告警、不阻断。
2. **`interrupt` + `chat` 与 stdin 读线程竞争**：审批输入可能被 `UserChannel` 的常驻读线程抢走。
3. **变更足迹按文件名排序取"最后一次"**：journal 记录没有时间戳，同一路径多次编辑时可能取到较早的 `applied` 记录，导致 hard/soft 冲突误判。

已修复（2026-12-27）：`interrupt` 审批只覆盖计划命令、运行时命令被静默 `auto` 放行的问题，现改为「计划命令 + 运行时命令」双通道闸门，见 8 节 P0-1。

---

## 1. 项目定位与运行形态

TacoAgent 是面向**本地代码仓库**的终端编码 Agent：输入一句自然语言任务或一个 issue，在指定 workspace 内完成「理解 → 检索 → 编辑 → 执行验证 → 自检修正」闭环，并把全过程写成可回放、可分叉的事件日志。

### 1.1 CLI 命令面（`cli/app.py`、`cli/{session,trace,memory}_commands.py`）

| 命令 | 作用 |
|---|---|
| `taco` / `tacoagent`（无子命令） | 直接进入交互式会话，默认 `multi-agent` 模式、`inline` 审批 |
| `taco run "<task>"` | 执行单任务；**强制 workflow 路由**（跳过意图分类模型调用） |
| `taco chat` | 交互式会话（多轮，带 session 上下文） |
| `taco info` | 版本信息 |
| `taco rollback [change_id]` | 列出/撤销文件写入（可带 `--user/--session` 定位隔离会话） |
| `taco session-new --user X` | 创建隔离会话副本 |
| `taco session-list --user X` | 列出该用户的会话 |
| `taco propose-merge` | 只读扫描兄弟会话的变更足迹重叠（hard 冲突时 exit 1） |
| `taco trace-show [id] [--events]` | 查看 trace 摘要或逐条原始事件 |
| `taco trace-fork <id> --at N` | 复制前缀事件到新 trace（含 `parentSession/seedLength`） |
| `taco trace-rewind <id> --at N` | 原地截断事件流并备份被丢弃后缀 |
| `taco memory-prune` | 按 `--keep-latest/--before/--id/--min-value` 清理任务记忆 |
| `taco memory-score` | 按价值评分列出任务记忆 |

`run` 的通用参数：`--workspace/-w`、`--max-attempts`（1–20，默认 3）、`--mode/--workflow-mode`（`multi-agent` 默认 / `single-agent` / 旧别名 `graph`、`react`）、`--user`、`--session`、`--approve`、`--approval`。

### 1.2 会话内斜杠命令（`_chat_loop`）

`/help`、`/mode single-agent|multi-agent|react`、`/files`、`/diff`、`/undo [id]`、`/model`、`/approve on|off`、`/clear`、`/new`（需要 `--user`）、`/exit`。

> 注意：README 后段仍提到 `/read`、`/create`、`/edit`、`/grep`、`/run`，这些命令在当前 `_chat_loop` 中并不存在，输入后会被当成普通任务交给 Agent（见第 8 节 P1-7）。

### 1.3 模型与环境配置（`core/model.py`）

| 变量 | 作用 | 默认 |
|---|---|---|
| `TACO_API_KEY` / `OPENAI_API_KEY` | 鉴权（任一存在即可） | 无，缺失即报错 |
| `TACO_MODEL` / `OPENAI_MODEL` | 模型名 | `gpt-4o-mini` |
| `TACO_BASE_URL` / `OPENAI_BASE_URL` / `OPENAI_API_BASE` | OpenAI 兼容端点 | `https://api.openai.com/v1` |

`.env` 发现规则：从当前目录向上查找**第一个包含 API key** 的 `.env`，`load_dotenv(override=False)`，不覆盖真实环境变量。所有请求统一经 `ChatOpenAI`，因此 DeepSeek / vLLM / Ollama 只需改 `TACO_BASE_URL`。

### 1.4 审批模式（`ApprovalMode`）

| 取值 | 行为 | 触发点 |
|---|---|---|
| `inline`（默认） | 命令执行前同步询问；非交互环境直接拒绝 | `command_run.invoke` → `approval_handler` |
| `auto` | 直接放行（`run --approve` 等价） | 同上 |
| `deny` | 一律拒绝，不执行 | 同上 |
| `interrupt` | 在图中独立 `approval` 节点挂起一次，审批计划中的风险命令；批准的命令集合作为**运行时闸门**，计划外的风险命令一律拒绝（不降级为 `auto`） | `graph/approval_node.py` + `InMemorySaver` |

`run` 与 `chat` 都支持 `--approval`；`run --approve` 与 `--approval` 同时给出时 `--approve` 优先（静默，不报冲突）。恢复最多 5 轮（`MAX_APPROVAL_ROUNDS`），非 TTY 下自动拒绝并提示改用 `--approval auto`。

---

## 2. 技术栈全景

### 2.1 依赖与版本约束（`pyproject.toml`）

| 类别 | 依赖 | 约束 | 用途 |
|---|---|---|---|
| 语言 | Python | ≥ 3.10 | 全量实现（`from __future__ import annotations` 普及） |
| 编排 | `langgraph` | ≥1.2.11,<1.3 | 图状态机、双流、`interrupt`、错误处理 |
| 模型 | `langchain-openai` | ≥0.3 | `ChatOpenAI`，兼容 OpenAI 协议 |
| 核心 | `langchain-core` | ≥0.3 | 消息类型、`bind_tools`、`add_messages`、`StructuredTool` |
| CLI | `typer` + `rich` | ≥0.12 / ≥13 | 命令、表格、流式渲染 |
| 配置 | `python-dotenv` | ≥1.0 | `.env` 发现与加载 |
| 打包 | `hatchling` | — | 产出 `taco` / `tacoagent` 两个入口 |

可选 extras：

| extra | 依赖 | 启用后获得 |
|---|---|---|
| `memory` | `mem0ai`、`qdrant-client` | 任务记忆的向量语义召回（默认关闭） |
| `search` | `tavily-python` | `searchAgent` 联网检索 |
| `multilang` | `tree-sitter` + JS/TS/Java/Go/Rust/C/C++/C#/Ruby/PHP 语法包 | 非 Python 符号级大纲 |
| `evaluation` | `deepeval`、`langsmith` | 工作流对比与 LLM 评分追踪 |
| `swebench` | `datasets`、`swebench` | 官方基准执行 |

### 2.2 分层与目录

```text
cli/        Typer 命令、事件渲染、工作区视图、trace/session/memory 命令
workflow/   拓扑声明（builder）、共享 driver、三套图装配、resume、会话驱动
graph/      节点实现：intent/planner/supervisor/actor/verifier/context/approval/final
core/       运行时、模型、provider、run log、checkpoint、codec、trace、journal、session、workspace
tools/      11 个受控工具 + 子 agent 工具 + 注册表与审计
memory/     分层记忆、SQLite 详情库、可选 Mem0、评分与清理
prompt/     各节点系统提示词
agents/     codeAgent / searchAgent 专家实现（独立上下文）
evals/      SWE-bench runner、工作流对比、记忆 A/B、DeepEval 集成
```

依赖方向单向：`cli → workflow → graph → core/tools/memory`，`graph` 不反向依赖 `cli`。

### 2.3 LangGraph 使用方式（关键技术点）

- **单一状态类型**：`StateGraph(TacoGraphState)`，7 个领域 `TypedDict` 多继承 + 1 个 `context` 通道。
- **reducer 语义**：只有 `messages` 用 `Annotated[list[BaseMessage], add_messages]`（追加），`context` 用自定义 `merge_context`（浅合并保兄弟字段），其余字段默认整体替换。
- **错误下沉**：`graph.set_node_defaults(error_handler=handle_node_error)`，节点异常统一转 `Command(goto="workflow_failure")`，再由 driver 抛 `WorkflowExecutionError`。
- **双流协议**：`graph.stream(..., stream_mode=["updates","custom"], version="v2")`。`updates` 是节点级状态增量，`custom` 是节点内 `get_stream_writer()` 发出的细粒度事件（token、工具、预算、压缩、审批）。
- **显式递归预算**：`recursion_limit = BASE_STEPS(10) + max_attempts × STEPS_PER_ATTEMPT(5)`，默认 25；react 以 `max_loops=15` 代入得 85。实际生效值以 `workflow/config` 事件写 run log。
- **不用 LangGraph 内置 checkpoint 做持久恢复**：项目自建 `CheckpointManager` + 追加式 run log，让「状态 = 日志投影」可审计，并支持事件级 `fork/rewind`。LangGraph 的 `InMemorySaver` 只服务同进程审批挂起。
- **节点可观测**：`observed_node(name, node)` 统一产出 `node_start/node_output`（含 `started_at`、`duration_ms`、`task_goal`、`input_instruction`、`return_result`、`task_status`），并把 `context` 通道摊平/收回。

### 2.4 当前技术点全量清单

| 域 | 技术点 | 落点 |
|---|---|---|
| 编排 | 声明式 DAG `WorkflowTopology` + `build_graph`；multi-agent 用动态图 `DynamicTopology` + `build_dynamic_graph`（节点返回 `Command(goto)`） | `workflow/builder.py` |
| 编排 | 三套图（single/multi/react）+ 一个会话驱动 | `workflow/*` |
| 编排 | 节点生命周期观测包装（兼容 `Command` 结果） | `workflow/node_observer.py` |
| 编排 | 统一 driver（runtime/recorder/checkpoint/事件翻译/trace 收尾） | `workflow/driver.py` |
| 编排 | 审批节点按需插入 planner/supervisor→monitor 之间（动态图由 decisions 表决定下一跳） | `builder.build_graph` / `routing.multi_agent_decisions` |
| 状态 | 7 组 `TypedDict` + `context` 嵌套通道 + 扁平兼容视图 | `graph/state.py` |
| 配置 | `OrchestrationConfig` 单一阈值来源 + `snapshot()` 落日志 | `graph/orchestration_config.py` |
| 预算 | `RunBudget` 只读快照（实例 deadline、actor 软预算、verifier 预留） | `graph/run_budget.py` |
| 路由 | 条件边集中为 `ROUTERS`，节点只写结论字段 | `graph/routing.py` |
| 退出 | `ActorExitReason` 枚举 + 成功/预算停止分类 | `graph/actor_exit.py` |
| 审批 | 4 模式 + 进程级 `InMemorySaver` + 同进程 resume | `graph/saver.py`、`approval_node.py`、`workflow/resume.py` |
| 模型 | `create_model()` 工厂 + `use_model_factory()` ContextVar 注入 | `core/model.py` |
| 模型 | 流式优先、首 chunk 前失败回退 `invoke`、中途失败直接抛 | `iter_model_stream` |
| 模型 | `ProviderClient`：deadline 感知超时、指数退避、用量归一化 | `core/provider.py` |
| 模型 | 请求/响应落 run log（含 messages 快照与内容 hash） | `iter_model_stream` |
| 工具 | `Tool` 协议 + `ToolRegistry.invoke` 三态审计（started/succeeded/failed） | `tools/registry.py`、`audit.py` |
| 工具 | 11 个默认工具 + `TodoWrite/TodoUpdate` + 两个 handoff 工具 | `tools/factory.py`、`node_utils.py` |
| 工具 | 参数边界（读 20k、大纲 120、正则 60、探索 60、命令 180s） | `graph/actor_budget.py` |
| 工具 | 超大结果转存 SQLite，只回传预览 + `memory_id` | `graph/tool_result_context.py` |
| 工具 | 执行前策略门（截断响应、绝对路径、测试/夹具/测试配置） | `graph/actor_policy.py` |
| 代码智能 | Python `ast` + 10+ 语言 tree-sitter 符号大纲 | `tools/code_intel.py` |
| 代码智能 | `explorer` 零模型检索 + 置信度公式 | `tools/subagent.py` |
| 代码智能 | `test_runner` 只回失败用例/错误摘要/疑似根因 | `tools/subagent.py` |
| 记忆 | 三层结构（rules / working / history+notepad+index） | `memory/layered.py` |
| 记忆 | 按节点 profile 裁剪（工作字段白名单 + 字符/条数预算） | `MEMORY_NODE_PROFILES` |
| 记忆 | SQLite 详情库（索引轻量、`memory_get` 精确取回） | `memory/external_store.py` |
| 记忆 | 可选 Mem0+Qdrant 语义召回（默认关闭） | `memory/memory.py` |
| 记忆 | 任务摘要生成、5 维价值评分、按分数/时间/条数清理 | `memory/memory.py`、`cli/memory_commands.py` |
| 持久化 | run log v2（session 头 + 命名空间事件 + `surfaceOp`） | `core/run_log.py` |
| 持久化 | 统一 codec（32k 截断 + sha256、消息往返） | `core/codec.py` |
| 持久化 | 字段级 reducer 注册表，live 累积与回放同一实现 | `core/checkpoint.py` |
| 持久化 | trace 摘要（head 20 + tail 80）+ timeline.md | `core/trace.py` |
| 持久化 | undo journal（两阶段、`O_EXCL` 发布、五元组版本） | `core/file_journal.py` |
| 持久化 | 会话 JSON + Markdown 摘要 + 原子写 | `core/session.py` |
| 持久化 | 会话隔离副本 + baseline 清单 + owner.json | `core/session_space.py` |
| 持久化 | 变更足迹三层比较（hard/soft/单边） | `core/change_footprint.py` |
| 持久化 | 崩溃释放的工作区租约（msvcrt / flock） | `session_space.workspace_lease` |
| 上下文 | 双阈值监控（usage 锚点 → tokenizer → 字符启发式） | `graph/context_monitor_node.py` |
| 上下文 | 规则截断 elision（4k 字符、保留最近 4 轮） | `graph/elision.py` |
| 上下文 | LLM 摘要兜底（保留 20k、切点不孤立 ToolMessage） | `graph/context_compressor_node.py` |
| 上下文 | 压缩账本 `compactions.jsonl` + `HISTORY_SUMMARY.md` | 同上 |
| 上下文 | actor 内滚动压缩（60k token、保留 12 条、头部 3 条） | `graph/actor_context.py` |
| Actor | 双层循环（外层图 / 内层工具轮） | `graph/actor_node.py` |
| Actor | activity vs productive 双信号 + 45s 续期 | `graph/actor_progress.py`、`actor_budget.py` |
| Actor | 中途 steer 注入 + `plan_superseded` 回 planner | `core/user_channel.py`、`actor_node` |
| Verifier | 命令统一执行/分类（passed/failed/blocked/timed_out） | `graph/verification_env.py` |
| Verifier | 增量重跑（目标测试+失败+未执行），末轮全量 | `graph/verification_plan.py` |
| Verifier | 命令并行（上限 4）+ 共享实例 deadline | `verification_env.py` |
| Verifier | 目标测试唯一权威 + patch gate + 失败证据回灌 | `graph/verifier_node.py` |
| Multi-agent | supervisor + searchAgent/codeAgent 独立上下文 | `multi_agent_supervisor_node.py`、`agents/*` |
| Multi-agent | scope 构建与裁剪（任务子集、TODO、验收、证据） | `graph/handoff_scope.py` |
| Multi-agent | 结构化 handoff 契约（status/summary/deliverables/cost） | `graph/state.py` |
| Multi-agent | 阈值自动换段（2500 tokens / 6 turns / 4 次） | `graph/handoff_gate.py` |
| 规划 | 仓库只读探测（语言、配置、测试目录、原生测试命令） | `graph/repo_probe.py` |
| 规划 | planner 预算自适应（simple/normal/complex）+ 子进程硬超时 | `planner_budget.py`、`single_agent_planner_node.py` |
| 沙箱 | 路径沙箱（4 层校验 + Windows 保留名/ADS） | `core/workspace.py` |
| 沙箱 | 编辑策略门（测试/夹具/配置不可改） | `graph/actor_policy.py` |
| 沙箱 | 本地执行隔离（Windows Job / POSIX cgroup v2） | `core/windows_job.py`、`posix_cgroup.py` |
| 沙箱 | 容器执行（只读根、无网络、cap-drop、非 root） | `core/container_sandbox.py` |
| 沙箱 | 命令审批（10 类风险正则，4 种模式） | `core/approval.py` |
| 沙箱 | 写回滚（版本指纹 + 冲突拒绝） | `core/file_journal.py` |
| 沙箱 | 并发与身份隔离（租约 + 会话副本 + 归属校验） | `session_space.py` |
| 沙箱 | 子进程环境变量脱敏（KEY/SECRET/TOKEN/… 过滤） | `tools/command_run.py` |
| CLI | 事件渲染（token 实时、工具单行、审批面板） | `cli/render.py` |
| 评测 | SWE-bench runner（每实例独立 clone、补丁收集、断点续跑） | `evals/swebench/` |
| 评测 | 工作流对比、记忆 A/B、DeepEval/LangSmith | `evals/*` |

---

## 3. 架构详解

### 3.1 分层视图

```text
┌─────────────────────────────────────────────────────────────┐
│ CLI (Typer + Rich)                                          │
│  run / chat / info / rollback / session-* / propose-merge   │
│  trace-show|fork|rewind / memory-prune|score                │
└───────────────┬─────────────────────────────────────────────┘
                │ stream_session_events（租约、turn、摘要、任务记忆）
┌───────────────▼─────────────────────────────────────────────┐
│ workflow 层                                                  │
│  builder（拓扑数据） + driver（统一驱动） + resume            │
│  single_agent / multi_agent / react / session                │
└───────────────┬─────────────────────────────────────────────┘
                │ LangGraph StateGraph（updates + custom 双流）
┌───────────────▼─────────────────────────────────────────────┐
│ graph 层                                                     │
│  intent_router → planner|supervisor → [approval] →          │
│  context_monitor → actor|verifier → context_compressor →     │
│  final（失败统一走 workflow_failure）                        │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼──────────────┐   ┌──────────────────────────┐
│ core 层                      │   │ memory 层                 │
│ runtime / model / provider   │◄──┤ layered / SQLite / Mem0   │
│ run_log / checkpoint / codec │   └──────────────────────────┘
│ trace / journal / session    │
│ workspace / windows_job /    │
│ posix_cgroup / container     │
└───────────────┬──────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│ tools 层：11 个受控工具 + 子 agent 工具 + JSONL 审计          │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 状态模型

`TacoGraphState` = 8 个领域 `TypedDict` 多继承 + `context` 通道：

| 分组 | 主要字段 |
|---|---|
| `CoreState` | `task`、`messages`（`add_messages`）、`plan_summary`、`todos`、`acceptance_criteria`、`final_answer`、`last_actor_summary`、`actor_exit_reason`、`attempts/max_attempts`、`last_error`、`workflow_error`、`patch_status`、`plan_superseded`、`user_channel` |
| `VerificationState` | `verification_commands`、`target_test_commands`、`verification_results`、`actor_verification_results`、`verification_docker_image`、`verification_checks`、`verification_status`、`verification_feedback`、`require_production_patch`、`passed`、`approval_decision` |
| `ContextState`（`context` 通道） | `research_notes`、`sources`、`session_context`、`context_summary`、token 计数/上限/预留/比例/保留量、双阈值、`context_should_*`、`context_next_node`、`compression_events`、`memory_profile_mode`、`memory_semantic_recall` |
| `HandoffState` | `agent_handoffs`、三个 `*_summary`、`session_id/turn`、handoff 三阈值与累计、`handoff_session_snapshot`、`handoff_auto_trigger_count` |
| `CoordinationState` | `coordination_phase`、四个工件 `task_contract/plan_artifact/current_step/verdict`、`failure_class/failure_signature/failure_repeats/escalation_level`、`retry_decision`、`step_budget` |
| `ReactState` | `react_token_usage`、`react_max_loops` |
| `BudgetState` | actor/planner/verifier 时间预算、`actor_token_budget`、`actor_max_turns`、收敛/无进展额度、`run_deadline_monotonic` |
| `IntentState` | `intent_route/reason/confidence`、`chat_response`、`force_workflow`、`disable_web_search` |

兼容层：`pack_context()` 把散落的 `ContextState` 字段收进 `context`，`node_view()` 再摊平给节点；节点代码始终看到扁平字段，checkpoint 里只存嵌套通道。

### 3.3 图拓扑（数据化）

| 工作流 | 节点链 | 适用 | 代价 |
|---|---|---|---|
| single-agent | intent_router → planner → context_monitor/compressor → actor → verifier（失败回 actor） | 实现/修复/重构等有明确验收的任务 | 模型调用较多 |
| multi-agent | intent_router → supervisor → {searchAgent \| codeAgent} → context_monitor → verifier（失败 → context_compressor → supervisor）；动态图，下一跳由 `Command(goto)` 在运行时决定 | 需要联网资料、研究后实现 | 调用链最长、token 最高 |
| react | intent_router → 单节点工具循环（默认 15 轮） | 小任务、低开销基线 | 无 planner/verifier，不保证收敛 |

拓扑有两种形态，都声明在 `workflow/builder.py`：

- **声明式 DAG**：`WorkflowTopology(nodes, observed, entry, edges, conditional, failure_node, node_defaults, approval_hop)` + `build_graph()`，用于 single-agent 与 react。
- **动态图**：`DynamicTopology(nodes, entry, failure_node, node_defaults)` + `build_dynamic_graph()`，用于 multi-agent。图里只有 `START → entry` 一条静态边，节点返回 `Command(update=..., goto=...)`；`routing.multi_agent_decisions()` 提供每个节点的下一跳判定，`build_dynamic_graph` 负责把普通 `dict` 输出节点包装成 `Command`（先合并刚发布的状态再查表）。新增/调整协作顺序只改 decisions 表，不动拓扑声明。

multi-agent 的 verifier 失败语义：verifier 发布 `retry_decision`（由 `failure_class` + 重复次数 + `escalation_level` + `attempts` 推导），`routing.multi_agent_should_retry()` 只在该决策允许时把控制权交给 `context_compressor`；`workflow/multi_agent_workflow.py` 的 verifier 包装在可重试时发布 `context_next_node="multi_agent_supervisor"`，压缩节点据此把控制权交回 supervisor，下一轮在压缩后的上下文里重新规划。environment 失败、额度耗尽、重复升级都直接进 `final`。共享的 `verifier_node` 本身仍只发布判定，single-agent 的 `verifier_route` 不受影响。

两种装配都只接收节点实现映射，因此测试对节点函数的 patch 仍然生效；动态图会自动观测所有实现节点（failure 节点除外，它保持终端并只由错误处理器进入）。

`completed_nodes` 用于 checkpoint 状态判定（`completed/running`），`failure_node` 用于把异常收口成 `failed`。

### 3.4 一次任务的时序

```text
CLI.run(task)
 → stream_session_events
     ├─ workspace_lease(workspace)              # 跨进程独占，冲突即 SessionBusyError
     ├─ SessionManager.start_turn(task)         # session_id / turn / 历史上下文（不含本轮）
     └─ workflow 事件流
 → prepare_workflow_run
     ├─ RuntimeState(trace_id="trace-xxxxxxxxxxxx", approval_mode, checkpoint_mode)
     ├─ WorkflowEventRecorder（写 trace/*，内部持有 RunLog）
     └─ CheckpointManager（轻量快照）
 → stream_graph_workflow
     ├─ bind_runtime(runtime)                   # ContextVar，不进图状态
     ├─ recorder.start(workflow, task, inputs)
     ├─ orchestration_config 事件               # 实际生效阈值 + recursion_limit
     └─ graph.stream(pack_context(inputs), ["updates","custom"], version="v2",
                     config={recursion_limit, configurable.thread_id?})
         ├─ custom(ai_delta)  → 直接下发，不落盘
         ├─ custom(其他)      → 落 run log 后下发
         ├─ __interrupt__     → approval_required(thread_id, request)，trace 以 interrupted 收尾
         └─ updates           → 合并 checkpoint → 记录 state/update → 翻译稳定事件
 → recorder.end(status, result) → 任务记忆摘要写 SQLite（仅 workflow 路由）
```

要点：
- `ai_delta`（token 级）只用于终端实时显示，**不写 trace**，避免日志被 chunk 撑爆。
- 节点级 `node_start/node_output` 由 `observed_node` 统一产出；业务事件（`tool_call`、`handoff`、`plan_snapshot`、`verifier_result`…）由节点自己 `stream_writer()` 发出。
- `recorder.end(status="failed")` 会在 `node_output.task_status == "failed"` 时自动触发，避免异常路径留下无 `run_end` 的悬挂 trace。

### 3.5 编排配置、预算、路由、退出

- **阈值单一来源**：`OrchestrationConfig`（frozen dataclass）提供 `max_attempts=3`、`actor_convergence_limit=4`、`actor_no_progress_turn_limit=2`、`context_token_limit=400_000`、`context_reserve_tokens=16_384`、`context_compression_ratio=0.65`、`context_keep_recent_tokens=20_000`；`actor_finalize_reserve_seconds = max(15, min(60, actor_budget//10))`。
- **预算只读快照**：`RunBudget.from_state()` 统一解释实例 deadline、actor 软预算、verifier 预留、token/turn 上限。verifier 重试**不续期**，`verifier_budget` 事件显式写 `deadline_extended=false` + `extension_policy=reuse_actor_remainder`。
- **Actor 退出原因**：`user_steer`、`natural_completion`、`instance_time_budget`、`token_budget`、`soft_budget_without_progress`、`no_progress`、`turn_limit`、`model_error`；`is_success` / `is_budget_stop` 供上层分类。
- **路由集中**：`ROUTERS` 解析 intent / context_monitor / context_compressor / actor / verifier。节点只写结论字段（`passed`、`verification_status`、`attempts`、`context_should_*`、`plan_superseded`、`context_next_node`），verifier 不再回写下一跳。
- **失败收口**：`handle_node_error` 把节点异常转成 `Command(update={passed:False, workflow_error, last_error}, goto="workflow_failure")`；driver 检测到 failure 节点后记录 `workflow_error`、以 `failed` 收尾并抛 `WorkflowExecutionError`。

### 3.6 审批挂起与恢复

- `approval_mode="interrupt"` 时，single-agent 的 `build_graph(include_approval=True)` 把 `approval` 节点插入 `approval_hop`（planner→monitor）；multi-agent 的动态图则在实现映射里加入 `approval`，并由 decisions 表把 supervisor 的下一跳改为 `approval`、approval 的下一跳设为 `context_monitor`。两种方式都会自动包装观测事件。
- 节点用 `langgraph.types.interrupt({kind:"risky_commands", risky_commands})` 挂起；状态存在进程级 `InMemorySaver`（`lru_cache(maxsize=1)`），`thread_id = runtime.trace_id`。
- **双通道**：节点同时发布 `risky_commands`（给用户看）与 `approved_commands`（精确批准的计划命令，空白归一化后匹配）。计划无风险命令时 `approved_commands` 为空，这不是「全部放行」，而是「运行时风险命令一律拒绝」。
- 工具层（`node_utils._approval_scope` → `CommandRunTool.approved_commands`）只放行集合内命令；命中集合外或缺失决策一律 `approval_denied`，错误信息提示「加入计划或改用 `--approval auto`」。
- driver 捕获 `__interrupt__` 后：`recorder.end(status="interrupted")` + 发出 `approval_required`（带 `thread_id`、`request`）并结束本轮流。
- CLI `_run_and_render` 看到 pending 后调用 `resume_workflow_events(...)`，用 `Command(resume=decision)` 继续同一 thread；最多 5 轮（重规划可能再次挂起）。
- **为什么不在 actor 内部挂起**：LangGraph 恢复会重放被中断节点，放在 actor 里会重跑整个工具循环（重复模型调用 + 重复写文件）。
- 跨进程恢复仍由 `core/checkpoint.py` 负责（事件回放），与审批挂起是两套机制。

---

## 4. 核心子系统

### 4.1 模型层：协议隔离与可替换性

- **统一工厂**：节点只调 `create_model()`；`use_model_factory()` 用 `ContextVar` 在上下文内替换工厂，离线回放/测试注入假客户端无需改业务代码。
- **流式与回退**（`iter_model_stream`）：先 `stream()` 产出 `delta`；provider 不支持流式或**首个 chunk 前**失败 → 回退 `invoke()`；流到一半失败 → **直接抛出**，避免展示半截答案后静默重试。
- **用量归一化**：`usage_metadata` 优先，回退 `response_metadata.token_usage`，统一成 `input/output/total_tokens`（含 cache/reasoning），再映射为日志 camelCase。
- **超时与重试唯一出口**：`ProviderClient`（`MIN_REQUEST_TIMEOUT=1.0`、退避 0.5s 基数、2.0 倍率、8s 上限）。actor 使用 `max_retries=1`，且只在「超时 + 无生产补丁 + 剩余 > 5s」时重试；verifier 使用 `max_retries=0`、固定 60s。
- **请求可审计**：绑定了 run log 时，`model_request` 记录交给模型的完整消息，`model_response` 记录内容 hash、字符数与 tool_calls。

### 4.2 工具层：受控、可审计、可绑定

工具不是裸函数，而是 `Tool` 协议对象，统一经 `ToolRegistry.invoke()`：

```text
模型 tool_call
  → actor 策略门（截断响应 / 绝对路径 / 测试路径）
  → actor 参数限流（_bound_tool_args）
  → ToolRegistry.invoke
       ├─ 写 tool_started 审计
       ├─ 执行 → 异常或 {"ok": false} 记 tool_failed，否则 tool_succeeded
       └─ 返回 dict
  → 结果裁剪（prompt_tool_result，>6k 转存 SQLite）→ ToolMessage 回灌
```

默认注册 11 个工具（`tools/factory.py::_default_registry`）：

| 工具 | 能力 | 关键约束（代码实际值） |
|---|---|---|
| `list_workspace_files` | 列目录 | 默认 50，上限 500，跳过 ignored 目录 |
| `file_read` | 读文本 | 默认 100k 字符；支持 1-based 行区间；actor 内限 20k |
| `code_outline` | 符号大纲 | ast / tree-sitter；默认 200，上限 500；actor 内限 120 |
| `explorer` | 只读检索 | 默认 40，schema 上限 100；actor 内限 60；返回 `file:line` + 置信度 |
| `file_create` | 新建 | 不覆盖已有文件；写 undo 记录 |
| `file_edit` | 编辑 | `exact`/`line`/`anchor`/`patch`；exact 必须唯一命中；带 recovery 提示 |
| `file_delete` | 删除 | 不支持目录递归；写 undo 记录 |
| `regex_search` | 正则检索 | 默认 200，上限 2000；actor 内限 60；非法正则报错 |
| `command_run` | 执行命令 | 默认 30s，上限 300s；命令 ≤8,000 字符；输出各截断 100,000 字符 |
| `test_runner` | 测试专用 | 默认 120s，上限 300s；只回 `failed_tests/error_summary/suspected_root_cause/evidence` |
| `memory_get` | 读记忆详情 | 只读，按 `memory_id` 精确取回 SQLite `detail_json` |

multi-agent 额外注册 `TodoWriteTool`、`TodoUpdateTool` 与两个子 Agent 交接工具（`CallSearchAgentTool`、`CallCodeAgentTool`）；子 Agent 使用独立消息历史，不把内部消息回灌 supervisor。

### 4.3 代码智能

`tools/code_intel.py` 按扩展名路由：`.py/.pyi` 用标准库 `ast`，其余语言用 tree-sitter 语法包（JS/TS/TSX/Java/Go/Rust/C/C++/C#/Ruby/PHP），统一映射为 class/function/method/interface/enum/type。语法包缺失时返回 `ok:false` + `supported_languages`，**不回退成全文注入**。

`explorer` 是零模型检索器：按行正则匹配（非法正则自动转义为字面量），每条命中给出 `file/line/column/excerpt`，置信度 `min(1.0, 0.35 + 0.15×命中文件数 + 0.02×命中数)`，无命中为 0。

`test_runner` 解析 pytest/unittest 失败行，输出最多 10 个失败用例、最多 20 条证据行、2,000 字符错误摘要与 500 字符疑似根因，并标注 `truncated`。

### 4.4 记忆层：三层结构 + 两级存储

```text
LayeredMemory
├── rules               # 工作区固定规则（相对路径、TODO/NOTEPAD/HISTORY_SUMMARY 语义）
├── working_memory      # 当前任务状态切片（按节点白名单与预算挑选）
└── history_summary_store
     ├── history        # HISTORY_SUMMARY.md 摘要（字符预算截断）
     ├── notepad        # NOTEPAD.md 持久笔记
     ├── context_summary/compression_events
     └── recent_task_memories  # SQLite 轻索引（ID/任务/状态/短提示）
```

**按节点裁剪**（`MEMORY_NODE_PROFILES`，数字为字符预算与条数）：

| 节点 | working 字段 | history | notepad | 外部索引 |
|---|---|---:|---:|---:|
| single_agent_planner / multi_agent_supervisor | session_id, session_turn, attempts, max_attempts | 700 | 500 | 4 |
| actor / codeAgent | 同上 | 800 | 700 | 4 |
| verifier | 同上 | 400 | 300 | 0 |
| searchAgent | session_id, session_turn | 0 | 0 | 0 |
| context_monitor | attempts, max_attempts | 200 | 0 | 0 |
| context_compressor | 计划/TODO/验收/命令/错误等 9 个字段 | 1200 | 1000 | 0 |
| 未登记节点（如 react） | 默认 profile（含 last_error） | 600 | 500 | 4 |

`memory_profile_mode="legacy-uniform"` 可切回旧版大而全的裁剪，仅用于 A/B 对照。

**两级存储**（`memory/external_store.py`）：

```sql
memories(memory_id TEXT PRIMARY KEY, created_at TEXT, session_id TEXT,
         session_turn INTEGER, task TEXT, status TEXT,
         summary_hint TEXT, detail_json TEXT)
CREATE INDEX idx_memories_created_at ON memories(created_at DESC)
```

写入为 `INSERT … ON CONFLICT(memory_id) DO UPDATE`（幂等）；layered 只注入索引（ID + 短提示），Agent 判定相关后再用只读 `memory_get` 取 `detail_json`。超大工具输出也走同一张表（`memory_id = "tool-" + sha256[:20]`）。

**任务摘要与价值评分**：`generate_task_summary` 从本轮事件提炼任务、结果、计划、TODO、工具、文件、错误；`save_task_summary` 同时写 `task_summaries.jsonl`、`LATEST_TASK_SUMMARY.md`、SQLite 详情库，可选写 Mem0。评分 5 维：outcome 0.25、file_relevance 0.25、richness 0.15、recency 0.15（半衰期 21 天）、uniqueness 0.20；`recall` 维度预留权重 0。清理默认保护最近 6 条。

### 4.5 持久化

**run log v2**（`core/run_log.py`）是唯一事实来源，首行为会话头，其后每行一个带命名空间的事件：

```json
{"type":"session","version":2,"id":"...","createdAt":1735848000000,"cwd":"..."}
{"type":"turn/start","seq":1,"time":1735848000123,"data":{...}}
{"type":"assistant/message","seq":2,"time":...,"data":{...},"surfaceOp":"append"}
```

- `EVENT_TYPES` 把旧 trace 事件名映射到 dsh 风格词表（`graph_update→state/update`、`tool_call→tool/call`、`context_elision→compact/elide`、`provider_retry→llm/retry-started` 等 40 余项）；未建模事件落 `plugin:<name>`。
- 消息历史是**派生面**：只有 `user/message`、`assistant/message`、`tool/result` 投影进 `derive_messages()`；`surfaceOp:"replace"` 隐藏被取代的 `sourceEventSeqs` 而不删原始记录，压缩因此可审计。
- `iter_events(until_seq=...)` 支持任意边界回放；`fork()` 复制前缀到新 trace 并记录 `parentSession/seedLength`（可继承 `delegationDepth`），`rewind()` 原地截断并备份 `events.rewound-<stamp>.jsonl`；边界校验拒绝落在**未闭合 turn** 内（防止 `tool_call` 与 `tool_result` 配对破损）。
- `sync()` 在 checkpoint 与 run_end 时 `fsync`，保证崩溃不丢已写事件。

**codec**（`core/codec.py`）：单字符串超过 `MAX_LOGGED_TEXT=32_000` 截断并附 `sha256:<12>`；checkpoint 快照用 `limit=None` 保留完整内容；消息统一走 `messages_to_dict/messages_from_dict`。

**checkpoint**（`core/checkpoint.py`）：
- 模式 `light`（默认，状态 + 切换点全量 manifest/git）、`strict`（额外写 `state.json`/`events.jsonl`）、`off`。
- 字段级 reducer 注册表 `REDUCERS = {"messages": add_messages}`；`apply_update()` 是 live 累积与日志回放的**同一实现**；未知字段默认替换。
- 快照记录 `trace_id`、`base_seq`、`base_event_id`（日志位置）。`rebuild_state_from_run_log(since_seq, until_seq)` 把快照当缓存，回放其后的增量；无快照时可 `include_run_start=True` 从日志整体重建。
- `restore_workspace_git()` 恒返回 `False`：历史 git 快照缺少写入归属，不强制 checkout 用户文件；工作区回滚只走 `FileJournal.rollback(change_id)`。

**trace**（`core/trace.py`）：`events.jsonl` 全量实时追加；`trace.json` 只在 `end()` 时生成，只保留 head 20 + tail 80 事件与统计（节点访问、工具成功/失败、审批、checkpoint、handoff），`timeline.md` 由同一份摘要渲染。

**压缩账本**：被 LLM 摘要折叠的原始消息追加写 `.tacoagent/memory/compactions.jsonl`（含 `previous_summary`、`compacted_messages`）；`HISTORY_SUMMARY.md` 只保留最新折叠视图 + handoff snapshot。

**undo 日志**（`core/file_journal.py`）：
- 写前把原始字节与版本写入 `.tacoagent/undo/<id>.json`，返回 `change_id`；版本指纹 = `sha256 + size + mtime_ns + inode + mode`。
- 两阶段落盘（`prepared → applied`，`fsync` + 原子替换），失败置 `uncertain`，未完成记录**不自动回滚**。
- 发布新文件用 `O_EXCL` 独占创建，绝不覆盖并发写入者；拒绝硬链接、符号链接、目录联接；`.git`、`.tacoagent` 禁写。
- 回滚时校验 `before` 的 sha256、当前版本等于记录中的 `after_version`，并把同路径前一条 `applied` 记录的 `after_version` 更新为还原后的版本，支持连续编辑的逆序撤销。

**会话**（`core/session.py`）：`.tacoagent/session/session.json` + `SESSION_SUMMARY.md`；上下文上限 7,000 字符、单条内容 4,000、保留 200 轮、assistant 摘要 800；`start_turn` 生成的上下文**排除本轮输入**（入口节点已放置），`/clear` 归档旧会话文件。

**多用户与工作区隔离**（`core/session_space.py`）：
- `SessionSpace(project, user_id)`：`user_id` 经 sha256 生成用户键；每个会话是 `.tacoagent/sessions/<uuid>/workspace` 的**私有副本**（复制时忽略 `.git/.tacoagent/.venv/node_modules/TODO/NOTEPAD/HISTORY_SUMMARY`），`owner.json` 记录归属，`open()` 校验归属与链接。
- 创建时捕获 `baseline.json`（`relative_path → sha256`），供变更足迹区分「改了同一文件」与「改成了同样内容」。
- `workspace_lease()`：`.tacoagent/execution.lock` + `msvcrt.locking`（Windows）/`flock`（POSIX）非阻塞锁，进程崩溃自动释放；冲突抛 `SessionBusyError`。
- `propose-merge`：只读比较目标与兄弟会话的足迹，输出 hard/soft/单边，hard 冲突时 exit 1，可直接用于 CI。

**变更足迹**（`core/change_footprint.py`）：纯读；从 undo 日志取每个路径的 `applied` 最终 sha，与 baseline 比较；分类 `hard`（同路径不同最终内容）、`soft`（同内容或删除 vs 编辑）、`a_only/b_only`。`uncertain` 与 `rolled_back` 不计入。

### 4.6 上下文管理：三处防线

**① 图级监控**（`context_monitor_node`）：

```text
token_count = 最近一条带 usage_metadata 的消息 total_tokens
            + 其后消息的本地估算（字符数/4）
            + 记忆快照估算
（无 usage 锚点 → 模型 tokenizer；tokenizer 不可用 → 纯字符启发式）

soft_threshold = token_limit × compression_ratio        # 400k × 0.65 = 260k
hard_threshold = token_limit − reserve_tokens           # 400k − 16,384 = 383,616
should_elide    = count > soft_threshold
should_compress = count > hard_threshold
```

**② 图级压缩**（`context_compressor_node`，先零成本后调模型）：
1. **elision**：把超过 4,000 字符的 `ToolMessage` 替换为 stub（保留 `tool_call_id`/`name`，配对不破），最近 4 个 HumanMessage 轮次原样保留；若已低于硬阈值，直接发 `context_elision` 返回，**不调用模型**。
2. **LLM 摘要**：按 `keep_recent_tokens=20,000` 选切点；候选切点必须「不是 ToolMessage」且「其后缀 ≤ 保留量」；切点落在非 HumanMessage 处时把该轮前缀单独抽出一起摘要（`split_turn`），避免孤立工具消息。输入含 `previous_summary`（增量）、待压缩消息、轮前缀、文件读写清单、分层记忆；失败发 `context_compression_failed` 并保留原消息。
3. 压缩即 session 边界：重置 `handoff_cost_accum`，把 handoff 历史压成 snapshot 写入 state 与 `HISTORY_SUMMARY.md`。

**③ Actor 内滚动压缩**（`actor_context.py`）：单次 actor 的 messages 超过 60k token 时，保留头部 3 条（system + 任务 + 循环策略）与最近 12 条，其余替换为一条摘要（工具调用计数、已触碰文件、memory_get 提示）。

**④ 工具结果有界化**（`tool_result_context.py`）：序列化结果 > 6,000 字符时写入 SQLite，仅回传 `ok/truncated_for_context/original_characters/preview/memory_id`。

### 4.7 Actor：双层状态机

外层（图）：`planner → [actor → verifier] → 失败定向续接 actor / 通过 final`。

内层（单个节点内，最多 `max_turns` 轮）：

```python
for turn in range(max_turns):
    if steer := _take_steer(state):        # 用户中途插话（以 / 开头的不注入）
        plan_superseded = True; break      # → actor_route 回到 planner
    if now >= maximum_deadline:  break     # instance_time_budget
    if tokens_used >= token_budget: break  # token_budget
    if now >= soft_deadline and not progress.has_productive_progress: break
    response = stream_model(provider.build(tools), messages)
    if not response.tool_calls: break      # natural_completion
    for call in tool_calls:
        rejection = 截断判定 or _tool_policy_rejection(...)
        if rejection: 记 policy_blocked（连续 2 次触发紧凑重述）
        else: 参数限流 → docker/本地执行 → 记 progress / 验证证据 / 编辑失败重试提示
    compact_actor_messages(messages)       # >60k token 时滚动压缩
    if progress.observe_turn(changed_files, failure_signatures): 视为 productive
    if turn_made_productive: soft_deadline = min(max, soft+45s)
    if 连续 N 轮无进展: break               # no_progress
else: exit_reason = TURN_LIMIT
```

终止原因全集：`natural_completion`、`user_steer`、`instance_time_budget`、`token_budget`、`soft_budget_without_progress`、`no_progress`、`model_error`、`turn_limit`。

关键预算常量：

| 常量 | 值 | 含义 |
|---|---:|---|
| `DEFAULT_ACTOR_TOKEN_BUDGET` | 200,000 | 单次 actor token 上限 |
| `DEFAULT_ACTOR_MAX_TURNS` | 30 | 单次 actor 最大轮次 |
| `PROGRESS_EXTENSION_SECONDS` | 45 | 有产出时的软预算续期 |
| `NO_PROGRESS_TURN_LIMIT` | 3 | 连续无进展轮次上限（single-agent 由 OrchestrationConfig 覆盖为 2） |
| `POLICY_REPROMPT_THRESHOLD` | 2 | 连续策略拦截触发紧凑重述 |
| `ACTOR_CONTEXT_TOKEN_LIMIT` | 60,000 | actor 内滚动压缩阈值 |
| `ACTOR_KEEP_RECENT_MESSAGES` | 12 | 压缩时保留的最近消息数 |

「进展」拆两级（`ProgressDetector`）：**activity**（新的成功观察）只维持循环；**productive**（`file_edit/file_create/file_delete/command_run/test_runner` 成功，或工作区变更文件集合/失败测试集合发生变化）才延长软预算，防止「无限探索」吃掉实例时钟。相同 `(name, args, result)` 的重复结果不计进展；`policy_blocked` 与 `ok:false` 不计进展。

策略门（`actor_policy.py`）在工具执行**前**硬拦截：
- 编辑目标为绝对路径 → 拒绝；
- 测试/夹具目录（`tests`、`spec`、`fixtures`、`snapshots`、`testdata`…）、测试配置文件名（`conftest.py`、`pytest.ini`、`tox.ini`、`setup.cfg`…）、测试文件名模式（`test_*.py`、`*.spec.ts`…）、`.github/` → 拒绝，理由固定为「测试是不可变证据，去改生产代码」；
- 模型响应因 `length/max_tokens` 截断时，**这一轮携带的工具参数一律不执行**，要求下轮完整重发。

### 4.8 验证闭环

`verifier_node` 的判定顺序：

```text
1. 执行验证命令（本地或 Docker 统一走 verification_env）
   → 每条结果分类 passed / failed / blocked / timed_out
   → 目标测试（FAIL_TO_PASS）优先，其余命令按 planner 建议补充；去重；复用 actor 已经跑过的命令
   → 增量：非首轮且有目标测试时，只重跑「目标测试 + 上轮 failed/timed_out/blocked + 从未执行」，
     已通过的命令复用证据（reused: true）并说明跳过了什么；末轮强制全量
2. 命令已失败或不可用 → 直接判失败，不再花模型调用「复审」
3. 仅当命令无失败/无阻塞/无缺失 → 调模型做结构化审查（60s，0 重试）
4. patch gate：require_production_patch 时必须有 production_files_changed
5. 最终判定：
   有 target_test_commands → passed = 目标测试通过 AND patch 通过
   否则 → passed = 模型审查通过 AND 无命令失败 AND 无阻塞 AND patch 通过
```

命令执行细节：默认并行（上限 4），每条超时 `min(60, 剩余)`，整体受实例 deadline 约束，结果按命令顺序回填；Docker 路径把多条命令合并成一段脚本（激活 testbed 环境 → 安装 setuptools/Cython → `pip install -e . --no-build-isolation` → 执行命令），只同步变更文件到 `/testbed`。

输出 `verification_status ∈ {passed, failed, blocked, timed_out, not_verified}`、`verification_feedback`（失败命令证据 + 失败检查项 + 推荐指令）、`last_error`（目标测试失败时附带**具体失败断言行**，如 ImportError/FAILED 行）。通过时把所有非 `blocked` 的 TODO 标记完成。`attempts` 每次 verifier 结束 +1，达到 `max_attempts` 后路由到 `final`。

失败时 verifier 还发布结构化判定与失败路由（`graph/coordination.py`）：

- `verdict` 工件：`{passed, failure_class, reason, evidence}` + `version/hash`，`evidence` 是失败命令的可执行证据行（≤700 字符）。
- `failure_class ∈ {environment, plan, implementation, criteria}`：`environment` = 依赖/工具链缺失或命令 blocked/timed_out；`plan` = 没有可用的生产改动；`implementation` = 有生产改动但证据仍失败；`criteria` = 无法从现有证据观察成功。
- `failure_signature` 是「失败类 + 失败命令 + 归一化证据」的哈希；同一签名连续出现 2 次即 `escalation_level +1`（第 1 次要求换策略，第 2 次停止并交还用户）。
- `retry_decision = {should_retry, action, reason}`：`environment`、`attempts ≥ max_attempts`、`escalation_level ≥ 2`、`criteria` 重复 2 次都返回 `should_retry=False`，multi-agent 因此直接进 `final`，不再无脑重试。
- 上下文隔离：verifier 的模型输入是 `task_contract`、`plan`、验收标准、命令证据和 `patch_status`，**不含** `last_actor_summary`。

`patch_status.inspect_workspace_patch` 用 `git status --porcelain` 判断是否有补丁，并区分 production 文件与辅助产物（`tests/`、`docs/`、`.github/`、`*.md`、`_fix_*`、`debug_*`、`*.log/.tmp/.bak` 等不算生产改动）。

### 4.9 multi-agent 协作与自动换段

- **supervisor 不直接动文件**：先 `TodoWriteTool` 落计划（未落计划前的委派直接返回错误），再通过交接工具委派。
- **scope 构建**（`handoff_scope`）：任务子集（按指令中的路径/符号抽取窗口）、相关 TODO、验收标准、验证命令与反馈、研究笔记、最近来源、历史交接摘要（**最新优先**，余量用 session snapshot 补足）、协调工件精简版（`task_contract`/`plan`/`current_step`，带版本号）、错误、涉及路径；超出预算时截断。
- **专家独立上下文**：`searchAgent` 只拿 `WebSearchTool`；`codeAgent` 拿工作区工具 + `TodoUpdateTool`，会话号形如 `codeAgent-<seq>|<session_id>`，内部消息**不回灌** supervisor。codeAgent 每 15 轮上限，检测到已有生产改动后累计只读调用 ≥ 收敛额度（默认 4）即提示收敛；todos 会持久化到 `TODO.md`。
- **交接记录结构**：`from_agent/to_agent/instruction/status/summary/deliverables(files_changed, tests_run, notes, blockers)/cost(turns, tokens, elapsed_ms)/scope/session_turn/turn_index/triggered_auto_handoff`，并保留旧 `result` 兼容字段。
- **阈值自动换段**（`handoff_gate`）：累计 tokens ≥ 2,500、累计 turns ≥ 6、或**距上次换段已产生 ≥ 4 条 handoff**（按批计数，触发一次后重新计数，不会每条都触发）时，把最近 12 条交接压成 snapshot（summary 220 字符、指令 160 字符），重置累计、`session_turn +1`，下一批专家拿到干净 scope。
- **工件交接**（`graph/coordination.py`）：agent 之间传的是带 `version/hash` 的结构化产物，而不是自然语言长文——`task_contract`（目标 + 验收标准 + 验证命令，supervisor 发布计划时生成）、`plan`（summary + 步骤 id/content/status）、`current_step`（每次 specialist 返回时记录 agent/instruction/status/changed_files）、`verdict`（verifier 判定）。`coordination_phase` 走 `planning → implementing → verifying → done/stopped`，只有 `verdict.passed` 能让本轮进入 `done`。
- **失败分类路由**：verifier 发布 `failure_class`（environment / plan / implementation / criteria）、`failure_signature`、`failure_repeats`、`escalation_level`、`retry_decision`；`routing.multi_agent_should_retry()` 只在该决策允许时把 verifier 接回 `context_compressor → supervisor`，environment、额度和升级耗尽都直接终局。同一失败重复 2 次要求换策略，再重复则停止交还用户。
- **重规划上下文隔离**：supervisor 只从 `verdict.evidence` + `failure_class/repeats/escalation_level` 和 `last_error` 得到失败摘要，不接收实现者自述（`last_actor_summary` 只写 final 报告）。
- **分步预算**：supervisor 单次 pass 内 `step_budget.max_specialist_calls`（默认 6）用尽后工具直接拒绝并提示收敛，`max_step_seconds`（默认 180s）作为 `deadline` 传入 `run_code_agent`/`run_search_agent`，专家循环到点即退出；全局仍由 `attempts/max_attempts` 兜底。
- **supervisor 预算**：循环上限 `min(12, actor_max_turns)`，单次 pass 累计 token 达到 `actor_token_budget` 即退出（`reason=token_budget`），每轮检查实例 deadline（multi-agent 当前未注入 deadline，见 8 节；单步 deadline 由 `step_budget` 提供），完全相同 handoff/计划不计进展，连续无进展即退出；退出原因、token 与 specialist 调用数写在 `supervisor_exit`，起点写 `supervisor_budget`。prompt 中 `sources` 只喂最近 20 条并记录省略数。

### 4.10 ReAct 模式

`react_node` 包一层 `core/react.stream_agent_events`：单消息循环（默认 15 轮），工具集与 actor 相同（但无策略门、无预算、无 patch gate），结束时取 `last_ai_content` 作为 `final_answer`，`passed=False`、`verification_status="not_verified"`。它使用 `stream_version=None`（兼容旧流协议），因此没有 v2 的 `updates/custom` 分帧，事件由节点自行 `node_start/node_output` 补足。

### 4.11 安全模型：六层纵深防御

| 层 | 机制 | 拒绝/触发条件 |
|---|---|---|
| 1 路径边界 | `WorkspaceSandbox.resolve()` | 绝对路径/盘符/`..`/Windows 冒号流/尾部空格或点/保留设备名 → 拒绝；解析后不在 root 下 → 拒绝；命中 `.git/.hg/.svn` → 拒绝；`.tacoagent` 可读写（任务记忆需要）；`iter_files` 跳过 14 类构建/缓存目录 |
| 2 编辑策略 | `actor_policy._tool_policy_rejection` | 改测试/夹具/测试配置/`.github`、绝对路径、空路径、截断响应 |
| 3 执行隔离 | `command_run` 后端选择 | `container`（强制，缺失即失败）/ `local`（仅进程内加固）/ `auto`（有镜像且 Docker 可达则容器，否则本地回退）。本地层：Windows Job Object（`KILL_ON_JOB_CLOSE`、进程数、单进程/整 job 内存、可选 CPU 硬上限）或 POSIX cgroup v2（`memory.max`、`memory.swap.max=0`、`pids.max`、`cgroup.kill`） |
| 4 命令审批 | `core/approval.RISK_PATTERNS` + `ApprovalScope` | `pip install`、`uv add/sync/pip install`、`npm/pnpm/yarn install 与 add`、`curl/wget`、`uvicorn`、`python -m http.server`；模式 `inline/auto/deny/interrupt`；`interrupt` 仅放行审批节点批准过的计划命令 |
| 5 写入回滚 | `FileJournal` | 版本指纹不一致 → `conflict` 不覆盖；硬链接/符号链接/目录联接拒绝；`.git/.tacoagent` 禁写；`O_EXCL` 不覆盖并发写入；日志写入与捕获用 `os.replace`/`os.rename` 原子落盘，遇 Windows 扫描器瞬时 `PermissionError` 按 0.05→0.8s 退避重试 |
| 6 并发与身份 | `workspace_lease` + `SessionSpace` | 同一工作区并发写 → `SessionBusyError`；会话归属不符/链接目录 → `PermissionError`；会话树发布优先原子重命名，瞬时锁重试后回退为复制，失败清理不掩盖原始错误 |

补充加固：
- 子进程环境变量过滤（`API_KEY/SECRET/TOKEN/PASSWORD/CREDENTIAL/PRIVATE_KEY/ACCESS_KEY/AUTH_TOKEN/COOKIE/SSH_AUTH_SOCK/GIT_ASKPASS`），并注入 `PYTHONIOENCODING=utf-8`。
- 命令长度 ≤8,000 字符、禁止 NUL；stdout/stderr 各截断 100,000 字符；超时先杀进程树（Windows `taskkill /F /T`，POSIX `killpg`），有 guardian 时改为关闭句柄/`cgroup.kill`。
- 容器参数：`--rm --network none --read-only --tmpfs /tmp:64m --tmpfs /run:8m --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --memory 1g --cpus 1.0 --user 65534:65534`，只挂载 workspace 到 `/workspace`。
- SWE-bench 评测：`DockerCommandRunner` 复用官方镜像容器执行 actor 命令与 verifier 测试，异常退出也通过 `atexit` 回收容器；运行器强制 `disable_web_search=True` 防止答案泄漏。

### 4.12 CLI 事件与渲染

`cli/render.py::_render_events` 边消费边渲染：`ai_delta` 原样流式输出（按节点切换换行），`node_start` 只对白名单节点打印一行，`tool_call/tool_result` 单行汇总（失败标红），`plan_snapshot` 打印计划与状态标记，`handoff` 打印委派方向，`verifier_result` 打印尝试次数与失败原因，`approval_required/approval_decision` 打印挂起与裁决，`workflow_error` 标红。全量消息事件（`ai_message`/`actor_summary`/`final_answer`）会避免与已流式输出的文本重复打印。

### 4.13 评测体系

| 组件 | 位置 | 能力 |
|---|---|---|
| SWE-bench runner | `evals/swebench/` | 数据加载、每实例独立 clone、强制任务路由、排除运行时文件、patch 收集、断点续跑、官方格式 `predictions.jsonl` |
| 官方 harness 适配 | `evals/swebench/` | 对接 SWE-bench 4.1.0 Docker 执行，读取逐实例 `report.json` |
| 工作流对比 | `evals/run_workflow_comparison.py` | 同一批样例跑 single/multi-agent，输出 `comparison.json` |
| 记忆 A/B | `evals/run_memory_profile_ab.py` | 八类节点记忆快照的 token/耗时微基准 |
| LLM 评分与追踪 | `deepeval` / `langsmith`（extra） | 端到端质量评分、trace 上报 |

---

## 5. 关键常数总表（以代码为准）

| 参数 | 值 | 来源 |
|---|---:|---|
| 上下文 token 上限 / 预留 / 压缩比例 / 保留量 | 400,000 / min(16,384, limit/5) / 0.65 / 20,000 | `context_monitor_node.py`、`orchestration_config.py` |
| elision 字符阈值 / 保留轮次 | 4,000 / 4 | `elision.py` |
| actor token / 轮次 / 续期 / 无进展 / 策略重述 | 200,000 / 30 / 45s / 2（single）·3（默认） / 2 | `actor_budget.py`、`actor_progress.py` |
| actor 内滚动压缩阈值 / 保留消息 | 60,000 tokens / 12 条（头部 3 条） | `actor_context.py` |
| 工具结果入 prompt 上限 | 6,000 字符（预览 5,300） | `tool_result_context.py` |
| 请求超时下限 / 退避基数 / 上限 / 倍率 | 1.0s / 0.5s / 8.0s / 2.0 | `provider.py` |
| actor 请求超时 / 重试次数 / 重试条件 | 60s / 1 / 超时 + 无生产补丁 + 剩余 > 5s | `actor_node.py`、`single_agent_workflow.py` |
| verifier 请求超时 / 重试 | 60s / 0 | `verifier_node.py` |
| 验证命令并行度 / 单条超时 | 4 / min(60, 剩余) | `verification_env.py` |
| verification 阶段预算（仅 single-agent 路径注入） | planner 60s / actor 300s / verifier 120s / 总 600s | `single_agent_workflow.py` |
| 递归上限 | 10 + max_attempts × 5（默认 25；react 85） | `orchestration_config.py` |
| 日志字符串截断 | 32,000 字符 + sha256:12 | `codec.py` |
| trace 摘要窗口 | head 20 / tail 80 | `trace.py` |
| handoff 阈值 / snapshot 条数 | 2,500 tokens / 6 turns / 4 次；12 条 | `handoff_gate.py` |
| supervisor 轮数上限 | min(12, actor_max_turns) | `multi_agent_supervisor_node.py` |
| 意图路由置信度下限 | 0.55（低于则走 chat） | `entry_nodes.py` |
| 会话上下文 / 单条 / 轮数 / assistant 摘要 | 7,000 / 4,000 / 200 / 800 字符 | `session.py` |
| 会话摘要事件上限 | 400 条 | `session_workflow.py` |
| planner 复杂度阈值 / 窗口占比 | 200 / 800 字符；15%/25%/35%，请求 50%/60%/75% | `planner_budget.py` |
| 仓库探测上限 | 400 文件 / 8KB 配置 / 25 顶层条目 | `repo_probe.py` |
| command_run 超时 / 长度 / 输出 | 30s（上限 300s）/ 8,000 字符 / 100,000 字符 | `command_run.py` |
| Windows Job 默认限额 | 单进程 2048MB / 整 job 4096MB / 64 进程 / CPU 0（关闭） | `windows_job.py` |
| POSIX cgroup 默认限额 | 2048MB / 64 pids，`swap.max=0` | `posix_cgroup.py` |
| 容器默认限额 | 网络 none / 1g / 1.0 CPU / 256 pids / 非 root 65534 | `container_sandbox.py` |
| explorer 置信度 | 0.35 + 0.15×文件数 + 0.02×命中数，封顶 1.0 | `tools/subagent.py` |
| 记忆评分权重 / 保护条数 / 半衰期 | 0.25/0.25/0.15/0.15/0.20(+recall 预留) / 6 / 21 天 | `memory/memory.py` |
| 审批恢复轮数上限 | 5 | `cli/app.py` |

### 5.1 本次修正的旧文档偏差

| 旧文档表述 | 代码实际 |
|---|---|
| `command_run` 默认 60s、上限 180s | 默认 30s、上限 300s（`CommandRunInput.timeout_seconds le=300`） |
| `explorer` 上限 60 | schema 上限 100；actor 参数限流后 60（两处不一致，见 8 节 P1-10） |
| 「四道闸」安全模型 | 六层纵深防御（路径/编辑/执行隔离/审批/回滚/并发身份） |
| 约 75 个文件、9,000 行 | 102 个文件、12,885 行 |
| 三种工作流 | 三套图 + 一个会话驱动（`session_workflow`） |
| checkpoint 可恢复工作区 | `restore_workspace_git` 恒 False，工作区回滚只走 `FileJournal` |
| README 的 `/read` `/create` `/edit` `/grep` `/run` | 当前 `_chat_loop` 未实现这些斜杠命令 |

---

## 6. 解决的问题（问题 → 机制 → 证据）

| # | 问题 | 机制 | 证据 / 效果 |
|---|---|---|---|
| 1 | 长任务上下文爆炸 | 图级双阈值 + elision + LLM 摘要 + actor 内滚动压缩 + 工具结果有界化 | 固定夹具记忆裁剪 58,820 → 7,547 tokens（实验值，-87%） |
| 2 | 每个节点收到全量记忆 | `MEMORY_NODE_PROFILES` 按节点白名单与字符预算裁剪 | searchAgent 的 history/notepad/index 全为 0 |
| 3 | 工具越权 | `WorkspaceSandbox` 四层校验 + 编辑策略门 | 绝对路径与 `..` 在解析阶段即抛 `WorkspaceBoundaryError` |
| 4 | 危险命令 | 10 类风险正则 + 4 种审批模式 | `approval.py::RISK_PATTERNS` |
| 5 | 改坏文件不可恢复 | `FileJournal` 版本化 undo + 两阶段落盘 + `O_EXCL` | 冲突检测五元组；不覆盖并发写入 |
| 6 | 过程不可追溯 | run log v2 + checkpoint + trace + 审计 JSONL | 40+ 事件映射；`fork/rewind` 到事件边界 |
| 7 | 「声称完成」但没改生产代码 | verifier + patch gate + 定向续接 | `require_production_patch`；失败断言原文回灌 |
| 8 | 修改测试来「通过」 | 测试路径硬拦截 | `_PROTECTED_PATH_PARTS` / 文件名模式 |
| 9 | 模型截断导致半截工具参数被执行 | `finish_reason ∈ {length,max_tokens}` 拒绝整轮工具调用 | `actor_policy._tool_calls_are_truncated` |
| 10 | 无限探索烧预算 | activity/productive 双信号 + 45s 续期 + 无进展止损 | `ProgressDetector.observe_turn` 用文件与失败集合 |
| 11 | 模型请求挂死拖垮预算 | `ProviderClient` deadline 传播 + 有条件重试 | 仅超时且无补丁时 1 次 |
| 12 | 中断后从头再来 | checkpoint 增量 + 日志回放 + 断点续跑 | `rebuild_state_from_run_log(since_seq, until_seq)` |
| 13 | 会话无法回退到分叉点 | run log v2 `fork/rewind` | 边界禁止落在未闭合 turn |
| 14 | 记忆只进不出 | 轻索引 + SQLite 详情 + `memory_get` + 评分清理 | 索引仅 ID/任务/状态/短提示 |
| 15 | 多 agent 消息膨胀 | 专家独立上下文 + 结构化交接 + 阈值换段 | handoff 2,500 / 6 / 4 |
| 16 | 多个工作流各写一套驱动 | `prepare_workflow_run` + `stream_graph_workflow` | 删除约 150 行重复循环 |
| 17 | Actor 节点臃肿 | 拆 `actor_policy/budget/progress/context/exit` | 节点只保留组装与编排 |
| 18 | 评测环境与泄漏 | 隔离仓库 + 禁用联网 + 统一验证分类 | `disable_web_search=True`；passed/failed/blocked/timed_out |
| 19 | 成绩口径混乱 | 报告拆「补丁率 / resolved 率 / 补丁后 resolved 率」 | 见第 7 节 |
| 20 | 会话无法暂停等待人工裁决 | `interrupt` 独立节点 + 进程级 saver + 同进程 resume + 批准集合闸门 | 恢复不重放 actor 工具循环；计划外风险命令被拒绝 |
| 21 | 命令超时后残留子进程 | Job Object / cgroup v2 / 容器 `--rm` + 进程树强杀 | 句柄关闭即杀整棵树 |
| 22 | 重试轮次重复跑全量测试 | 增量验证（目标+失败+未执行），末轮全量 | `verification_skipped` 事件 |
| 23 | planner 凭空猜测试命令 | 仓库只读探测 + 兜底计划复用原生测试命令 | `repository.test_commands` |
| 24 | planner 超时拖死小任务 | 复杂度自适应窗口 + 子进程硬截止 | `planner_budget_start` 事件 |
| 25 | 多会话合并前无法预判冲突 | baseline + undo 足迹三层比较 + `propose-merge` | hard 冲突 exit 1 |

---

## 7. 评测结果（历史，2026-09；本次未重跑）

统一条件：`single-agent`、`deepseek-v4-pro`、planner 150s / actor 300s / verifier 120s、实例硬上限 600s。

| 运行 | 提交 | 完成 | resolved | 空补丁 | 错误 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `taco10lf` | 10 | 7 | 2 | 2 | 1 | 早期配置 |
| `new10lf20260906` | 10 | 9 | **6** | 1 | 0 | 最终配置（node-trimmed 记忆 + 硬阶段状态机） |
| `contexttrim10official` | 10 | 4 | 3 | 5 | 1 | 上下文裁剪对照 |

数据来源：`.swe-official/*.json` 官方汇总；过程见 `docs/SWEBENCH_NEW10_RESULTS_2026-09-06.md`、`docs/SWEBENCH_NEW10_FINALVERIFY_RESULTS_2026-09-07.md`。

> 口径提醒：这些数字早于本轮审批/guardian/编排重构，仅作历史基线；若要对外引用需重跑。

---

## 8. 可改进点审视

按「影响面 × 修复成本」排序。每条给出证据位置与建议，便于直接开工。

### P0 — 安全 / 正确性

**P0-1（已修复，2026-12-27）`interrupt` 审批可能静默放行真实命令**
- 原问题：`graph/approval_node.py::_risky_commands` 只扫描 `state["verification_commands"]`；无风险命令时直接返回 `approved=True`。`graph/node_utils.py::_effective_approval_mode` 在 `interrupt` + 已批准时把工具模式改成 `auto`。而 actor 真正执行的是模型生成的 `command_run` tool_call，不在 `verification_commands` 中，于是计划外的 `pip install` 等命令会被直接执行。
- 修复（双通道）：
  1. `core/approval.py` 新增 `normalize_command()` 与 `ApprovalScope`（空白归一化后的命令集合）。
  2. `approval_node` 同时发布 `risky_commands`（展示）与 `approved_commands`（精确放行集）；计划无风险命令时集合为空，不再代表「全部放行」；也支持 UI 回传 `approved_commands` 子集，且会与计划命令求交，不能借审批越权。
  3. `node_utils._effective_approval_mode` 在批准后返回 `interrupt`（不再是 `auto`），并由 `_approval_scope()` 把集合注入 `CommandRunTool.approved_commands`。
  4. `CommandRunTool` 在 `interrupt` 模式下只放行集合内命令；集合为空、缺失决策或命令不在集合内一律 `approval_denied`，错误信息提示「加入计划或改用 `--approval auto`」，不再回退 inline handler。
- 回归测试：`tests/test_approval.py` 新增 9 项，覆盖「计划无风险命令 + actor 发起 `pip install` 必须拒绝」「仅放行计划内命令」「空白归一化」「UI 子集求交」「拒绝后集合为空」「工具层集成拒绝」；全量 `338 passed, 7 skipped`（`test_change_footprint.py` 已改用仓库统一的短临时目录，并给会话发布目录的 rename 增加瞬时锁重试）。

**P0-2 `auto` 沙箱模式静默降级为本地执行**
- 证据：`tools/command_run.py::_select_backend` 在 `TACO_SANDBOX_IMAGE` 未设置或 Docker 不可达时返回 `local_fallback`，只在结果里带 `sandbox` 字段，不告警、不阻断。
- 后果：用户以为命令在容器里跑，实际在宿主机跑（仅 Job/cgroup 资源限额）。
- 建议：启动时打印一次沙箱后端与降级原因；或提供 `TACO_SANDBOX_STRICT=1` 让 auto 模式不可用时直接失败；把降级写进 run log 事件。

**P0-3 `interrupt` + `chat` 与 stdin 读线程竞争**
- 证据：`cli/app.py::_chat_loop` 启动 `UserChannel.start_stdin_reader()` 常驻读 stdin；`_ask_interrupt_approval` 用 `typer.confirm` 也读 stdin。
- 后果：`taco chat --approval interrupt` 时审批输入可能被后台线程抢走，表现为「按了 y 但没生效」。
- 建议：挂起等待审批期间暂停/关闭 stdin reader（或在 resume 前 join），恢复后再重启；或审批改用独立 fd/tty 输入。

### P1 — 一致性 / 质量

**P1-4 multi-agent 没有实例总时长与阶段预算**
- 证据：`workflow/multi_agent_workflow.py::stream_multi_agent_workflow_events` 的 inputs 只有 `max_attempts/actor_convergence_limit/user_channel`，没有 `run_deadline_monotonic`、`actor_time_budget_seconds`、`verifier_*`、`context_*`；`RunBudget.from_state` 因此全部落默认值（`remaining=None`，actor 软预算 = min(300, 300−120) = 180s，上限 300s）。
- 后果：multi-agent 只受 supervisor 12 轮与 actor 自身 30 轮约束，没有「整单 10 分钟」上限；与 single-agent 行为不一致。
- 建议：提取 `build_workflow_inputs(mode, ...)` 统一构造三套 inputs，multi-agent/react 也接受 CLI 的 `--budget` 类参数。

**P1-5 无进展阈值在两种模式下不一致**
- 证据：single-agent 写入 `actor_no_progress_turn_limit=OrchestrationConfig(2)`；multi-agent 未写，`RunBudget` 回退到 `NO_PROGRESS_TURN_LIMIT=3`。同一参数两种行为。
- 建议：并入 P1-4 的统一 inputs 构造。

**P1-6 verifier 模型调用无重试，网络抖动直接判 `not_verified` → `final`**
- 证据：`verifier_node.py` 用 `ProviderClient(request_timeout=60, max_retries=0)`；`routing.verifier_route` 对 `not_verified` 直接去 `final`，不消耗修正额度。
- 后果：一次瞬时超时就让本可修好的任务收尾为「未验证」，与「429/5xx/超时重试、400 不重试」的既有约定不符（这里连超时都没重试）。
- 建议：verifier 也接入 `ProviderClient.invoke` 的重试（仅超时、1 次、受 deadline 约束）；或把「环境/网络失败」单独记为 `environment_failed`，不进入最终判定。

**P1-7 文档与代码漂移（多处）**
- 证据：README 的 `/read /create /edit /grep /run`；旧 TECH 的 `command_run 60/180`、`explorer 60`、「四道闸」、文件数/行数；`--approve` 与 `--approval` 冲突时静默优先。
- 建议：把「斜杠命令表」「工具上限表」「常数表」改为从代码常量生成/校验（一条 pytest 断言即可），并在 CI 中跑；删除 README 中不存在的命令说明。

**P1-8 子 agent 串行执行**
- 证据：`multi_agent_supervisor_node` 在 supervisor 循环内同步调用 `run_search_agent` / `run_code_agent`，`CallSearchAgentTool` 之间没有并行批次。
- 后果：多个独立检索/实现子任务耗时线性叠加。
- 建议：只读的 `searchAgent` 允许并行（线程池 + 结果聚合），写入类 `codeAgent` 保持串行；在 supervisor prompt 中明确「可并行委派只读任务」。

**P1-9 恢复后的 run 落在新 trace**
- 证据：`workflow/resume.py` 调用 `prepare_workflow_run` 会生成新的 `trace_id`；原 trace 已以 `interrupted` 收尾；`resume` 不接收 `session_context/user_channel/max_attempts` 之外的输入。
- 后果：一次任务的事件被拆到两条 trace，`trace-show` 需要人工拼接；恢复轮次的记忆/会话上下文与首轮不同。
- 建议：`resume_workflow_events` 接受原 `trace_id` 并续写同一 `events.jsonl`；至少在新 trace 头写 `parentSession/resumedFrom`。

**P1-10 `explorer` 上限三处不一致**
- 证据：`ExplorerInput.max_results le=100`（tool schema）、`ExplorerTool.invoke` `min(...,100)`、`_bound_tool_args` `min(...,60)`。
- 后果：模型看到的上限与运行时上限不同，容易触发「参数被悄悄改小」。
- 建议：抽 `MAX_EXPLORER_RESULTS` 常量，schema/bound/doc 共用。

**P1-11 变更足迹取「最后一次」依赖 UUID 文件名顺序**
- 证据：`core/file_journal.py::change` 的 record 没有时间戳；`core/change_footprint.py::_read_final_per_path` 用 `sorted(root.glob("*.json"))`（UUID 名）遍历并覆盖，得到的是「名称序最后一个 applied」而非时间序最后。
- 后果：同一路径多次编辑时可能取到较早的 `after_version`，把实际存在的 hard 冲突判成 soft 或反之。
- 建议：journal record 增加 `created_at`/自增 `sequence`，足迹按该字段排序取最后；补一条「同路径三次编辑」测试。

### P2 — 性能 / 可观测性 / 可维护性

| 编号 | 问题 | 证据 | 建议 |
|---|---|---|---|
| P2-12 | 每次工具调用后都跑一次 `git status` | `actor_node.py` 工具循环内 + 每轮结束各调 `inspect_workspace_patch` | 按需触发（仅在编辑/命令后）或加 200ms 节流；大仓库可改为 `git status -uno` |
| P2-13 | checkpoint light 模式全量 manifest + bare git commit | `checkpoint.py::save` 在状态切换点 `rglob` + 逐文件 sha256 | 大仓库改为增量（只对变更路径）+ 可配置关闭 git 快照 |
| P2-14 | `model_request` 把完整 messages 写进 JSONL | `core/model.py::iter_model_stream`；codec 只截断单字符串，不限制列表总量 | 只存摘要（角色+长度+hash）+ 最近 N 条，或按 run 设置总预算 |
| P2-15 | 新事件未进 `EVENT_TYPES` | `approval_required`/`approval_decision`/`handoff` 之外的新事件会落 `plugin:` | 补齐词表并加单测：所有 `stream_writer` 事件类型都必须有映射 |
| P2-16 | 隔离未启用时无法区分原因 | `command_run` 里 `isolation` 为空字符串（平台不支持/不可写/被环境变量关闭都为空） | 返回 `isolation_reason`（unsupported/disabled/probe_failed） |
| P2-17 | 三份 `_translate_event` 重复 | `single/multi/react_workflow.py` | 抽 `EVENT_TRANSLATORS` 表，公共分支共享 |
| P2-18 | `--approve` 覆盖 `--approval` 无提示 | `cli/app.py::run` `mode = AUTO if approve else approval` | 二者同时给出时报 `BadParameter` |
| P2-19 | 审批恢复 5 轮后静默结束 | `_run_and_render` 循环结束无事件 | 发出 `approval_rounds_exhausted` 并提示人工处理 |
| P2-20 | `RECOVERY.md` 暗示可还原工作区 | `restore_workspace_git` 恒 False，但 Markdown 仍列 Git commit | 文案改为「快照可查、不可自动还原；回滚请用 change_id」 |
| P2-21 | 记忆 recall 维度未启用 | `MEMORY_SCORE_WEIGHTS["recall"]=0.0`，无 recall 埋点 | 在 `memory_get` 命中时累加计数并传入 `score_task_memories` |
| P2-22 | Mem0 只读 `OPENAI_*` | `memory/memory.py::_create_mem0` 用 `OPENAI_API_KEY/OPENAI_MODEL`，不认 `TACO_*` | 与模型层统一走 `TACO_*` 优先、`OPENAI_*` 回退 |
| P2-23 | 评测容器未对齐通用容器加固 | `verification_env.py::DockerCommandRunner` 无 `--cap-drop/--read-only/--pids-limit`，镜像内 root | 若仅评测用需在文档与代码注释显式标注；否则补最小加固（cap-drop、pids、内存） |
| P2-24 | 测试缺口 | 336 项用例覆盖了沙箱/guardian/审批节点；审批双通道已补 9 项回归 | 仍缺 multi-agent 预算、足迹排序、chat+interrupt stdin 三类回归，建议各补 1 条端到端用例 |

---

## 9. 扩展指南

| 想做的事 | 落点 |
|---|---|
| 新增工具 | 实现 `Tool` 协议（`name`/`description`/`invoke`），在 `_default_registry` 注册；自动获得审计；若需模型可调，再在 `build_structured_tools` 加 schema |
| 新增图节点 | 写 `def node(state) -> dict`；静态 DAG 在 `WorkflowTopology` 登记节点与边（`observed` 集合内的节点自动包装），动态图在 `DynamicTopology.nodes` 登记节点并在 `routing.multi_agent_decisions()` 补下一跳；再补 `_translate_event` 分支 |
| 新增工作流 | 复用 `prepare_workflow_run` + `stream_graph_workflow`，只提供 graph、inputs 与事件翻译；固定流程用 `WorkflowTopology`，运行时决定顺序用 `DynamicTopology` |
| 调整阈值 | 改 `OrchestrationConfig` 默认值或从 workflow inputs 透传；不要在节点里硬编码 |
| 换模型后端 | 设 `TACO_MODEL`/`TACO_BASE_URL`；测试用 `use_model_factory()` 注入假客户端 |
| 接入新语言 | 在 `pyproject` 的 `multilang` 增加 tree-sitter 包，并在 `code_intel` 的 `_LANGUAGE_BY_SUFFIX`/`_GRAMMAR_MODULES` 注册 |
| 调整记忆策略 | 改 `MEMORY_NODE_PROFILES` 的 `working/history/notepad/external_index`；或传 `memory_profile_mode="legacy-uniform"` 做对照 |
| 新增审批入口 | 只改 `approval_node`（决策来源）与 `_effective_approval_mode`（工具消费），不要在 actor 内部挂起 |
| 新增沙箱后端 | 实现 `open()/assign(pid)/close()` 三个方法，在 `_local_guardian()` 注册，并按 `isolation` 字段回报类型 |

---

## 10. 关键文件索引

| 主题 | 文件 |
|---|---|
| CLI 入口与命令 | `cli/app.py`、`cli/{session,trace,memory}_commands.py`、`cli/render.py` |
| 工作流装配与驱动 | `workflow/builder.py`、`workflow/driver.py`、`workflow/resume.py`、`workflow/session_workflow.py` |
| 状态模型 | `graph/state.py` |
| 编排配置 / 预算 / 路由 / 退出 | `graph/orchestration_config.py`、`run_budget.py`、`routing.py`、`actor_exit.py` |
| 审批 | `graph/approval_node.py`、`graph/saver.py`、`core/approval.py` |
| Actor 与策略 | `graph/actor_node.py`、`actor_policy.py`、`actor_budget.py`、`actor_progress.py`、`actor_context.py` |
| 验证闭环 | `graph/verifier_node.py`、`verification_env.py`、`verification_plan.py`、`verification_feedback.py`、`patch_status.py` |
| 上下文管理 | `graph/context_monitor_node.py`、`context_compressor_node.py`、`elision.py` |
| 多 Agent 协作 | `graph/multi_agent_supervisor_node.py`、`graph/coordination.py`、`handoff_gate.py`、`handoff_scope.py`、`agents/*` |
| 规划 | `graph/single_agent_planner_node.py`、`planner_support.py`、`planner_budget.py`、`repo_probe.py` |
| 运行时与 provider | `core/runtime.py`、`core/provider.py`、`core/model.py` |
| 持久化与回放 | `core/run_log.py`、`core/checkpoint.py`、`core/codec.py`、`core/trace.py` |
| 安全与回滚 | `core/workspace.py`、`core/file_journal.py`、`core/container_sandbox.py`、`core/windows_job.py`、`core/posix_cgroup.py` |
| 会话与多用户 | `core/session.py`、`core/session_space.py`、`core/change_footprint.py` |
| 工具 | `tools/factory.py`、`tools/registry.py`、`tools/command_run.py`、`tools/code_intel.py`、`tools/subagent.py` |
| 记忆 | `memory/layered.py`、`memory/service.py`、`memory/external_store.py`、`memory/memory.py` |
| 评测 | `evals/run_workflow_comparison.py`、`evals/swebench/`、`docs/SWE_BENCH_*.md` |
