# TacoAgent 技术栈、底层机制与架构详解

> 更新时间：2026-12-20　｜　范围：`src/tacoagent/` 全量模块 + `evals/` + `docs/` 实验记录
> 源码规模：约 75 个 Python 文件、约 9,000 行（`src/tacoagent/`）
> 说明：文中数值均为代码常量或实验文档中的实测值，括号内标注来源文件。

## 1. 项目定位与运行形态

TacoAgent 是面向**本地代码仓库**的终端编码 Agent：输入一句自然语言任务或一个 issue，它在指定 workspace 内完成「理解 → 检索 → 编辑 → 执行验证 → 自检修正」的闭环，并把全过程写成可回放的事件日志。

运行形态：

```text
taco                       # 无子命令直接进入交互式会话（默认 multi-agent）
taco run "<task>"          # 单次执行
taco chat                  # 交互式会话
taco info                  # 当前模型 / base_url / 配置状态
taco rollback [change_id]  # 撤销文件写入
taco trace|session|memory …# 会话日志、轨迹、任务记忆管理
```

会话内斜杠命令：`/help`、`/mode multi-agent|single-agent|react`、`/files`、`/diff`、`/undo [id]`、`/model`、`/approve on|off`、`/clear`、`/exit`。

模型配置（`core/model.py`）：

| 变量 | 作用 | 默认 |
|---|---|---|
| `TACO_API_KEY` / `OPENAI_API_KEY` | 鉴权 | 无（缺失即报错） |
| `TACO_MODEL` / `OPENAI_MODEL` | 模型名 | `gpt-4o-mini` |
| `TACO_BASE_URL` / `OPENAI_BASE_URL` | OpenAI 兼容端点 | `https://api.openai.com/v1` |

`.env` 发现规则：从当前目录向上查找第一个**含 API key** 的 `.env`，用 `load_dotenv(override=False)` 加载，不覆盖真实环境变量。

## 2. 技术栈全景

### 2.1 依赖与版本约束（`pyproject.toml`）

| 类别 | 依赖 | 版本约束 | 用途 |
|---|---|---|---|
| 语言 | Python | ≥ 3.10 | 全量实现 |
| 编排 | `langgraph` | ≥1.2.11,<1.3 | 图状态机、流式、错误处理 |
| 模型 | `langchain-openai` | ≥0.3 | `ChatOpenAI`，兼容 OpenAI 协议 |
| 核心 | `langchain-core` | ≥0.3 | 消息类型、`bind_tools`、`add_messages` |
| CLI | `typer` + `rich` | ≥0.12 / ≥13 | 命令、表格、流式渲染 |
| 配置 | `python-dotenv` | ≥1.0 | 环境加载 |
| 打包 | `hatchling` | — | 产出 `taco` / `tacoagent` 入口 |

可选 extras：

| extra | 依赖 | 启用后获得 |
|---|---|---|
| `memory` | `mem0ai`、`qdrant-client` | 记忆的向量语义召回 |
| `search` | `tavily-python` | `searchAgent` 联网检索 |
| `multilang` | `tree-sitter` + JS/TS/Java/Go/Rust/C/C++/C#/Ruby/PHP 语法包 | 非 Python 符号级大纲 |
| `evaluation` | `deepeval`、`langsmith` | 工作流对比与 LLM 评分追踪 |
| `swebench` | `datasets`、`swebench` | 官方基准执行 |

### 2.2 LangGraph：图编排的底层逻辑

- **状态即单一类型**：`StateGraph(TacoGraphState)`，`TacoGraphState` 由 7 个领域 `TypedDict` 多继承 + 1 个 `context` 通道组成（见 3.2）。
- **reducer 语义**：只有 `messages` 字段用 `Annotated[list[BaseMessage], add_messages]`，节点返回的消息会**追加**而非覆盖；其余字段默认替换。`context` 通道用自定义 `merge_context` 做浅合并，实现「子字段局部更新不丢兄弟字段」。
- **错误处理下沉**：`graph.set_node_defaults(error_handler=handle_node_error)`，任何节点抛错都会路由到 `workflow_failure` 节点并转成 `workflow_error` 事件，再由 driver 抛 `WorkflowExecutionError`。
- **流式协议**：`graph.stream(..., stream_mode=["updates","custom"], version="v2")`。`updates` 是节点级状态增量，`custom` 是节点内 `get_stream_writer()` 发出的细粒度事件（token、工具调用、预算、压缩等）。
- **为什么不用 LangGraph 的 checkpoint 后端**：项目自建 `CheckpointManager` + 追加式 run log（见 3.7），目的是让「状态 = 日志投影」可审计，且能把 `fork/rewind` 做到事件级边界。

### 2.3 模型层：协议隔离与可替换性

- **统一工厂**：所有节点只调 `create_model()`，不直接 new `ChatOpenAI`。`use_model_factory()` 用 `ContextVar` 在上下文内替换工厂，离线回放/测试注入假客户端时不改业务代码。
- **流式与回退**（`iter_model_stream`）：先 `stream()` 产出 `delta`，结束时给出完整响应；provider 不支持流式或**首个 chunk 前**失败时回退 `invoke()`；流到一半失败则**直接抛出**，避免展示半截答案后静默重试。
- **用量归一化**：`usage_metadata` 优先，回退 `response_metadata.token_usage`；字段统一成 `input/output/total_tokens`，再映射为日志的 camelCase（`inputTokens` 等）。
- **超时与重试的唯一出口**：`ProviderClient`（见 2.7）。

### 2.4 工具层：受控、可审计、可绑定

工具不是裸函数，而是 `Tool` 协议对象，统一经 `ToolRegistry.invoke()`：

```text
模型 tool_call
  → actor 策略门（路径/测试文件/截断）
  → actor 参数限流（_bound_tool_args）
  → ToolRegistry.invoke
       ├─ 写 tool_started 审计
       ├─ 执行 → 异常或 {"ok": false} 记 tool_failed，否则 tool_succeeded
       └─ 返回 dict 结果
  → 结果裁剪（_prompt_tool_result）→ ToolMessage 回灌
```

默认注册 11 个工具（`tools/factory.py::_default_registry`）：

| 工具 | 能力 | 关键约束 |
|---|---|---|
| `list_workspace_files` | 列目录 | 上限 500，跳过 ignored 目录 |
| `file_read` | 读文本 | 支持行区间；actor 内上限 20,000 字符 |
| `code_outline` | 符号大纲 | ast / tree-sitter；上限 120 项 |
| `explorer` | 只读检索 | 返回 `file:line` + 置信度，不返回整文件 |
| `file_create` | 新建 | 不覆盖已有文件 |
| `file_edit` | 编辑 | `exact`/行模式/unified patch；`old_text` 必须唯一 |
| `file_delete` | 删除 | 不支持目录递归 |
| `regex_search` | 正则检索 | 上限 60 条结果 |
| `command_run` | 执行命令 | 超时上限 180s；风险命令需审批 |
| `test_runner` | 测试专用 | 只回传失败用例与错误摘要 |
| `memory_get` | 读记忆详情 | 只读，按 `memory_id` 精确取回 |

multi-agent 额外注册 Todo 工具与两个**子 Agent 交接工具**（`CallSearchAgentTool`、`CallCodeAgentTool`），子 Agent 使用独立消息历史，不把内部消息回灌给 supervisor，避免消息膨胀。

### 2.5 代码智能：ast + tree-sitter

`tools/code_intel.py` 按扩展名路由语言：`.py/.pyi` 用标准库 `ast`，其余 11 种语言用 tree-sitter 语法包（`tree_sitter_javascript`、`language_typescript`、`language_tsx`、`java`、`go`、`rust`、`c`、`cpp`、`c_sharp`、`ruby`、`php`），把语法节点映射成统一符号类型（class/function/method/interface/enum/type）。语法包缺失时抛 `UnsupportedLanguageError`，不回退成全文注入。

`explorer` 是「零模型」的检索器：按行正则匹配（非法正则自动转义为字面量），每条命中给出 `file/line/column/excerpt`，置信度公式 `min(1.0, 0.35 + 0.15×命中文件数 + 0.02×命中数)`，命中为空时置信度 0。

### 2.6 记忆层：三层结构 + 两级存储

分层记忆（`memory/layered.py`）：

```text
LayeredMemory
├── rules               # 固定工作区规则（相对路径、TODO/NOTEPAD/HISTORY_SUMMARY 的语义等）
├── working_memory      # 当前任务状态切片（按节点白名单挑选）
└── history_summary_store
     ├── history         # HISTORY_SUMMARY.md 摘要（按字符预算截断）
     ├── notepad         # NOTEPAD.md 持久笔记
     └── external_index  # SQLite 外部记忆的轻量索引（ID/任务/状态/短提示）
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

**两级存储**（`memory/external_store.py`）：详细记录落 SQLite（`.tacoagent/memory/external_memory.sqlite3`），表结构：

```sql
memories(memory_id TEXT PRIMARY KEY, created_at TEXT, session_id TEXT,
         session_turn INTEGER, task TEXT, status TEXT,
         summary_hint TEXT, detail_json TEXT)
CREATE INDEX idx_memories_created_at ON memories(created_at DESC)
```

写入为 `INSERT … ON CONFLICT(memory_id) DO UPDATE`；layered 只注入索引（ID + 短提示），Agent 判定相关后再用只读 `memory_get` 取 `detail_json`。语义召回（Mem0/Qdrant）只负责产出相关 ID，默认关闭以避免额外 embedding 请求。

### 2.7 持久化：run log + checkpoint + 压缩账本 + undo 日志

**run log v2**（`core/run_log.py`）是唯一事实来源，首行为会话头，其后每行一个带命名空间的事件：

```json
{"type":"session","version":2,"id":"...","createdAt":1735848000000,"cwd":"..."}
{"type":"turn/start","seq":1,"time":1735848000123,"data":{...}}
{"type":"assistant/message","seq":2,"time":...,"data":{...},"surfaceOp":"append"}
```

- `EVENT_TYPES` 把旧 trace 事件名映射到 dsh 风格词表（`graph_update→state/update`、`tool_call→tool/call`、`context_elision→compact/elide`、`provider_retry→llm/retry-started` 等 40 余项）；未建模事件落 `plugin:<name>`。
- 消息历史是**派生面**：只有 `user/message`、`assistant/message`、`tool/result` 投影进 `derive_messages()`；`surfaceOp:"replace"` 隐藏被取代的 `sourceEventSeqs` 而不删原始记录，压缩因此可审计。
- `iter_events(until_seq=...)` 支持任意边界回放；`fork()` 复制前缀到新 trace 并记录父会话，`rewind()` 原地截断并备份被丢弃事件，边界校验拒绝落在**未闭合 turn** 内（防止 `tool_call` 与 `tool_result` 配对破损）。

**codec**（`core/codec.py`）：日志中字符串超过 `MAX_LOGGED_TEXT = 32000` 截断并附 `sha256:<digest>`；checkpoint 保留完整内容；消息统一走 LangChain `messages_to_dict/messages_from_dict`。

**checkpoint**（`core/checkpoint.py`）：字段级 reducer 注册表 `REDUCERS = {"messages": add_messages}`，`apply_update()` 是 live 累积与日志回放的**同一实现**；未知字段默认替换。`rebuild_state_from_run_log(since_seq, until_seq)` 把快照当缓存，回放其后的增量，崩溃不会静默丢状态。

**压缩账本**：被压缩的原始消息追加写 `.tacoagent/memory/compactions.jsonl`；`HISTORY_SUMMARY.md` 只保留最新折叠视图。

**undo 日志**（`core/file_journal.py`）：写前把原始字节与版本写入 `.tacoagent/undo/<id>.json`，返回 `change_id`；版本指纹为 `sha256 + size + mtime_ns + inode + mode`；发布新文件用 `O_EXCL` 独占创建，绝不覆盖并发写入者；记录按 `prepared → applied` 两阶段落盘（`fsync` + 原子替换），未完成记录不自动回滚。

### 2.8 并发、隔离与多用户

- **运行期依赖不进图状态**：`RuntimeState` 通过 `bind_runtime()` 注入 `ContextVar`，driver 在 `graph.stream` 期间绑定、结束后解绑；checkpoint 里只有纯 JSON。
- **工作区租约**：一次会话/任务持有 workspace lease（`core/session_space.py::workspace_lease`），配合 undo 的跨进程锁，保证「同一工作区不并发写」。
- **多用户/多会话**：`taco run --user alice --session <id>` 让会话记录、undo 归属、回退检查都按用户隔离；回退时校验归属，运行中禁止从 CLI 回退。
- **流式渲染**：`ai_delta` 只用于终端实时显示，**不写入 trace**，避免每个 chunk 撑大日志。

### 2.9 评测体系

| 组件 | 位置 | 能力 |
|---|---|---|
| SWE-bench runner | `evals/swebench/` | 数据加载、每实例独立 clone、强制任务路由、排除运行时文件、patch 收集、断点续跑、官方格式 `predictions.jsonl` |
| 官方 harness 适配 | `evals/swebench/` | 对接 SWE-bench 4.1.0 Docker 执行，读取逐实例 `report.json` |
| 工作流对比 | `evals/run_workflow_comparison.py` | 同一批样例跑 single/multi-agent，输出 `comparison.json` |
| 记忆 A/B | `evals/run_memory_profile_ab.py` | 八类节点记忆快照的 token/耗时微基准 |
| LLM 评分与追踪 | `deepeval` / `langsmith`（extra） | 端到端质量评分、trace 上报 |

防泄漏：SWE-bench 运行器设置 `disable_web_search=True`，禁止 `searchAgent` 联网检索到基准答案。

## 3. 架构详解

### 3.1 分层视图

```text
┌─────────────────────────────────────────────────────────────┐
│ CLI (Typer + Rich)                                          │
│  run / chat / info / rollback / trace / session / memory     │
└───────────────┬─────────────────────────────────────────────┘
                │ stream_session_events（会话包装：租约、turn、摘要、任务记忆）
┌───────────────▼─────────────────────────────────────────────┐
│ workflow 层                                                  │
│  single_agent_workflow / multi_agent_workflow / react        │
│  driver：prepare_workflow_run → stream_graph_workflow        │
└───────────────┬─────────────────────────────────────────────┘
                │ LangGraph StateGraph（updates + custom 流）
┌───────────────▼─────────────────────────────────────────────┐
│ graph 层：intent_router / planner / supervisor / actor /     │
│            verifier / context_monitor / compressor           │
└───────────────┬─────────────────────────────────────────────┘
                │
┌───────────────▼──────────────┐   ┌──────────────────────────┐
│ core 层                      │   │ memory 层                 │
│ runtime / provider / model   │◄──┤ layered / MemoryService   │
│ checkpoint / run_log / codec │   │ external_store(SQLite)    │
│ trace / approval / journal   │   └──────────────────────────┘
└───────────────┬──────────────┘
                │
┌───────────────▼─────────────────────────────────────────────┐
│ tools 层：11 个受控工具 + 子 Agent 交接工具 + 审计 JSONL      │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 状态模型

`TacoGraphState` = 7 个领域 `TypedDict` 多继承 + `context` 通道：

| 分组 | 主要字段 |
|---|---|
| `CoreState` | `task`、`messages`(add_messages)、`plan_summary`、`todos`、`acceptance_criteria`、`final_answer`、`last_actor_summary`、`attempts`/`max_attempts`、`last_error`、`workflow_error`、`patch_status`、`plan_superseded`、`user_channel` |
| `VerificationState` | `verification_commands`、`target_test_commands`、`verification_results`、`actor_verification_results`、`verification_checks`、`verification_status`、`verification_feedback`、`require_production_patch`、`passed` |
| `ContextState`（`context` 通道） | `research_notes`、`sources`、`session_context`、`context_summary`、token 计数/上限/预留/比例/保留量、双阈值、`context_should_elide/compress`、`context_next_node`、`compression_events` |
| `HandoffState` | `agent_handoffs`、三个 `*_summary`、`session_id/turn`、handoff 三个阈值与累计、`handoff_session_snapshot` |
| `ReactState` | `react_token_usage`、`react_max_loops` |
| `BudgetState` | actor/planner/verifier 时间预算、`actor_token_budget`、`actor_max_turns`、收敛额度、无进展额度、`run_deadline_monotonic` |
| `IntentState` | `intent_route/reason/confidence`、`chat_response`、`force_workflow`、`disable_web_search` |

兼容层：`pack_context()` 把散落的 `ContextState` 字段收进 `context` 通道，`node_view()` 再把 `context` 摊平给节点读写——节点代码始终看到扁平字段，checkpoint 里只存一个嵌套通道。

### 3.3 一次任务的时序

```text
CLI.run(task)
 → stream_session_events
     ├─ workspace_lease(workspace)          # 独占工作区
     ├─ SessionManager.start_turn(task)     # session_id / turn / 历史上下文
     └─ workflow 事件流
 → prepare_workflow_run
     ├─ RuntimeState(trace_id="trace-xxxxxxxxxxxx")
     ├─ WorkflowEventRecorder（写 trace/*）
     └─ CheckpointManager（轻量快照）
 → stream_graph_workflow
     ├─ bind_runtime(runtime)               # ContextVar 注入
     ├─ recorder.start(workflow, task, inputs)
     └─ graph.stream(..., ["updates","custom"], version="v2")
         ├─ custom 事件 → 原样下发（ai_delta 不落盘）
         └─ updates 事件 → 合并 checkpoint → 记录 state/update → 翻译成稳定事件下发
 → recorder.end(status, result) → 任务记忆摘要写入 SQLite
```

节点级事件契约：`node_start` / `node_output` 由 `_observed_node` 包装器统一产出（含 `started_at`、`duration_ms`、`task_status`、`input_instruction`、`return_result`），业务事件（`tool_call`、`handoff`、`plan_snapshot`、`verifier_result`…）由节点自己 `stream_writer()` 发出。

### 3.4 三种工作流的节点拓扑

| 工作流 | 节点链 | 适用 | 代价 |
|---|---|---|---|
| single-agent | intent_router → planner → context_monitor/compressor → actor → verifier（失败回 actor） | 实现/修复/重构等有明确验收的任务 | 模型调用多，比纯 ReAct 慢 |
| multi-agent | intent_router → supervisor → {searchAgent \| codeAgent} → verifier（失败回 supervisor） | 需要联网资料、来源、研究后实现 | 调用链最长，token 成本最高 |
| react | intent_router → 单节点工具循环（`max_loops` 默认 15） | 小任务、低开销基线 | 无 planner/verifier，易耗尽轮次未落盘 |

> 口径说明：CLI 的 `run`/无子命令交互默认 `multi-agent`（`cli/app.py` 的 `WorkflowMode.MULTI_AGENT`），而 `session_workflow.py` 的函数级默认是 `single-agent`；`docs/WORKFLOWS.md` 描述的是后者。对外使用以 CLI 为准。

### 3.5 Actor：双层状态机

外层（图）：

```text
planner → [actor → verifier] → 失败定向续接 actor / 通过 final
```

内层（单个节点内，最多 `max_turns` 轮）：

```python
for turn in range(max_turns):
    if steer := _take_steer(state):        # 用户中途插话
        plan_superseded = True; break      # → actor_route 回到 planner
    if now >= maximum_deadline:  break     # instance_time_budget
    if tokens_used >= token_budget: break  # token_budget
    if now >= soft_deadline and not has_productive_progress: break
    response = stream_model(provider.build(tools), messages)
    if not response.tool_calls: break      # natural_completion
    for call in tool_calls:
        rejection = 截断判定 or _tool_policy_rejection(...)
        if rejection: 记 policy_blocked（连续 2 次触发紧凑重述）
        else: 参数限流 → 执行 → 记 progress / 验证证据 / 编辑失败重试提示
    if turn_made_productive: soft_deadline = min(max, soft+45s)   # 只有编辑/执行才续期
    if 连续 3 轮无新结果: break            # no_progress
```

终止原因全集：`natural_completion`、`user_steer`、`instance_time_budget`、`token_budget`、`soft_budget_without_progress`、`no_progress`、`model_error`。

关键预算常量（`graph/actor_budget.py`、`actor_progress.py`）：

| 常量 | 值 | 含义 |
|---|---:|---|
| `DEFAULT_ACTOR_TOKEN_BUDGET` | 200,000 | 单次 actor 节点 token 上限 |
| `DEFAULT_ACTOR_MAX_TURNS` | 30 | 单次 actor 最大轮次 |
| `PROGRESS_EXTENSION_SECONDS` | 45 | 有产出时的软预算续期 |
| `NO_PROGRESS_TURN_LIMIT` | 3 | 连续无进展轮次上限 |
| `POLICY_REPROMPT_THRESHOLD` | 2 | 连续策略拦截触发紧凑重述 |
| `file_read.max_chars` | 20,000 | 单次读取截断 |
| `regex_search.max_results` | 60 | 检索条数上限 |
| `explorer.max_results` | 40（上限 60） | 探索条数 |
| `command_run.timeout_seconds` | 60（上限 180，且不超实例剩余） | 命令超时 |

「进展」被拆成两级（`ProgressDetector`）：**activity**（新的成功观察，如读到不同文件）只维持循环；**productive**（`file_edit/file_create/file_delete/command_run/test_runner` 成功）才延长软预算。这是为了防止「无限探索」吃掉实例时钟。相同 `(name, args, result)` 的重复结果不计进展；`policy_blocked` 与 `ok:false` 不计进展。

策略门（`graph/actor_policy.py`）在工具执行**前**硬拦截：

- 编辑目标为绝对路径 → 拒绝；
- 测试/夹具目录（`tests`、`spec`、`fixtures`、`snapshots`…）与测试配置文件名（`conftest.py`、`pytest.ini`、`setup.cfg`…）、测试文件名模式（`test_*.py`、`*.spec.ts`…）→ 拒绝，理由固定为「测试是不可变证据，去改生产代码」；
- 模型响应因 `length/max_tokens` 截断时，**这一轮携带的工具参数一律不执行**，要求下轮完整重发。

### 3.6 上下文管理：双阈值 + 两级压缩

监控（`context_monitor_node`）：

```text
token_count = 最近一条带 usage_metadata 的消息 total_tokens
            + 其后消息的本地估算（字符数/4）
            + 记忆快照估算
（无 usage 锚点 → 模型 tokenizer；tokenizer 不可用 → 纯字符启发式）

soft_threshold = token_limit × compression_ratio        # 默认 400k × 0.65 = 260k
hard_threshold = token_limit − reserve_tokens           # 默认 400k − 16,384
should_elide    = count > soft_threshold
should_compress = count > hard_threshold
```

压缩（`context_compressor_node`）分两级，**先零成本、后调模型**：

1. **elision（规则级）**：把超过 `4,000` 字符的 `ToolMessage` 替换成 stub（保留 `tool_call_id` 与 `name`，配对不破），最近 `4` 个 HumanMessage 轮次原样保留；若 elision 后已低于硬阈值，直接发 `context_elision` 事件返回，**不调用模型**。
2. **LLM 摘要（兜底）**：按 `keep_recent_tokens`（默认 20,000）选切点，候选切点必须满足「不是 `ToolMessage`」且「其后缀 token ≤ 保留量」；若切点落在非 HumanMessage 位置，会把该轮前缀单独抽出来一起摘要（`split_turn`），避免留下孤立工具消息。摘要输入包含 `previous_summary`（增量更新模式）、待压缩消息、轮前缀、文件读写清单与分层记忆；失败时发 `context_compression_failed` 并保留原消息。

压缩后的模型视图为 `[Context compaction] + retained tail`，原始消息追加进 `compactions.jsonl`，`HISTORY_SUMMARY.md` 只存最新折叠视图。

### 3.7 验证闭环

`verifier_node` 的判定顺序（`graph/verifier_node.py`）：

```text
1. 执行验证命令（本地或 Docker 统一走 verification_env）
   → 每条结果分类 passed / failed / blocked / timed_out
2. 命令已失败或不可用 → 直接判失败，不再花模型调用「复审」
3. 仅当命令无失败/无阻塞且必需命令都跑了 → 调模型做结构化审查
4. patch gate：require_production_patch 时必须有 production_files_changed
5. 最终判定：
   有 target_test_commands（SWE-bench FAIL_TO_PASS）→ passed = 目标测试通过 AND patch 通过
   否则 → passed = 模型审查通过 AND 无命令失败 AND 无阻塞 AND patch 通过
```

输出 `verification_status ∈ {passed, failed, blocked, timed_out, not_verified}`、`verification_feedback`（命令证据 + 模型检查项 + 下一步指令）、`last_error`（失败断言原文会一起回灌，下一轮不至于只知道「还没过」）、`context_next_node = final | actor`。通过时把所有非 `blocked` 的 TODO 标记完成。

`attempts` 在每次 verifier 结束时 +1，达到 `max_attempts`（CLI 默认 3）后路由到 `final`，不再续接。

### 3.8 multi-agent 协作与自动会话切换

- **supervisor 不直接动文件**：先 `TodoWriteTool` 落计划，再通过交接工具委派。
- **scope 构建**：`handoff_scope` 把任务子集、相关 TODO、验收标准、验证命令、验证反馈、研究笔记、来源、历史交接摘要、错误、涉及路径打包给专家，超限时裁剪并置 `scope_truncated`。
- **专家独立上下文**：`searchAgent` 只拿 `WebSearchTool`；`codeAgent` 拿工作区工具 + `TodoUpdateTool`，会话号形如 `codeAgent-<seq>|<session_id>`，内部消息不回灌 supervisor。
- **交接记录结构**：`from/to/instruction/status/summary/deliverables(files_changed, tests_run, blockers)/cost(turns, tokens, elapsed_ms)/scope/session_turn/turn_index/triggered_auto_handoff`。
- **阈值自动换段**（`handoff_gate`）：累计 tokens ≥ 2,500、累计 turns ≥ 6、或 handoff 次数 ≥ 4 时，把最近 12 条交接压成快照（摘要 220 字符、指令 160 字符），重置累计并把 `session_turn` +1，下一批专家拿到干净的 scope。
- SWE-bench 运行器强制 `disable_web_search=True`，防止基准答案泄漏。

### 3.9 安全模型（四道闸）

| 闸 | 机制 | 拒绝/触发条件 |
|---|---|---|
| 1 路径边界 | `WorkspaceSandbox.resolve()` | 绝对路径、`..` 逃逸、解析后不在 root 下 |
| 2 编辑策略 | `actor_policy._tool_policy_rejection` | 改测试/夹具/测试配置、绝对路径、空路径 |
| 3 命令审批 | `core/approval.RISK_PATTERNS` | `pip install`、`uv add/sync`、`npm/pnpm/yarn install`、`curl/wget`、`uvicorn`、`python -m http.server` 等；模式 `inline`（询问）/`auto`（放行）/`deny`（拒绝） |
| 4 可回滚 | `FileJournal` | 版本指纹不一致报 `conflict` 不覆盖；硬链接/符号链接/目录联接拒绝；`.git`、`.tacoagent` 禁写 |

补充：`iter_files` 跳过 `.git/.tacoagent/__pycache__/.venv/node_modules/dist/build` 等 12+ 目录，避免把构建产物喂给模型。

## 4. 关键算法与常数总表

| 参数 | 值 | 来源 |
|---|---:|---|
| 上下文 token 上限 / 预留 / 压缩比例 | 400,000 / min(16,384, limit/5) / 0.65 | `context_monitor_node.py` |
| 近期保留 token / elision 字符阈值 / 保留轮次 | 20,000 / 4,000 / 4 | `context_compressor_node.py`、`elision.py` |
| actor token / 轮次 / 续期 / 无进展 / 策略重述 | 200,000 / 30 / 45s / 3 / 2 | `actor_budget.py`、`actor_progress.py` |
| 请求超时下限 / 退避基数 / 上限 / 倍率 | 1.0s / 0.5s / 8.0s / 2.0 | `provider.py` |
| SWE-bench 阶段预算 | planner 150s / actor 300s / verifier 120s / 实例 600s | 实验文档 |
| 日志字符串截断 | 32,000 字符 + sha256 | `codec.py` |
| handoff 阈值 | 2,500 tokens / 6 turns / 4 次 | `handoff_gate.py` |
| 意图路由置信度下限 | 0.55（低于则走 chat） | `entry_nodes.py` |
| 会话摘要事件上限 | 400 条 | `session_workflow.py` |
| explorer 置信度 | 0.35 + 0.15×文件数 + 0.02×命中数，封顶 1.0 | `tools/subagent.py` |

## 5. 解决的问题（问题 → 机制 → 证据）

| # | 问题 | 机制 | 证据 / 效果 |
|---|---|---|---|
| 1 | 长任务上下文爆炸 | 双阈值监控 + elision + LLM 摘要三级防线 | 八节点记忆裁剪后固定夹具输入 58,820 → 7,547 tokens（-87.17%），构造耗时 -34.34% |
| 2 | 每个节点收到全量记忆 | `MEMORY_NODE_PROFILES` 按节点白名单与字符预算裁剪 | 见 2.6 表；searchAgent 的 history/notepad/index 全为 0 |
| 3 | 工具越权 | `WorkspaceSandbox` + 编辑策略门 | 绝对路径与 `..` 在解析阶段即抛 `WorkspaceBoundaryError` |
| 4 | 危险命令 | 风险正则 + 三级审批模式 | `approval.py::RISK_PATTERNS` 10 类模式 |
| 5 | 改坏文件不可恢复 | `FileJournal` 版本化 undo，两阶段落盘 | 冲突检测 5 元组；`O_EXCL` 不覆盖并发写入 |
| 6 | 过程不可追溯 | run log v2 + checkpoint + trace + 审计 JSONL | 40+ 事件映射；`fork/rewind` 到事件边界 |
| 7 | 「声称完成」但没改生产代码 | verifier + patch gate + 定向续接 | `require_production_patch`；失败断言原文回灌 |
| 8 | 修改测试来「通过」 | 测试路径硬拦截 | `_PROTECTED_PATH_PARTS` / 文件名模式 |
| 9 | 模型截断导致半截工具参数被执行 | `finish_reason ∈ {length, max_tokens}` 直接拒绝整轮工具调用 | `actor_policy._tool_calls_are_truncated` |
| 10 | 无限探索烧预算 | activity / productive 双信号 + 45s 续期 + 3 轮止损 | `ProgressDetector` |
| 11 | 模型请求挂死拖垮预算 | `ProviderClient` 统一 deadline 传播 + 指数退避 | 超时且无补丁才允许 1 次重试 |
| 12 | 中断后从头再来 | checkpoint 增量 + 日志回放 + 断点续跑 | `rebuild_state_from_run_log(since_seq, until_seq)` |
| 13 | 会话无法回退到分叉点 | session log v2 fork/rewind | 边界禁止落在未闭合 turn |
| 14 | 记忆只进不出 | 轻索引 + SQLite 详情 + `memory_get` 精确取回 | 索引只有 ID/任务/状态/短提示 |
| 15 | 多 agent 消息膨胀 | 专家独立上下文 + 交接结构化 + 阈值换段 | handoff 阈值 2,500 / 6 / 4 |
| 16 | 三个工作流各写一套驱动 | `prepare_workflow_run` + `stream_graph_workflow` | 删除约 150 行重复循环 |
| 17 | Actor 节点臃肿 | 拆 `actor_policy/budget/progress/context` | 节点只保留组装与编排 |
| 18 | 评测环境与泄漏 | 隔离仓库 + 禁用联网 + 统一验证分类 | `disable_web_search=True`；passed/failed/blocked/timed_out |
| 19 | 成绩口径混乱 | 报告拆「补丁率 / resolved 率 / 补丁后 resolved 率」 | 见第 6 节 |

## 6. 评测结果（SWE-bench Verified，10 实例抽样）

统一条件：`single-agent`、`deepseek-v4-pro`、planner 150s / actor 300s / verifier 120s、实例硬上限 600s。

| 运行 | 提交 | 完成 | resolved | 空补丁 | 错误 | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `taco10lf` | 10 | 7 | 2 | 2 | 1 | 早期配置 |
| `new10lf20260906` | 10 | 9 | **6** | 1 | 0 | 最终配置（node-trimmed 记忆 + 硬阶段状态机） |
| `contexttrim10official` | 10 | 4 | 3 | 5 | 1 | 上下文裁剪对照 |

数据来源：`.swe-official/*.json` 官方汇总；实验过程见 `docs/SWEBENCH_NEW10_RESULTS_2026-09-06.md`、`docs/SWEBENCH_NEW10_FINALVERIFY_RESULTS_2026-09-07.md`。

## 7. 已知不足与后续方向

1. **超时语义**：wall-clock 会被宿主挂起误杀，计划改为子进程 5s 心跳 watchdog，暂停区间记 `suspended_seconds`。
2. **仓库准备**：GitHub TLS 抖动直接导致实例失败，需本地 bare mirror + 3 次指数退避，并把网络错误标 `infra_error`（不消耗有效尝试）。
3. **确定性静态门**：首次编辑后跑 `compileall` + AST 未定义名检查，可零模型成本拦住「删了 `import os` 又继续用」类错误。
4. **diff 风险约束**：删除导入、替换异常语义 API（`check_call → run`）、删除行数 > 新增 2 倍时要求更小补丁。
5. **Verifier 四态化**：拆 `passed / code_failed / environment_failed / timeout`，仅 `code_failed` 消耗修正额度，避免本地假阴性淘汰官方已判 resolved 的补丁。
6. **token 长尾**：单实例最高 202,335 tokens，需限制诊断注入范围，超阈值工具输出转存外部记忆。
7. **本地 verifier 假阴性**：本地判定 0/10，而官方确认其中 2 个补丁 resolved——本地环境不可用时不应作为最终判据。

## 8. 扩展指南

| 想做的事 | 落点 |
|---|---|
| 新增工具 | 实现 `Tool` 协议（`name`/`description`/`invoke`），在 `_default_registry` 注册；自动获得审计 |
| 新增图节点 | 写 `def node(state) -> dict`，用 `_observed_node` 包装，注册到 `StateGraph` 并声明条件边 |
| 新增工作流 | 复用 `prepare_workflow_run` + `stream_graph_workflow`，只提供 graph、inputs 与 `_translate_event` |
| 换模型后端 | 设 `TACO_MODEL`/`TACO_BASE_URL`；测试用 `use_model_factory()` 注入假客户端 |
| 接入新语言 | 在 `pyproject` 的 `multilang` 增加 tree-sitter 语法包，并在 `code_intel` 的 `_LANGUAGE_BY_SUFFIX`/`_GRAMMAR_MODULES` 注册 |
| 调整记忆策略 | 改 `MEMORY_NODE_PROFILES` 的 `working/history/notepad/external_index` |

## 9. 关键文件索引

| 主题 | 文件 |
|---|---|
| CLI 入口与命令 | `src/tacoagent/cli/app.py`、`cli/{session,trace,memory}_commands.py` |
| 工作流装配 | `workflow/{single_agent,multi_agent,react,session}_workflow.py`、`workflow/driver.py` |
| 状态模型 | `graph/state.py` |
| Actor 与策略 | `graph/actor_node.py`、`actor_policy.py`、`actor_budget.py`、`actor_progress.py`、`actor_context.py` |
| 验证闭环 | `graph/verifier_node.py`、`verification_env.py`、`verification_feedback.py`、`patch_status.py` |
| 上下文管理 | `graph/context_monitor_node.py`、`context_compressor_node.py`、`elision.py` |
| 多 Agent 协作 | `graph/multi_agent_supervisor_node.py`、`handoff_gate.py`、`handoff_scope.py` |
| 运行时与 provider | `core/runtime.py`、`core/provider.py`、`core/model.py` |
| 持久化与回放 | `core/run_log.py`、`core/checkpoint.py`、`core/codec.py`、`core/trace.py` |
| 安全与回滚 | `core/workspace.py`、`core/approval.py`、`core/file_journal.py`、`core/session_space.py` |
| 工具 | `tools/factory.py`、`tools/registry.py`、`tools/code_intel.py`、`tools/subagent.py` |
| 记忆 | `memory/layered.py`、`memory/service.py`、`memory/external_store.py`、`memory/memory.py` |
| 评测 | `evals/run_workflow_comparison.py`、`evals/swebench/`、`docs/SWE_BENCH_*.md` |
