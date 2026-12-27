# TacoAgent

## Documentation

- [Sandbox design and defenses](docs/SANDBOX.md)
- [Project summary (2026-09-01)](docs/TACOAGENT_PROJECT_SUMMARY_2026-09-01.md)
- [Single-agent SWE-bench Verified rerun (2026-09-01)](docs/SWE_BENCH_SINGLE_AGENT_RERUN_2026-09-01.md)
- [Workflow architecture and selection](docs/WORKFLOWS.md)
- [ReAct SWE-bench Verified smoke report (2026-08-28)](docs/SWE_BENCH_REACT_SMOKE_2026-08-28.md)
- [Single-agent SWE-bench Verified smoke report (2026-08-28)](docs/SWE_BENCH_SINGLE_AGENT_SMOKE_2026-08-28.md)
- [Full single-agent SWE-bench smoke without planner fallback (2026-08-29)](docs/SWE_BENCH_SINGLE_AGENT_FULL_2026-08-29.md)
- [Full single-agent SWE-bench smoke with 300-second budget (2026-08-29)](docs/SWE_BENCH_SINGLE_AGENT_FULL_300S_2026-08-29.md)
- [Single-agent convergence changes and SWE-bench rerun (2026-08-30)](docs/SWE_BENCH_SINGLE_AGENT_CONVERGENCE_2026-08-30.md)
- [Single-agent 10-minute SWE-bench experiment (2026-08-30)](docs/SWE_BENCH_SINGLE_AGENT_10MIN_2026-08-30.md)
- [Default 10-minute single-agent reproduction (2026-08-30)](docs/SWE_BENCH_SINGLE_AGENT_DEFAULT_10MIN_2026-08-30.md)
- [Verifier reliability improvements (2026-08-30)](docs/VERIFIER_IMPROVEMENTS_2026-08-30.md)
- [10-case SWE-bench verifier-v2 experiment (2026-08-30)](docs/SWE_BENCH_SINGLE_AGENT_VERIFIER_V2_10_CASES_2026-08-30.md)

## 本地代码助手（快速开始）

TacoAgent 现在可以直接当作本地代码助手使用：默认工作区就是你当前所在的目录。

```bash
python -m pip install -e .
cp .env.example .env          # 填入 TACO_API_KEY（或 OPENAI_API_KEY）
cd /path/to/your/project      # 进入要修改的项目
taco                          # 直接进入交互式助手
```

会话内常用命令：

| 命令 | 作用 |
|---|---|
| `/help` | 查看全部命令 |
| `/mode multi-agent\|single-agent\|react` | 切换工作流（默认 multi-agent） |
| `/files` | 列出当前工作区文件 |
| `/diff` | 查看未提交的改动 |
| `/undo [id]` | 撤销最近一次（或指定）文件改动 |
| `/model` | 查看当前模型与接口配置 |
| `/approve on\|off` | 本会话内自动放行高风险命令 |
| `/clear` | 归档当前会话并开始新会话 |
| `/exit` | 退出 |

也支持单次执行：`taco run "把 utils.py 里的重复逻辑抽成函数"`（`run` 直接把任务送给工作流，不再调用意图分类模型；`chat` 才做意图判断）。模型输出按 token 实时流式渲染（Actor 与 react 模式），工具调用、验证结果在流结束后单行汇总；provider 不支持流式或调用失败时会自动回退到普通调用。高风险命令（安装依赖、网络下载、启动服务等）默认需要确认：交互式 `taco run` 会询问，`chat` 中默认跳过，可用 `/approve on` 放行。

审批策略由 `--approval` 选择（`run` 与 `chat` 都支持）：

| 取值 | 行为 |
|---|---|
| `inline`（默认） | 命令执行前同步询问；非交互环境直接拒绝 |
| `auto` | 直接放行（等价于 `run --approve`） |
| `deny` | 一律拒绝，不执行 |
| `interrupt` | 在图中 `approval` 节点挂起，CLI 打印风险命令并询问；答复后由同一进程 `resume_workflow_events` 继续执行 |

```bash
taco run "安装 pytest 并跑测试" --approval interrupt
taco chat --approval auto
```

`interrupt` 的挂起点是进程内 checkpoint（`InMemorySaver`），因此**必须由同一进程继续**；跨进程恢复仍使用 `.tacoagent/` 下的自建 checkpoint。

模型接口兼容 OpenAI 协议：`TACO_MODEL` + `TACO_BASE_URL` 即可接入 DeepSeek 或本地 vLLM/Ollama 等；旧的 `OPENAI_*` 变量仍然有效。所有写入都会记录到 `.tacoagent/undo/`，可用 `/undo` 或 `taco rollback` 回滚。

TacoAgent is a compact starter project for building terminal agents with Typer
and Rich. It includes a workspace-scoped agent, one-shot task execution,
interactive chat, and a small test suite.

Normal tasks now use the `multi-agent` collaboration workflow by default: a
supervisor/planner agent writes the todo plan and delegates focused work through
tool handoffs to a `searchAgent` (web/document research) and a `codeAgent`
(workspace implementation), then a `verifier` checks the result and loops back
for fixes. Handoffs, specialist output, and verification are streamed as
events. The CLI can still select the single-context `single-agent` graph or the
lightweight `react` tool loop with `/mode` or `--mode`.

## Install

```bash
python -m pip install -e .
```

## Use

```bash
taco run "summarize this workspace"
taco chat
taco info
```

The model backend is configured through `.env` and created with
`langchain_openai.ChatOpenAI`; file and command operations remain scoped to the
selected workspace.

Future agent tools belong in `src/tacoagent/tools/`. Implement the `Tool`
protocol and register instances with `build_tool_registry()`.

Every registered invocation is audited as `tool_started`, `tool_succeeded`, or
`tool_failed`. The default agent writes JSON Lines records to
`.tacoagent/tool_calls.jsonl` inside its workspace.

The CLI uses the current directory by default (pass `--workspace/-w` to point at
another project). Every file path must be relative and is resolved by
`WorkspaceSandbox`; absolute paths and `..` escapes are rejected.

Use `/read <relative-path>` in chat or as a task to read a UTF-8 file. The read
tool also rejects symbolic links whose resolved targets leave the workspace.

Use `/create <relative-path> [content]` to create a new UTF-8 file. Creation is
restricted to the workspace and never overwrites an existing file.

Use `/edit <relative-path> <old-text> => <new-text>` for a focused edit. The old
fragment must occur exactly once; otherwise the tool fails without changing the file.

Use `/grep <pattern> [relative-path]` to run a Python regular-expression search
inside the workspace. Results include file path, line, column, match, and line text.

Use `/run <command>` to execute a command with the workspace as its working
directory. `CommandRunTool` defaults to 30 seconds and rejects timeouts above
300 seconds; timeout and non-zero exit results are logged as tool failures.

Use `build_structured_tools(workspace)` (or `create_tools`) to obtain a list of
LangChain `StructuredTool` instances ready for `model.bind_tools(...)`.

Copy `.env.example` to `.env`, set `TACO_API_KEY` (or the legacy
`OPENAI_API_KEY`), and call `tacoagent.create_model()`. The factory loads `.env`
with `python-dotenv` and returns `langchain_openai.ChatOpenAI`; `TACO_MODEL`
defaults to `gpt-4o-mini`, and `TACO_BASE_URL` selects an OpenAI-compatible
endpoint.
# TacoAgent

## Optional backends and evaluation runs

Install the CLI with `python -m pip install -e .`. Add only the backends you
use, for example `python -m pip install -e ".[memory,multilang,search]"`.
The memory extra adds Mem0 and Qdrant, multilang adds tree-sitter grammars,
and search adds Tavily. The default ChatOpenAI adapter uses langchain-openai,
LangChain messages and python-dotenv.

For offline replay, wrap a workflow in
`with tacoagent.core.model.use_model_factory(factory):`. The factory receives
the model name and keyword options. Return a client implementing invoke and
stream, with message content and usage_metadata. Tool workflows additionally
need bind_tools and LangChain-compatible tool calls and chunks.

Graph inputs use a nested `context` mapping. Partial updates preserve sibling
fields. memory_snapshot contains recalled memory layers, context_summary
summarizes this run, and research_notes records specialist evidence.
The workflow driver accepts legacy flat inputs and keeps flat event payloads.

Run `python -m evals.run_workflow_comparison --handoff-ab` from the repository
root with model access configured. The comparison runs the same examples in
single-agent and multi-agent modes. Check event_types for actual handoffs
and fallback responses before comparing scores. This compares entire workflows,
including planner changes. Reports go to `evals/runs/<id>/comparison.json`.
SWE-bench uses its run ID under the same root. Explicit output paths override
defaults. Historical tracked results are left in place.
