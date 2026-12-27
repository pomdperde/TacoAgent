# TacoAgent 沙箱技术文档

> 更新时间：2026-12-27　｜　校对基准：`main@d7157e7` 之后的本地工作区
> 范围：`core/workspace.py`、`core/container_sandbox.py`、`core/windows_job.py`、`core/posix_cgroup.py`、`core/approval.py`、`core/file_journal.py`、`core/session_space.py`、`graph/actor_policy.py`、`graph/verification_env.py`、`tools/command_run.py`、`tools/subagent.py`、`tools/audit.py`

## 0. 结论先行

TacoAgent 的沙箱不是单一机制，而是**六层纵深防御 + 一套评测专用容器**：

| 层 | 机制 | 默认状态 |
|---|---|---|
| L1 | 路径沙箱 `WorkspaceSandbox` | 始终启用 |
| L2 | 编辑策略门（测试文件不可改、截断响应不执行） | 始终启用 |
| L3 | 命令执行隔离：平台内核围栏（Windows Job Object / Linux cgroup v2）/ 通用 Docker 沙箱 | `auto`（有镜像且 Docker 可用则容器） |
| L3' | SWE-bench 评测容器（actor 与 verifier 共用官方镜像） | 仅 `verification_docker_image` 存在时启用 |
| L4 | 命令审批（安装依赖、下载、长驻服务） | `inline`，失败即拒绝 |
| L5 | 写入回滚 `FileJournal` | 文件工具写入自动记录 |
| L6 | 工作区租约 + 每用户独立副本 | 多会话/多用户时启用 |

默认组合是「进程内路径沙箱 + 本地执行器 + inline 审批 + 版本化 undo」；本地执行器额外由平台内核围栏托管——Windows 走 Job Object（§4.3），Linux 走 cgroup v2（§4.4）——内存、进程数与进程树回收由内核保证。配置 `TACO_SANDBOX_IMAGE` 后命令升级为 **deny-by-default 的一次性容器**。**注意**：SWE-bench 评测走的是另一套容器策略（见 §6），加固程度低于通用容器沙箱。

## 1. 威胁模型

| 威胁 | 具体表现 | 对应防线 |
|---|---|---|
| 路径逃逸 | `../`、绝对路径、Windows 盘符、NTFS 数据流、保留设备名 | L1 |
| 链接逃逸 | 工作区内符号链接/junction 指向工作区外 | L1 + L5 |
| 篡改证据 | 改测试、`conftest.py`、CI 配置让结果变绿 | L2 |
| 凭据外泄 | 命令继承 `OPENAI_API_KEY`；读 `.git/config` 远端地址 | L1 + L3 |
| 破坏性执行 | `sudo`、fork bomb、无限内存 | L3：容器隔离 / Windows Job Object 资源上限 |
| 依赖污染 | `pip install`、`npm install` 改动环境 | L4 |
| 进程泄漏 | 超时后子进程仍存活 | L3：关 Job 句柄（内核清树）/ `taskkill /T` / `docker rm -f` |
| 并发写冲突 | 两个会话同时改同一文件 | L5 版本指纹 + L6 租约 |
| 不可恢复写入 | 覆盖用户未提交修改 | L5 undo 日志 |
| 评测环境失真 | 本地装不出依赖，agent 拿不到真实反馈 | L3' 官方镜像执行 |

## 2. L1 路径沙箱：`WorkspaceSandbox`

所有文件工具与 undo 日志都经它解析路径。构造时 `resolve()` 固定绝对根目录并 `mkdir(parents=True)`。

### 2.1 `resolve()` 四步校验

```text
1. _validate_requested_path(requested)
     拒绝：绝对路径 / 带盘符 / 任何 '..' 段
2. resolved = (root / requested).resolve()        # 解析符号链接、junction
3. _is_within(root, resolved)
     normcase(abspath(...)) 后用 os.path.commonpath 比较
     大小写不敏感；跨盘符 ValueError 视为越界
4. 相对路径逐段检查是否命中 PROTECTED_DIRECTORIES（.git/.hg/.svn）
```

`.tacoagent` 是「忽略」而非「保护」：任务记忆需要写入；`.git/.hg/.svn` 一律不可读不可写——读取会泄露 `.git/config` 凭据，写入会破坏仓库。

### 2.2 Windows 绕过防护

`os.name == "nt"` 时额外拒绝三类输入：

| 输入 | 真实行为 | 防御 |
|---|---|---|
| 含 `:` 的段（`file.txt:stream`） | NTFS 备用数据流，绕过普通文件检查 | 拒绝 |
| 以空格或 `.` 结尾（`evil.txt.`） | 被静默裁剪成 `evil.txt` | 拒绝 |
| 保留设备名（`con`/`prn`/`aux`/`nul`/`com1-9`/`lpt1-9`） | 指向设备 | 取首个 `.` 前部分 casefold 比对后拒绝 |

用 `commonpath` 而非 `startswith`，避免 `/workspace-2` 被误判为 `/workspace` 子路径。

### 2.3 目录剪枝

| 集合 | 内容 | 语义 |
|---|---|---|
| `IGNORED_DIRECTORIES`（14 项） | `.tacoagent`、`.git`、`.hg`、`.svn`、`__pycache__`、`.mypy_cache`、`.pytest_cache`、`.ruff_cache`、`.venv`、`venv`、`node_modules`、`dist`、`build`、`.tox` | 不遍历、不列给模型 |
| `PROTECTED_DIRECTORIES`（3 项） | `.git`、`.hg`、`.svn` | 解析阶段硬拒绝 |

`iter_files()` 在 `os.walk` 中原地过滤 `dirnames`，剪枝发生在下钻之前。`files(limit)` 夹在 `1..500`。

## 3. L2 编辑策略门：`actor_policy`

在任何工具执行前运行，只作用于三个写工具：

```python
EDIT_TOOLS = {"file_edit", "file_create", "file_delete"}
```

判定顺序：`file_path` 为空 → 拒绝；绝对路径 → 拒绝；命中受保护规则 → 拒绝并附固定理由。

| 类型 | 内容 |
|---|---|
| 目录段（只看父级） | `tests`、`test`、`testing`、`__tests__`、`spec`、`specs`、`fixtures`、`snapshots`、`testdata`、`__snapshots__` |
| 文件名 | `conftest.py`、`pytest.ini`、`tox.ini`、`noxfile.py`、`setup.cfg`、`.coveragerc` |
| 文件名模式 | `test_*.py`、`*_test.py`、`*.spec.{ts,tsx,js,jsx}`、`*.test.{ts,tsx,js,jsx}` |
| 路径前缀 | `.github/` |

拒绝理由统一追加「Tests and test configuration are immutable evidence; change production code instead.」，引导模型改生产代码而不是换写法重试。

同模块还负责**截断保护**：响应 `finish_reason ∈ {length, max_tokens, max_output_tokens}` 时，本轮所有工具参数**不执行**——半截 JSON 可能把路径或 patch 截成危险值。

## 4. L3 执行隔离（通用）：双后端

`command_run` 支持三种模式（`TACO_SANDBOX_MODE`，默认 `auto`）：

| 模式 | 行为 | 适用 |
|---|---|---|
| `local` | 仅进程内加固，宿主执行 | 本地开发、无 Docker |
| `container` | 强制 Docker 沙箱；不可用则返回 `sandbox: unavailable`，绝不静默降级 | CI、不可信仓库 |
| `auto` | 有 `TACO_SANDBOX_IMAGE` 且 Docker 可用则容器，否则回退本地（标 `local_fallback`） | 默认 |

### 4.1 容器后端：`ContainerSandbox`

每条命令一个 `--rm` 一次性容器，启动参数即安全策略：

```text
docker run --rm --name taco-cmd-<12hex>
  --network none                    # 默认无网络
  --read-only                       # 根文件系统只读
  --tmpfs /tmp:rw,size=64m          # 唯一可写区
  --tmpfs /run:rw,size=8m
  --cap-drop ALL
  --security-opt no-new-privileges
  --pids-limit 256                  # 防 fork bomb
  --memory 1g --cpus 1.0
  --user 65534:65534                # nobody，非 root
  -e HOME=/tmp -w /workspace
  -v <workspace>:/workspace         # 只挂载工作区
  <image> sh -lc "<command>"
```

关键性质：

- 不继承宿主环境变量，容器内只有 `HOME=/tmp`，API key 天然不可达；
- 无 Docker socket，容器内无法再操控宿主 Docker；
- 只读根 + 双 tmpfs，写操作限制在 `/tmp`、`/run` 与工作区挂载点；
- 可用性探测 `docker info` 超时 8s 且**结果缓存**，避免每条命令等 8 秒；
- 超时后 `docker rm -f <name>`，不留孤儿容器；
- 单流输出 100,000 字符后截断并标 `*_truncated`。

可配置项：

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `TACO_SANDBOX_MODE` | `auto` | `auto` / `local` / `container` |
| `TACO_SANDBOX_IMAGE` | 空 | 沙箱镜像；为空则不启用容器 |
| `TACO_SANDBOX_NETWORK` | `none` | 容器网络模式 |
| `TACO_SANDBOX_MEMORY` | `1g` | 内存上限 |
| `TACO_SANDBOX_CPUS` | `1.0` | CPU 配额 |
| `TACO_SANDBOX_PIDS` | `256` | 进程数上限（最小 1） |
| `TACO_SANDBOX_USER` | `65534:65534` | 容器内 UID:GID |

### 4.2 本地后端：进程级加固

容器不可用时的兜底，做五件事：

1. **环境变量脱敏**：`_sandboxed_env()` 过滤名称匹配 `API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_?KEY|ACCESS_?KEY|AUTH_TOKEN|COOKIE|SSH_AUTH_SOCK|GIT_ASKPASS`（大小写不敏感）的变量，补 `PYTHONIOENCODING=utf-8`；
2. **固定 cwd**：始终 `cwd = workspace.root`；
3. **独立进程组**：Windows `CREATE_NEW_PROCESS_GROUP`，POSIX `start_new_session=True`；
4. **平台内核围栏**：Windows 用 Job Object（§4.3），Linux 用 cgroup v2（§4.4）；命令启动后立即加入围栏，内存、进程数与进程树回收由内核负责；
5. **超时强杀**：围栏可用时直接关句柄 / 杀 cgroup，内核回收整棵树；围栏不可用才退回 `taskkill /F /T /PID`（Windows）或 `killpg(SIGKILL)`（POSIX），5 秒宽限后再 `kill()`。

### 4.3 Windows Job Object：`core/windows_job.py`

`taskkill` 有两个绕不过去的洞：TacoAgent 进程自己被 Ctrl-C 或被杀时它根本没机会执行；而且它无法约束内存和进程数。Job Object 把这几件事移进内核。

| 限制 | Win32 标志 | 默认值 | 作用 |
|---|---|---|---|
| 关句柄即杀树 | `KILL_ON_JOB_CLOSE` | 始终开启 | TacoAgent 崩溃、异常退出、`taskkill` 来不及执行时，内核照样回收整棵树 |
| 进程数上限 | `ACTIVE_PROCESS` | 64 | 挡住递归构建、fork bomb 式扇出 |
| 单进程内存 | `PROCESS_MEMORY` | 2048 MB | 一个失控进程只炸自己 |
| 整个 job 内存 | `JOB_MEMORY` | 4096 MB | 防止 64 个进程各吃 2 GB 拖垮系统 |
| CPU 硬配额 | `CPU_RATE_CONTROL` + `HARD_CAP` | 关闭（0） | Windows 8+；需要空 job 才能设置，故设为尽力而为 |

生命周期：

```text
CreateJobObjectW
  → SetInformationJobObject(JobObjectExtendedLimitInformation)
  → Popen(command)                      # shell=True，CREATE_NEW_PROCESS_GROUP
  → OpenProcess(PROCESS_SET_QUOTA|PROCESS_TERMINATE, pid)
  → AssignProcessToJobObject            # 之后派生的子进程自动继承
  → 正常结束 / 超时 / 异常 → CloseHandle # KILL_ON_JOB_CLOSE 回收残余进程
```

降级规则（任一步失败都不阻断命令执行）：

| 情况 | 结果 |
|---|---|
| 非 Windows、`kernel32` 加载失败 | `supported() == False`，完全不介入 |
| `CreateJobObjectW` 或 `SetInformationJobObject` 失败 | 关闭句柄，退回 §4.2 第 5 条 |
| `AssignProcessToJobObject` 失败（进程已退出、句柄被拒） | 不声称托管，退回 `taskkill` |
| `TACO_SANDBOX_JOB=0` | 不创建 job |

结果标注：命中 Job 时 `sandbox` 为 `local_job` / `local_fallback_job`；未命中仍是 `local` / `local_fallback`，便于从审计日志里区分实际生效的防线。

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `TACO_SANDBOX_JOB` | `1` | 设 `0` 关闭 Job Object 托管 |
| `TACO_SANDBOX_MEMORY_MB` | `2048` | 单进程内存上限 |
| `TACO_SANDBOX_JOB_MEMORY_MB` | `4096` | 整个 job 内存上限 |
| `TACO_SANDBOX_MAX_PROCS` | `64` | 进程数上限 |
| `TACO_SANDBOX_CPU_PERCENT` | `0` | 硬 CPU 配额，0 表示不设置 |

三个必须写明的边界：

- **assign 存在启动窗口**：赋值发生在 `Popen` 返回之后，`CreateProcess` 到 assign 之间派生的子进程会逃出 job。窗口约等于进程启动延迟，严格做法是 `CREATE_SUSPENDED` → assign → `ResumeThread`，但 `subprocess.Popen` 不暴露主线程句柄，需要改走 `CreateProcessW`。
- **后台进程会被一并回收**：`start notepad`、`npm run dev &` 这类故意常驻的子进程在 job 关闭时死亡。这是有意的，对应 §1 的「进程泄漏」。
- **不是安全边界**：job 只约束资源与生命周期，子进程仍是同一用户令牌、同一完整性级别。要隔离权限得用 AppContainer 或容器。

### 4.4 POSIX cgroup v2：`core/posix_cgroup.py`

Linux 没有 Job Object，对应物是 cgroup v2。结构完全对称：建叶子 cgroup → 写限制 → 把命令移进去 → 关闭时杀组删目录。

| 限制 | 控制文件 | 默认值 | 作用 |
|---|---|---|---|
| 内存上限 | `memory.max` | 2048 MB | 超出触发 cgroup OOM，只杀组内进程 |
| 禁 swap | `memory.swap.max` | 0 | 防止靠换页绕过内存上限；控制器缺失时跳过 |
| 进程数上限 | `pids.max` | 64 | 挡住扇出与 fork bomb |

生命周期：

```text
mkdir /sys/fs/cgroup/tacoagent/cmd-<12hex>
  → 写 memory.max / memory.swap.max / pids.max
  → Popen(command)
  → 写 <pid> 到 cgroup.procs        # 之后 fork 的子进程自动继承
  → 正常结束 / 超时 / 异常
  → 写 1 到 cgroup.kill             # 5.14+；否则逐个 SIGKILL cgroup.procs
  → rmdir（进程异步消亡，最多重试 2s）
```

cgroup v2 控制文件默认只有 root 可写，因此需要满足以下任一条件才会启用：

| 条件 | 判定方式 |
|---|---|
| 以 root 运行 | `/sys/fs/cgroup` 可写 |
| 用户会话已委派 | 父 cgroup `Delegate=yes`，能创建 `tacoagent` 子目录 |
| 显式指定根 | `TACO_SANDBOX_CGROUP_ROOT` 指向可写的 cgroup v2 目录 |

探测方式是在根下创建再删除一个探针目录，结果缓存；探测失败即视为不可用，不会只应用半套限制。

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `TACO_SANDBOX_CGROUP` | `1` | 设 `0` 关闭 cgroup 托管 |
| `TACO_SANDBOX_CGROUP_ROOT` | `/sys/fs/cgroup` | cgroup v2 挂载点或已委派子目录 |
| `TACO_SANDBOX_MEMORY_MB` | `2048` | `memory.max` |
| `TACO_SANDBOX_MAX_PROCS` | `64` | `pids.max` |

结果标注：命中时为 `local_cgroup` / `local_fallback_cgroup`，未命中仍是 `local`。降级触发条件包括：非 Linux、无 cgroup v2 挂载、目录不可写、`memory.max` 或 `pids.max` 写入失败、`assign` 失败、`TACO_SANDBOX_CGROUP=0`。

三个边界：

- **非 root 且未委派时不可用**：这是最常见的情况，此时本地后端仍只有进程组 + 超时；`auto` 模式下能拿到容器后端才是更强的选择。
- **进程被移出原 cgroup**：命令不再计入用户会话 `user.slice` 的统计，`systemd-oomd` 等策略看不到它。这是隔离的代价，不是缺陷。
- **不是安全边界**：与 Job Object 一样只约束资源与生命周期，不改变 uid、capability 与 namespace。

### 4.5 输入输出边界

| 限制 | 值 | 位置 |
|---|---:|---|
| 命令长度 | 8,000 字符 | `command_run._MAX_COMMAND_CHARS` |
| 空字节 | 拒绝 | 防参数截断注入 |
| 超时 | `>0`，上限 300s | `CommandRunTool.invoke` |
| 单流输出 | 100,000 字符 | `_clip_output` |

`test_runner` 是 `command_run` 的包装：复用同一套审批与沙箱后端，只把结果压缩成 `failed_tests` / `error_summary` / `suspected_root_cause` / `evidence`，默认超时 120s，上限 300s。

## 5. L4 命令审批：`core/approval.py`

10 条正则命中即生成 `ApprovalRequest`（ID `approval-<8hex>`）：

| 类别 | 匹配 |
|---|---|
| Python 包安装 | `pip install`（含 `python -m pip`）、`uv pip install` |
| 依赖变更 | `uv add`、`uv sync` |
| Node 包安装 | `npm install`、`pnpm install`、`yarn install/add` |
| 网络下载 | `curl`、`wget` |
| 长驻服务 | `uvicorn`、`python -m http.server` |

每条正则都以 `(?:^|&&|\|\||;)` 锚定命令起始，避免 `echo "pip install"` 误判。

三种模式：

| 模式 | 行为 |
|---|---|
| `inline`（默认） | 交给审批回调；无回调、回调异常、用户拒绝 → 一律 `ok:false` + `approval_denied` |
| `auto` | 直接放行（仍带 `approval` 元数据，便于审计） |
| `deny` | 直接拒绝 |
| `interrupt` | 图内挂起：由 `approval` 节点用 `interrupt()` 收集答复，工具侧按答复映射成 `auto`/`deny`，不会二次询问 |

设计取向是 **fail-closed**：审批链路任何异常都不会退化成默认允许。CLI 默认 `_confirm_approval` 交互确认；`taco run --approve` 等价于 `--approval auto`；会话内 `/approve on` 由 `_SessionApproval` 放行；`--approval interrupt` 则把确认推迟到图内 `approval` 节点（`graph/approval_node.py`），答复后在同一进程内恢复。若工具意外带着 `interrupt` 模式被调用（例如 ReAct 模式没有该节点），会回退到 inline 回调而不会默认放行。

## 6. L3' SWE-bench 评测容器：`DockerCommandRunner`

这是 2026-12 新增的第二套容器策略，与 §4 的通用沙箱**不同**。

### 6.1 为什么需要

官方 SWE-bench 镜像里仓库已 `pip install -e .` 并编译好扩展。本地宿主通常装不出这些依赖，actor 只能拿到 `ModuleNotFoundError`，等于没有反馈。把命令放进官方镜像后，actor 每轮都能拿到真实测试结果。

### 6.2 工作方式

```text
启动：docker create --name taco-actor-<slug>-<8hex> --workdir /testbed <image> sleep infinity
      docker start
执行：先 inspect_workspace_patch(workspace).changed_files
      → 只把这些文件 mkdir -p / docker cp 到 /testbed/<relative>
      → docker exec <container> bash -lc
          "source /opt/miniconda3/bin/activate && conda activate testbed && cd /testbed && <command>"
回收：actor 结束时 docker rm -f；另注册 atexit 兜底
```

- **一个 actor 生命周期复用一个容器**，不重复 `pip install`；
- 只同步 agent 真正改过的文件，避免整仓拷贝；
- verifier 走 `run_docker_commands`：一次性容器 + 额外 `pip install -e .`（用于官方镜像里尚未应用补丁的场景）。

### 6.3 与通用沙箱的差异（关键）

| 维度 | 通用 `ContainerSandbox` | 评测 `DockerCommandRunner` |
|---|---|---|
| 生命周期 | 每条命令一次性 `--rm` | 整个 actor 复用 |
| 根文件系统 | `--read-only` + tmpfs | 可写 |
| 网络 | 默认 `none` | 镜像默认（通常有网） |
| 用户 | `65534:65534` | 镜像内默认用户（通常 root） |
| capabilities | `cap-drop ALL` | 未限制 |
| 资源上限 | 1g / 1.0 CPU / 256 pids | 未限制 |
| 工作区挂载 | `-v workspace:/workspace` | 不挂载，按需 `docker cp` |
| 审批链 | 经过 `approval` | **不经过**（直接 `docker exec`，也不写 tool_calls.jsonl） |
| 用途 | 用户仓库的通用命令 | 仅 SWE-bench 评测 |

结论：**评测容器是「环境正确的容器」，不是「安全边界」**。它解决的是反馈真实性，安全性依赖镜像本身与评测机隔离，不能当作不可信代码的沙箱。

## 7. L5 写入回滚：`FileJournal`

### 7.1 版本指纹

`version()` 返回 `sha256 + size + mtime_ns + inode + mode`，并满足：

- 只接受**普通文件且 `st_nlink == 1`**（硬链接会让「改 A 等于改 B」，回滚语义不成立）；
- 读前读后比对 `(ino, size, mtime_ns)`，读取期间被改则 `FileConflictError`。

### 7.2 状态机

```text
prepared   → 原始字节(base64) + before_version 已 fsync 落盘
applied    → 磁盘写入 + 回读校验通过
uncertain  → 写入过程抛异常，需人工确认
rolled_back→ 已恢复
```

记录写 `.tacoagent/undo/<change_id>.json`，走 `mkstemp → fsync → os.replace`，保证记录本身原子可见。

### 7.3 发布与恢复

- **新建/覆盖**：`os.open(path, O_WRONLY|O_CREAT|O_EXCL, 0o600)` 独占创建。历史实现用 `os.link` 发布临时名，临时名被外部清理移走后目标文件会永久 `st_nlink == 2`，导致后续编辑全部失败；现已改为直接独占写入。
- **覆盖既有文件**：先把旧文件 `os.rename` 到 `.captured`（保留 inode，外部编辑器仍持有的句柄不会丢数据），再独占创建新文件；失败则尝试装回 captured 内容。
- **回读校验**：发布后再取 `version()`，与预期不符则报「File changed after publication; operation is uncertain」。
- **链接零容忍**：从工作区根到目标路径逐段检查 `is_symlink()` / `is_junction()`。
- **元数据禁写**：`path()` 拒绝绝对路径、`..`、空路径，以及首段为 `.git` / `.tacoagent` 的路径。

### 7.4 `taco rollback` 语义

- 状态非 `applied` → `conflict`，提示需人工恢复，**不猜**恢复方式；
- 恢复前校验 before image 的 sha256，防日志被篡改；
- 恢复复用同一套「版本比对 → rename 捕捉 → O_EXCL 装回」，中途被改则失败；
- 成功后**链式修正**：同一路径、`after_version == 本次 before_version` 的历史记录指针一并更新，支持连续编辑的逆序撤销。

## 8. L6 并发与身份隔离

### 8.1 工作区租约

`workspace_lease(workspace)` 对 `.tacoagent/execution.lock` 加非阻塞独占锁：Windows `msvcrt.locking(LK_NBLCK)`，POSIX `fcntl.flock(LOCK_EX|LOCK_NB)`。拿不到锁立即 `SessionBusyError`——快速失败优于排队。锁由 OS 在进程崩溃时释放，无需清理僵尸锁。`FileJournal.change/rollback` 全部在锁内执行。

### 8.2 每用户独立副本

`SessionSpace(project, user_id)` 为每个 session 建独立副本 `.tacoagent/sessions/<session_id>/workspace`，并写 `owner.json`：

```json
{"user_id": "...", "session_id": "..."}
```

打开时三重校验：存储路径无链接、`owner.json` 完全相等、`workspace` 是非链接真实目录。**会话之间永不自动合并**。

创建副本时：

- 排除 `.git`、`.tacoagent`、`.venv`、`venv`、`node_modules`、`__pycache__`、`TODO.md`、`NOTEPAD.md`、`HISTORY_SUMMARY.md`；
- 跳过符号链接与 junction；
- 采集基线清单 `baseline.json`（`relative_path → sha256`），用于区分「改同一文件且内容不同」与「改成同样内容」；
- 在 `.creating-*` 临时目录组装完成后原子 `rename`，失败整体 `rmtree`。

### 8.3 边界声明

`session_space.py` 明确：身份必须由可信调用方提供，**这不是操作系统级沙箱**。它解决「多用户会话互不干扰」，不解决「防恶意用户窃取」。

## 9. 两条完整链路

### 9.1 `command_run`

```text
模型 tool_call(command_run)
 1. 参数校验   空命令 / NUL / >8,000 字符 / 超时 ≤0 或 >300 → 直接报错
 2. 策略门     非写工具放行；finish_reason 截断则整轮不执行
 3. 风险识别   classify_command_risk → 10 类模式
 4. 审批       deny → 拒绝；inline → 回调（无回调/异常/拒绝均拒绝）；auto → 放行
 5. 选后端     local / container / auto（Docker 探测结果缓存）
 6. 执行       容器：deny-by-default；本地：平台内核围栏（Job Object / cgroup v2）+ 脱敏环境 + 新进程组 + 固定 cwd
 7. 超时       关句柄 / 杀 cgroup（内核清树）/ taskkill / docker rm -f，5 秒宽限
 8. 输出裁剪   单流 100,000 字符，标 *_truncated
 9. 审计       ToolExecutionLogger → .tacoagent/tool_calls.jsonl
```

评测模式下第 5-6 步被替换为 `DockerCommandRunner`（复用官方镜像容器，见 §6），**跳过第 3-4 步审批**。

### 9.2 文件写入

```text
actor_policy（绝对路径 + 测试路径）
  → FileJournal.path()（相对路径 + 禁元数据 + 逐段禁链接）
  → version()（普通文件 + nlink==1 + 读取期间未变）
  → prepared 落盘
  → O_EXCL 发布（覆盖时先 rename 捕捉旧 inode）
  → 回读校验
  → applied
```

## 10. 防线能力对照

| 能力 | local | 通用 container | 评测 container |
|---|---|---|---|
| 路径不出工作区 | ✅ L1 | ✅ + 只挂载工作区 | ✅ L1（容器内为独立 /testbed） |
| 不读 `.git` 凭据 | ✅ | ⚠️ 挂载内仍可读 | ⚠️ 镜像内即含 `.git` |
| 不继承 API key | ✅ 正则脱敏 | ✅ 不继承宿主环境 | ✅ 不继承宿主环境 |
| 文件系统只读 | ❌ | ✅ | ❌ |
| 无网络 | ❌ | ✅ `--network none` | ❌ |
| 资源上限 | ⚠️ 平台相关：Windows Job Object / Linux cgroup v2；无权限委派时不生效 | ✅ | ❌ |
| 非 root | ❌ | ✅ uid 65534 | ❌（多为 root） |
| capability 限制 | ❌ | ✅ | ❌ |
| 进程树回收 | ✅（关 job 句柄，崩溃也生效） | ✅ | ⚠️ 只 `rm -f`，容器内进程随容器结束 |
| 命令审批 | ✅ | ✅ | ❌ 绕过 |
| 写入可回滚 | ✅ | ✅（工作区内） | ✅（工作区内） |

## 11. 值得改进

按投入产出排序。

### P0：评测容器与安全沙箱是两套策略

1. **评测容器未加固**：`DockerCommandRunner` 可写根、有网络、root、无 cap 限制、无资源上限。模型生成的任意命令都会在镜像内执行。建议至少加 `--network none`（除非 `pip install` 需要）、`--cap-drop ALL`、`--security-opt no-new-privileges`、`--memory/--pids-limit`，与 `ContainerSandbox` 参数对齐。
2. **评测路径绕过审批与审计链**：actor 的 `command_run` / `test_runner` 直接调 `docker exec`，`pip install`、`curl` 等不经 `classify_command_risk`，也不写 `tool_calls.jsonl`（仅 run log 保留结果）。建议把高风险命令仍送审批（或对评测模式显式声明 `approval_mode`），并补一条审计事件。
3. **`auto` 静默降级到 `local_fallback`**：对不可信仓库这是真实风险。建议 CI/不可信场景强制 `container`，并在结果中把 `local_fallback` 标为降级告警而不是普通字段。

### P1：容器沙箱本身的边界

4. **容器内可读 `.git`**：整目录挂载，模型能读到远端地址与 hooks。建议只挂载工作区内容、用独立 volume，或在挂载前剥离 `.git`。
5. **无 syscall 过滤**：未启用自定义 seccomp/AppArmor。建议给沙箱镜像配最小 seccomp 白名单。
6. **网络是二值开关**：`none` 之外没有域名白名单，开网即全开。建议代理白名单模式。
7. **审批基于字符串正则**：`bash -c "$(echo cGlwIGluc3RhbGw= | base64 -d)"` 可绕过。正则只能挡「诚实模型」，容器隔离才是最终防线，文档与提示里不应把审批当安全边界。
8. **超时只杀客户端**：`docker exec` 超时后容器内进程可能继续跑（尤其评测容器无 `--init`）。建议命令外层加 `timeout` 包装，或超时后重建容器。

### P2：可恢复性与可观测性

9. **undo 只覆盖文件工具**：`command_run` 直接改磁盘（`sed -i`、代码生成器）不进入 journal。建议对评测/长任务在关键节点做 `git diff` 快照，或把命令执行前后的 patch 指纹写进 run log。
10. **增量同步开销**：`DockerCommandRunner` 每条命令都全量扫 `changed_files` 再 `docker cp`。大仓库建议缓存上次同步的指纹，只传变化文件。
11. **Windows `chmod` 语义弱**：回滚只保证内容与时间戳，不保证 ACL。
12. **输出上限 100k**：对本地 `command_run` 足够，但测试全量输出仍可能占满上下文；actor 已有 6k 压缩与 memory 落盘，建议在沙箱层就按调用方预算截断。
13. **cgroup v2 依赖权限委派**：Linux 侧已实现（§4.4），但在非 root 且父 cgroup 未 `Delegate=yes` 的机器上不生效，实际仍是进程组 + 超时。建议在文档/CLI 里给出开启委派的指引，并把「本地围栏未生效」作为可观测字段输出。
14. **job assign 存在启动窗口**：`CreateProcess` 与 `AssignProcessToJobObject` 之间派生的子进程会逃出 job。如需严格，改为 `CreateProcessW(CREATE_SUSPENDED)` → assign → `ResumeThread`。

## 12. 验证要点（测试覆盖）

| 场景 | 断言 |
|---|---|
| `../`、绝对路径、盘符路径 | `WorkspaceBoundaryError` |
| `NUL`、`con.txt`、`a.txt:stream`、`b.txt.` | Windows 下被拒绝 |
| 编辑 `tests/`、`conftest.py`、`.github/workflows/*` | 策略门拒绝，工具未执行 |
| `finish_reason=length` 且带工具参数 | 本轮无任何工具执行 |
| 目标文件被外部改动 | `FileConflictError`，原文件不被覆盖 |
| 连续两次编辑 | 可逆序撤销 |
| 两个进程同时写 | 第二个 `SessionBusyError` |
| 容器超时 | 容器被 `rm -f`，`timed_out: true` |
| 本地超时（Windows） | 关 job 句柄后孙进程一并消亡，`sandbox: local_job`，1s 超时 15s 内返回 |
| 本地超时（Linux，已委派） | 关 cgroup 后组内进程全部消亡，`sandbox: local_cgroup`；无委派时降级为 `local` |
| `memory.max` / `pids.max` | 在 assign 之前写入，值为 `MB<<20` 与配置的进程数 |
| 关闭 job 句柄 | 已派生的孙进程被回收（`test_close_terminates_grandchildren`） |
| 进程数超 `TACO_SANDBOX_MAX_PROCS` | 额外 `CreateProcess` 失败，脚本只能起满配额 |
| `TACO_SANDBOX_JOB=0` | 不创建 job，结果标 `local` |
| `mode=container` 且 Docker 不可用 | `sandbox: unavailable`，不降级 |
| 发布后文件硬链接数 | `st_nlink == 1`，无 `.taco-write-*` 残留 |
| 评测容器复用 | 同一 actor 只 `docker create` 一次、只 `rm -f` 一次 |
| 评测命令失败 | 归类为 `failed` / `command_failed`，输出保留 |

## 13. 文件索引

| 主题 | 文件 |
|---|---|
| 路径沙箱 | `src/tacoagent/core/workspace.py` |
| 通用容器沙箱 | `src/tacoagent/core/container_sandbox.py` |
| Windows Job Object 围栏 | `src/tacoagent/core/windows_job.py` |
| Linux cgroup v2 围栏 | `src/tacoagent/core/posix_cgroup.py` |
| 命令执行与本地加固 | `src/tacoagent/tools/command_run.py` |
| 测试执行包装 | `src/tacoagent/tools/subagent.py` |
| 风险识别与审批模式 | `src/tacoagent/core/approval.py` |
| 编辑策略门 | `src/tacoagent/graph/actor_policy.py` |
| 写入回滚 | `src/tacoagent/core/file_journal.py` |
| 租约与会话隔离 | `src/tacoagent/core/session_space.py` |
| 评测容器 | `src/tacoagent/graph/verification_env.py` |
| 工具审计 | `src/tacoagent/tools/audit.py` |
| 沙箱测试 | `tests/test_sandbox_hardening.py`、`tests/test_container_sandbox.py`、`tests/test_windows_job.py`、`tests/test_posix_cgroup.py`、`tests/test_docker_command_runner.py`、`tests/test_file_rollback.py` |
