# 构建版本信息（Version Stamping）

本文档介绍项目中的构建版本信息机制：如何在构建产物（Python wheel 包、C++ 二进制）中嵌入 git commit、构建时间等元数据，以及如何为新组件接入该机制。

## 原理

版本信息的注入基于 Bazel 的 [workspace status](https://bazel.build/docs/user-manual#workspace-status) 机制，整体流程如下：

```
workspace_status.sh          Bazel stamp 机制             gen_version_info.py
┌──────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│ 执行 git 命令     │───>│ stable-status.txt    │───>│ 读取 status 文件      │
│ 输出 key-value   │    │ volatile-status.txt  │    │ 生成 .py 或 .h 文件   │
└──────────────────┘    └──────────────────────┘    └──────────────────────┘
```

### 1. workspace_status_command

`.bazelrc` 中配置了：

```
build --workspace_status_command=bazel/workspace_status.sh
```

每次 `bazel build` 时，Bazel 会执行该脚本，脚本输出 key-value 对：

| 变量名 | 示例值 | 说明 |
|--------|--------|------|
| `STABLE_GIT_COMMIT` | `2cd6c5a9` | git short commit hash (8位) |
| `STABLE_GIT_COMMIT_FULL` | `2cd6c5a9...` | git 完整 commit hash |
| `STABLE_GIT_REPO` | `git@github.com:alibaba/tair-kvcache.git` | 远程仓库地址 |
| `STABLE_STUB_GIT_COMMIT` | `2cd6c5a9` | 显式传入的扩展工程 Git 仓库的短 hash；未传入时为 `unknown` |
| `STABLE_STUB_GIT_COMMIT_FULL` | `2cd6c5a9...` | 显式传入的扩展工程 Git 仓库的完整 hash |
| `STABLE_STUB_GIT_REPO` | `https://example.com/team/backend.git` | 显式传入的扩展工程 Git 仓库的 origin 地址 |
| `STABLE_KVCM_VERSION` | `0.0.1` | 语义版本号 |
| `STABLE_BUILD_TIMESTAMP` | `20260409113826` | 构建日期+时间，用于完整版本号，避免同 commit 打包冲突 |
| `BUILD_DATE` | `20260409` | 构建日期 |
| `BUILD_TIME` | `2026-04-09 11:38:26` | 构建时间 |

**`STABLE_` 前缀与 volatile 变量的区别**：

- `STABLE_` 前缀的变量写入 `stable-status.txt`，值变化时**会触发**依赖目标重新构建。适用于 git commit、版本号等不频繁变化的值。
- 无前缀的变量写入 `volatile-status.txt`，值变化时**不会触发**重新构建。适用于构建时间等每次都会变化的值，避免不必要的重新编译。

### 2. genrule + stamp

在 BUILD 文件中通过 `stamp = 1` 的 genrule 调用 `gen_version_info.py`，该脚本读取 Bazel 生成的 status 文件，输出格式化的版本信息文件。

- Python 组件：生成 `_version_info.py`，包含 `VERSION`、`GIT_COMMIT`、`FULL_VERSION` 等模块级变量
- C++ 组件：生成 `build_version.h` 和 `build_version.cc`，包含 `kKvcmVersion`、`kKvcmGitCommit`、`kKvcmFullVersion` 等常量

### 3. py_wheel stamp

Python wheel 包的版本号通过 `py_wheel` 规则的 `stamp` 属性注入。`stamp = 1` 时，`version` 字段中的 `{VARIABLE}` 占位符会被替换为 status 文件中的实际值：

```python
py_wheel(
    name = "my_wheel",
    version = "{STABLE_KVCM_VERSION}+{STABLE_BUILD_TIMESTAMP}.{STABLE_GIT_COMMIT}",
    stamp = 1,
    ...
)
```

最终 wheel 内部的版本号为 `0.0.1+20260409113826.2cd6c5a9`（符合 [PEP 440](https://peps.python.org/pep-0440/) local version 规范）。

> **注意**：Bazel 输出路径中的文件名在分析阶段确定，仍包含字面占位符。使用 `.dist` 后缀目标（如 `bazel build :my_wheel.dist`）可在 `dist/` 目录下获得正确文件名的 wheel 文件。

## 版本号格式

最终的完整版本号格式为：

```
{STABLE_KVCM_VERSION}+{STABLE_BUILD_TIMESTAMP}.{STABLE_GIT_COMMIT}
```

示例：`0.0.1+20260409113826.2cd6c5a9`

- `0.0.1`：语义版本号，在 `bazel/workspace_status.sh` 中定义
- `20260409113826`：构建日期+时间，使用单个数字段避免 PEP 440 对纯数字 local version segment 去除前导零
- `2cd6c5a9`：git commit 短 hash

## 文件结构

```
bazel/
├── workspace_status.sh   # Bazel workspace status 脚本，提供 stamp 变量
├── gen_version_info.py   # 版本信息文件生成器（支持 Python / C++ 输出）
├── version.bzl           # 可复用的 Starlark 宏（version_info_py / version_info_cc）
└── BUILD                 # exports_files 声明
```

## 使用方式

### 为 Python 组件接入版本信息

1. 在 BUILD 文件中加载宏并生成版本模块：

```python
load("//bazel:version.bzl", "version_info_py")

version_info_py(name = "gen_version_info")

py_library(
    name = "my_lib",
    srcs = glob(["*.py"]) + [":gen_version_info"],
)
```

2. 在 Python 代码中导入使用：

```python
from my_package._version_info import FULL_VERSION, GIT_COMMIT, BUILD_TIME

logger.info("version: %s (commit: %s, build: %s)", FULL_VERSION, GIT_COMMIT, BUILD_TIME)
```

生成的 `_version_info.py` 包含以下变量：

| 变量名 | 类型 | 示例值 | 说明 |
|--------|------|--------|------|
| `VERSION` | str | `"0.0.1"` | 语义版本号 |
| `GIT_COMMIT` | str | `"2cd6c5a9"` | 短 commit hash |
| `GIT_COMMIT_FULL` | str | `"2cd6c5a9..."` | 完整 commit hash |
| `GIT_REPO` | str | `"git@github.com:..."` | 远程仓库地址 |
| `BUILD_DATE` | str | `"20260409"` | 构建日期 |
| `BUILD_TIMESTAMP` | str | `"20260409113826"` | 构建日期+时间 |
| `BUILD_TIME` | str | `"2026-04-09 11:38:26"` | 构建时间 |
| `FULL_VERSION` | str | `"0.0.1+20260409113826.2cd6c5a9"` | 完整版本号 |

### 为 C++ 组件接入版本信息

1. 在 BUILD 文件中加载宏并生成版本库：

```python
load("//bazel:version.bzl", "version_info_cc")

version_info_cc(name = "build_version")

cc_library(
    name = "my_lib",
    deps = [":build_version"],
    ...
)
```

`version_info_cc` 会生成稳定的 `build_version.h` 声明文件和包含实际字符串值的 `build_version.cc`。构建时间变化时只需要重编这个很小的 `.cc`，依赖方通常只需要重新链接。

2. 在 C++ 代码中包含使用：

```cpp
#include "my_package/build_version.h"

// 可用的常量：
// kKvcmVersion        - "0.0.1"
// kKvcmGitCommit     - "2cd6c5a9"
// kKvcmGitCommitFull - "2cd6c5a9..."
// kKvcmGitRepo       - "git@github.com:..."
// kKvcmBuildDate     - "20260409"
// kKvcmBuildTimestamp - "20260409113826"
// kKvcmBuildTime     - "2026-04-09 11:38:26"
// kKvcmFullVersion   - "0.0.1+20260409113826.2cd6c5a9"

std::cout << "Version: " << kKvcmFullVersion << std::endl;
```

### 为 py_wheel 包添加版本号

在 `py_wheel` 规则中启用 stamp：

```python
py_wheel(
    name = "my_package",
    version = "{STABLE_KVCM_VERSION}+{STABLE_BUILD_TIMESTAMP}.{STABLE_GIT_COMMIT}",
    stamp = 1,
    ...
)
```

构建带正确文件名的 wheel：

```bash
# 标准构建（输出文件名包含字面占位符，但 wheel 内部元数据正确）
bazel build //path/to:my_package

# 推荐：使用 .dist 目标获取正确文件名
bazel build //path/to:my_package.dist
# 输出位于 bazel-bin/path/to/my_package.dist/
# 文件名示例：my_package-0.0.1+20260409113826.2cd6c5a9-cp310-cp310-linux_x86_64.whl
```

## 当前接入组件

| 组件 | 类型 | 版本信息位置 |
|------|------|-------------|
| sglang connector | Python wheel + 日志 | `py_connector/common/_version_info.py`，启动时打印 |
| vllm connector | Python wheel + 日志 | `py_connector/common/_version_info.py`，启动时打印 |
| client pybind | Python wheel | wheel 包版本号 |
| optimizer pybind | Python wheel | wheel 包版本号 |
| manager (C++) | C++ 二进制 | `common/build_version.h` / `.cc`，`./main -v` 输出 |

## 修改版本号

语义版本号定义在 `bazel/workspace_status.sh` 中：

```bash
echo "STABLE_KVCM_VERSION 0.0.1"
```

发版时修改此值即可，所有组件会自动使用新版本号。

## 无 .git 目录时的行为

如果源码不在 git 仓库中（例如直接下载的源码包），构建流程**仍然可以正常完成**，不会失败。具体行为：

- `workspace_status.sh` 中的所有 git 命令都有 `|| echo unknown` 兜底，git 信息会退化为 `unknown`
- `STABLE_KVCM_VERSION`、`STABLE_BUILD_TIMESTAMP`、`BUILD_DATE`、`BUILD_TIME` 不依赖 git，不受影响
- 最终版本号为 `0.0.1+20260409113826.unknown`，PEP 440 合法
- py_wheel stamp 中 `{STABLE_GIT_COMMIT}` 被替换为 `unknown`，wheel 正常构建
- C++ 常量同理，编译不受影响

## 定制构建的双仓版本溯源

直接在本仓独立构建时，无需额外设置。`workspace_status.sh` 记录当前工作目录
的 Git 版本，不自动查找父仓或扩展工程；`STABLE_STUB_GIT_*` 为 `unknown`。

需要记录定制构建的两个仓库时，扩展工程必须显式配置两个入口：

1. 从本仓目录运行 `workspace_status.sh <扩展工程目录>`。当前工作目录写入
   `STABLE_GIT_*`，参数指定的目录写入 `STABLE_STUB_GIT_*`。
2. 将 `@kv_cache_manager//package/git_commit:embedding_workspace` 指向扩展工程
   的 `WORKSPACE` 文件。`git_log.py` 通过该文件找到扩展工程目录，并读取前一步
   记录的 commit 对应的历史。

两项设置分别负责采集版本与定位历史，不能相互替代。完整的 wrapper、文件导出
和 `.bazelrc` 示例见[构建与依赖](build_dependencies.md#recording-both-source-revisions)。
脚本不读取父目录配置，也不再通过 `internal_source` 目录推断仓库。
无法读取 Git 信息时，相应字段为 `unknown`。

`git_commit` 规则复制全部 status，自动包含新增字段；`git_commit_log` 使用双方
采集的完整 SHA 生成各自最近 10 条提交，同仓库同 SHA 时不重复。不同仓库的
第二段沿用 `=== internal_source (branch: ...) ===` 标识以保持输出兼容；这个名称
不表示还需要同名目录。生成过程支持子模块和 worktree 的 `.git` 文件。
这两个文件由现有 Bazel 规则在打包前生成，原 target、包路径和版本号格式不变。
`gen_version_info.py` 继续只消费已有字段，无需修改。

仓库 URL 会去除 `https://user:token@host/path`、`ssh://user@host/path` 中的
userinfo，避免把 checkout 凭据写进版本文件；SCP 风格的 SSH 地址保留原格式。
Git 历史或 stub 版本无法读取时，构建日志会输出 warning，同时保留降级产物。
`STABLE_STUB_GIT_*` 变化会使依赖 workspace status 的 stamped 目标重新生成，
可能包括二进制版本信息和 wheel，不只是提交日志文件。

## 提交历史中的分支名

workspace status 新增 STABLE_GIT_BRANCH 和 STABLE_STUB_GIT_BRANCH，
并由现有规则自动写入 git_commit。git_commit_log 在各段标题中展示分支，
例如 === workspace (branch: main) === 和
=== internal_source (branch: feature/backend) ===，不重复列出 status 字段。

默认读取各仓库当前 symbolic HEAD；按 SHA 检出的 detached HEAD 明确显示
detached HEAD，不从包含该 SHA 的分支猜测来源。无 Git 信息时为 unknown。
同仓库同 SHA 仍只输出 workspace 历史一段。

CI 若明确知道每个仓库的来源分支，可分别通过 KVCM_GIT_BRANCH、
KVCM_STUB_GIT_BRANCH 显式传入，优先于本地 HEAD。不会自动套用通用 CI 分支变量，
避免把另一个仓库的分支误标到当前仓库。现有仅传 SHA 的流水线无需修改，
将显示 detached HEAD。分支标签来自本次采集的 status，不在日志生成时重新推断。
