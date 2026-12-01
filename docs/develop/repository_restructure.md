# 仓库多组件架构重构与开发者迁移指南

> [English Version](repository_restructure_en.md)

本次重构将 `alibaba/tair-kvcache` 从单一的 `kv_cache_manager` 组件仓库升级为面向整个 **Tair KVCache** 系统的多组件仓库骨架（`src/master`、`src/common`、`src/server`、`src/client`），同时解耦了外部依赖与扩展点注入机制。本次调整严格保持现有开源边界与对外服务/客户端 API 不变，仅聚焦于目录结构升级与构建扩展机制解耦。

---

## 一、为什么要做这次重构

此前 `alibaba/tair-kvcache` 顶层目录直接放置 `kv_cache_manager/`，同时混放了全局元数据管理服务（Master）与客户端/连接器代码。随着 Tair KVCache 向完整的分布式 KVCache 系统演进（涵盖公共基础库、Master、存储 Server 与统一 Client），原有平铺目录存在两个问题：

1. **缺乏多组件分层**：`master`、`server`、`client` 与共享基础库 `common` 缺少清晰的顶层目录规划，后续新增组件难以自然并入。
2. **扩展与依赖机制耦合**：旧构建通过仓内目录软链在默认实现与外部扩展间切换，容易产生本地工作区脏状态，也不利于将第三方依赖源与业务扩展清晰隔离。

本次重构一步到位地将 Master 主体直接拍平迁入 `src/master/`，同时将尚未迁往 `src/client/` 的客户端与 Python 连接器暂留在 `kv_cache_manager/`，既避免 Master 文件日后二次搬迁，又保证现有客户端 RPM 与 Python Wheel（vLLM / SGLang / `manager_client` / `kvcm_py_client`）对下游 100% 兼容。

---

## 二、具体做了哪些改动

### 1. 目录结构升级（`src/` 多组件分层）

| 变更前 | 变更后 | 说明 |
| --- | --- | --- |
| `kv_cache_manager/{BUILD,main.cpp,common,config,data_storage,event,manager,meta,metrics,optimizer,protocol,service}` | `src/master/...` | Master 主体代码通过 `git mv` 直接拍平迁入 `src/master/`，保留完整 Git 历史；C++ 头文件引用同步切换为 `#include "src/master/..."`，无需任何 `strip_include_prefix` 或 `-iquote` 兼容层 |
| `kv_cache_manager/{client,client_java,manager_client,py_connector}` | `kv_cache_manager/{client,client_java,manager_client,py_connector}`（暂保持不变） | 客户端 SDK 与 Python 连接器暂留原位，避免先误入 `src/master/` 后二次迁移，并完整保留下游 `import kv_cache_manager.*` 与 RPM 接口兼容；后续随 `src/client/` 演进统一迁移 |
| （无） | `src/common/` | 预留给后续跨组件共享基础库（工具、公共协议与可观测组件） |
| （无） | `src/server/` | 预留给后续开源的分布式缓存存储 Server |
| （无） | `src/client/` | 预留给后续开源的统一缓存 Client |
| `open_source/kv_cache_manager/` | `open_source/src/{master,common,client}/` | 默认依赖与外部扩展桩实现同步对齐 `src/` 分层 |

### 2. 构建与扩展机制解耦（`@tair_kvcache_deps` 与 `@tair_kvcache_ext`）

本次重构引入了两个标准 Bazel 本地外部仓库（在 `WORKSPACE` 中通过 `local_repository` 声明），分别负责**第三方依赖源**与**可插拔扩展实现**，替代旧的仓内目录软链切换机制：

| Bazel 仓库名 | 默认指向路径 | 具体职责 | 为什么单独拆分 / 何时覆写 |
| --- | --- | --- | --- |
| `@tair_kvcache_deps` | `open_source/deps/` | **第三方依赖清单与下载源**：集中管理 `http.bzl`、`git.bzl`、`pip.bzl`、`requirements_*.txt` 及依赖构建规则 | 仅涉及第三方包镜像与版本锁定；如果下游/离线环境只需替换下载镜像，可通过 `--override_repository=tair_kvcache_deps=...` 或父仓 `.internal_bazelrc` 设置 `TAIR_KVCACHE_OVERLAY_ROOT` 覆写，无需在开源仓内建立软链 |
| `@tair_kvcache_ext` | `open_source/` | **可插拔源码扩展与运行期装配**：包含 `workspace.bzl`、`runtime_deps.bzl`，以及开源主线预留扩展点的默认桩实现（位于 `open_source/src/`，涵盖存储后端、服务发现、监控扩展与客户端 SDK 接口） | 涉及编译期注入的业务扩展实现；下游作为父仓引入本仓时，`.bazelrc` 自动 `try-import %workspace%/../.internal_bazelrc` 并通过 `TAIR_KVCACHE_OVERLAY_ROOT`（或 `--override_repository=tair_kvcache_ext=...`）无侵入替换，不修改仓库内受控文件 |

- **监控与扩展解耦**：开源仓库保留通用监控抽象、Prometheus exporter 及标准扩展注册接口，移除与特定专有监控后端的强耦合。
- **独立纯开源配置**：默认直接以仓库内的 `.bazelversion`、`.bazeliskrc` 和公开下载源开箱编译，无需任何外部环境变量或覆写配置。

### 3. CI 与仓库元数据同步

- `.github/workflows/` 与 `.github/CODEOWNERS` 已同步覆盖 `src/master/` 与 `kv_cache_manager/`。
- `README.md`、`README_zh.md`、`docs/`、`package/`、`tools/` 和 `integration_test/` 下的构建目标与路径说明已同步更新。

---

## 三、对开发者的影响与兼容性说明

### 1. 保持兼容（无需改动外部调用方）

- **对外服务协议与 API**：gRPC / HTTP 的 MetaService、AdminService、DebugService 协议（`kv_cache_manager.proto.*`）及配置语义未作破坏性变更。
- **C++ 命名空间**：目标统一命名空间为 `namespace tair_kvcache`（后续新增到 `src/common/`、`src/server/`、`src/client/` 的组件将直接使用，Master 既有代码本次暂沿用 `namespace kv_cache_manager`，后续再统一迁至 `namespace tair_kvcache`）。
- **C++ Client RPM 与 Python Wheel**：
  - `kv-cache-manager-client` RPM 仍安装头文件至 `include/kv_cache_manager/*.h`；
  - `kvcm_vllm_connector`、`kvcm_sglang_connector`、`tair-kvcache-manager-client`、`kvcm_py_client` 四个 Python Wheel 的包名与 `import kv_cache_manager.*` 接口均保持 100% 不变。

### 2. 需要调整的使用方式（Before → After）

| 场景 | 变更前 | 变更后 |
| --- | --- | --- |
| Master C++ 头文件引用 | `#include "kv_cache_manager/manager/..."` | `#include "src/master/manager/..."` |
| Client C++ 头文件引用 | `#include "kv_cache_manager/client/..."` | `#include "kv_cache_manager/client/..."`（不变） |
| 编译 KVCM 主服务 | `bazelisk build //kv_cache_manager:main` | `bazelisk build //src/master:main` |
| 编译全量 Master 目标 | `bazelisk build //kv_cache_manager/...` | `bazelisk build //src/master/...` |
| 运行全量单元测试 | `bazelisk test //kv_cache_manager/...` | `bazelisk test //src/master/... //kv_cache_manager/...` |
| 构建 Python Client / Connector Wheel | `bazelisk build //kv_cache_manager/manager_client:...` | `bazelisk build //kv_cache_manager/manager_client:...`（不变） |
| 仓内 Python Protobuf / Optimizer 导入 | `from kv_cache_manager.protocol.protobuf import ...` | `from src.master.protocol.protobuf import ...` |

### 3. 正在开发中的分支 / PR 如何平滑升级

本次目录迁移通过独立的纯 `git mv` 提交完成，Git 能够自动识别绝大多数文件重命名。合并或 rebase 到最新 `main` 时的建议步骤：

```bash
git fetch origin
git rebase origin/main
```

- **Master 源码修改**：Git 会自动把你对 `kv_cache_manager/{service,manager,meta,...}` 的修改应用到 `src/master/{service,manager,meta,...}`；若有新增的 `#include "kv_cache_manager/<master_subdir>/..."`，请改为 `#include "src/master/<master_subdir>/..."`。
- **Master 新增文件**：若你的分支在旧 Master 路径下新增了文件，rebase 后请手动移动到 `src/master/` 对应目录并更新 `BUILD` 标签。
- **Client / `py_connector` / `manager_client` 修改**：文件仍位于 `kv_cache_manager/`，仅当新引用了 Master 侧 `common`/`protocol` 头文件或目标时改为 `src/master/...`。

---

## 四、快速验证命令

在仓库根目录即可独立完成开源构建与测试：

```bash
# 编译 Master 与 Client/Connector 全量目标
bazelisk build //src/master/... //kv_cache_manager/...

# 运行核心单元测试
bazelisk test \
  //src/master/metrics/test:MetricsRegistryTest \
  //src/master/metrics/test:MetricsReporterFactoryTest \
  //kv_cache_manager/manager_client:all \
  //kv_cache_manager/py_connector/test:test_service_discovery_factory
```
