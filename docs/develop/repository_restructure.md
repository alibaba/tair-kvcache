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

### 2. 显式构建装配与依赖入口

公共仓库可独立构建；下游仓库通过本地仓库映射引用这一份源码，并在自己的 Bazel 根组织整体构建。公共 `.bazelrc` 不读取父目录配置，也不再通过 overlay 替换源码目录。

| 位置 | 职责 |
| --- | --- |
| `MODULE.bazel`、`MODULE.bazel.lock` | Bazel 7.6.1 的模块依赖、工具链与解析结果 |
| `thirdparty/<库>/` | 库的适配、补丁、来源及必要 vendored 源码；已归一的库使用同目录 `repositories.bzl` |
| `bazel/dependencies.bzl`、`bazel/bzlmod_toolchains.bzl` | 固定源码仓库与本机构建工具链的模块扩展 |
| `bazel/python/` | 公共 Python 依赖与锁文件 |
| `package/kvcm_ops/requirements.txt` | kvcm_ops 自身的运行依赖，打包时不读取下游依赖目录 |
| `open_source/src/` | 公共默认扩展实现，与公共源码属于同一个 Bazel 仓库 |

存储、进程生命周期、Client SDK、服务发现等扩展由公开接口及构建设置选择实现。下游使用自己的构建配置绑定实现，复用公共 Master 的主程序和启动流程；不以同名占位类或源码目录覆盖替换实现。

构建由 `MODULE.bazel` 统一解析，不再执行 WORKSPACE。普通模块使用 `bazel_dep`；现有 C++ 源码版本及补丁通过各库 `repositories.bzl` 固定，模块扩展统一生成仓库。下游通过 `local_path_override` 指向本地组件；需要改变公共依赖时，在下游根显式使用 `override_repo`，保证公共与下游消费者使用同一份解析结果。

Python 解释器、头文件与 pip 依赖使用同一 CPython 工具链。`--config=py3` / `py310` 默认使用 3.10，`py311` 与 `py312` 分别使用 3.11、3.12，wheel 的 ABI 标签跟随选择。首次构建会下载相应工具链；不再在构建过程中修改系统 Python。更新依赖后提交对应根的 `MODULE.bazel.lock`。Trace converter 的附加目录通过 `--converter-dir` 或 `--converter-module` 显式传入。

旧 overlay、隐式 `bind` 和父目录配置探测已退出公共构建。工具链规则迁移到可解析的模块版本；业务 C++ 依赖保持原固定来源。`rules_python` 的大 wheel 补丁继续保留，嵌入方也必须在自己的根显式应用，见 `thirdparty/rules_python/README.md`。两个独立工作区、不同架构或配置可能分别编译；整体构建中的共用仓库身份保持唯一。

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
