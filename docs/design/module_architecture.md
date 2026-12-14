# 模块架构与关联关系

本文档描述 Tair KVCache 各模块的职责，以及模块之间的关联关系（依赖方向、控制流、数据流）。目的是在修改或新增功能时，能快速判断当前模块受哪些模块约束、又会影响到哪些模块，避免遗漏关联模块带来的隐性约束。

> **维护提示**：当模块的职责、依赖方向或调用关系发生变化，或新增/删除模块时，请同步更新本文档与文末的 Mermaid 图，并同步更新 [AGENTS.md](../../AGENTS.md) 中的缩略图。

相关文档：[基本概念](basic_concepts.md)、[分层存储设计](tiered_storage.md)、[ReportEvent Snapshot URI 版本方案](report_event_snapshot_uri_version.md)、[高可用与选主机制](ha_leader_elector.md)、[CacheReclaimer 异步删除设计](cache_reclaimer_async_delete.md)、[后台扫描 GC 设计](cache_garbage_collector.md)、[EventReport 主动回收纳入后台 GC](event_report_background_gc.md)、[配置指南](../configuration.md)、[优化器文档](../optimizer.md)。

---

## 1. 系统概览

仓库包含以下相对独立的部分：

| 部分 | 路径 | 说明 |
|---|---|---|
| **KVCache Manager** | `kv_cache_manager/` | 核心系统：全局 KVCache 元数据管理服务。本文档的主体。 |
| **Client & Connectors** | `kv_cache_manager/client/`、`kv_cache_manager/py_connector/`、`kv_cache_manager/client_java/`、`kv_cache_manager/manager_client/` | 推理引擎接入层：C++ SDK、vLLM/SGLang/TRT-LLM 连接器、Java 元数据客户端、轻量 Python HTTP 客户端。 |
| **Optimizer** | `kv_cache_manager/optimizer/` | 缓存仿真与优化：既支持离线回放 KVCache 访问 trace，也提供在线 TraceQuery 服务。完整 optimizer 用于策略/容量分析；LiteHit 用最小状态精确计算多容量 full-attention LRU 命中率。 |
| **HiSim（旧版，已停止维护）** | `hisim/` | 独立的 LLM 推理仿真系统，通过回放 trace 预测 TTFT/TPOT/吞吐等指标，不依赖 Manager 运行时。迁移入口见 [README](../../README_zh.md#tair-kvcache-hisim)。 |
| **Tooling** | `package/`、`tools/`、`integration_test/` | 部署包、`kvcm_ops` 运维 CLI、Admin/Meta/Debug 客户端、配置检查/压测脚本与端到端集成测试。 |

KVCache Manager 采用中心化元数据管理 + 去中心化数据搬运：KVCM 负责 KVCache 的全局元数据管理（查询、写入、容量管理），推理引擎通过 Client/Connector 接入；实际的 KVCache 数据由引擎经传输层直接读写存储后端，不经过 KVCM。

### 服务端组件协作图

下图展示主要运行时协作关系，方便 README 展示与汇报；分组表示职责，不表示严格的对象所有权。完整模块依赖与运行时语义见后文。推理服务通过 Client/Connector 调用 `ReportEvent` 上报 L1.5/L2 缓存状态，经 `CacheManager` / `MetaSearcher` 更新索引，并维护 `EventReportBackend` 的 Reporter 生命周期与 Snapshot 状态；该上报链路不搬运 KVCache 数据，GC 基于上述状态仅清理失效元数据。

![KVCM 服务端组件关系](../image/kvcm-server-components-zh.png)

[中文 4K PNG](../image/kvcm-server-components-zh.png) · [中文 SVG](../image/kvcm-server-components-zh.svg) · [English PNG](../image/kvcm-server-components-en.png) · [English SVG](../image/kvcm-server-components-en.svg)

---

## 2. 模块职责

进程装配由 `CommandLine` 管理：先启动可选 `ProcessExtension`，再初始化 Server；Server 初始化成功后、Start 前经 `OnServerReady` 把 Server 的 MetricsRegistry 借给扩展（扩展自有指标与 Server 同 registry 导出），退出或启动失败时先停止、等待 Server，经 `OnServerShutdown` 让扩展释放 registry 引用后再销毁 Server，再关闭扩展，最后释放日志设施；`OnServerShutdown` 抛异常被宿主 containment 记录日志，不跳过其余 teardown。扩展接口和默认空实现均由本仓提供，使用方通过公开的 Bazel label flag 选择自己的工厂实现；公共构建不反向引用使用方仓库。此生命周期独立于分片选主与 Storage 实例，接口和失败处理约束见 [进程扩展](../develop/process_extensions.md)。

以下服务端、通用支撑与客户端模块均位于 `kv_cache_manager/` 下；仿真、优化与工具链见本节末尾。

### 服务端核心（自上而下的调用链）

服务进程支持两种 Worker。默认的 KVCM Worker 装配 CacheManager 和选主，ProxyWorker 复用 Meta 的
HTTP/gRPC 接入层，使用 `routing/` 按业务键选列、广播所有列、固定 role 0 或随机选择就绪列；每列只向 Leader 转发。
部署示例、角色目标和扩展入口见[分区代理](partition_proxy.md)。

| 模块 | 目录 | 职责 |
|---|---|---|
| **入口** | `main.cpp` | 构造 `CommandLine` 并运行，唯一依赖 `service`。 |
| **service** | `service/` | 接入层。`Server` 在启动时创建并串联几乎所有组件（整个服务的装配入口）；`ServiceRequestExecutor` 以共享有界 FIFO 将 Meta HTTP/gRPC Request 分发至工作线程；`*ServiceImpl`（meta/admin/debug）实现与传输无关的业务入口，`grpc_service/`、`http_service/` 是对应传输适配层，`util/` 负责 proto↔领域对象转换、Leader 请求门禁、调用守卫与访问日志。`OptimizerEventStreamService` 复用 Meta gRPC server 暴露订阅流，不新增端口。 KVMeta 默认关闭，启用时将 KVMetaService 注册到主 gRPC listener。 |
| **manager** | `manager/` | 编排层与业务核心。`CacheManager` 是中心门面，对外提供注册实例、查询/写入/删除 Cache、`ReportEvent`/`GetHostCacheState`、容量回收、后台 GC、分层迁移与副本补齐等能力，并协调 `MetaSearcherManager`、`WriteLocationManager`、`DataStorageSelector`、`CacheReclaimer`、`ReclaimerTaskSupervisor`、`CacheGarbageCollector`、`MigrationManager`、`ReplicaTopUpWorker`、`SchedulePlanExecutor`、`StartupConfigLoader` 等子组件，同时把生成的 `SelectLocationPolicy` 传给 `MetaSearcher`。 `KvMetaManager` 提供隔离的变长对象接口，复用 Registry、MetaIndexer 和存储后端。 |
| **meta** | `meta/` | 元数据平面。`MetaIndexerManager` 按 `instance_id` 隔离管理 `MetaIndexer` 并共享 `QueryExecutor`；`MetaIndexer` 维护 cache key → `CacheLocation` 的索引，提供 Get/Put/CAS/Sample 与分片锁；`MetaStorageBackendManager` 组合 local、Redis、memory-primary + async Redis 等后端并负责恢复/备份。`CacheLocation` 是被广泛共享的核心类型。 |
| **config** | `config/` | 配置模型 + 注册表 + HA 协调层。定义 Instance Group/Instance/Storage/Quota/回收/迁移等配置对象；`RegistryManager` 持久化实例注册信息（local/Redis registry backend）；`CoordinationBackend`（memory/file/redis）+ `LeaderElector` 提供一主多备的分布式选主。 |
| **data_storage** | `data_storage/` | 可插拔的 KVCache 数据存储后端。`DataStorageManager` 管理后端集合、URI、健康探测与水位；`DataStorageBackend` 抽象物理存储；`EventReportBackend` 维护 EventReport 类型的 Reporter/Snapshot 状态与 GC 清理判定；`DataStorageUri` 统一位置描述。内置/可选后端：HF3FS、NFS、TairMemPool（DRAM/SSD）、Mooncake（构建开关）、VCNS HF3FS（构建开关）、EventReport（L1.5/L2）与 Dummy。 |

### 通用支撑模块（被多层复用）

| 模块 | 目录 | 职责 |
|---|---|---|
| **common** | `common/` | 基础设施层：日志、JSON、错误码、Redis 客户端、`RequestContext`（逐请求追踪上下文）、`concurrent_hash_map`、`lru_cache`、`loop_thread`、SDK 与存储后端共用的 `LockFreeThreadPool`、服务发现、崩溃处理等。几乎所有 C++ 模块都依赖它。 |
| **metrics** | `metrics/` | 可观测性。`MetricsRegistry`/`MetricsCollector` 收集指标，多种 reporter（local/logging/dummy）上报，`PrometheusExporter` 通过 HTTP 暴露。 |
| **event** | `event/` | 轻量事件总线。`EventManager` 将领域事件分发给注册的 `EventPublisher`；除默认日志发布器外，`OptimizerEventPublisher` 会将缓存读取事件转换为 protocol 中的 `TraceQueryRequest`，再经 `SubscriptionEventSink` 交给 service 层的 gRPC 流。 |
| **protocol** | `protocol/protobuf/` | gRPC/proto 契约。定义 meta/admin/debug/kv_meta 以及 optimizer 事件流服务，生成 C++ 与 Python 桩。 |

### 客户端与连接器

| 模块 | 目录 | 职责 |
|---|---|---|
| **client** | `client/` | C++ 客户端 SDK（含 pybind），是推理引擎与 KVCM 之间的桥梁。对外提供 `ManagerClient`/`RTPLLMClient` 门面，内部由两条链路组成（见下）：**元数据面** `MetaClient`（经 gRPC 桩 `internal/stub` 调用 KVCM 服务）与**数据面** `TransferClient`（经 `internal/sdk` 在推理引擎显存/内存与存储后端之间搬运 KVCache 数据）。通过 `InitParams.role_type` 支持 SCHEDULER/WORKER/HYBRID。面向外部，不被服务端核心调用。 变长对象使用独立的 `KvMetaClient` 和 `KvMetaTransferClient`，由 `KvMetaObjectClient` 组合。 |
| **py_connector** | `py_connector/` | 推理框架集成（Python）。将 client 接入 vLLM/SGLang/TRT-LLM，含 CUDA kernel 辅助，负责在引擎的推理流程中按正确顺序调用元数据面与数据面接口。此外自带一个纯 Python 的 HTTP 元数据面客户端 `KvCacheManagerClient`（`common/manager_client.py`），可通过统一服务发现 URL 获取 Manager 入口，并作为 C++ `MetaClient` 之外的另一条元数据面通路。位于 Python 侧栈顶。 |
| **client_java** | `client_java/` | Java 元数据客户端。`MetaClient` 接口覆盖 MetaService 的主要元数据 RPC；`AutoFailoverClient` 组合 gRPC 主链路、HTTP 兜底、服务发现和 Leader 自动发现/故障转移。只覆盖元数据面，不含数据搬运。 |
| **manager_client** | `manager_client/` | 轻量 Python HTTP 客户端独立 wheel（`tair-kvcache-manager-client`）。复用 `py_connector/common/manager_client.py`，仅依赖 `requests`，不打包传输 SDK、推理连接器、PyTorch 或原生扩展。 |

> **三个面的界定**：本文档区分三个面——**元数据面**指 MetaService 的接口（`GetCacheLocation`/`GetCacheLocationsByBackend`/`GetHostCacheState`/`StartWriteCache`/`FinishWriteCache`/`GetCacheMeta`/`RemoveCache`/`RegisterInstance`/`ReportEvent` 等）及 client 侧调用这些接口的逻辑，是推理引擎读写 KVCache 的热路径；**数据面**指 KVCache 数据在引擎显存/内存与存储后端之间的实际搬运（`TransferClient`，不经过 KVCM）；**管控面**仅指 AdminService 的接口（Storage 增删改、Instance Group 管理、账号、配置快照、运维监控、Leader 运维等），供运维/管理工具使用，不在推理引擎的读写热路径上。

client 覆盖元数据面与数据面两条链路，其对应关系如下（管控面由 AdminService 承载，不属于 client SDK 的常规链路）：

| 链路 | 组件 | 依赖 | 对应 KVCM 服务端接口 |
|---|---|---|---|
| 元数据面 | `MetaClient` → `internal/stub:grpc_stub` | `protocol`、`config`、`service/util:manager_message_proto_util` | MetaService：`GetCacheLocation` / `StartWriteCache` / `FinishWriteCache` / `GetCacheMeta` / `RemoveCache` 等 |
| 数据面（数据搬运） | `TransferClient` → `internal/sdk` | `data_storage`（URI/common_define）、`common` | 不经过 KVCM，直接读写存储后端 |
| KVMeta 对象侧路 | `KvMetaObjectClient` → `KvMetaClient` + `KvMetaTransferClient` | `protocol`、`internal/stub`、`internal/sdk`、`data_storage` | 元数据经独立 KVMetaService；数据直接读写存储后端 |

`StartWriteCache` 携带逐块标签和可选的刷新目标。`CacheManager` 在筛选写入位置时收集标签匹配且已有副本需要更新的 key。
`MetaIndexer` 在当前实例的分片锁内重新检查副本，只替换 `SERVING`、`WRITING` 副本的标签。已有副本充足时跳写，需要补副本时新副本同时获得对应标签。此前返回的读快照保留原值，迁移在创建目标副本时继承源的当前标签。[StartWriteCache 接口说明](../api/meta_service.md#start-write-cache)

**客户端侧提供多种等价的元数据面入口**，最终都落到服务端同一套 `*ServiceImpl`（`grpc_service`/`http_service` 只是传输适配层）：

1. **C++ `MetaClient`（gRPC）**：走 `internal/stub:grpc_stub`，供 C++ 侧与经 pybind 的引擎使用。
2. **Python `KvCacheManagerClient`（HTTP）**：位于 `py_connector/common/manager_client.py`，用 `requests` 覆盖除 `getHostCacheState` 外的元数据 `/api/*` 端点（`registerInstance`/`getInstanceInfo`/`getCacheMeta`/`getCacheLocation`/`getCacheLocationLen`/`getCacheLocationsByBackend`/`startWriteCache`/`finishWriteCache`/`removeCache`/`trimCache`/`getClusterInfo`/`reportEvent`）。`manager_uri` 可直接使用 HTTP(S) 地址，也可使用通用服务发现 URL；启用 Leader 发现后，客户端以动态发现的 Manager 端点调用 `/api/getClusterInfo`，再根据 `leader_endpoint.meta_http_port` 直连 Leader，并处理 `SERVER_NOT_LEADER` 重试。普通 API 请求使用可配置的 `request_timeout_seconds`（默认 1 秒），Leader 查询保留独立的 5 秒超时。独立 wheel `manager_client` 复用该实现。
3. **Java `client_java`（gRPC + HTTP）**：`MetaClient` 覆盖 MetaService 的主要元数据 RPC；`AutoFailoverClient` 以 gRPC 为主链路、HTTP 为兜底，并结合服务发现与 Leader 自动发现做故障转移。只覆盖元数据面。

普通 KVCache 数据面统一走 C++ `TransferClient`（经 pybind），与元数据面选哪条通路无关。KVMeta 只有显式创建
`KvMetaObjectClient` 时才启用变长对象路径。

client 通过 `InitParams.role_type` 区分角色：**SCHEDULER**（调度节点）只创建 `MetaClient` 做元数据匹配与写地址申请；**WORKER**（推理节点）只创建 `TransferClient` 做数据搬运；**HYBRID** 两者都有。WORKER 的存储配置由 `MetaClient::GetStorageConfig()` 从 KVCM 下发获得，保证与服务端一致。

| 客户端 | 形态 | 覆盖面 | 典型场景 |
|---|---|---|---|
| `client` | C++ / pybind | 元数据 + 数据 | 引擎原生接入、性能敏感路径 |
| `py_connector` | Python | 引擎连接器 + 数据（经 C++ `TransferClient`） | vLLM / SGLang / TRT-LLM |
| `manager_client` | Python / HTTP | 元数据 | 轻量工具、运维脚本、独立安装 |
| `client_java` | Java / gRPC + HTTP | 元数据 | Java 服务接入 |

### 仿真、优化与工具链

| 模块 | 目录 | 职责 |
|---|---|---|
| **optimizer（离线）** | `optimizer/` | Trace 回放与策略评估：支持 LRU/RandomLRU/LeafAwareLRU/TTL、RadixTree 索引、命中率/容量统计与可视化。 |
| **LiteHit** | `optimizer/liteHit/` | 容量无关的 full-attention 命中率分析：一次回放产生 facts，事后投影任意 LRU 容量，支持 re-blocking 与多 block size。 |
| **optimizer（在线）** | `optimizer/service/` | 在线 TraceQuery 服务：经服务发现定位 KVCM Leader，订阅 `SubscribeEvents` 事件流，输出命中率、MRC、reuse interval 等指标。 |
| **hisim（旧版，已停止维护）** | `hisim/` | 独立 LLM 推理仿真：CPU 回放真实负载，预测 TTFT/TPOT/吞吐，不依赖 KVCM 运行时。迁移入口见 [README](../../README_zh.md#tair-kvcache-hisim)。 |
| **kvcm_ops / tools** | `package/kvcm_ops/`、`tools/` | 运维 CLI（Storage/Instance/Instance Group/配置管理）、Admin/Meta/Debug RPC 客户端、配置检查、压测与 Trace 转换。 |
| **integration_test** | `integration_test/` | 多服务端到端测试：Admin/Meta/Debug/Reclaimer/GC/Redis 协调/optimizer/vLLM E2E。 |

---

## 3. 依赖方向与关联关系

### 3.1 核心依赖链

服务端核心是一条清晰的单向下降链：

```
service → manager → meta → config → data_storage → common
```

- `common`、`protocol` 是最底层的通用模块，被各层广泛依赖；`event` 的 optimizer 发布链路直接使用 `protocol` 定义的 `TraceQueryRequest`。
- `metrics`、`event` 是通用支撑模块，被 `manager` 与 `service` 复用。
- `service` 在启动时实例化 `CacheManager`（注入 `MetricsRegistry` + `RegistryManager`），并通过 `config` 的 `LeaderElector` 串行门控 recover/cleanup；选主层判定失锁时通过快速回调关闭 service 请求入口，恢复成功路径在同一轮有效租约下开放入口。

### 3.2 需要特别注意的反向边（近似环）

修改这两处时要特别小心，它们是有意为之的“向上依赖”，通过拆分细粒度 Bazel target 才避免了真正的循环依赖：

1. **`common:request_context` → `metrics:metrics_collector`**：`RequestContext` 会直接采集指标，因此 common 反向依赖 metrics 的采集器 target。
2. **`metrics:metrics_reporter` → `manager:cache_manager`**：reporter 需要读取实时 cache 状态，因此 metrics 反向依赖 manager。由于 `manager` 依赖的是 `metrics_registry`/`metrics_collector`，而 reporter 位于独立的 `metrics_reporter` target，二者不构成 Bazel 环。

### 3.3 客户端与 Optimizer

- **client** 是独立的对外分支，仅共享 `common`、`config`、`data_storage`、`protocol` 以及 `service/util:manager_message_proto_util`；**py_connector** 通过 pybind 位于 client 之上。核心服务端不依赖 client。运行时，元数据面可经 C++ `MetaClient`（gRPC）、Python `KvCacheManagerClient`（HTTP，`manager_client` 复用同一实现）或 Java `client_java`（gRPC + HTTP）调用 KVCM 服务，数据面经 C++ `TransferClient` 直接读写存储后端——这几条链路是理解端到端流程的关键（见第 4 节）。
- **optimizer** 负责 KVCache 访问 trace 的仿真与优化（命中率/容量分析、逐出与容量参数调优），并通过独立 online runtime/service 提供实时 TraceQuery。full-attention LRU 的在线多容量统计复用 LiteHit；在线进程还可通过通用服务发现找到全部 KVCM endpoint，在 KVCM 的 Meta gRPC 端口调用 `SubscribeEvents` 并直接回放事件。KVCM 不反向发现 Optimizer。

### 3.4 模块关系图

```mermaid
flowchart TD
    main["main.cpp（入口）"]
    main --> command["CommandLine（进程生命周期）"]
    command --> process_extension["ProcessExtension（可选进程扩展）"]
    process_extension -. "OnServerReady 借入 / OnServerShutdown 释放" .-> metrics

    subgraph access["接入层"]
        service["service<br/>Server / ServiceRequestExecutor / *ServiceImpl<br/>grpc · http · util · 请求门禁"]
    end

    subgraph core["编排与业务核心"]
        manager["manager<br/>CacheManager / KvMetaManager + 子组件"]
    end

    subgraph dataplane["元数据 / 存储 / 配置"]
        meta["meta<br/>MetaIndexer · CacheLocation"]
        config["config<br/>Registry · LeaderElector · Coordination"]
        data_storage["data_storage<br/>DataStorageManager · Backends"]
    end

    subgraph crosscut["通用支撑"]
        metrics["metrics"]
        event["event"]
        protocol["protocol (proto/grpc)"]
        common["common"]
    end

    subgraph clientside["客户端侧（对外分支）"]
        client["C++ client SDK"]
        py_connector["py_connector<br/>vLLM/SGLang/TRT-LLM"]
        client_java["client_java<br/>gRPC/HTTP + Leader 发现"]
        manager_client["manager_client<br/>Python HTTP"]
    end

    optimizer["optimizer（仿真与优化）"]
    ops["kvcm_ops / Admin CLI"]

    %% 核心下降链（控制流）
    main --> service --> manager --> meta --> config --> data_storage --> common

    %% 通用支撑依赖
    manager --> event
    event --> protocol
    manager --> metrics
    service --> metrics
    service --> event
    service --> config
    service --> data_storage
    service --> protocol
    manager --> protocol
    event --> protocol
    config --> protocol
    meta --> config
    meta --> data_storage

    %% 有意的反向边（近似环，见 3.2）
    common -. request_context .-> metrics
    metrics -. metrics_reporter .-> manager

    %% 客户端分支
    py_connector --> client
    client --> config
    client --> data_storage
    client --> protocol
    client --> common
    client -. proto 转换复用 .-> service
    client_java -. 元数据面 .-> service
    manager_client -. 元数据面 .-> service

    %% 运维工具
    ops -. AdminService .-> service
    client -. KvMetaClient / 主 gRPC listener .-> service

    %% optimizer 的关联
    optimizer -. cache_location 类型 .-> meta
    optimizer --> common
    optimizer --> protocol
    optimizer -. gRPC SubscribeEvents（运行时） .-> service

    %% 底层通用模块被广泛依赖
    meta --> common
    config --> common
    data_storage --> common
    metrics --> common
    event --> common
```

图例：实线箭头表示“依赖 / 调用”；虚线箭头表示需要特别注意的反向边或弱耦合。

---

## 4. 关键运行时流程（控制流 + 数据流）

完整的端到端流程涉及三方：**推理引擎（经 py_connector）**、**client（元数据面 + 数据面）**、**KVCM 服务端**。关键点在于：**元数据操作走元数据面到 KVCM，实际 KVCache 数据搬运走数据面直连存储后端，二者不混**。KVCM 只管理“数据在哪、能不能读写”，不经手数据本身。元数据面到 KVCM 有两条等价通路——C++ `MetaClient`（gRPC）或 py_connector 的 Python `KvCacheManagerClient`（HTTP `/api/*`），下文以“元数据面”统称；数据面统一走 C++ `TransferClient`。

服务端内部流程都以 `RequestContext` 贯穿，指标采集在链路上逐层进行。HA 部署下只有 Leader 处理读写请求；client 先经 `GetClusterInfo` 发现 Leader 再直连（详见 [ha_leader_elector.md](ha_leader_elector.md)）。

### 4.1 服务端请求的通用路径

Meta HTTP/gRPC 业务请求经 `Request` / `ServiceRequestExecutor` 分发到共享有界 FIFO 工作池，默认等待队列容量2048。gRPC 使用独立 CompletionQueue，HTTP 以协程挂起释放 IO 线程；业务与 Leader 门禁在 worker 执行。Admin、Debug、健康检查和 Optimizer stream 保持原路径。指标与停机顺序见 [MetaService Reactor 请求分发](service_request_dispatch.md)。


一次元数据面请求进入 KVCM 后（C++ gRPC、Python HTTP、Java gRPC/HTTP 入口等价）：

```
client（MetaClient/gRPC 或 HTTP）→ service（grpc/http 适配 → *ServiceImpl，Leader 门禁）
    → manager（CacheManager）→ meta（索引）/ data_storage（存储状态）→ common
```

除 `GetClusterInfo`、健康检查、集群监控和 Leader 运维等少数接口外，元数据面与管控面的读写请求都由 Leader 处理；Follower 返回 `SERVER_NOT_LEADER`，客户端重新发现 Leader 后重试。

### 4.2 实例注册

推理引擎启动时经 client 注册实例，`CacheManager::RegisterInstance` 校验并落库实例配置（block_size、location spec、模型部署等）到 `RegistryManager`（config），并在 `MetaIndexerManager` 中为该 `instance_id` 建立索引。**约束**：KVCache 仅在同一 `instance_id` 内复用，跨 Instance 不匹配。

QueryExecutor 和指标等 Manager 配置在生产启动阶段完成；IndexerManager 通过内部栅栏串行化配置更新与创建，QueryExecutor 配置还要求索引表为空。
`MetaSearcherManager` 用同 ID 锁协调 Searcher 创建、提取和归还，不同 Instance 的慢 `Init/Open` 在全局 map 锁外并行，
成功后才发布。`MetaIndexerManager` 自身也以同 ID 锁协调 Create/Extract/Restore，并以生命周期栅栏隔离配置、创建和 Cleanup。
Searcher 构造异常后，下一次尝试可复用同一 Registry 注册对象、配置和有效直方图边界下已初始化的 Indexer，补建 Searcher。
Registry 增量恢复保留已加载的 active/pending 对象身份，Cleanup 后重载或删除再注册仍会生成新身份。
两个 Manager 的 Cleanup 在上层排空后调用；IndexerManager 另有内部生命周期栅栏。Indexer Init 完成后即可服务，Redis 全量回填仍异步执行。
删除 Instance 时，Registry 先持久化删除意图并使该 ID 对普通请求不可见；CacheManager 排空 Searcher 持有者，沿原有 TrimCache/Executor 链路删除缓存数据。全量 Trim 后排空 Indexer 持有者并复扫残留，必要时继续 Trim；确认无残留后同步异步写入、删除独立的持久化 metadata 记录（计数、用量），随后释放后端资源并清除删除意图。失败时保留删除意图供重试，同 ID 注册被拒绝；主备切换或重启后的 Recover 只恢复删除中状态并打印告警，不执行 Trim，需后续重试 RemoveInstance 才能完成清理。
配置 `meta_storage_backend_config.memory_primary=true` 时仅支持 `cached + local + async_redis`：
Recover 保持原有 Redis-first 条件双写和队列反压，Redis 写未接受时不更新 local；全量回填完成并进入 Running 后，
普通写才切换为 local-first，Redis 通过 `WriteRoute::secondary` 条件写做有界非等待备份，满队列丢弃新备份。
Recover 保留未回填 key 的回源、写前补齐与 tombstone；并发读允许按原链路读到旧值，最终由回填和并发写收敛。
物理删除准入沿用原提交顺序：shard lock 内 CAS local DELETING 并提交异步备份，释放锁后由 executor 执行 `Sync`，
成功后才调度物理删除。local 写失败的项不会进入 Redis 备份，Reconcile 因而沿用原分类、删除和 Sync 链路，
不再为 memory-primary 缺失引用增加专属补偿。
不新增队列级粘性失败状态或锁内 Redis 等待；Redis 启动恢复、原锁外物理删除 Sync 与模块依赖方向均不变，
不新增模块或依赖边。

### 4.3 读取（命中并加载 KVCache）

从完整视角看，读取由推理引擎驱动，client 的两条链路依次参与：

1. **匹配**：引擎经 `ManagerClient::MatchLocation`（元数据面）调用 KVCM `CacheManager::GetCacheLocation(sByBackend)`。KVCM 内部由 `MetaSearcher` 经 `MetaIndexer` 查得 `CacheLocation`，`DataStorageSelector` 依据后端可用性/水位选出返回哪个存储位置，返回一组存储位置 URI（`Locations`）。支持前缀匹配、反向滚动滑动窗口匹配、混合注意力（Mamba/SWA）和按 block key 批量查询等类型。
2. **加载**：引擎拿到 URI 后，经 `ManagerClient::LoadKvCaches`（数据面 `TransferClient`）由对应 SDK 从存储后端把 KVCache 数据读入引擎显存/内存。此步**不经过 KVCM**。

### 4.4 两阶段写入（申请地址 → 写入 → 确认）

为保证数据可靠性，写入分两阶段，同样由引擎驱动、两条链路配合：

1. **申请写地址（StartWriteCache）**：引擎经 `ManagerClient::StartWrite`（元数据面）调用 KVCM `CacheManager::StartWriteCache`。KVCM 过滤掉已存在的 block，经 `DataStorageSelector` 选择存储后端，由 `WriteLocationManager` 生成写入地址，返回 `write_session_id` 与写入位置 URI，对应 `CacheLocation` 进入 `writing` 态。
2. **写入数据（SaveKvCaches）**：引擎经 `ManagerClient::SaveKvCaches`（数据面 `TransferClient`）把 KVCache 数据写入返回的存储位置。此步**不经过 KVCM**。
3. **确认（FinishWriteCache）**：引擎经 `ManagerClient::FinishWrite`（元数据面）回调 KVCM，`CacheManager` 依据 `success_block_mask` 将成功的 `CacheLocation` 置为 `serving` 并写入元数据索引；失败的 block 不会转正，保证只有真正写成功的数据可被后续读取命中。

原有按 spec 串行分配的路径通过 `CreateBatch` 一次提交给存储后端；默认后端按原请求边界串行调用
`Create`，PACE 合并同尺寸请求后使用共用线程池并发调用原 `Create`。返回顺序、key/spec 映射和
上层失败回收流程不变；原有等大 spec 的单次 `Create` 路径保持原样。

### 4.4.1 端到端时序（读取与写入）

```mermaid
sequenceDiagram
    participant E as 推理引擎<br/>(py_connector)
    participant M as 元数据面<br/>(MetaClient/gRPC<br/>或 Python/HTTP)
    participant T as TransferClient<br/>(数据面)
    participant K as KVCM 服务端
    participant S as 存储后端

    Note over E,S: 读取流程
    E->>M: 匹配 (MatchLocation / getCacheLocation)
    M->>K: GetCacheLocation (gRPC 或 HTTP)
    K-->>M: Locations (URIs)
    M-->>E: 命中的 URI
    E->>T: LoadKvCaches(URIs, 显存 buffers)
    T->>S: 读取 KVCache 数据
    S-->>E: 数据载入显存

    Note over E,S: 写入流程（两阶段）
    E->>M: 申请写地址 (StartWrite / startWriteCache)
    M->>K: StartWriteCache (gRPC 或 HTTP)
    K-->>M: write_session_id + 写入 URI
    M-->>E: 写地址
    E->>T: SaveKvCaches(URIs, 显存 buffers)
    T->>S: 写入 KVCache 数据
    S-->>E: 写入完成 (success_mask)
    E->>M: 确认 (FinishWrite / finishWriteCache)
    M->>K: FinishWriteCache (gRPC 或 HTTP)
    K-->>E: 确认 (serving)
```

### 4.5 容量回收（后台异步）

`CacheReclaimer` 依据 Quota 与存储水位选出待逐出的 key，并把 Location 删除作为端到端异步任务提交给 `SchedulePlanExecutor`。Executor worker 完成元数据 Get/CAS/Sync；Sync 成功后通过定时队列等待删除 delay（等待不占 worker），随后删除 `data_storage` 数据并 CAD `meta` 索引。Reclaimer 在任务终态前按 Instance Group 与 BaseStorageType 维护 pending Location、删除 bytes credit 和硬配额，用于去重、避免过度逐出及提供有界反压；回收动作通过 `event` 上报。完整生命周期和异常语义见 [CacheReclaimer 异步删除设计](cache_reclaimer_async_delete.md)。

跨 Instance 逐出由 `instance_reclaim_budget_policy` 选择：三种策略通过 `meta` 的公共 `SampleReclaimCandidates` 接口无副作用地采集 key 和访问时间。`GROUP_LRU` 要求候选读取成功，并通过 no-touch Location 读取做资格过滤，再按 Group 访问时间顺序做删除准入；`USAGE_PROPORTIONAL` 按用量分配预算并跨轮轮转；`FIXED_PER_INSTANCE` 保留原预算和顺序。三者共用 Location 保护规则及上述 Executor 异步生命周期，不改变 Instance 隔离或模块依赖方向。具体配置和采样边界见 [Group LRU 设计](cache_reclaimer_group_lru.md)。

### 4.6 分层存储迁移（异步 Prepare 与回收协同）

分层迁移由 `CacheReclaimer` 根据 migration strategy 的 source storage 类型水位触发。Reclaimer cron 线程只完成 LRU 候选采样、同轮回收准入和异步 Job 构造，不在 cron 线程执行可能较慢的 Backend Create、最新 Location 查询或 Copy：

1. 同一轮先执行 Reclaim 准入。删除请求被 Executor 接受后，Reclaimer 会同步把精确的 `(instance_id, block_key, location_id)` 记入 `pending_locations_`。
2. 再构造 Migration Prepare Job。Job 携带候选 block 以及按 block 组织的 pending Location 快照，并完全持有跨异步边界所需的输入；Executor worker 不直接访问 Reclaimer 的可变状态。
3. `MigrationManager` worker 重新读取当前 Instance、配置、strategy 和 Location，排除快照中的待删除 Location，再执行 Backend Create 以及统一的 Copy/Mark 准入与分发。配置已删除、Leader generation 已变化或 lifecycle gate 已关闭时，旧 Job 直接失效。
4. Copy 完成后再次校验精确 source Location 仍为 `SERVING` 且 create time 未变化；若跨轮回收已经删除或替换 source，则不提升目标 Location，并清理本次生成的目标。

上述顺序只保证“同轮先做 Reclaim 准入”，不等待物理删除完成；当水位只达到 migration threshold 而未达到 reclaim threshold 时，迁移仍可独立触发。Admin 发起的迁移保持同步 Prepare 语义，但与 Reclaimer 路径复用 `MigrationManager` 的统一分发、活跃任务表和 Instance Group Copy 并发硬限制。

Reclaim、系统任务和 Migration 共用进程级 `SchedulePlanExecutor`。ready task 按 `Reclaim → System → Migration Continuation → Migration Prepare` 的顺序选择；Prepare、Copy 和迁移 cleanup 共同受 migration worker budget 约束。budget 必须小于线程池总大小，以保证长时间 Backend Create/Copy 不能占满所有 worker，至少有一个 worker 不会被 Migration 占用。任务优先级只影响尚未运行的任务，不能抢占已经执行的任务。参数约束和默认值见[配置指南](../configuration.md#scheduleplanexecutor-线程与迁移预算)。

Migration 的背压分两层：活跃 Copy 数与 queued/running Prepare 数用于 Reclaimer 的跨轮提前剪枝，`MigrationManager::BatchSubmit` 再对 Instance Group Copy 并发做原子硬准入。同一 `generation + instance group + instance + source + target` 最多存在一个 queued/running Prepare，避免 Backend Create 变慢时 cron 重复堆积同一路由。Copy 路径还会在目标 `CLS_WRITING` 对 Reclaimer 可见前写入 active-task reservation，防止孤儿清理误删正在准备或执行的目标。副本补齐走另一条独立的投递与预留通道，不复用本节的两层背压、活跃任务表和 Instance Group Copy 并发硬限制，边界见 4.11。

```mermaid
flowchart LR
    subgraph cron["CacheReclaimer cron（单线程状态）"]
        sample["采样 / LRU 候选"]
        reclaim["Reclaim 准入"]
        pending["pending_locations_"]
        snapshot["按 block 复制 pending 快照"]

        sample --> reclaim
        reclaim --> pending
        sample --> snapshot
        pending --> snapshot
    end

    subgraph executor["共享 SchedulePlanExecutor"]
        reclaim_task["kReclaim<br/>Get / CAS / Sync / Delete"]
        prepare["kMigrationPrepare<br/>fresh 校验 / Backend Create / 分发"]
        continuation["kMigrationContinuation<br/>Copy / cleanup"]
    end

    migration["MigrationManager<br/>统一 Copy / Mark 准入与活跃任务表"]
    monitor["MigrationManager monitor<br/>完成校验 / promote / cleanup"]

    reclaim -->|优先入队| reclaim_task
    snapshot -->|Async Prepare Job| prepare
    prepare --> migration
    migration --> continuation
    continuation --> monitor
    migration -->|Mark| meta["MetaIndexer"]
    migration -->|Create target| storage["DataStorageBackend"]
    monitor --> meta
    monitor --> storage
    reclaim_task --> meta
    reclaim_task --> storage
```

### 4.7 后台 metadata GC

`CacheGarbageCollector` 只在 Leader 上运行，复用公共 `LoopThread`，按 Registry 快照和 backend cursor 串行推进统一 maintenance scan；扫描协调不占用共享的删除 worker。dual-backend 模式扫描 no-touch 的内存 hot view，single-backend 模式扫描唯一 backend，因此前者对已淘汰的冷 metadata 只提供 best-effort 收敛。基础 V1 识别超过 grace、且不属于活跃 Migration Copy 目标的 `CLS_WRITING`，并对普通 `CLS_SERVING` Location 按 storage 批量调用低成本 `MightExist()`。EventReport 扩展消费同一个 round/cursor 和 metadata batch，由 `EventReportBackend` 基于 Reporter lifecycle 与 Snapshot generation 返回三态 metadata cleanup 判定，不维护事件 intent 或独立扫描 lane。普通候选通过 `SchedulePlanExecutor::SubmitAsync` 在 worker 中重新读取 authoritative metadata，再执行精确值条件 CAS、物理删除和最终 CAD；EventReport 候选也提交到共享 Executor，由 worker 重新校验 Backend/token/lifecycle lease 后执行 expected-value metadata-only RMW。所有规则共用 Instance 隔离、GC inflight 窗口、target budget 和 pending 去重；本模块不为整个 Executor 增加进程级队列容量限制。详细边界见 [后台扫描 GC 设计](cache_garbage_collector.md) 与 [EventReport 主动回收纳入统一后台 GC](event_report_background_gc.md)。

### 4.8 推理侧缓存状态上报（ReportEvent / GetHostCacheState）

除引擎通过 `StartWriteCache`/`FinishWriteCache` 主动写入的 KVCache 外，KVCM 还支持推理服务经 Client/Connector 调用 `ReportEvent`，把其 L1.5/L2 本地缓存状态上报为 metadata：

- **Reporter 身份**：`instance_id + storage_type + host_ip_port`；同一 host 的 L1.5 与 L2 是两个独立 reporter。
- **增量为主、快照可选**：`ADD`/`DELETE` 可持续上报；具备全量能力的 reporter 可低频发送 `SNAPSHOT` 做对账。成功 snapshot 会提交 `committed_snapshot_version`；KVCM 在 reporter 提供的 URI 上追加 `s_version`，作为该 reporter 的查询栅栏，不修改数据面。
- **生命周期**：`EVENT_NODE_REGISTER`/`HEARTBEAT` 维护 reporter liveness；节点失活或当前进程尚未收到合法事件时，其 metadata 不会被查询返回；后台 GC 结合 reporter lifecycle 与 snapshot generation 清理 stale metadata。
- **查询**：`GetCacheLocation`/`GetCacheLocationsByBackend` 可命中 EventReport Location；`GetHostCacheState` 以 `top_k_host_count` 和 `backend_types` 计算主机级本地/全局连续命中块数，供调度器评估跨机复用。
- **数据面**：ReportEvent 只写 metadata；缓存数据仍由对应缓存系统持有，读取不经过 KVCM。

`ReportEvent` 与 `GetHostCacheState` 均为 Leader-only；`EventReportBackend` 负责 EventReport 类型的后端状态与清理判定，不搬运数据。完整语义见 [ReportEvent 与查询接口行为](../api/report_event.md) 和 [ReportEvent 增量上报与权威快照设计](report_event_snapshot_uri_version.md)。

### 4.9 HA 故障转移

`LeaderElector`（config）基于 `CoordinationBackend`（memory/file/redis）的分布式锁选主。Follower 不处理元数据面/管控面业务读写，只服务 `GetClusterInfo`、健康检查、集群监控和 Leader 运维类请求。`Server` 在成为 Leader 时调用 `CacheManager::DoRecover` 恢复状态，随后启动 GC、恢复 Reclaimer、启动 MigrationManager 与副本补齐 worker，并在持锁轮次与租约仍有效时开放 leader-only 请求。失锁时先同步关闭请求入口；选主层暂停本节点竞选，等待已开始的恢复返回并串行清理，同时继续刷新主节点发现信息。降级回调通知 GC/Reclaimer 停止新工作并排空 leader-only 请求，再 join GC、停止 MigrationManager，随后停止副本补齐 worker，最后调用 `DoCleanup` 清理运行时状态（正在进行的写入按失败处理）。副本补齐 worker 的停止位置受两条约束：其投递方 `GetCacheLocation` 属 leader-only，排空之后不再有读线程投递；而 `DoCleanup` 会清空读路径的去重标记，因此停止必须早于它。Python `KvCacheManagerClient` 使用服务发现 URL 时，会在每次 Leader 刷新前重新选择一个 Manager 发现端点，避免把 Leader 查询入口固定在单个节点上；Java `AutoFailoverClient` 在收到 `SERVER_NOT_LEADER` 或连接失败后也会重新发现 Leader 并重试。

`CacheManager` 使用独立的有界 worker 恢复 Instance，每任务持有自己的 `RequestContext`，执行前在 CacheManager 的
`metrics_lifecycle` 共享锁内重新读取 Registry；已删除的快照条目直接跳过，不重新注册。
每个 `MetaAsyncRedisBackend` 使用另一组有界 worker 创建专属 consumer 连接；普通 RedisClient 的首次连接、
读池懒建和重连共用默认 64 的进程级握手预算，协调 RedisClient 使用独立的固定 4 个许可；
主动健康探测直接使用 hiredis，不占用任一预算。
两层 worker 不共用父子等待的线程池；连接任务全部结束后才发布 backend，首轮 Instance 任务全部结束后
恢复回调才返回。Cleanup 前由 Server 关闭并排空业务请求，CacheManager 停止并 join 恢复重试，再通过
`recover_run_mutex_` 等待整轮恢复结束，随后调用两个 Manager 的 Cleanup。部分失败沿用原有后台重试，
每个 Instance 的异常独立记录且不阻断其他实例；线程准备和 backend Open 的异常会等待已启动线程结束后清理。
这些异常边界不改变底层既有 `noexcept` 函数的终止行为。Server 的租约校验与业务门禁保持原语义。
上述变化不新增模块或依赖边；参数和失败处理见 [HA 设计](ha_leader_elector.md#43-有界并行恢复)。

### 4.10 KVCM 到在线 Optimizer 的事件流

`CacheManager` 在有活跃 optimizer 订阅的 `GetHostCacheState` 路径采集查询，并携带该请求配置中的 block size；普通缓存读取事件不重复送入 optimizer。启用 optimizer publisher 后，单 worker 按事件顺序转换为 `TraceQueryRequest`，保留原始 instance ID 和采集时的 block size，再写入每个 gRPC 订阅者的独立有界队列。KVCM 的 `OptimizerEventStreamService` 注册在现有 Meta gRPC server 上，不新增端口。

Optimizer 作为客户端通过 `ServiceDiscoveryFactory` 获取 KVCM seed endpoint，再调用 `MetaService.GetClusterInfo` 定位当前 Leader；任意时刻只向 Leader 保持一条 `SubscribeEvents` response stream。supervisor 周期刷新服务发现和 Leader，并通过同一 Meta gRPC 端口上的 `OptimizerEventStreamService.GetConfiguration` 拉取 Instance Group / Instance 快照，按 Group 后 Instance 的顺序自动注册新增配置；分析 ID 为 `<原 instance_id>_bs<block_size>`，事件必须与已注册的 block size 匹配，未知实例或尺寸不匹配会触发额外刷新，不将事件投递给另一尺寸的状态。单实例冲突单独跳过，其他实例继续同步；Group 级冲突仍会阻断同步。block size 切换成功后清理旧分析状态和指标。切主时先同步配置，再迁移 stream。配置替换与事件回放在订阅器内串行，stream 收到有效事件后直接调用 `OnlineOptimizerManager::TraceQuery`，Optimizer 侧不再增加业务队列。

### 4.10 KVMeta 变长通用对象侧路

配置 `kvcm.kv_meta.enabled=true` 后，`KvMetaClient` 通过主 gRPC 端口上的独立 service 调用 `KvMetaManager`。
每个 miss 按真实 value size 向 PACE 分配对象；`KvMetaObjectClient` 负责元数据事务和数据搬运。KVMeta 按已提交
对象的真实字节统计 usage，并用独立 LRU worker 回收到 group 的 `used_percentage` 水位。普通 Reclaimer 和
Cache GC 跳过带完整 KVMeta schema marker 的 instance，固定 block 分配和 `TransferClient` 不变。详见
[KVMeta EMB Cache 设计](kv_meta_object_storage.md)。

### 4.11 副本补齐（draining 节点上的读命中触发）

存储节点进入 draining 后仍保持 `healthy=true` 并继续服务已有数据，但不再接受新分配。读路径若命中 draining 节点上的 `CLS_SERVING` Location，该副本会随节点下线而消失。`ReplicaTopUpWorker` 在健康节点上补出第二份副本，使数据在下线窗口内平滑迁移。该能力由 `kvcm.top_up.enabled` 控制，默认关闭。

**归属与生命周期。** worker 由 `CacheManager` 持有，只在 Leader 上运行，不接入共享的 `SchedulePlanExecutor`。启停位置与其约束见 4.9。

**触发与 draining 判定。** `CacheManager::MarkDrainingHits` 在读路径上、`FilterLocationSpecByName` 之前扫描结果，对每个 `CLS_SERVING` Location 解析 spec URI，并按位置取回 block key。`CacheLocation` 不携带 block key，只能依赖下标对齐：`QT_PREFIX_MATCH` 会按 `block_mask` 过滤 key，因此传入的是过滤后的列表，`QT_BATCH_GET` 与 `QT_REVERSE_ROLL_SW_MATCH` 本身即与结果同序。无法归属的项跳过，宁漏勿错。draining 状态经 `DataStorageManager` 转发到 `DataStorageBackend` 的 `IsOnDrainingNode` 与 `GetDrainingDeadline`；两者是带默认实现的虚接口，默认分别返回「无节点在下线」与 0，因此未适配的后端行为不变，节点级 draining 信息由部署侧后端自行上报。

**准入与背压。** 并发闸门就是 worker 线程数：`max_concurrency` 个线程即最大在途 copy 批数，`backend->Copy` 是同步的，不再另设字节限流。队列有界（`queue_capacity`），`Submit` 在队列满或已停止接单时立即返回 false，读路径不因此阻塞。单次出队上限为 `batch_size`，同一批共享一次 `BatchAddLocation` 与一次 Copy。若剩余下线窗口不足 `min_remaining_ms`，任务被丢弃并停止接单，避免产生「dst 已分配但 copy 未完成」的悬挂态；Meta 未上报 deadline 时以 `fallback_grace_ms` 作为本地兜底窗口，起点即本次读到的时刻。

**去重标记。** `CacheManager` 侧维护 `top_up_marked_keys_`，键为 `instance_id/block_key/源 location id`，容量上限 `mark_dedup_capacity`。查表与插入必须在同一临界区内完成，否则并发读线程会为同一 block 补出多份副本。集合满即停止接受新标记并计数，既不驱逐已有标记，也不为让出槽位而拖慢读路径。标记只在任务失败时由终结回调释放；成功则保留，避免热点 block 被反复补齐。`DoCleanup` 统一清空。

**目标预留与回收边界。** worker 按 `(instance_id, block_key)` 维护 `active_destinations_`，每个条目记录 `preparing` 计数与已回填的 `bound` id 集合。同一 block 的多个并发目标各自独立持有一份预留，注销时只释放自己那一份，归零才擦除条目；若每个 block 只存一个目标 id，绑定会被后来者覆盖，而任一 scope guard 先跑就会擦掉共享条目，回收路径随即把仍在 copy 的另一个目标判为孤儿。`CacheReclaimer`（两处）与 `CacheGarbageCollector`（一处）在把 `CLS_WRITING` 判为孤儿之前先查 `HasActiveTopUpDestination`。该机制与 4.6 中 Migration 的 active-task reservation 是两套独立通道：补齐不复用 Migration 的两层背压、活跃任务表与 Instance Group Copy 并发硬限制，任务也不携带 instance group。

**执行流程。** 一个 Location 的全部 spec 一起补齐，即使只有部分 spec 落在 draining 节点上：这样目标副本的 spec 集合与源一致，也不破坏选路策略只看 `location_specs().front().uri()` 的既有假设。

1. 在目标存储上分配 dst，得到 URI。分配部分失败时先扫完整个响应、收集全部成功项再判定，否则失败点之后的成功分配既不会被收集也不会被释放，而此时尚无元数据，按元数据扫描的 GC 也发现不了。
2. 先登记目标预留，再由 `BatchAddLocation` 把 dst 发布为 `CLS_WRITING`。登记必须先于发布，否则回收路径可能在预留生效前就看到该 `CLS_WRITING`。
3. `Copy` 搬运字节。
4. 提升前复核源身份：要求源 location id 与 `CLS_SERVING` 状态匹配，提交方携带 `create_time` 时一并比对，用于识别「原 location 已删除、随机 id 被新 location 复用」；未携带（值为 0）则只按 id 与状态复核。读路径返回的是 `SelectAndMergeValidLocations` 合成的聚合视图，其 id 形如 `<源 id>_merged` 并继承 winner 的 `create_time`，而 location id 取自不含下划线的字符集，故剥离后缀无歧义。复核不通过即按 source lost 丢弃目标而不提升，否则并发的 `RemoveCache`/`TrimCache` 会被复活。
5. 复核通过后由 `BatchCASLocationStatus` 提升到 `CLS_SERVING`。
6. 任一步失败：CAS 到 `CLS_DELETING`，删除 URI，再删除元数据。URI 未全部删除成功时保留 `CLS_DELETING` 元数据，让按元数据扫描的 GC 重新发现并重试；若此时删掉元数据，GA 将永久失去引用、任何清理路径都无法再发现它。状态未推进到 `CLS_DELETING` 时不删 URI，因为并发者可能已接管或删除该 location，而删除流水线会连带回收 URI。

**依赖方向。** 上述调用沿 manager → config（Registry / DataStorageManager）→ data_storage 与 meta 的既有链路进行，与 4.6 的 Migration Copy 一致，不新增模块或依赖边。

**已知边界。** 补齐产生的副本对 `RemoveInstance` 的实例排空不可见：该路径只选中排空时已存在的 Location，而在途目标尚未发布或刚刚发布。因此在会执行实例移除的环境中不应开启 `kvcm.top_up.enabled`。参数、默认值与取值范围见[配置指南](../configuration.md)。

---

## 5. 修改功能前的提示

修改某个模块前，先对照第 3 节的依赖关系图与第 4 节的运行时流程，确认它的上游（谁依赖它、会被它影响）和下游（它依赖谁、受谁约束），不要遗漏被依赖方带来的约束。尤其注意 3.2 的两条反向边、`CacheLocation` 的生命周期与状态流转约束，以及改动 `protocol` proto 时需遵循 [proto 修改指南](../develop/proto_modification_guide.md)。涉及元数据面行为时，同时检查 C++ `MetaClient`、Python `KvCacheManagerClient`/`manager_client` 与 Java `client_java` 的语义一致性；涉及 EventReport 时，先确认 reporter lifecycle、snapshot generation 与 Leader-only 约束。改动容量回收、后台 GC、实例移除或 `DoCleanup` 的清理顺序时，先对照 4.11 确认副本补齐的目标预留与去重标记：`CacheReclaimer` 与 `CacheGarbageCollector` 在把 `CLS_WRITING` 判为孤儿前会查询 `HasActiveTopUpDestination`，该判定点与去重标记的清空时机共同决定在途补齐目标的生命周期。
