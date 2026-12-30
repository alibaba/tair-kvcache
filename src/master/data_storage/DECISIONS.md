# data_storage 模块设计决策与已知边界

本文件沉淀 `src/master/data_storage/` 的关键设计选择（`[DECISION]`）、刻意容忍的边界（`[ACCEPTED]`）及计划专票修复的问题（`[PLANNED]`）。全局索引与维护约定见 [docs/README.md](../../../docs/README.md#模块决策与已知边界)。

---

## `[DECISION]` 高级存储能力统一采用显式 opt-in 契约，默认保守失败封闭

- **结论**：`DataStorageBackend` 对自动配额（`SupportsStorageCapacity`）、自适应回收（`SupportsAdaptiveReclaim`/`GetReclaimCapacity`）、幂等删除（`SupportsIdempotentDelete`）、异步 Copy（`SupportsAsyncCopy`）与只读降级（`InReadOnlyMode`）均默认返回 `false`，由具体后端按需显式声明，避免调用方对不支持这些语义的后端误做危险假设。
- **不变量**：`MightExist()`、`GetStorageCapacity()`、`GetReclaimCapacity()` 均为低延迟只读缓存观测接口，禁止在调用线程执行阻塞网络/磁盘 I/O 或在异步回调中持有入参视图；无法保证低延迟时 `MightExist()` 保守返回 `true`（防误删），而排空截止时间查询在不确定时保守返回 `0`（防误触发迁移）。
- **详见**：[data_storage_backend.h](data_storage_backend.h)

## `[DECISION]` 内置文件与对象后端每次分配生成唯一物理路径/Key，多块文件通过 .retired 追踪回收

- **结论**：`HF3FS`、`NFS`（`AllocateStorageFiles`/`RetireStorageFiles`）与 `Mooncake`（`MakeObjectKey`）在每次分配时生成唯一物理文件名/对象 key，避免延迟删除或并发补写复用旧物理地址导致误删新数据；多块共享同一文件时在同目录写 `.retired` 标记，全部块回收后再删数据文件。
- **边界**：切勿将分配命名改回仅按逻辑 `block_key` 确定性生成；若共享挂载不支持文件锁、按偏移读写与数据同步，或客户端可能在部分块回收后才创建文件，应配置 `key_count_per_file=1`；旧版缺少分配标识的 URI 仍可读取但需另行清理。
- **详见**：[file_allocation.h](file_allocation.h)、[mooncake_backend.cc](mooncake_backend.cc)、[元数据异步复制](../../../docs/design/metadata_replication.md#4-异常处理)

## `[ACCEPTED]` EventReportBackend 优先保证缓存可用性，不提供原子 snapshot 视图或 version 持久化

- **结论**：以内存中的 reporter 存活状态与 snapshot generation 控制可见性，支持不依赖首次 snapshot 的实时增量上报；不提供 version 持久化、重启扫描恢复、跨 reporter 原子快照、snapshot 分页或 exactly-once 事件投递。
- **已知边界**：snapshot 写入期间可能同时查到新旧 generation，失败 snapshot 的部分写入或 mixed-generation location 可能产生缓存 false positive（数据面读取失败须按 miss 处理）；仅做实时增量、永不做 snapshot 的 reporter 可能导致未触碰旧元数据长期残留。
- **详见**：[ReportEvent 增量上报与权威快照设计](../../../docs/design/report_event_snapshot_uri_version.md#13-接受的取舍)

## `[PLANNED]` 开源内置存储后端目前仅支持固定配额，尚不支持自动配额发现

- **现状**：开源构建中包含的存储后端当前均仅支持固定配额，尚未实现自动配额采样（原记录于本目录 `KNOWN_ISSUE.md`）。
- **计划方向**：按后端逐步补齐自动配额支持；接入后端需覆写 `SupportsStorageCapacity()` 并通过 `GetStorageCapacity()` 无阻塞返回缓存的容量采样（首次成功前返回 unknown 而非 `0`）。
- **详见**：[data_storage_backend.h](data_storage_backend.h)

## `[PLANNED]` EventReportBackend 存在热路径 std::random_device 依赖与百级节点短查询快照开销

- **现状**：snapshot token/version 生成依赖 `std::random_device`（部分平台可能阻塞或延迟抖动）；`GetQueryVisibilitySnapshot` 在 `nodes_mutex_` 读锁下遍历当前实例全部在线 reporter 并逐个加锁拷贝 `mediums`，且稳态 `OnHeartbeat` 仍持 `nodes_mutex_` 写锁，在百级在线节点 × 极短高频查询下存在固定 $O(N)$ 扫描与锁争用边界。
- **计划方向**：确认不要求密码学随机后改为低锁/无锁单调序列与随机前缀组合；高 QPS 短查询压测暴露瓶颈时引入不拷贝 `mediums` 的轻量快照重载或 COW/RCU 不可变可见性快照。
- **详见**：[ReportEvent follow-up 状态与 TODO](../../../docs/design/report_event_followup_todo.md#仍未完成)
