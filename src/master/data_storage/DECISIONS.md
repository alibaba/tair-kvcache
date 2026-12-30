# data_storage 模块设计决策与已知边界

本文件只记录 `src/master/data_storage/` 中仅凭读代码容易改错、改回已被否决方案或评审误判的反直觉取舍（`[DECISION]`）、刻意容忍的边界（`[ACCEPTED]`）与计划专票修复的问题（`[PLANNED]`）；常规接口契约见 `data_storage_backend.h` 与 `docs/design/`。全局索引与准入原则见 [docs/README.md](../../../docs/README.md#模块决策与已知边界)。

---

## `[DECISION]` 内置文件与对象后端每次分配必须生成唯一物理路径/Key，多块文件通过 .retired 追踪回收

- **结论**：`HF3FS`、`NFS`（`AllocateStorageFiles`/`RetireStorageFiles`）与 `Mooncake`（`MakeObjectKey`）每次分配附加唯一物理文件名/对象 key，防止延迟删除或并发补写复用旧物理地址导致误删新数据；`HF3FS`/`NFS` 多块共享同一文件时在同目录写 `.retired` 标记，全部块回收后再删数据文件。
- **禁止改写与边界**：切勿为了“去重”或“路径可读”将分配命名改回仅按逻辑 `block_key` 确定性生成；对 `HF3FS`/`NFS`，若共享挂载不支持文件锁、按偏移读写与数据同步，或客户端可能在部分块回收后才创建文件，应配置 `key_count_per_file=1`，且缺少分配标识的旧文件路径会被 `RetireStorageFiles` 跳过、需另行清理（`Mooncake` 普通 `Delete` 仍直接按 URI `key` 删除，不要求新后缀）。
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
