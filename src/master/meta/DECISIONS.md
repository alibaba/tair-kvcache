# meta 模块设计决策与已知边界

本文件只记录 `src/master/meta/` 中仅凭读代码容易改错、改回已被否决方案或评审误判的反直觉取舍（`[DECISION]`）、刻意容忍的边界（`[ACCEPTED]`）与计划专票修复的问题（`[PLANNED]`）；常规功能设计见 `docs/design/`，系统级主备复制硬约束见 [AGENTS.md](../../../AGENTS.md#约束)。全局索引与收录原则见 [docs/README.md](../../../docs/README.md#模块决策与已知边界)。

---

## `[DECISION]` memory_primary 不做容量不足自动回退，Recover 阶段禁止切为 local-first

- **结论**：`memory_primary`（支持 `cached + local` 搭配 `async_redis` 或 `rocksdb`）在 `Recover` 阶段保持持久层优先写（`persistent-first`），进入 `Running` 后普通写才切为 `local-first` 非等待异步备份；物理删除与回滚始终保留 shard lock 外的真实 `Sync`。其中 `async_redis` 启动仍依赖 Redis Open 与辅助计数恢复。
- **禁止改写**：local 容量须按全量索引配置（`strict_capacity_limit=true`、`no_evict_on_insert=true`），不要将其改造成容量不足时自动切回持久层优先的降级模式，也不建设在线自动全量校准或 WAL；普通写成功仅代表 local 已提交，故障重启允许恢复较旧持久状态。
- **详见**：[Meta 内存主存储与 Redis 异步备份](../../../docs/design/meta_memory_primary_async_backup.md#1-结论与适用边界)、[Local 与 RocksDB 组合后端](../../../docs/design/local_rocksdb_metadata.md)、[重启与备份校准](../../../docs/design/meta_memory_primary_async_backup.md#93-重启与备份校准)

## `[DECISION]` 元数据内存紧凑化的锁序不变量、计费口径与暂不实施项

- **锁序不变量**：`MetaLocalBackend` 的维护回调可能先持有 LRU shard 锁再获取 `ItemMutex(key)`，因此普通路径必须**先释放 item 锁**，再调用可能获取 LRU 锁的 `AdjustCharge`/`Release`/`Erase`；另 `LocationSpec` 通过别名 `shared_ptr` 引用 `InstanceInfo` 中的名称，发布后不可原位修改 `InstanceInfo`。
- **计费口径**：`EstimateMemUsage()`/`GetMemUsage()` 返回用于严格容量准入的 LRU charge，不等价于物理 RSS 或 cgroup 内存，不可直接用对象 `sizeof` 差额替代容量验收。
- **暂不实施项**：URI 压缩、`LocationSpec` 去虚表、单 spec 内联和定长 key 专用 LRU 会改动现有 API、JSON 模板或缓存并发模型，须在明确负载与分配证据支撑后单独设计。
- **详见**：[元数据内存紧凑化设计与实现](../../../docs/design/meta_location_item_memory_compaction.md#已实现的表示与同步)

## `[ACCEPTED]` memory_primary 的 Sync(keys) 是队列屏障，且全新 key 回滚可能留下空壳 hash

- **结论**：`Sync(keys)` 只等待屏障前已入队的异步操作完成处理，无法逐笔确认 Redis 写入，也不覆盖入队前已单独失败的写操作；首次建 key 时持久层同时写入 `prev_block_key` 与 location，若随后 local 写入失败，强删仅对 location field 执行 `HDEL`，`MaybeReclaimEmptyKeys` 不回收返回 `EC_NOENT` 的 key，可能在 Redis 留下仅含 `prev_block_key`、无 location 的空壳 hash（不占用数据面 URI）。
- **重评条件**：若空壳 hash 造成显著 Redis 内存膨胀，或需要强于队列屏障的持久化确认语义，再单独治理。
- **详见**：[Meta 内存主存储与 Redis 异步备份](../../../docs/design/meta_memory_primary_async_backup.md#83-新增-location-失败后的回滚与-uri-释放)、[后台扫描 GC 清理残留 CLS_DELETING](../../../docs/design/cache_gc_deleting_location_cleanup.md#已知边界)

## `[ACCEPTED]` memory_primary 辅助元数据计数采用有界异步备份，非跨队列一致性快照

- **结论**：为避免 `PersistMetaData` 在容量选择等热路径同步阻塞 Redis，辅助计数按真实 `metadata_key` 复用现有异步 consumer 有界入队；丢备份会导致普通数据与计数之间出现近似偏差，重启后可能影响配额与回收决策。
- **重评条件**：需要精确基线时通过受控停写校准恢复，不在热路径引入跨队列事务协议。
- **详见**：[Meta 内存主存储与 Redis 异步备份](../../../docs/design/meta_memory_primary_async_backup.md#91-辅助元数据仍从-redis-恢复)
