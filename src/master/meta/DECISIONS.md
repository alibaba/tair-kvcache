# meta 模块设计决策与已知边界

本文件沉淀 `src/master/meta/` 的关键设计选择（`[DECISION]`）、刻意容忍的边界（`[ACCEPTED]`）及计划专票修复的问题（`[PLANNED]`）。全局索引与维护约定见 [docs/README.md](../../../docs/README.md#模块决策与已知边界)。

---

## `[DECISION]` memory_primary 仅在 Running 阶段切为 local-first 非阻塞备份，Recover 维持 persistent-first

- **结论**：`MetaStorageBackendConfig.memory_primary`（仅支持 `cached + local + async_redis`）在启动与 `Recover` 阶段维持 Redis Open、辅助计数恢复与 `persistent-first` 阻塞写，避免将未回填完成的空内存当作完整索引；进入 `Running` 后普通写才切为 `local-first` + 非等待异步备份（队列满直接丢弃备份、不回退 local），物理删除与回滚继续保留 shard lock 外的真实 `Sync`。
- **不变量**：local 容量必须按全量索引配置（`strict_capacity_limit=true`、`no_evict_on_insert=true`），不设计成容量不足时自动回退 Redis-first 的降级模式；普通写成功仅代表 local 已提交，故障重启允许恢复较旧 Redis 状态，不建设在线自动全量校准或 WAL。
- **详见**：[Meta 内存主存储与 Redis 异步备份](../../../docs/design/meta_memory_primary_async_backup.md#1-结论与适用边界)、[重启与备份校准](../../../docs/design/meta_memory_primary_async_backup.md#93-重启与备份校准)

## `[DECISION]` 元数据主备复制采用按通道异步复制，备机内存进度与本地磁盘备份解耦

- **结论**：主节点普通写不等待备机；`MetadataEncodingPipeline` 锁外单次编码供复制窗口与本地 RocksDB 共享；备机 `MetadataReplicaStore` 先应用 Local 推进内存进度 `M`，再非阻塞提交本地 RocksDB（磁盘队列满或 I/O 失败不阻塞健康内存复制与热接管）。
- **不变量**：主备通道数（`async_queue_count`）须一致，跨通道无原子提交保证；磁盘进度 `D` 出现缺项后不再推进且不能标识精确持久化快照，`Q` 仅表示恢复收件箱临时接收；热备只读白名单仅限 `GetCacheLocation`、`GetCacheLocationLen`、`GetCacheLocationsByBackend`、`GetCacheMeta`，不更新 LRU、不触发清理且跳过 EventReport 地址。
- **边界**：异步故障切换可能丢失主机已应答但未复制的写，恢复完成不保证找回全部已确认写入；Redis 协调模式前提是协调服务自身不发生已确认续租回退。
- **详见**：[元数据异步复制](../../../docs/design/metadata_replication.md#1-数据路径)、[元数据故障切换与恢复](../../../docs/design/metadata_failover_recovery.md#1-选主与请求准入)

## `[DECISION]` 元数据内存紧凑化采用共享不可变句柄、按需冷扩展与 backend 级分段锁

- **结论**：`CacheLocation` ID 与 `LocationSpec` name 统一为 `shared_ptr<const string>`（在线复用配置/事件句柄，Redis 读通过上限 65536 的弱引用 interner 共享）；`MetaMemCacheItem` 内联单 location 与规范 `prev_key`，多 location 或非内联属性按需分配 `LocalItemExtra`；`MetaLocalBackend` 以 `2^num_item_mutex_shard_bits` 把 backend 级 `shared_mutex`（默认 16 位 / 65536 把）替代逐 item 锁。
- **不变量与锁序**：维护回调可能先持有 LRU shard 锁再获取 `ItemMutex(key)`，因此普通路径必须**先释放 item 锁**，再调用可能获取 LRU 锁的 `AdjustCharge`/`Release`/`Erase`；`InstanceInfo` 发布后不可原位修改（被别名 `shared_ptr` 持有）；`EstimateMemUsage()`/`GetMemUsage()` 返回用于严格容量准入的 LRU charge，不等价于物理 RSS 或 cgroup 内存。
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
