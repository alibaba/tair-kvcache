# manager 模块设计决策与已知边界

本文件只记录 `src/master/manager/` 中仅凭读代码容易改错、改回已被否决方案或评审误判的反直觉取舍（`[DECISION]`）、刻意容忍的边界（`[ACCEPTED]`）与计划专票修复的问题（`[PLANNED]`）；常规功能设计见 `docs/design/`。全局索引与收录原则见 [docs/README.md](../../../docs/README.md#模块决策与已知边界)。

---

## `[DECISION]` WriteLocationManager 采用双层独立分片，已实测否决单层全片扫描与分组加锁

- **结论**：使用独立 `SessionShard`（默认 128）与 `LocationShard`（默认 512）分片保护写会话和 `location_id` 倒排索引，保持 `HasLocationId()` 严格 $O(1)$；按 `LocationShard` 分组批量加锁与单层全片扫描均已实测否决，勿在无新压测证据下重构为单层同片。
- **不变量**：`Put` 必须先递增 `LocationShard` 再写 `SessionShard`，移除顺序相反，保证 `HasLocationId` 零假阴性且两层锁永不嵌套；`ExpireSize()` 为无锁近似值，仅用于观测指标。
- **重评条件**：单机写入持续达到数百万至千万级 `location/s` 且火焰图确认 `Add/RemoveToLocationIndex` 缓存行争用进入 Top 热点时，优先按 `location_id` 路由前缀同片对齐方案演进。
- **详见**：[WriteLocationManager 锁分片设计与方案权衡](../../../docs/design/write_location_manager_sharding.md#4-备选架构方案对比与后续演进参考)

## `[ACCEPTED]` 残留 CLS_DELETING 清理仅放行幂等删除 URI，且不改写现有写会话/直接删除状态机

- **结论**：GC 重放残留 `CLS_DELETING` 须满足全部门控：同一 Location 所有 spec 归属同一 storage host、后端非只读降级、逐 URI 满足 `SupportsIdempotentDelete()`（非自适应后端还须逐 URI 满足 `SupportsOrdinaryDelete()`），并在重新准入且 `Sync(keys)` 成功后等待完整 `delay_before_delete_ms`，再执行物理删除与基于复核快照的 `CAD`，防止地址复用误删新数据或打断在途读者。
- **已知边界**：主动停机与真实失租仍共用写会话清理流程；`RemoveCache`/`RemoveInstance` 等直接删除仍走普通 `Delete`；`FinishWriteCache` 在极窄窗口内仍可能将 `CLS_DELETING` 改回 `CLS_SERVING`；代次检查无法撤销已发出的网络请求。
- **重评条件**：若出现明确故障或需为直接删除引入分配身份校验，再单独立项改造状态机，不在无关 PR 中顺手改动。
- **详见**：[后台扫描 GC 清理残留 CLS_DELETING](../../../docs/design/cache_gc_deleting_location_cleanup.md#已知边界)

## `[ACCEPTED]` Group LRU 按需初筛在慢实例耗尽采样超时时，本轮可能无法提交其他实例的删除

- **结论**：为避免全局冷序选取前全量读取候选 Location，Group LRU 改为收集全部采样并全局排序后按窗口（默认 256）分批初筛；单轮超时让出机制仅记录**初筛 `FilterLocIDImpl` 读取跨过截止时间**的实例（下一轮仍参与采样，仅在存在其他完整非空样本时排除出候选池），不覆盖采样阶段超时。
- **已知边界**：若某慢实例在采样阶段耗尽 `future_timeout_ms`（默认 60s），其余已完成采样的实例本轮不会提交删除；多实例高度交错时小窗口会增加分批读取次数。
- **重评条件**：实际运行中观测到采样超时持续拖慢回收进度时，单独提 PR 处理。
- **详见**：[Group LRU 按需资格检查](../../../docs/design/cache_reclaimer_group_lru_lazy_eligibility.md#51-收集超时与暂停停止)、[CacheReclaimer Group 级 LRU](../../../docs/design/cache_reclaimer_group_lru.md#11-已确认取舍与后续优化)

## `[ACCEPTED]` StartWriteCache 副本门槛采用无锁分步流程，不保证严格并发上限

- **结论**：过滤、分配与登记 Location 沿用无锁分步流程，不引入额外锁、原子名额预留或条件插入，也不主动删除超出门槛的副本。
- **已知边界**：并发请求同时读到副本不足时可能各自创建一份；已登记可见的 `WRITING` 仅降低重复分配概率，不消除并发读旧值竞争。
- **重评条件**：若需要严格并发副本上限保证，须单独设计，不能将其视为现有 `min_replica_count` 或按类型补写的既有契约。
- **详见**：[StartWriteCache 按存储类型补写副本](../../../docs/design/start_write_storage_replica.md#43-并发语义)

## `[ACCEPTED]` 长期静默空实例自动回收存在 Follower 探测、切主并发与双层残留边界

- **结论**：空实例静默超时仅基于 Leader 业务层访问与当前判空视图，注册表与统计 Hash 不做跨进程任期校验。
- **已知边界**：仅打到 Follower 的 `GetClusterInfo` 不刷新静默时间；排队中请求、写会话和排队清理任务不单独保活实例；切主窗口无法拦截旧主已发出的异步写/删；双层模式恢复时跳过的超大/多 Location 条目在内存判空时不可见，且 Redis 扫描跨主从切换/扩缩容可能漏 key。开放热备独立读服务前须对相关组关闭自动回收。
- **详见**：[长期静默空实例自动回收设计](../../../docs/design/idle_empty_instance_gc.md#62-known-issues)

## `[ACCEPTED]` KvMetaManager 删除优先保证立即 miss，未确认写入默认只清元数据

- **结论**：主动 `Remove` 先条件删除元数据并扣减 `SERVING` usage，等待 `delay_before_delete_ms` 后再尽力物理删除，避免物理删除故障阻塞主链路；写会话运行期超时（`ExpireSession`）在确认删除 `WRITING` 元数据后默认保留底层分配，仅当仍是原后端且 URI 显式满足 `SupportsExpiredWriteReclaim()` 时才触发结构化 `Delete`；启动恢复遇到 `WRITING`/`DELETING` 则始终只清元数据、不释放底层分配。
- **已知边界**：逻辑 usage 与物理占用可能短暂偏离；V1 不提供强一致容量 reservation、跨 key 原子可见或 payload checksum。
- **详见**：[KVMeta 通用对象存储](../../../docs/design/kv_meta_object_storage.md#9-失败语义与限制)

## `[PLANNED]` StartWriteCache / FinishWriteCache 在特定特性分支存在 O(N) 锁与配置重复查询

- **现状**：`FilterWriteCacheWithMinReplica` 在区分 `HF3FS`/`VCNS_HF3FS` 或结合 `excluded_storage_types` 过滤分层迁移 `tiered_target_per_key` 时逐 key 获取 `DataStorageManager::rw_lock_` 读锁；`GenWriteLocation` 按 `tiered_targets` 分组时未复用同函数内的 `type_by_storage` 缓存；`FinishWriteCache` 的 Mark 清标循环内逐 key 重复调用 `GetMigrationMarkClearPolicy` 查询 `InstanceGroup`。另 `genSelectLocationPolicy` 每次请求有 2 次固定 $O(1)$ `rw_lock_` 读锁。
- **计划方向**：在请求内按 storage name 缓存后端类型将 `rw_lock_` 读锁收口至 $O(\text{storage 数})$，并将 `GetMigrationMarkClearPolicy` 提到循环外；高 QPS 场景下可顺带合并 `genSelectLocationPolicy` 的两次后端快照查询。
- **详见**：[StartWriteCache 按存储类型补写副本](../../../docs/design/start_write_storage_replica.md#44-known-issue)、[分层存储设计](../../../docs/design/tiered_storage.md#54-known-issue)
