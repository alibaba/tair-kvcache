# 性能指南

本文档整理 KVCacheManager 主读写链路和异步回收链路的性能要求、设计建议与常见经验提示，供开发和评审参考。

---

## 1. 适用范围

以下文件/模块属于高频热路径，改动时请参考本文档：

| 链路 | 关键文件（`kv_cache_manager/`） |
|---|---|
| 接入与调度 | `service/grpc_service/meta_service_grpc.*`、`service/http_service/meta_service_http.*`、`service/meta_service_impl.*`、`service/service_request_executor.*` |
| 主读写编排 | `manager/cache_manager.*`、`manager/meta_searcher.*`、`manager/write_location_manager.*`、`manager/cache_location_view.*` |
| 异步回收与驱逐 | `manager/cache_reclaimer.*`、`manager/cache_reclaimer_group_lru.cc`、`manager/delete_admission.*`、`manager/reclaim_delete_task.cc`、`manager/schedule_plan_executor.*` |
| 元数据索引与存储 | `meta/meta_indexer.*`、`meta/meta_local_backend.*`、`meta/cache_location.*`、`meta/spec_storage/location_spec_storage.*` |
| 存储调度与公共热点 | `data_storage/data_storage_manager.*`、`common/standard_uri.*`、`common/client_pool.h`、`common/logger.*`、`metrics/metrics_collector.*` |

> 本指南主要面向上述热路径；`AdminService`、`DebugService`、启动初始化、配置解析、离线工具及测试代码等非热路径不适用。

---

## 2. 强制要求

以下三条在热路径改动中原则上必须遵守（如有特殊原因需要例外，请在 PR 中说明）：

### 要求 1：避免与 block / location / spec 数量线性相关的全局锁竞争

- 在热路径的逐 key / 逐 location / 逐 spec 循环内，不要反复获取全局唯一锁（包括 `std::mutex` 和 `std::shared_mutex`——高频 `shared_lock` 在多核下同样会引起缓存行颠簸），也不要对单个共享 `std::atomic`（如全局指标计数）做逐元素高频写入。
- 优先使用分片锁、只读快照，或先在锁外准备好分组数据再按批/按分片加锁，减少锁的获取次数与持有时间。
- 历史参考：`#515`（gRPC 每 poller 独立 CQ）、`#518`（`WriteLocationManager` 锁分片）、`#522`（降低高频 Counter 争抢）、`#530`（`DeleteAdmission` 批量加锁）、`#537`（限制本地批锁宽度并复用 thread-local 指标）。

### 要求 2：热路径外部 / 后端 I/O 必须批量合并

- 在读写过滤或回收热路径上，对存储后端（`Exist` / `Create` / `Delete`）或元数据后端的访问，必须先按 storage host / shard 分组合并后批量下发，禁止逐 block / 逐 location 串行往返调用。
- 历史参考：`#493`、`#520`（普通存储 `Exist` 批量合并）。

### 要求 3：热路径队列、连接池与 in-flight 上限必须有规模估算依据

- 新增或修改热路径线程池队列长度、连接池上限、异步准入 in-flight 限额时，应结合并发规模与请求特征做大致估算（如最大并发 worker 数 × 单请求扇出，或目标吞吐 × 处理延迟），并在代码注释中说明推导依据和相关维度，避免直接填写过小常数导致量级错配。
- 历史参考：`#530`（移除 24,576 默认 `cluster_locations` 上限，统一收敛到 `pending_location_limit_per_group_type` 默认 300,000）。

---

## 3. 设计建议

以下做法在热路径上收益明显，建议优先采用；如需在性能与实现复杂度之间权衡，可按场景灵活选择。

### 建议 1：正常执行路径尽量避免逐元素 JSON 序列化和完整 URI 解析

- 在热路径的常规逻辑中（如等值比较、提取 host/size/单个参数、阶段间数据传递），优先直接使用结构化对象（如 `CacheLocationConstPtr`、`CacheLocation::Equals`）和零分配访问接口（`StandardUri::ExtractHostName`、`StandardUri::ExtractValidParamAs`、`LocationSpecStorage` 专用访问器），减少无谓的 `ToJsonString()` 与完整 `StandardUri` 构造。
- 错误/告警日志或调试输出需要序列化完整信息时可正常使用，但注意仅在确实触发日志输出时再构造字符串，避免正常路径白做序列化。
- 历史参考：`#494` / `#501` / `#520` / `#536`（零分配 URI 字段提取）、`#530`（移除热路径 `ToJsonString()` 比较）。

### 建议 2：尽量减少同一链路的重复查 Meta 与全量计算后再截断

- 上游阶段已经读出的只读元数据（如 `CacheLocation`）能顺带传给下游复用时优先复用；采样与资格检查能先按轻量排序键（如访问时间）挑最冷批次并凑够配额即早停时，优先按需早停。
- 若因状态新鲜度要求、或避免引入复杂缓存耦合而选择重查，可在评估开销可接受后采用。
- 历史参考：`#526`（Group LRU 按需资格检查）、`#532`（单遍有界 Top-K 堆采样）、`#539`（`Collect → Submit` 复用 `LocationMap`）、`#549`（恢复期降采样比与 `RANDOMKEY` 批量早停）。

---

## 4. 常见坑与经验提示

以下记录本仓曾踩过的真实性能陷阱，供遇到同类场景时参考：

- **无需有序遍历的高频点查索引优先用哈希表而非 `std::set` / `std::map`**：仅用于存在性判断或点查、且在数万规模下高频增删的索引，若不需要范围查询或有序遍历，使用哈希表通常能显著降低节点分配与查找开销（参考 `#545`）。
- **持久 `std::unordered_map` 慎用每批无条件 `reserve(size() + batch)`**：libstdc++ 中 `reserve()` 通过 `rehash()` 实现，当目标桶数小于当前桶数时会主动缩桶；稳态水位在质数桶边界附近波动时可能触发每批反复全表重哈希（参考 `#551`）。

---

## 5. PR 说明与防退化测试

- **PR 说明**：当热路径改动可能影响吞吐、延迟或内存开销，或因实现取舍偏离本文档要求时，在 PR 描述中说明原因与评估结论。
- **防退化测试**：为热路径优化补充单元测试时，优先验证确定性的行为、调用次数或结构不变量（如批量调用次数、早停上界、稳态不缩桶），避免编写依赖机器速度的墙钟耗时断言。
