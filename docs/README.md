# 项目文档

### 设计文档

- [Checksum 元数据存储](design/checksum_metadata.md) - 接收调用方计算的 checksum，按 block/spec 持久化与查询，支持 v6d 自有 CRC
- [模块架构与关联关系](design/module_architecture.md) - 各模块职责、依赖方向、控制流与数据流，附 Mermaid 图
- [基本概念](design/basic_concepts.md) - Storage、Instance Group、Instance、Block、CacheLocation 等核心概念
- [HTTP/gRPC 业务线程池设计](design/service_request_dispatch.md) - 仅 Meta 入池，Admin/健康检查保留；含 gRPC 异步适配、配置与停机设计
- [分层存储设计](design/tiered_storage.md) - 多层缓存读写、Copy / Mark 迁移、回收协同，以及完整配置与 Admin 操作示例
- [StartWriteCache 按存储类型补写副本](design/start_write_storage_replica.md) - 请求级副本目标、与 min-replica/Mark 的关系、实现范围及验证记录
- [Client SDK I/O 契约](design/client_sdk_io_contract.md) - deadline 语义、buffer 生命周期、各后端取消能力矩阵
- [ReportEvent 增量上报与权威快照设计](design/report_event_snapshot_uri_version.md) - 增量/快照协同、提交屏障、故障恢复、性能取舍与 Subscriber 集成
- [ReportEvent / GetHostCacheState 小 block 性能记录](design/report_event_performance.md) - local/Redis 指标解释、锁与可见性语义、有界并发、容量基准及后续优化边界
- [高可用与选主机制](design/ha_leader_elector.md) - HA 架构、LeaderElector 状态机、CoordinationBackend、Leader 发现
- [KVCM 环境变量启动与自动初始化](design/kvcm_env_startup_bootstrap.md) - 环境变量配置、Storage/Instance Group 映射及参数变化后的更新行为
- [CacheReclaimer 异步删除与过度逐出优化](design/cache_reclaimer_async_delete.md) - 异步删除生命周期、in-flight credit、反压与无进展退避
- [自适应回收与反压退避设计](design/free_busy_backpressure.md) - 水位驱逐、主动 GC 和 TrimCache 按存储后端上报的基准负载能力共享额度，遇到后端繁忙拒收时收紧准入并退避重试
- [KVCM × PACE CopyGA 异步化设计](design/async_copyga.md) - 缓存异步迁移的执行流程、并发与容量控制、数据一致性及异常处理
- [后台扫描 GC](design/cache_garbage_collector.md) - 基于 authoritative cursor 的后台全量巡检；V1 清理长期 orphan WRITING 和普通 SERVING storage-missing，并提供无副作用读取、精确值条件 CAS 与 HA 生命周期
- [长期静默空实例自动回收设计](design/idle_empty_instance_gc.md) - 组级超时、推理引擎保活、单进程和 Redis 主备条件删除
- [后台扫描 GC 清理残留 CLS_DELETING](design/cache_gc_deleting_location_cleanup.md) - 基于存储幂等释放能力、分片在途表与完整读者宽限期等待，在后台 GC 中安全回收残留 DELETING Location
- [CacheReclaimer 跨 Instance 公平逐出](design/cache_reclaimer_instance_fairness.md) - 按 Instance 用量分配采样与逐出预算，并与异步 credit 协同
- [CacheReclaimer 按用量逐出的跨轮轮转](design/cache_reclaimer_cross_round_rotation.md) - 保留比例预算和水位停止保护，避免有预算的小 Instance 长期轮不到
- [CacheReclaimer Group 级 LRU](design/cache_reclaimer_group_lru.md) - 跨 Instance 统一比较采样候选，默认 Group LRU，也可按配置选择容量比例或固定预算策略
- [Group LRU 按需资格检查](design/cache_reclaimer_group_lru_lazy_eligibility.md) - 按全局冷序分批检查 Location，选满即停，说明删除预算、超时轮转与指标口径
- [EventReport 主动回收纳入后台扫描 GC](design/event_report_background_gc.md) - 由 EventReportBackend 提供状态驱动的批量判定，复用统一 GC round 回收 stale snapshot 与 down host metadata
- [Recover 期间允许 EventReport GC 清理](design/event_report_gc_during_recover.md) - 复用删除标记保护整 key 回收与在线重建，逐 key 处理恢复期清理边界
- [Meta 内存主存储与 Redis 异步备份](design/meta_memory_primary_async_backup.md) - Recover 保持持久化优先，Running 切换内存优先异步备份并复用原锁外 Sync
- [元数据异步复制](design/metadata_replication.md) - 变更捕获、复制窗口、备机内存与本地持久化
- [元数据故障切换与恢复](design/metadata_failover_recovery.md) - 选主、热接管、本机与新机恢复、故障处理
- [元数据内存紧凑化设计与实现](design/meta_location_item_memory_compaction.md) - Location、spec name、item 与分段锁的实现及容量验收边界
- [WriteLocationManager 锁分片设计与方案权衡](design/write_location_manager_sharding.md) - 双层分片并发不变量、端到端与微基准性能数据，以及同片扫描与 `location_id` 路由前缀方案对比
- [KVMeta 通用对象存储](design/kv_meta_object_storage.md) - 面向 EPD embedding 的变长 exact-key 元数据、事务、主链路隔离与 RTP 接入

### 开发文档
- [仓库多组件架构重构与开发者迁移指南](develop/repository_restructure.md)（[English](develop/repository_restructure_en.md)） - `src/` 多组件布局、依赖与扩展机制升级、兼容性及新旧构建命令对照
- [开发指南](develop/README.md) - 开发者入门指南和开发环境配置
- [Group LRU 持续流量验证](../integration_test/reclaimer/group_lru_validation.md) - 多 Instance 持续写入、停止访问后的清零、采样比例对照、结果口径与复现方法
- [Commit 要求](develop/commit_requirements.md) - 提交前检查和 commit message 格式约定
- [Pull Request 协作指南](develop/pull_request_guidelines.md) - PR 的可评审性、协作表达、标题和双语正文约定
- [性能指南](develop/performance_guidelines.md) - 主读写链路与回收链路的热路径范围、性能要求、设计建议与常见经验提示
- [构建版本信息](develop/version_stamping.md) - Version Stamping 机制原理与使用方式
- [存储节点替换期间的复制诊断](develop/replication_audit.md)（[English](develop/replication_audit_en.md)） - 排空期复制与查询诊断记录：开关与实例过滤、事件类型、关联排查步骤
- [API 文档](api/) - API 接口说明和使用示例
- [ReportEvent 与查询接口行为](api/report_event.md) - 面向调用方的事件上报、全量对账、查询、错误处理和测试覆盖清单
- [KVMeta 通用对象 API](api/kv_meta_service.md) - embedding 等变长对象的独立 gRPC 接口契约

### 部署文档
- [镜像文档](../open_source/docker/README.md) - Docker镜像构建和使用说明
- [部署指南](deploy/README.md) - 部署说明
- [配置指南](configuration.md) - 详细的项目配置说明和参数解释

### 模块决策与已知问题

记录各模块中不易直接从代码看出的设计约束、已知且暂不修复的限制，以及计划后续修复的已知问题，供开发与评审参考。本表只作为目录索引，具体内容以对应目录的 `DECISIONS.md` 为准。

| 模块 | 文档 | 涵盖主题 |
|---|---|---|
| `manager` | [src/master/manager/DECISIONS.md](../src/master/manager/DECISIONS.md) | `WriteLocationManager` 分片方案、残留 `DELETING` 清理、Group LRU、写路径、空实例回收、`KvMetaManager` 删除行为 |
| `meta` | [src/master/meta/DECISIONS.md](../src/master/meta/DECISIONS.md) | `memory_primary` 阶段行为与 `Sync`/空壳 hash/异步计数、元数据内存紧凑化锁顺序与暂不实施项 |
| `data_storage` | [src/master/data_storage/DECISIONS.md](../src/master/data_storage/DECISIONS.md) | 唯一分配路径与 `.retired` 清理、自动配额现状、`EventReportBackend` 可见性与热路径开销 |

编写与维护要求：
- **哪些内容需要写入**（仅满足以下条件之一时新增）：
  1. `[DECISION]` **关键设计约束**：仅凭读代码容易误改的约束，如隐蔽的锁顺序、重要不变量，或经过验证并已否决的替代方案。
  2. `[ACCEPTED]` **已知且暂不修复的限制**：当前决定接受的限制、弱一致性窗口或方案取舍，避免在无关 PR 中被误判为新缺陷或被意外改动。
  3. `[PLANNED]` **计划后续修复的已知问题**：已确认需要修复、但留待后续单独 PR 处理的问题；修复合入后应及时删除对应条目。
- **哪些内容不要写入**：常规功能设计与架构说明（应放在 `docs/design/*.md`）、通过阅读代码或接口注释即可看清的设计、已在 [AGENTS.md](../AGENTS.md#约束) 说明的系统级约束、通用工程规范以及变更流水记录。
- **篇幅与维护**：每条保持简明（约 3–5 行），只写结论、前提或限制，以及后续需要重新评估的条件，详细背景链回 `docs/design/*.md`。维护模块或新增条目时，同步删除已修复、已失效，或已由单元测试、代码检查或构建规则直接保证的旧条目。
- **归属与拆分**：跨模块条目记录在主要负责模块的 `DECISIONS.md` 中，其他相关模块最多保留一行链接。不限于顶层模块，单个文件变长后可按子目录继续拆分（如 `<module>/<subdir>/DECISIONS.md`），并在上表补充索引；在已有文件中增删条目无需修改本表。只记录与本仓库代码直接相关的内容，不包含特定环境、私有部署或外部扩展实现细节。

### 模块文档
- [优化器文档](optimizer.md) - 缓存优化策略和算法说明
- Prometheus Metrics
  - [English](prometheus-en_US.md) - Prometheus metrics endpoint documentation
  - [中文](prometheus-zh_CN.md) - Prometheus 指标端点文档
- Crash Stack Trace
  - [English](crash-handler-en_US.md) - Crash signal handler & offline stack decoder
  - [中文](crash-handler-zh_CN.md) - 崩溃堆栈打印与离线解析


---

更多文档将会陆续迁移到本repo。
