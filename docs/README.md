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

### 模块决策与已知边界

面向研发与评审，记录各模块紧贴代码的**高信号边界与暗坑**，避免后续改动误改、重造已被否决的方案，或在评审时误报。本表只做目录级路由索引，具体条目以对应目录的 `DECISIONS.md` 为唯一来源。

| 模块 | 文档 | 涵盖主题 |
|---|---|---|
| `manager` | [src/master/manager/DECISIONS.md](../src/master/manager/DECISIONS.md) | `WriteLocationManager` 分片取舍、残留 `DELETING`/Group LRU/写路径/空实例回收/`KvMetaManager` 已知边界 |
| `meta` | [src/master/meta/DECISIONS.md](../src/master/meta/DECISIONS.md) | `memory_primary` 边界与 `Sync`/空壳 hash/异步计数取舍、内存紧凑化锁序与暂不实施项 |
| `data_storage` | [src/master/data_storage/DECISIONS.md](../src/master/data_storage/DECISIONS.md) | 唯一分配路径与 `.retired` 约束、自动配额现状、`EventReportBackend` 可见性与热路径边界 |

准入原则与维护约定：
- **何时新增（满足以下任一条件才写，宁缺毋滥）**：
  1. **防误改/防返工（`[DECISION]`，极克制）**：涉及反直觉不变量、隐蔽锁序，或已实测否决了“看起来更优雅”的替代方案——不写下来仅凭读代码很容易改错或改回旧方案。
  2. **防误报/防顺手乱修（`[ACCEPTED]`）**：本次变更明确留下了刻意容忍的边界、弱一致窗口或暂不处理的取舍——不写下来容易在评审中被当成新 Bug，或在无关 PR 中被防御性改写。
  3. **专票债务边界（`[PLANNED]`）**：已确认要修、但明确留给后续专项 PR 处理的已知问题——避免无关 PR 顺手夹带，修复合入后立即删除。
- **不应写入**：普通功能方案介绍与架构摘要（归属 `docs/design/*.md`）、读代码或接口注释即可看清的常规设计、已在 [AGENTS.md](../AGENTS.md#约束) 声明的系统级约束、通用工程实践及历史变更流水。
- **写法与清理**：每条控制在 3–5 行（只写结论、关键前提/边界与重评或删除条件，完整背景链回 `docs/design/*.md`）；每次维护该模块或新增条目时，顺手清理已修复、前提已变或已由代码/单测/构建硬约束兜住的旧条目。
- **归属与拆分**：跨模块条目只落主责模块，关联模块最多一行链接；不限于顶层模块，单个 `DECISIONS.md` 随演进变长时可按子目录继续拆分（如 `<module>/<subdir>/DECISIONS.md`）以保持单文件精简；新目录首次创建 `DECISIONS.md` 时在本表补一行，已有文件增删条目无需改本表；仅记录与本仓库代码直接相关的内容，不包含特定环境、私有部署或外部扩展实现细节。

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
