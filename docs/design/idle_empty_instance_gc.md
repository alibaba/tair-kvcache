# 长期静默空实例自动回收设计

Instance Group 可以设置静默超时。只有 **Leader 业务层在完整静默窗口内没有记录到对应 `instance_id` 的访问、[判空范围](#41-判空范围)内没有 block key、没有活跃迁移和外部 Searcher / Indexer 引用** 时，才会回收实例。Leader 处理的有效心跳和带实例 ID 的 `GetClusterInfo` 都会刷新活跃度。静默回收默认关闭（`0`），按组设置正数超时后启用。

支持单进程内存协调和共享 Redis 注册表的 Redis 主备。策略按组设置，按实例独立计时，仅用于普通 block 缓存实例。

`RegistryManager` 持久化实例注册信息，`MetaIndexer` 管理该实例的 block key，`CacheManager` 编排回收。现有 `CacheGarbageCollector` 按 key 和 Location 清理失效元数据，Admin `RemoveInstance` 会主动 Trim 实例内的缓存。自动回收使用条件删除入口，确认空后复用实例退役和注册表收尾。 [模块架构](module_architecture.md) · [后台扫描 GC](cache_garbage_collector.md) · [手工删除实现](../../kv_cache_manager/manager/cache_manager.cc)

## 1. 空闲时的实例流量

以下是各推理引擎接入 KVCM 后的行为。表中的空闲指实例已注册、没有推理请求，且已有的缓存读写已排空。Leader 在业务层处理 Meta 请求时刷新对应 `instance_id` 的活跃时间。一个部署注册多个 ID 时，各 ID 独立计时。

| KVCM 接入方式 | 注册时机 | 空闲时的请求 |
| --- | --- | --- |
| RTP-LLM publisher | 直连接入时，先用带实例 ID 的 `GetClusterInfo` 发现 Leader，再注册实例和节点。 | publisher 就绪后默认每秒通过 `ReportEvent` 发送带实例 ID 的 `EVENT_HEARTBEAT`。重新发现 Leader 时还会发送 `GetClusterInfo`。 [ReportEvent 实现](../../kv_cache_manager/manager/cache_manager.cc) |
| vLLM `TairKvCacheConnector` | scheduler 和 worker 初始化时注册。 | 查询和写会话由推理或保存任务触发。默认没有周期心跳或 Leader 探测。 [vLLM connector](../../kv_cache_manager/py_connector/vllm/v1_connector.py) |
| SGLang `HiCacheKVCM` | 第一次存储操作时注册。 | 预取和写回线程按队列处理任务。默认没有周期心跳或 Leader 探测。 [SGLang connector](../../kv_cache_manager/py_connector/sglang/connector.py) |
| TensorRT-LLM KVCM 示例 | worker 注册 KV cache buffer 时注册实例。 | 复用同一个 Python client，默认没有周期心跳或 Leader 探测。 [TensorRT-LLM connector](../../kv_cache_manager/py_connector/trtllm/connector.py) |

**Python connector 的 Leader 探测。** `auto_discover_leader` 默认关闭。显式开启后，共享 client 初始化时发一次 HTTP `GetClusterInfo`，之后按 `discovery_refresh_interval_seconds` 周期发送，默认间隔 30 秒。请求带配置中的 `instance_id`，仅当探测到达 Leader 时才为已注册的对应 ID 续期。每次发现都从配置的入口发起，可能持续落在 Follower 上。单独配置服务地址发现时，传输失败触发地址刷新。gRPC 传输保活只作用于连接，空 ID 的 `GetClusterInfo` 只查询集群信息。 [Python Manager client](../../kv_cache_manager/py_connector/common/manager_client.py) · [gRPC client](../../kv_cache_manager/client/src/internal/stub/grpc_stub.cc) · [Leader 发现](ha_leader_elector.md)

## 2. 组配置与静默窗口

**`0` 是组级关闭开关。** `InstanceGroup.empty_instance_idle_timeout_seconds` 同时控制是否回收和静默时长，无需另设布尔开关。支持通过 `UpdateInstanceGroup` 热更新，无需重启。同组各实例独立计时。

| 配置方式 | 生效行为 |
| --- | --- |
| 创建组、读取启动 JSON 或恢复旧注册表时缺省 | 使用 `0`，默认关闭静默回收。 |
| 显式设为 `0` | 关闭该组新的自动回收。即使实例无访问、无 key，也会保留。重启和切主后仍关闭。 |
| 正整数 | 启用，按秒设置完整静默窗口。由 `0` 改回正数时，关闭期间的空闲时间不计入新窗口。 |
| 更新组时省略字段 | 沿用当前值，包括显式的 `0`。 |
| 负数 | 配置校验失败。 |

关闭成功后，旧分页探测在下轮停止，提交前的组版本检查会拦截旧候选。关闭不撤销已提交的删除。组内有待完成的删除时，更新会被拒绝，需等收尾后再设置 `0`。普通 key GC、容量驱逐和手工删除不受这个开关影响。

Admin proto 使用 `Int64Value` 区分缺省和显式 `0`。 [JSON 配置](../../kv_cache_manager/config/instance_group.cc) · [Admin proto](../../kv_cache_manager/protocol/protobuf/admin_service.proto) · [proto 转换](../../kv_cache_manager/service/util/manager_message_proto_util.cc)

[环境变量初始化](kvcm_env_startup_bootstrap.md#instance-group)支持在 `KVCM_INSTANCE_GROUP` 中指定该字段。普通启动只为新组设置超时。已有组可通过 `kvcm_ops update_instance_group` 单独调整，或在 `bootstrap --reconcile` 时显式指定。

内置 `default` 组也默认关闭。要启用 7 天的静默窗口，可在 `kvcm_ops update_instance_group` 中指定 `--name default --empty_instance_idle_timeout_seconds 604800`。改为 `0` 即可关闭。旧版内置组可能缺少更新接口必填的 `reclaim_strategy.storage_unique_name`。显式调整超时时，工具会为只有一个存储候选且该字段为空的 `default` 组补上候选名称。

每个启用的实例用 `steady_clock` 记录最近访问时间。观察到新注册、策略启用、组配置换版或实例恢复后，扫描器从当前时刻开始计时，留出一个完整窗口。最近访问只保存在运行时。扫描读取最新组配置，提交时检查实例记录和组配置是否仍匹配。 [组版本更新](../../kv_cache_manager/config/registry_manager.cc)

## 3. 访问统计与启用范围

| 请求 | 计时规则 |
| --- | --- |
| 带已注册实例 ID 的 Meta 请求 | Leader 通过服务准入检查后，在业务执行前登记读、写、实例查询和 `ReportEvent` 等访问。缓存 miss 或后续业务失败仍算访问。 |
| `RegisterInstance` | 新实例注册后初始化。Meta 和 Admin 的重复注册在进入 `CacheManager::RegisterInstance` 时统一刷新计时。 |
| 带已注册实例 ID 的 `GetClusterInfo` | 仅 Leader 在本地登记。Follower 正常返回发现结果，不参与续期。 |
| 全局探测和内部维护 | 空 ID 的 `GetClusterInfo`、健康检查、实例列表、GC 和 Reclaimer 只执行各自的操作。 |

HTTP 和 gRPC 共用 `MetaServiceImpl` 的业务入口。请求在工作线程中按 ID 更新进程内的最近访问时间和访问序号，排队期间不续期。回收器通过已有的 Searcher 和 Indexer 引用判断是否还有操作在使用实例。排队和异步任务的边界见[已知限制](#62-known-issues)。 [Meta 服务实现](../../kv_cache_manager/service/meta_service_impl.cc) · [服务端生命周期](../../kv_cache_manager/service/server.cc)

### 3.1 当前 PR 的启用条件

| 实际协调后端 | 注册表 | 自动回收 |
| --- | --- | --- |
| 默认内存协调或 `memory://` | Local 或 Redis | 单进程独占相应注册表和实例元数据时可用。 |
| Redis | 共享 Redis | 仅在 Leader 运行。各节点共用选主命名空间和注册表。 |
| 文件协调，或 Redis 协调搭配本地注册表 | 其他组合 | 仅保存组配置，保留实例。 |

注册表、选主和 block 元数据是三种用途。单独把 block 元数据放在 Redis 上不会启用主备。使用内存协调时，蓝绿切换要等旧进程停止接入和后台写入。 [协调后端选择](../../kv_cache_manager/config/coordination_backend_factory.cc) · [服务装配](../../kv_cache_manager/service/server.cc)

### 3.2 Redis 主备的访问和切主

1. **访问计时。** Leader 在本地按 ID 记录访问。Follower 处理 `GetClusterInfo` 时沿用现有的 Leader 地址查询，不为静默回收额外读写 Redis。
2. **切主恢复。** 新主接管注册记录后，扫描器为正常服务的实例重新计时，等待完整静默窗口。旧主异常退出时，新主也能独立推进回收。已经持久化的自动删除按原删除 ID 接续，无需重新计时。旧主延迟写入的风险见[已知限制](#62-known-issues)。
3. **分阶段检查。** 回收器在关闭准入、提交删除标记、调用 `Retire` 和执行注册表收尾前，都检查本机仍持有 Leader 锁、处于服务状态，且租约至少剩一个选主循环间隔。检查只读本地状态，新删除和接续任务都适用。失主后停止推进下一阶段，已发出的存储请求仍可能完成。

[本地租约检查](../../kv_cache_manager/service/server.cc) · [选主生命周期](ha_leader_elector.md) · [集成测试](../../integration_test/redis_coordination/redis_leader_recovery_test.py)

## 4. 判空与删除提交

Leader 完整恢复注册表后启动低频实例扫描，按启用组枚举候选。`CacheManager::DoRecover()` 可能在后台重试部分实例的恢复，扫描器只处理 indexer 已就绪的候选。以实例为单位推进各阶段，按轮限制并发、Redis 页数和 I/O，未完成的探测保留游标供后续推进。达到静默超时即有资格进入扫描，实际回收还受扫描预算和后端可用性影响。普通 key/Location GC 开关由原路径管理，实例回收由组策略控制。 [恢复与实例管理](../../kv_cache_manager/manager/cache_manager.cc) · [普通 GC 启动](../../kv_cache_manager/manager/cache_garbage_collector.cc)

普通候选发现残留 key、写屏障失败、扫描失败或后端不支持判空时，等待 `min(empty_instance_idle_timeout_seconds, 300)` 秒再探测。退避不刷新访问时间。期间即使最后一个 key 被清理，也要等退避结束后才重新判空。组配置换版会清除旧退避。

已进入自动删除流程的实例重新判空时，如果发现残留 key、`SyncAll` 失败或扫描失败，等待 30 秒再探测。写入删除标记或退役元数据失败时，等待 10 秒再判空。退役成功后，注册表收尾失败只需重试收尾，下一轮即可重试。等待期间扫描器继续处理其他实例。退避按删除 ID 在当前 Leader 内存中记录，切主或重启后重新检查。

### 4.1 判空范围

回收器按实例检查当前服务使用的 block key。只有属性或空 Location 的条目也算 key，含 WRITING、SERVING、DELETING 或 EventReport Location 的条目同样保留实例。计数可能在切主后偏离实值，回收以实际列举结果为准。

| 元数据模式 | 判空依据 |
| --- | --- |
| Local | 用 `ListKeys` 检查该实例的本地索引。 |
| 内存与 Redis 双层 | `kRecover` 期间跳过。进入 `kRunning` 后与在线查询一致，只检查内存索引，不扫描 Redis。 |
| 仅 Redis 或 Async Redis | 用 `GetScanShardCount` 取得分片数。单节点用 `ListKeys`，Tair 代理报告正数 `nodecount` 时依次调用 `ListKeysInShard`。 |

探测前保留 `SyncAll` 写屏障。读取失败、屏障失败或恢复未完成时保留实例。发现任意 key 就结束本轮探测。空页仍须继续，直到游标归零。分片模式下，每个分片从游标 `0` 开始，所有分片都扫完且全程未发现 key 才可提交。每轮最多推进 8 页，未完成时保留分片号和原始游标。 [探测入口](../../kv_cache_manager/meta/meta_storage_backend_manager.cc) · [回收线程](../../kv_cache_manager/manager/cache_manager_idle_reclaim.cc)

纯 Redis 判空使用 `INFO cluster` 和 `SCAN MATCH` 或 `ISCAN MATCH`。实例前缀按字面量匹配。无法识别拓扑或直连原生 Redis Cluster 时跳过回收，分片扫描失败也不会回退到单节点扫描。完整扫描会遍历所在 DB，大库的回收延迟可能显著大于静默超时。持久层残留和扫描中途切主的限制见[已知限制](#62-known-issues)。 [Redis 扫描实现](../../kv_cache_manager/common/redis_client.cc)

### 4.2 并发提交顺序

```mermaid
flowchart LR
    A[静默候选] --> B[分页确认零 key]
    B --> C[封住实例准入并复核]
    C --> D[提交实例删除标记]
    D --> E[按删除阶段退役并收尾]
    B -->|有 key 或读失败| F[保留实例]
    C -->|有访问或状态变化| F
    E -->|可重试错误| G[保留标记]
    G --> E
```

1. **取候选。** 捕获实例身份、组配置和活动序号。单个回收线程在写屏障前开启探测。写批次在释放分片锁前使当前探测失效，覆盖探测开始前已在途的写入。没有有效探测时，写批次只读取标志。
2. **核实元数据。** 在后台完成写屏障和分页探测。请求可继续访问。任何活动或元数据变更使旧候选及其游标失效。这样可以把一次 Redis 前缀扫描摊开，同时缩短封住单个实例准入的时间。
3. **提交条件删除。** Redis 主备模式下先在实例锁外复核本地 Leader 身份和租约，随后尝试取得生命周期写锁，锁忙就跳过本轮。拿到锁后在实例锁内复核访问序号。若有新访问，放弃本轮回收。否则关闭实例准入，摘除 Searcher 和 Indexer，确认对象身份和探测结果仍然有效。若还有外部持有者，恢复对象并重新开放准入。释放生命周期锁后再提交注册表。
4. **持久化并收尾。** Registry 在写锁内复核实例注册记录和组版本，写入 `kDeleting` 和本次自动回收的删除 ID，阻止同 ID 并发注册。随后回收器调用 `Retire` 退役实例元数据，清理实例指标，最后调用 `CompleteRemoveInstance` 删除注册记录。物理缓存仍由现有缓存回收流程处理。 [回收实现](../../kv_cache_manager/manager/cache_manager_idle_reclaim.cc) · [删除标记和终态](../../kv_cache_manager/config/registry_manager.cc)

从置为 `closing` 到 Registry 提交期间，需要实例准入的 Meta 请求（含 `RegisterInstance`）可能收到 `INSTANCE_NOT_EXIST`，包括最终放弃删除的情况。这个窗口包含等待 Registry 锁和持久化写入的时间。若本次提交未进入 `pending`，恢复运行时对象后重新开放准入。 [请求准入](../../kv_cache_manager/service/meta_service_impl.cc) · [回收提交](../../kv_cache_manager/manager/cache_manager_idle_reclaim.cc)

扫描沿用现有 Leader 生命周期。停止或失锁时先关闭自动删除准入，再等扫描和已接纳的任务退出，最后清理实例对象。 [现有失锁门禁](ha_leader_elector.md#323-失锁与业务门禁) · [元数据退役](../../kv_cache_manager/meta/meta_indexer.cc)

### 4.3 失败恢复与同 ID 重注册

本地检查失败且未进入 pending 时，恢复运行时对象并重新开放准入。写入结果不明时，在本进程内保留门禁并沿用原删除 ID 重试。重启或切主后以注册表为准。正常实例重新计时，带 `idle_removal_id` 的 `kDeleting` 实例按[相同范围](#41-判空范围)重新判空，发现 key 时保留数据和删除意图并记录异常。若目录已标为 `<id>:retired`，仅完成注册表收尾。 [现有恢复入口](../../kv_cache_manager/manager/cache_manager.cc) · [注册表恢复](../../kv_cache_manager/config/registry_manager.cc)

升主时，Registry 先校验并恢复完整快照，再由服务端开放请求和回收。快照不完整时升主失败，Meta 和 Admin 的注册入口保持关闭，回收器也不会启动。

同一进程内用运行时对象区分实例代际，重复注册沿用当前代际。删除期间同 ID 注册沿用 pending 门禁，收尾成功后同 ID 注册创建新代际并重新计时。组里有 pending 实例时，Admin 暂时拒绝组更新和删除，包括把超时改为 `0`。手工 `RemoveInstance` 沿用原有 Trim 语义。 [组更新门禁](../../kv_cache_manager/config/registry_manager.cc) · [手工删除](../../kv_cache_manager/manager/cache_manager.cc)

注册表沿用原目录格式。正常注册和删除标记阶段的目录值均为实例 ID，自动删除只在实例详情中附加 `idle_removal_id`。退役成功后依次把目录值改为 `<id>:retired`、删除详情、移除目录项。删除 ID 用于识别自动回收和跟踪重试，存储层不校验该 ID。 [注册表收尾](../../kv_cache_manager/config/registry_manager.cc)

## 5. 实现范围与锁粒度

- **回收专用改动。** 组级配置、按实例的访问登记、Leader 扫描、判空和条件删除组成核心路径。回收线程及扫描提交的实现集中在 `cache_manager_idle_reclaim.cc`，由 `CacheManager` 接入实例生命周期。访问登记集中在业务层，传输层和请求执行器沿用原有逻辑。Redis 字面前缀处理放到判空路径，普通扫描继续使用原有接口。 [回收实现](../../kv_cache_manager/manager/cache_manager_idle_reclaim.cc)
- **复用删除收尾。** 自动回收有独立条件入口，只复用删除标记、对象退役和注册表收尾。活跃迁移、Searcher 或 Indexer 的外部引用会阻止提交。
- **按实例短时协调。** 请求从共享表中取得实例状态，然后在实例锁内更新时间或关闭准入。扫描器遇到活跃迁移或仍有引用时跳过。摘除对象和清理 metrics 时短时复用 `metrics_lifecycle_->mut_`。分页扫描、`SyncAll`、退役和重试在这些锁之外执行。注册表的删除标记和收尾复用已有 Registry 写锁。 [手工删除](../../kv_cache_manager/manager/cache_manager.cc) · [注册表写入](../../kv_cache_manager/config/registry_manager.cc) · [现有生命周期锁](../../kv_cache_manager/metrics/metrics_lifecycle.h)
- **Redis 判空超时。** 只有静默回收的拓扑查询和扫描命令设置 2 秒 socket 读写超时，普通扫描沿用原有配置。发生超时就放弃本次探测，后续轮次重新检查。停机还可能等待 Redis 建连、连接池、注册表写入和元数据退役。 [Redis 扫描命令](../../kv_cache_manager/common/redis_client.cc)

**关闭与重新开启。** 所有组的超时均为 `0` 时，扫描器检查组配置后跳过普通实例枚举，仍接续已提交的删除。支持回收的部署在业务层保留一次按 ID 的内存查表，未处于观察期的实例跳过计时。重新启用时，从扫描器首次看到新配置起等待完整窗口。 [候选枚举](../../kv_cache_manager/config/registry_manager.cc) · [回收入口](../../kv_cache_manager/manager/cache_manager_idle_reclaim.cc)

## 6. 可观测性与验收

现有访问日志可用于核对保活来源，按实例 ID 筛选时需要记录相应请求载荷。每次回收完成记录一条带实例 ID 的 INFO。回收器按日志点每 10 秒最多输出一条失败 WARN，indexer 打开失败沿用原有日志。有 key 的正常实例以指标计数，已进入删除阶段的实例发现残留 key 时额外记录限频 WARN。普通候选遇到不支持的后端或分片拓扑时跳过，pending 实例遇到同样情况仍计入 `scan_failed` 并输出限频 WARN。

`idle_instance_reclaim.result_count` 通过现有 metrics registry 上报，`result` 是固定标签。结果包括 `removed`、`not_empty`、`pending_has_keys`，以及 `open_indexer_failed`、`sync_failed`、`scan_failed`、`mark_failed`、`retire_failed`、`complete_failed`。`closing_rejected` 统计实例准入被关闭的请求。每次重试独立计数。实例 ID 由日志提供。

| 场景 | 验收条件 |
| --- | --- |
| 配置与启用条件 | 缺省与显式 `0` 均关闭，正数启用，重启后配置仍生效。全关时无普通回收候选，重新启用时给出完整窗口。文件协调或 Redis 协调搭配本地注册表时保留实例。 |
| Redis 主备 | 同一窗口内，持续向 Leader 探测的 ID 保留，仅向 Follower 探测的空实例可回收。主动降级或强杀旧主后，新主为正常服务的实例重新等待完整窗口。检测到失主或租约不足时停止推进删除，保留已持久化的删除意图。 |
| 访问归属 | 零推理但同 ID 有心跳时保留。心跳业务返回失败仍刷新已注册实例。到达 Leader 的带实例 ID 的 `GetClusterInfo` 参与续期，空 ID 探测只用于集群发现。 |
| 判空 | 双层恢复期间跳过，恢复完成后只查内存。纯 Redis 中间页为空但游标非零时继续扫描，后续分片有 key、扫描报错或写屏障失败时保留实例。 |
| 竞争与锁粒度 | 探测期间的业务访问使候选失效。分别持有 Searcher 或 Indexer，验证回收跳过该实例，释放引用后可重新回收。验证 `closing` 时业务请求被拒绝，其他实例仍可读写。 |
| 重启与重试 | 注入删除标记结果不明、元数据退役失败和注册表收尾失败。验证进程内重试及重启接续，存活实例重新计时，同 ID 在收尾后可以注册。 |
| RTP-LLM 灰度 | 用实际镜像按 ID 检查 `ReportEvent`、`GetClusterInfo` 和注册访问，覆盖纯远端缓存和 HBM 与远端缓存同时启用。要保留的在线 ID 在零推理跨过一个超时窗口后仍能续期。停进程并确认 key 清零后，等待自动回收并验证同 ID 重注册。 |
| Python connector 灰度 | 对比默认配置和启用 Leader 探测时的空闲流量。周期请求稳定到达 Leader 的 ID 跨过一个超时窗口仍可续期。组已启用回收时，采用默认 connector 配置的空实例可以静默到期。回收后检查下一笔缓存请求和推理的表现。 |

[CacheManager 测试](../../kv_cache_manager/manager/test/cache_manager_test.cc)覆盖并发提交和失败重试，[元数据后端测试](../../kv_cache_manager/meta/test/meta_storage_backend_manager_test.cc)覆盖双层与分片判空。

### 6.1 灰度注意事项

**升级与回退。** 注册表目录和实例统计沿用主干格式。静默回收没有新增 Lua 依赖，Redis 选主仍使用原有脚本。升级后，注册表中缺少超时字段的组默认关闭，已保存的正数继续生效。此前默认 7 天的试验版本会省略值为 `604800` 的字段。如需沿用 7 天窗口，请在升级后显式设置 `604800`。灰度前请确认[判空命令](#41-判空范围)可用。旧版不会自动接续删除，更新组时也可能丢弃超时字段。回退前等待 pending 删除完成、关闭组策略，再确认没有在途删除。此前若试用过写入 `<id>:serving:…` 或 `<id>:retired:…` 的中间版本，需先核对并恢复兼容的注册表，当前版本不会迁移这些目录项。

**在线的空实例也可能回收。** 组启用回收后，vLLM、SGLang 等进程即使仍在运行，若 Leader 业务层在完整窗口内没有记录到对应 ID 的访问，仍可能回收符合条件的空实例。对需要在空闲时保留注册的部署，按 ID 核对 Leader 实际收到的请求间隔，设置超时时给请求耗时和短时失败留出余量。 [访问日志配置](../configuration.md)

**回收后恢复流量。** 缓存请求可能返回 `INSTANCE_NOT_EXIST`。此时 `GetClusterInfo` 仍可返回集群信息，恢复注册需要再次调用 `RegisterInstance`。现有 vLLM 默认异步查缓存遇到该状态会重查，可能持续推迟推理调度。SGLang 会把存储操作降级为 miss 或失败。为允许回收在线空实例的部署启用策略前，验证实际 connector 的恢复行为。 [vLLM 异步查询](../../kv_cache_manager/py_connector/vllm/location_query_manager.py) · [SGLang connector](../../kv_cache_manager/py_connector/sglang/connector.py)

### 6.2 Known Issues

1. **仅向 Follower 探测无法保活。** Follower 收到带实例 ID 的 `GetClusterInfo` 时仍可返回 Leader 地址，但不会刷新静默时间。如果整个窗口内所有探测都落在 Follower，且 Leader 业务层没有记录到该 ID 的其他访问，符合条件的空实例仍可能被回收。固定入口或负载均衡的会话保持可能让所有探测长期落到同一个 Follower。延长超时只能降低部分场景下的概率。需要保留在线空实例时，应确认心跳或其他实例请求能稳定到达 Leader。
2. **Follower 独立提供读服务前需调整回收逻辑。** 当前实例读写由 Leader 处理。若以后允许 Follower 直接响应缓存查询等请求，Leader 将看不到这些访问和仍在执行的请求，可能回收仍在使用的实例。开放此类服务前，应让这些请求参与续期和删除前的在途检查，并验证读请求与回收、切主并发的场景。在此之前，应对提供此类服务的组关闭自动回收。
3. **切主时无法拦截旧主已发出的操作。** 新主不等待旧主的异步写入排空，`SyncAll()` 只覆盖本进程。注册表和统计 Hash 没有跨进程的任期或代际校验。旧主若在本地检查后停顿或遇到慢 I/O，切主后仍可能写入删除标记、清除同 ID 新实例的注册记录，或覆盖、删除、重建统计信息。迟到的 block 写入可能留下孤儿 key 或混入新实例。主动降级也存在这个窗口。

   生产建议采用天级静默窗口，减少普通实例恢复后与旧写入重叠的机会。已持久化的删除会直接接续，延长窗口无法保护这些操作。计划切主前先停止接入，等待在途删除和异步写入完成。异常切主后，确认旧进程和存储请求已排空、注册表和元数据一致，再复用相同 ID。

4. **排队中的请求不续期。** HTTP 或 gRPC 已接收、尚未进入业务层的请求不会阻止回收。若回收先关闭准入，请求执行时可能收到 `INSTANCE_NOT_EXIST`。若同 ID 已重新注册，排队请求可能访问新实例。
5. **写会话与异步任务不单独保留实例。** 已写入的 `WRITING` 条目仍算 key。若实例已无 key，写会话或排队中的 EventReport 清理任务尚未持有 Searcher 或 Indexer，且静默窗口已满，实例可能先被回收。后续回调按 ID 查找实例时可能找不到原实例。设置超时时应为排队、写会话和异步清理留足时间。
6. **双层模式可能留下 Redis 独有的 key。** 恢复时可能跳过 Location 过多或过大的条目。进入 `kRunning` 后，这些条目对在线查询和静默判空都不可见。若内存为空且满足其他条件，实例仍会被回收。`MetaIndexer::Retire()` 只删除实例统计记录，Redis 中的 block key 和关联存储数据可能残留。同 ID 重新注册并恢复时，符合回填条件的旧 key 可能重新出现。需要确保持久层也为空的组应关闭自动回收。 [恢复跳过逻辑](../../kv_cache_manager/meta/meta_storage_backend_manager.cc) · [退役逻辑](../../kv_cache_manager/meta/meta_indexer.cc)
7. **Redis 扫描跨切主或拓扑变化可能漏 key。** 分页扫描沿用后端游标，不校验 Redis 进程身份。扫描期间若发生重启、主从切换、扩缩容或槽迁移，旧游标可能漏掉仍存在的 key，导致误判为空。计划变更前应暂停受影响组的回收，待拓扑稳定后再开启。遇到明确的读取错误时丢弃进度，下轮从头扫描。
