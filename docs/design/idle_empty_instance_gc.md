# 长期静默空实例自动回收设计

Instance Group 可以设置静默超时。只有 **Leader 在完整静默窗口内没有收到对应 `instance_id` 的访问、元数据确认零 key、没有在途操作** 时，才会回收实例。Leader 收到的有效心跳和带实例 ID 的 `GetClusterInfo` 都会刷新活跃度。已有组默认关闭，注册、启用和进程恢复后从新的完整窗口起算。

支持单进程内存协调和共享 Redis 注册表的 Redis 主备。策略按组设置，按实例独立计时，仅用于普通 block 缓存实例。

`RegistryManager` 持久化实例注册信息，`MetaIndexer` 管理该实例的 block key，`CacheManager` 编排回收。现有 `CacheGarbageCollector` 按 key 和 Location 清理失效元数据，Admin `RemoveInstance` 会主动 Trim 实例内的缓存。自动回收使用条件删除入口，确认空后复用实例退役和注册表收尾。 [模块架构](module_architecture.md) · [后台扫描 GC](cache_garbage_collector.md) · [手工删除实现](../../src/master/manager/cache_manager.cc)

## 1. 空闲时的实例流量

以下是各推理引擎接入 KVCM 后的行为。表中的空闲指实例已注册、没有推理请求，且已有的缓存读写已排空。Leader 按本机收到的 Meta 请求刷新对应 `instance_id` 的活跃时间。一个部署注册多个 ID 时，各 ID 独立计时。

| KVCM 接入方式 | 注册时机 | 空闲时的请求 |
| --- | --- | --- |
| RTP-LLM publisher | 直连接入时，先用带实例 ID 的 `GetClusterInfo` 发现 Leader，再注册实例和节点。 | publisher 就绪后默认每秒通过 `ReportEvent` 发送带实例 ID 的 `EVENT_HEARTBEAT`。重新发现 Leader 时还会发送 `GetClusterInfo`。 [ReportEvent 实现](../../src/master/manager/cache_manager.cc) |
| vLLM `TairKvCacheConnector` | scheduler 和 worker 初始化时注册。 | 查询和写会话由推理或保存任务触发。默认没有周期心跳或 Leader 探测。 [vLLM connector](../../kv_cache_manager/py_connector/vllm/v1_connector.py) |
| SGLang `HiCacheKVCM` | 第一次存储操作时注册。 | 预取和写回线程按队列处理任务。默认没有周期心跳或 Leader 探测。 [SGLang connector](../../kv_cache_manager/py_connector/sglang/connector.py) |
| TensorRT-LLM KVCM 示例 | worker 注册 KV cache buffer 时注册实例。 | 复用同一个 Python client，默认没有周期心跳或 Leader 探测。 [TensorRT-LLM connector](../../kv_cache_manager/py_connector/trtllm/connector.py) |

**Python connector 的 Leader 探测。** `auto_discover_leader` 默认关闭。显式开启后，共享 client 初始化时发一次 HTTP `GetClusterInfo`，之后按 `discovery_refresh_interval_seconds` 周期发送，默认间隔 30 秒。请求带配置中的 `instance_id`，仅当探测到达 Leader 时才为已注册的对应 ID 续期。每次发现都从配置的入口发起，可能持续落在 Follower 上。单独配置服务地址发现时，传输失败触发地址刷新。gRPC 传输保活只作用于连接，空 ID 的 `GetClusterInfo` 只查询集群信息。 [Python Manager client](../../kv_cache_manager/py_connector/common/manager_client.py) · [gRPC client](../../kv_cache_manager/client/src/internal/stub/grpc_stub.cc) · [Leader 发现](ha_leader_elector.md)

## 2. 组配置与静默窗口

`InstanceGroup.empty_instance_idle_timeout_seconds` 为非负 `int64`，单位为秒，缺省值和 `0` 都表示关闭。旧注册表和启动 JSON 缺字段时读作关闭。通过现有 Admin API 配置该值，proto 用已有的 `Int64Value` 区分缺省和显式 `0`。更新时在组版本校验内处理字段缺省，沿用当前值，兼容旧工具更新其他属性。 [JSON 配置](../../src/master/config/instance_group.cc) · [Admin proto](../../src/master/protocol/protobuf/admin_service.proto) · [proto 转换](../../src/master/service/util/manager_message_proto_util.cc)

每个启用的实例用 `steady_clock` 记录最近访问时间。观察到新注册、策略启用、组配置换版或实例恢复后，扫描器从当前时刻开始计时，留出一个完整窗口。最近访问只保存在运行时。扫描读取最新组配置，提交时检查实例记录和组配置是否仍匹配。 [组版本更新](../../src/master/config/registry_manager.cc)

## 3. 访问统计与启用范围

| 请求 | 计时规则 |
| --- | --- |
| Leader 收到的带已注册实例 ID 的 Meta 请求 | HTTP 解析和 gRPC 接收后，在入队前刷新，包括读、写、缓存 miss、实例查询和 `ReportEvent`。业务层失败仍保留这次访问。 |
| `RegisterInstance` | 新实例注册后初始化。Leader 收到携带已注册 ID 的注册请求时刷新计时。 |
| 带已注册实例 ID 的 `GetClusterInfo` | 仅 Leader 在本地登记。Follower 正常返回发现结果，不参与续期。 |
| 全局探测和内部维护 | 空 ID 的 `GetClusterInfo`、健康检查、实例列表、GC 和 Reclaimer 只执行各自的操作。 |

HTTP 和 gRPC 共享按实例的准入状态。业务请求入队前保留当前实例的访问引用，在执行完成、取消或入队失败后释放。计时覆盖可归属到已注册实例的 Meta 请求入口。实例删除和后台任务通过已有的删除保护、运行时对象引用和元数据变更校验参与并发控制。业务请求使用进程内状态记录访问。 [Meta 服务实现](../../src/master/service/meta_service_impl.cc) · [服务端生命周期](../../src/master/service/server.cc)

### 3.1 当前 PR 的启用条件

| 实际协调后端 | 注册表 | 自动回收 |
| --- | --- | --- |
| 默认内存协调或 `memory://` | Local 或 Redis | 单进程独占相应注册表和实例元数据时可用。 |
| Redis | 共享 Redis | 仅在 Leader 运行。主备使用同一选主和写入者协调命名空间。 |
| 文件协调，或 Redis 协调搭配本地注册表 | 其他组合 | 仅保存组配置，保留实例。 |

注册表、选主和 block 元数据是三种用途。单独把 block 元数据放在 Redis 上不会启用主备。使用内存协调时，蓝绿切换要等旧进程停止接入和后台写入。 [协调后端选择](../../src/master/config/coordination_backend_factory.cc) · [服务装配](../../src/master/service/server.cc)

### 3.2 Redis 主备的访问和切主

1. **访问计时。** Leader 在本地按 ID 记录访问，切主后重新给予完整静默窗口。Follower 处理 `GetClusterInfo` 时沿用现有的 Leader 地址查询，不为静默回收额外读写 Redis。见 [已知限制](#62-known-issues)。
2. **回收前检查。** 存在启用策略的普通候选或正在推进该类探测时，Leader 每轮调用 `CanReclaim()`，确认零 key 后在提交前再检查一次。Lua 原子校验选主锁持有者、任期和 `:idle_writers` 中唯一写入者的凭证。检查失败时放弃普通探测，已进入删除流程的实例仍可接续。没有普通候选和探测时跳过检查。最终删除仍受注册表条件写保护。
3. **旧主排空。** 新主在开放业务前将本任期的写入者登记到 `:idle_writers` Hash，该键与选主锁同槽。降级时，旧主暂停驱逐，持生命周期写锁摘出 indexer，避免指标采集同时获取引用。在锁外等待已接纳的任务释放引用，各实例共用 2 秒等待预算。该预算仅限制等待引用的时间。所有 indexer 均无其他持有者、`SyncAll()` 成功且对象清理完成后，才撤销本任期的登记。异步 Redis 同步失败时，即使消费线程已退出也保留登记。新主确认只剩本任期的写入者后，才为已恢复的实例开始计算完整静默窗口。
   若本地已排空但注销失败，进程保留原任期和写入者凭证，按需启动一个后台线程，2 秒后重试，连续失败时每 10 秒重试。注销脚本只删除凭证匹配的字段。重试无需 Follower 流量，重新升主也不会覆盖旧凭证，队列清空后线程退出。进程退出后内存中的重试记录会丢失。
4. **异常退出。** 进程被强杀或无法确认排空时，写入者记录保留。新主继续服务，回收器以 `observation_unavailable` 和限频日志提示。先核对选主锁和当前任期，确认旧进程已终止，旧连接和异步写入已排空，再由运维移除已确认失效的旧任期字段。不要按 TTL 自动忽略旧主，也不要清空整个 Hash。

[写入者登记与排空检查](../../src/master/config/redis_idle_reclaim.cc) · [选主生命周期](ha_leader_elector.md) · [集成测试](../../integration_test/redis_coordination/redis_leader_recovery_test.py)

## 4. 判空与删除提交

Leader 在恢复后启动低频实例扫描，按启用组枚举候选。`DoRecover()` 可能把部分恢复交给后台重试，候选须同时具备完整注册信息和已就绪的 indexer。以实例为单位推进各阶段，按轮限制并发、Redis 页数和 I/O，未完成的探测保留游标供后续推进。达到静默超时即有资格进入扫描，实际回收还受扫描预算和后端可用性影响。普通 key/Location GC 开关由原路径管理，实例回收由组策略控制。 [恢复与实例管理](../../src/master/manager/cache_manager.cc) · [普通 GC 启动](../../src/master/manager/cache_garbage_collector.cc)

普通候选发现残留 key、写屏障失败、扫描失败或后端不支持判空时，等待 `min(empty_instance_idle_timeout_seconds, 300)` 秒再探测。退避不刷新访问时间。期间即使最后一个 key 被清理，也要等退避结束后才重新判空。组配置换版会清除旧退避。已进入删除流程的实例仍按原节奏重试。

### 4.1 判空范围

零 key 指该实例的完整 block key 空间为空。只有属性或空 Location 的条目也算 key，含 WRITING、SERVING、DELETING 或 EventReport Location 的条目同样保留实例。使用无副作用的读取，已有 key 计数可作为扫描提示。该计数可能因 failover 偏离实值，删除由实际存储决定。 [MetaIndexer](../../src/master/meta/meta_indexer.cc)

| 元数据模式 | 判空依据 |
| --- | --- |
| Local | 对该实例实际的本地 key 空间做存在性探测。 |
| Redis 或 Async Redis | `SyncAll` 成功后按实例前缀探测持久层。单节点用 `SCAN`，Tair 代理按分片用 `ISCAN`。对前缀做 glob 转义。发现任意 key 即保留，所有分片都扫完且身份复核通过后才能确认空。 |
| 内存与 Redis 双层 | 同时检查本地和持久层。内存主存储模式先完成异步写屏障，再读取 Redis。 |
| 其他持久层 | RocksDB 等后端尚未接入完整判空和代际保护，保留实例。 |

读取错误、屏障失败、恢复未完成和游标未结束都保留实例。`MetaStorageBackendManager::ListPersistentKeys` 能直接读取持久层。普通 `Scan` 在双层 Running 时通常读取内存，普通 GC 的 maintenance view 也可能省略 Redis 冷 key。 [元数据后端的扫描入口](../../src/master/meta/meta_storage_backend_manager.cc) · [Redis 前缀扫描](../../src/master/common/redis_client.cc)

Redis 判空先通过 `INFO cluster` 识别拓扑。单节点沿用 `INFO server` 的 `run_id` 校验。Tair 代理返回正数 `nodecount` 时，从分片 0 开始，每页在 `ISCAN` 前后用 `IINFO <分片号> server` 校验该分片的 `run_id`。游标归零后继续下一分片。最后一页完成后，按相反顺序复核之前的分片身份。每页及每次复核都检查分片数，共用每轮 8 页预算。完整扫描会遍历所在 DB，回收延迟可能显著大于静默超时。 [Redis 扫描实现](../../src/master/common/redis_client.cc)

代理需要支持上述命令并返回可区分各分片的进程标识。分片数变化、身份变化或重复、命令失败时保留实例，丢弃本轮进度，不回退到普通 `SCAN`。原生 Redis Cluster 直连、未知拓扑仍跳过。分片数和进程标识无法识别同一批节点间的在线槽迁移，迁移前应暂停该组回收，待路由稳定后再启用。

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

1. **取候选。** 捕获实例身份、组配置和活动序号。仍有业务请求、写会话或 EventReport 已调度的元数据收尾时，引用阻止提交。单个回收线程在写屏障前开启探测。写批次在释放分片锁前使当前探测失效，覆盖探测开始前已在途的写入。没有有效探测时，写批次只读取标志。
2. **核实元数据。** 在后台完成写屏障和分页探测。请求可继续访问。任何活动或元数据变更使旧候选及其游标失效。这样可以把一次 Redis 前缀扫描摊开，同时缩短封住单个实例准入的时间。
3. **提交条件删除。** Redis HA 在锁外复核选主任期和旧主排空状态，随后尝试取得生命周期写锁，锁忙就跳过本轮。拿到锁后在按实例的短临界区内复核访问序号和在途引用，再关闭准入，摘除对象并复核运行时代际和探测有效性。遇到仍在途的请求、写会话或后台任务就跳过本轮。释放内存锁后执行 Registry 条件提交。访问先获得准入时刷新窗口，删除先关闭准入时阻止该代际继续写入。
4. **持久化并收尾。** 在 Registry 已有临界区内检查实例仍是同一条注册记录且组版本匹配，提交 `kDeleting` 并记录自动回收原因和删除 ID。复用该状态阻止同 ID 并发注册，再复用已有的 searcher/indexer detach、owner drain、元数据 `Retire`、注册表 `CompleteRemoveInstance` 和 metrics 清理。自动回收只退役确认空的实例元数据与运行时对象，物理缓存由现有缓存回收路径处理。 [现有实例删除](../../src/master/manager/cache_manager.cc) · [删除标记和终态](../../src/master/config/registry_manager.cc) · [写会话](../../src/master/manager/write_location_manager.h)

从置为 `closing` 到 Registry 提交期间，需要实例准入的 Meta 请求（含 `RegisterInstance`）可能收到 `INSTANCE_NOT_EXIST`，包括最终放弃删除的情况。这个窗口包含等待 Registry 锁和持久化写入的时间。若本次提交未进入 `pending`，恢复运行时对象后重新开放准入。 [请求准入](../../src/master/service/grpc_service/meta_service_grpc.cc) · [回收提交](../../src/master/manager/cache_manager_idle_reclaim.cc)

扫描沿用现有 Leader 生命周期。停止或失锁时先关闭自动删除准入，再等扫描和已接纳的任务退出，最后清理实例对象。 [现有失锁门禁](ha_leader_elector.md#323-失锁与业务门禁) · [元数据退役](../../src/master/meta/meta_indexer.cc)

### 4.3 失败恢复与同 ID 重注册

本地条件检查失败且未进入 pending 时恢复准入。持久化结果不明时保留门禁，以同一删除 ID 重试。Redis 明确拒绝自动删除标记时重新读取详情。如果记录已消失、任期更新或实例代际已变，旧主停止自动重试，保留注册门禁直到降级清理。其余可重试任务按扫描预算推进。重启或切主后读取注册表中的自动删除意图并接续。实例尚待退役时重新验证零 key，有残留时保留数据和删除意图并记录异常。确认已退役后仅完成注册表收尾。 [现有恢复入口](../../src/master/manager/cache_manager.cc) · [注册表恢复](../../src/master/config/registry_manager.cc)

Redis HA 的 Registry 部分恢复期间，已加载实例可幂等注册，pending 实例沿用删除门禁。对尚未加载的 ID，Meta 和 Admin 注册接口返回 `SERVICE_NOT_READY`。同版本切回单进程内存协调前须排空旧集群，独占原 Redis 注册表。恢复带代际的 retired 标记时，详情存在则校验删除状态、代际和删除 ID 后按原值条件清理，详情已不存在则仅按标记原值清理目录项。

单进程用运行时对象区分实例代际，重复注册沿用当前代际。删除期间同 ID 注册沿用 pending 门禁，收尾成功后同 ID 注册创建新代际并重新计时。已入队请求绑定原运行时对象，写会话和后台任务通过在途检查与已有引用排空收敛。组里有 pending 实例时，Admin 暂时拒绝组更新和删除，包括把超时改为 `0`。手工 `RemoveInstance` 沿用原有 Trim 语义。 [组更新门禁](../../src/master/config/registry_manager.cc) · [手工删除](../../src/master/manager/cache_manager.cc)

Redis 主备复用选主任期。新注册生成随机 `registration_id`，接管时沿用该 ID 并更新 `registration_epoch`。缺字段的旧记录在接管时补齐。Registry 对详情使用原 JSON 的精确比较，对目录使用包含任期和代际的短值进行单 key 条件更新。收尾按顺序写入带删除 ID 的 retired 标记、删除匹配的详情、移除匹配的目录项。跨 key 步骤可分别重试。Redis 统计 Hash 的首次绑定、定时保存、异步写入、析构保存和退役也校验代际及任期。迟到的保存不会重建已退役的统计记录。 [Registry 条件写](../../src/master/config/registry_redis_backend.cc) · [统计信息条件写](../../src/master/meta/redis_metadata_fence.h)

## 5. 实现范围与锁粒度

- **回收专用改动。** 组级配置、按实例的访问登记、Leader 扫描、判空和条件删除组成核心路径。回收线程及扫描提交的实现集中在 `cache_manager_idle_reclaim.cc`，由 `CacheManager` 接入实例生命周期。HTTP 和 gRPC 在既有请求入口挂接实例状态，沿用现有执行器。请求入口保留运行时实例引用，以覆盖策略启用前就已入队的请求。已观测的实例才更新活跃时间。Redis 字面前缀处理放到判空路径，普通扫描继续使用原有接口。 [回收实现](../../src/master/manager/cache_manager_idle_reclaim.cc)
- **复用删除收尾。** 自动回收有独立条件入口，只复用删除标记、对象退役和注册表收尾。写会话、迁移和 EventReport 优先用现有状态或引用确认在途，自动候选遇忙跳过。
- **按实例短时协调。** 请求从共享表中取得实例状态，然后在实例锁内更新时间或关闭准入。扫描器遇到活跃迁移或仍有引用时跳过。摘除对象和清理 metrics 时短时复用 `metrics_lifecycle_->mut_`。分页扫描、`SyncAll`、退役和重试在这些锁之外执行。注册表的删除标记和收尾复用已有 Registry 写锁。 [手工删除](../../src/master/manager/cache_manager.cc) · [注册表写入](../../src/master/config/registry_manager.cc) · [现有生命周期锁](../../src/master/metrics/metrics_lifecycle.h)
- **Redis 判空超时。** 拓扑查询、分片扫描和身份复核沿用 2 秒 socket 读写超时。发生超时就放弃本次探测，后续轮次重新检查。停机还可能等待 Redis 建连、连接池、注册表写入和元数据退役。 [Redis 扫描命令](../../src/master/common/redis_client.cc)

策略关闭时仍需查表和持有请求引用，以保护动态启用前已排队的请求。为估算这部分开销，在单进程、本地元数据、2 个服务端工作线程下，用 8 条 HTTP 长连接访问同一实例。基线为 `f08bd3bf`，开启时超时设为 3600 秒。三种配置交错运行各 9 轮，每个接口预热 0.7 秒、采样 2.5 秒。下表为各轮吞吐和客户端 P99 的中位数，单元格单位为请求数/秒和微秒。

| 请求 | 基线 | 默认关闭 | 开启 |
| --- | ---: | ---: | ---: |
| `ReportEvent` 心跳 | 55,720 / 225 | 55,132 / 226 | 54,792 / 226 |
| `GetCacheLocation` 单 key 未命中 | 44,384 / 259 | 44,356 / 262 | 44,268 / 260 |

两项请求的吞吐差异均在轮间波动范围内。共享环境中部分采样与构建重叠，结果仅供评估 HTTP 入口开销，未覆盖 gRPC 高并发和 Redis 扫描负载。

## 6. 可观测性与验收

现有访问日志可用于核对保活来源，按实例 ID 筛选时需要记录相应请求载荷。每次回收完成记录一条带实例 ID 的 INFO。回收器按日志点每 10 秒最多输出一条失败 WARN，indexer 打开失败沿用原有日志。有 key 的正常实例以指标计数，已进入删除阶段的实例发现残留 key 时额外记录限频 WARN。普通候选遇到不支持的后端或分片拓扑时跳过，pending 实例遇到同样情况仍计入 `scan_failed` 并输出限频 WARN。

`idle_instance_reclaim.result_count` 通过现有 metrics registry 上报，`result` 是固定标签。结果包括 `removed`、`not_empty`、`pending_has_keys`，以及 `open_indexer_failed`、`sync_failed`、`scan_failed`、`mark_failed`、`retire_failed`、`complete_failed`。`closing_rejected` 统计实例准入被关闭的请求。无法确认当前选主任期或旧主排空时计入 `observation_unavailable`。每次重试独立计数。实例 ID 由日志提供。

| 场景 | 验收条件 |
| --- | --- |
| 配置与启用条件 | 老配置和 `0` 关闭回收。启用和修改超时后至少等待完整的新窗口。文件协调或 Redis 协调搭配本地注册表时保留实例。 |
| Redis 主备 | 同一窗口内，持续向 Leader 探测的 ID 保留，仅向 Follower 探测的空实例可回收。切主后旧主排空前不发起新回收，确认排空后重新等待完整窗口，旧主迟到的删除和统计保存不影响新代。 |
| 访问归属 | 零推理但同 ID 有心跳时保留。心跳业务返回失败仍刷新已注册实例。到达 Leader 的带实例 ID 的 `GetClusterInfo` 参与续期，空 ID 探测只用于集群发现。 |
| 判空 | 纯 Local、Redis 和双层各验证零 key。内存空但 Redis 有 key、Redis 中间页为空但游标非零、异步写失败等情况不会提前提交。 |
| 竞争与锁粒度 | 在排队、探测结束和提交前分别注入注册、写入或 `ReportEvent`，验证访问先获得准入时保留，提交先获得准入时旧代际无法再写入。阻塞 A 的扫描、写屏障及引用排空，同时执行 B 的读写，检查 B 能继续完成请求。 |
| 重启与重试 | 注入删除标记结果不明、元数据退役失败和注册表收尾失败。验证进程内重试及重启接续，存活实例重新计时，同 ID 在收尾后可以注册。 |
| RTP-LLM 灰度 | 用实际镜像按 ID 检查 `ReportEvent`、`GetClusterInfo` 和注册访问，覆盖纯远端缓存和 HBM 与远端缓存同时启用。要保留的在线 ID 在零推理跨过一个超时窗口后仍能续期。停进程并确认 key 清零后，等待自动回收并验证同 ID 重注册。 |
| Python connector 灰度 | 对比默认配置和启用 Leader 探测时的空闲流量。周期请求稳定到达 Leader 的 ID 跨过一个超时窗口仍可续期。默认配置下的空实例可以静默到期。回收后检查下一笔缓存请求和推理的表现。 |

单测可复用 `CacheManagerTest` 中的 owner drain、Redis 残留和收尾失败用例。 [CacheManager 测试](../../src/master/manager/test/cache_manager_test.cc)

### 6.1 灰度注意事项

**主备升级。** Redis 选主并共享 Redis Registry 时，接管和注册就会为普通 block 实例写入任期及代际，包括暂未启用回收的组，以保护后续动态启用。旧版只识别裸 ID 的目录值。先排空旧进程并备份注册表，使用同一版本接管，避免新旧进程混跑或直接降级。协调 Redis 和注册表需要支持 Lua，协调任期与注册记录需要持久保存。Redis 元数据判空另需支持[拓扑和进程身份查询](#41-判空范围)。无法保证任期单调或存在已确认写入回滚风险的环境应关闭策略。

**在线的空实例也可能回收。** 组启用回收后，vLLM、SGLang 等进程即使仍在运行，若 Leader 在完整窗口内没有收到对应 ID 的实例请求，且零 key、无在途操作，仍可按同一规则回收。对需要在空闲时保留注册的部署，按 ID 核对 Leader 实际收到的请求间隔，设置超时时给请求耗时和短时失败留出余量。 [访问日志配置](../configuration.md)

**回收后恢复流量。** 缓存请求可能返回 `INSTANCE_NOT_EXIST`。此时 `GetClusterInfo` 仍可返回集群信息，恢复注册需要再次调用 `RegisterInstance`。现有 vLLM 默认异步查缓存遇到该状态会重查，可能持续推迟推理调度。SGLang 会把存储操作降级为 miss 或失败。为允许回收在线空实例的部署启用策略前，验证实际 connector 的恢复行为。 [vLLM 异步查询](../../kv_cache_manager/py_connector/vllm/location_query_manager.py) · [SGLang connector](../../kv_cache_manager/py_connector/sglang/connector.py)

### 6.2 Known Issues

1. **仅向 Follower 探测无法保活。** Follower 收到带实例 ID 的 `GetClusterInfo` 时仍可返回 Leader 地址，但不会刷新静默时间。如果整个窗口内所有探测都落在 Follower，且 Leader 未收到该 ID 的其他访问，零 key、无在途操作的实例仍可能被回收。固定入口或负载均衡的会话保持可能让所有探测长期落到同一个 Follower。延长超时只能降低部分场景下的概率。需要保留在线空实例时，应确认心跳或其他实例请求能稳定到达 Leader。
2. **Follower 独立提供读服务前需调整回收逻辑。** 当前实例读写由 Leader 处理。若以后允许 Follower 直接响应缓存查询等请求，Leader 将看不到这些访问和仍在执行的请求，可能回收仍在使用的实例。开放此类服务前，应让这些请求参与续期和删除前的在途检查，并验证读请求与回收、切主并发的场景。在此之前，应对提供此类服务的组关闭自动回收。
