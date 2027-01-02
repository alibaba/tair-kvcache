# KVCacheManager Service Configuration Manual

## Commandline arguments

Argument list:

```TEXT
    -c, --config_file      config file path
    -l, --log_config_file  config file path for logger
    -e, --env              set env config values, e.g., -e a=1 -e b=2
    -d, --daemon           run worker as daemon
    -h, --help             display this help and exit
    -v, --version          version and build time
```

Example:

```TEXT
/home/admin/kv_cache_manager/bin/kv_cache_manager_bin \
    -c '/home/admin/kv_cache_manager/etc/default_server_config.conf' \
    -l '/home/admin/kv_cache_manager/etc/default_logger_config.conf' \
    -e 'kvcm.registry_storage.uri=redis://your_auth_token@redis-host:6379/?db=1&cluster_name=placeholder'
```

### Redis URI

Registry、Meta 和 Coordination Redis 后端共用以下 URI 格式：

```TEXT
redis://[auth_token@]host:port/?db=<non-negative-integer>[&param=value...]
```

- `auth_token` 会作为 Redis `AUTH` 命令的单个参数传入；`auth=...` query 参数不会用于认证。
- `db` 必须放在 query 参数中；未配置时使用 DB 0。`redis://host:port/1` 中的 `/1` 是 path，不能用于选择 DB。
- `db > 0` 依赖 Redis 服务端支持 `SELECT`。Redis Cluster 不支持多逻辑 DB，此时应使用 DB 0，并通过 `cluster_name` 和 key 前缀隔离，或使用独立 Redis 实例。

## KVCacheManager Server Config

### 后台回收并行度

| 配置 | 默认值 | 说明 |
|---|---|---|
| `kvcm.cache_reclaimer.cron_thread_count` | 4 | 跨 Group 驱动线程数，范围 1–32。同一 Group 每次只运行一轮。 |
| `kvcm.cache_reclaimer.worker_size` | 32 | 进程内所有 Group 共享的采样和初筛工作线程数。 |

以上进程配置重启生效。每个 InstanceGroup 可通过 `cache_config.reclaim_strategy.max_slices_per_group` 在线调整分片上限。详见[并行回收设计](design/cache_reclaimer_parallel.md#9-配置与兼容性)。

### Registry 首次初始化与升级

`kvcm.startup_config` 只用于首次创建 Registry。未指定文件时，Master 在空库中创建 `default` 组和 `nfs_01` 存储，内置组的本地索引容量固定为 64 MiB。若 Master 同时收到非空的 `KVCM_INSTANCE_GROUP` 和至少一个存储环境变量，则跳过内置资源，由 Bootstrap 创建业务资源。指定文件时，新库先校验配置、打开新存储并检查配额，再持久化待完成的配置、写入存储和实例组、标记完成。预检失败时可修正文件重试。待完成状态下，新主只使用持久化的配置，核对已有项并补齐缺失项，遇到同名不同内容拒绝晋升。完成后修改启动文件不会改变集群。请用 Admin 更新。即使删空也会保持为空。

Redis、[Nacos](design/nacos.md) 与本地文件后端使用同一流程。无路径的 local 仅在当前进程的后端生命周期内保留数据。持久化 local 适用于单写者，需对 Registry 所在目录有写权限。恢复时无法读取完整配置或缺失必要引用会阻止晋升。已保存的合法存储暂时打不开时单独重试，其余存储与 Admin 可用。

**租期变更**  所有后端的默认租期统一为 30000 毫秒。原先未指定租期的 Redis 集群从 10 秒变为 30 秒，主节点异常退出且锁未主动释放时，等待过期的时间可能增加约 20 秒。如需保留原切换节奏，请在所有副本显式设置 `kvcm.leader_elector.lease_ms=10000`。Nacos 低于 30000 毫秒会拒绝启动。

**升级 Redis 时**，先停止旧写入者并备份同一 DB 的完整 Registry，再启动新版本。旧版本不识别初始化标记，不支持与新版本交替初始化。

- 旧库无标记且至少有一条有效配置时，完整校验通过后按现状接管。不需要原文件，不覆盖 Admin 的更改。无法判别旧版中断和有意删除，合法的部分配置也按现状接管，缺项由 Admin 补充。缺少实例详情或所属组等损坏情况需从备份修复后再试。
- 无标记且为空的历史库与新库无法区分。若需保留有意清空的旧库，停写并确认库为空、标记不存在后，在对应 DB 执行 `HSET kvcm_bootstrap:<cluster_name> complete 1`。不要覆盖已有标记。
- 原有 `kvcache_registry:<cluster_name>:` 哈希格式与 Redis 选主键保持不变。增加独立的 `kvcm_bootstrap:<cluster_name>` 哈希。首次创建时，存储和组各有一条与对应哈希同槽的 `kvcm_seed:{...}:...` 写入记录，防止迟到的初始化请求在 Admin 删除后重建配置。备份和恢复时一起保留这些键，禁用过期和淘汰。Redis 权限需允许执行 Lua 脚本及脚本中的哈希和字符串操作。


### 通用服务配置

KVCM server可识别的配置参数列表如下。可通过配置文件、启动参数--env、系统环境变量进行配置。
CacheReclaimer 异步删除相关参数的生命周期语义见
[CacheReclaimer 异步删除与过度逐出优化设计](design/cache_reclaimer_async_delete.md)。

```TEXT
## 参数配置方式有3种，相同配置按照从前往后的覆盖关系（后覆盖前）
## 1. 在配置文件中配置，如下示例
## 2. 通过启动参数配置，如：$BINARY_NAME --env kvcm.service.rpc_port=6381
## 3. 通过环境变量配置，set_env(kvcm.service.rpc_port, 6381)

# 指定系统Registry自身数据存储位置
# cluster_name必填；db必须通过query参数指定
# kvcm.registry_storage.uri=redis://your_auth_token@127.0.0.1:6379/?db=1&cluster_name=kvcm_cluster

# 指定协调后端服务的URI（用于多节点选主、节点信息存储等）。Redis选主key按cluster_name隔离。
# kvcm.coordination.uri=redis://your_auth_token@127.0.0.1:6379/?db=2&cluster_name=kvcm_app_0
# 旧配置 kvcm.distributed_lock.uri 仍可使用（向后兼容），但新配置优先

# 选主节点名前缀，留空使用 host:admin_http_port。所有后端都会追加下划线和 16 位随机串。
# kvcm.leader_elector.node_id=node_0

# 所有选主后端默认 30000 ms。Nacos 最小 30000 ms，文件和环境变量合并后按最终值校验。
# kvcm.leader_elector.lease_ms=600000
# Redis 可显式沿用旧的 10 秒租约
# kvcm.leader_elector.lease_ms=10000

# 指定选主逻辑后台循环间隔时间。仅单节点的部署模式下建议配置一个较大的值。
# kvcm.leader_elector.loop_interval_ms=10000
# 多节点的部署模式下建议配置一个较低的值。建议低于kvcm.leader_elector.lease_ms/10。
# kvcm.leader_elector.loop_interval_ms=100

# 同一列的主备需使用相同复制协议。v2 与 v1 无法互相复制，升级前保留可识别的主机备份。
# 缺少副本标识的旧备盘不能独立接管，恢复后应核验备机竞选资格。
# 主备复制模式可选。每个副本独享本机运行时文件，同一个副本重启后沿用该文件。
# 父目录须由服务用户管理，重启期间保留文件。建议使用 /run 下的本机目录。
# kvcm.meta_replication.restart_lease_file=/run/kvcm/meta-a.lease

# 额外指定日志级别，覆盖日志配置文件中的设置，方便进行动态调整
# 0: auto, 1: fatal, 2: error, 3: warn, 4: info, 5: debug
kvcm.logger.log_level=4

# 指定Metaservice主服务的RPC监听端口
kvcm.service.rpc_port=6381

# 是否在主 gRPC 端口上启用通用对象（embedding 等）MetaService。
# 默认 false；启用后与固定 block MetaService 共用 kvcm.service.rpc_port。
kvcm.kv_meta.enabled=false

# 指定Metaservice主服务的HTTP监听端口
kvcm.service.http_port=6382

# 指定管控接口的RPC监听端口，如果不指定则和主服务一致
kvcm.service.admin_rpc_port=6491

# 指定管控接口的RPC监听端口，如果不指定则和主服务一致
kvcm.service.admin_http_port=6492

# HTTP I/O 线程数未配置或设为 0 时取硬件并行数，无法获取时使用 1。gRPC 线程数单独配置。
kvcm.service.io_thread_num=2

# 每个 gRPC Server 的同步线程上限（含 poller）。默认 0，自动取 max(3, 硬件并行数)。
# Manager 开启 optimizer 事件发布时，主 Meta Server 的自动上限额外加上 max_subscribers，
# 为长期订阅预留线程；独立 Admin Server 不增加。显式设置正数时仍作为总上限，不额外增加。
# -1 沿用 gRPC 框架默认，不额外设限；显式上限必须 >= 2。
# Meta/Admin 分端口时各有独立配额，都使用这个值；共用端口时只有一套配额。
# 不限制 HTTP、Meta 共享业务 worker、独立 CQ 轮询线程、后台任务及 gRPC 其他内部线程。
# Admin/Debug 等同步 RPC 和 Optimizer 同步流式 RPC 仍占用该配额。
# 同步 RPC 的线程配额耗尽时可能返回 RESOURCE_EXHAUSTED；异步 Meta 不再因该线程配额被拒绝。
# KVMeta 与普通 Meta 请求共用普通队列，三个 Match 方法默认使用快速队列。修改后需要重启。
# 环境变量形式：kvcm_service_grpc_max_threads。
kvcm.service.grpc_max_threads=0

# 主 Meta 和 Proxy gRPC 端口接收的单条消息大小上限（字节），默认 64 MiB。
# 取值范围为 1 到 2147483647。独立 Admin 端口不受影响。修改后需要重启。
# 通过 Proxy 转发时，建议在 Proxy 和后端使用相同的上限。
# 环境变量 kvcm_service_grpc_max_receive_message_bytes 可覆盖此配置。
kvcm.service.grpc_max_receive_message_bytes=67108864

# 每个 gRPC Server 的内存配额（字节）。0 表示不设置，沿用框架默认。
# 仅约束 gRPC 纳入配额管理的内存，不是进程 RSS 上限；Meta/Admin 分端口时配额各自独立。
# 与线程上限独立配置，修改后需要重启。环境变量形式：kvcm_service_grpc_memory_quota_bytes。
kvcm.service.grpc_memory_quota_bytes=0

# HTTP ReportEvent 在途原始请求体总预算（字节），仅计入请求体达到 8 MiB 的请求。
# 0 每 200 ms 读取 /proc/meminfo 计算预算，范围为 64 MiB 至 1 GiB。正数使用固定值，上限为 1 GiB。
# 自动模式从 MemAvailable 扣除 max(512 MiB, MemTotal 的 1%) 后按 8 倍处理开销折算。
# 无法读取有效样本或超过 1 秒未更新时，自动预算使用 64 MiB。
# 在 HTTP 收完请求体后、JSON 解析前检查预算。超额返回 SERVICE_BUSY，小于 8 MiB 直接进入正常处理。修改后需要重启。
# 环境变量形式：kvcm_service_http_report_event_body_budget_bytes。
kvcm.service.http_report_event_body_budget_bytes=0

# Meta gRPC CompletionQueue 轮询线程数，每个 poller 独占 1 个 ServerCompletionQueue。
# 0 表示自动取 clamp(hardware_concurrency() / 4, 2, 32)；正数使用固定值。
# 承担网络推进、protobuf 请求解析和完成事件处理；不执行业务，不计入 grpc_max_threads。
# 独立 Admin Server 保留同步框架，不创建这些轮询线程。修改后需要重启。
# 环境变量形式：kvcm_service_grpc_cq_thread_num。
kvcm.service.grpc_cq_thread_num=0

# Meta HTTP/gRPC 共享业务池。Admin、健康检查、Debug、Optimizer 保留原执行路径。
# 正数显式指定业务线程总数。0 或省略时取 max(2, ceil(有效 CPU 核数 × 1.5))。
# Linux 启动时按硬件并发数、CPU 亲和性、可见的 cgroup v1/v2 配额取较小值，保留小数核。
# grpc_max_threads 不再为 Meta worker 提供回退值。若要沿用旧的正数预算，请显式设置相同的 worker_thread_num。
# 环境变量形式：kvcm_service_worker_thread_num。
kvcm.service.worker_thread_num=0

# 普通请求等待上限默认 2048，不含正在执行的任务。0 表示无界。
# 有界队列为 KVMeta PutFinish 额外预留每个可处理普通请求的线程一个等待位，达到各自上限时返回 SERVICE_BUSY。
# gRPC 拒绝仍是 transport OK + 业务 SERVICE_BUSY，不等价于原 RESOURCE_EXHAUSTED。
# 环境变量形式：kvcm_service_worker_queue_capacity。
kvcm.service.worker_queue_capacity=2048

# fast_path_ratio 取值 [0, 1)，默认 0.2。快速专属线程数为 ceil(总数 × 比例)，至少留 1 个普通线程。
# 32 核自动分配 48 个业务线程，其中快速专属 10、普通专属 6、共享 32。比例为 0 或总数为 1 时共用单池。
# 普通专属线程取剩余预算和 ceil(总数 / 8) 中的较小值。其余线程优先取快速请求，每次完成后重新选择。
# GetCacheLocation、GetCacheLocationLen、GetCacheMeta 使用快速池。
# StartWriteCache、FinishWriteCache、其他 Meta 和全部 KVMeta 请求留在普通池。两种协议共用相同分配，重启生效。
# 试用版 fast_path_worker_thread_num 已移除，使用时启动报错，请迁移到比例。
# 环境变量形式为 kvcm_service_fast_path_ratio。
kvcm.service.fast_path_ratio=0.2

# 快速池等待队列，启用分池时必须为正数。此时 worker_queue_capacity 只限制普通池。
# 每秒 1 万次、每次 4 块的 Match 负载下，64 个等待位约对应 6.4 ms 的到达量。请按实际突发量和耗时调整。
# 两池独立拒绝，队满返回 SERVICE_BUSY，不转投另一池。
# 分池后 service.request_* 指标增加 path=fast/normal 标签，升级时请核对按这些指标聚合的监控和告警。
kvcm.service.fast_path_worker_queue_capacity=64

# discard_pending（默认）：停止提交，丢弃尚未被 worker 取出的任务并返回 SERVER_NOT_LEADER。
# drain：停止提交，继续准备并检查已接收任务的业务门禁。两者都等待已领取任务及协议收尾。
# 关闭队列前先停止 LeaderElector；其后 Leader-only 请求通常返回 SERVER_NOT_LEADER，不执行写入。
# 环境变量形式：kvcm_service_worker_shutdown_mode。
kvcm.service.worker_shutdown_mode=discard_pending

# 是否开启DebugService服务，可以通过DebugService直接操作集群内部状态
kvcm.service.enable_debug_service=false

# 首次初始化 Registry 时使用的 JSON 文件。完成后以 Registry 为准。
kvcm.startup_config=package/etc/default_startup_config.json

# 删除、系统任务与分层迁移共享的后台线程池总大小，必须大于 1
kvcm.schedule_plan_executor_thread_count=64

# 分层迁移 Prepare/Copy/cleanup 最多同时占用的共享线程池 worker 数；必须满足
# 0 < migration_worker_budget < executor_thread_count
kvcm.schedule_plan_migration_worker_budget=3

# GetHostCacheState 大请求使用的独立有界 metadata query executor。
# worker_count 包含当前 RPC caller；默认 4 表示 caller + 3 个后台线程，设为 1 可禁用并行。
kvcm.meta_query.worker_count=4

# key/投影元素数达到该阈值才进入并行路径；小请求保持串行。
kvcm.meta_query.parallel_threshold=256

# 每个并行任务一次领取的连续元素数，必须不大于 parallel_threshold。
kvcm.meta_query.chunk_size=128

# WriteLocationManager 锁分片配置（合法范围 [1, 4096]，修改后需要重启）。
# 非 2 的幂会自动向上对齐到最近的 2 的幂（例如 37 -> 64、100 -> 128），以便热路径使用位掩码寻址。
# 默认值 128（会话分片）/ 512（location 倒排索引分片）面向 32~128 核节点开箱即用，通常无需手动调整。
# 环境变量形式：kvcm_write_location_manager_session_shard_count / kvcm_write_location_manager_location_shard_count。
kvcm.write_location_manager.session_shard_count=128
kvcm.write_location_manager.location_shard_count=512

# CacheReclaimer 基础采样量，默认 100。GROUP_LRU 按有效 Instance 数计算 Group 预算后重新分配，
# 该模式下此值不是单个 Instance 的硬上限；各模式的预算规则见下文。
kvcm.cache_reclaimer.key_sampling_size_total=100

# 单个采样任务的 key 数和单次删除请求的批大小。
kvcm.cache_reclaimer.key_sampling_size_per_task=1000
kvcm.cache_reclaimer.del_batch_size=1000

# CacheReclaimer 删除 Future 在 delay 结束后可继续抵扣水位的最长时间；到期只关闭 credit，
# 不取消底层删除。默认 60000ms。
kvcm.cache_reclaimer.inflight_delete_timeout_ms=60000

# 无论是否开启自适应回收，统一使用以下两项作为在途删除硬上限（默认 300,000 个 Location、2 TiB）：
# - 未实现自适应回收的存储后端或关闭自适应回收的实例组：按 Instance Group × BaseStorageType 限制水位驱逐；
# - 开启自适应回收的实例组：三路删除按存储实例共享硬上限；存储后端可上报建议的基准在途负载容量，仍受该硬上限约束。
# 可在线修改实例组顶层字段 adaptive_reclaim_locations_scale / adaptive_reclaim_bytes_scale 按倍率缩放基准容量（省略或填 0 使用默认倍率 1.0），
# 以及 adaptive_reclaim_decay_factor 调整每次收到明确 busy 时的乘性衰减系数（范围 [0.5, 1.0]，省略或填 0 使用默认值 0.95，最低衰减至初始窗口的 50%；填 1.0 不降速）。
kvcm.cache_reclaimer.pending_location_limit_per_group_type=300000
kvcm.cache_reclaimer.pending_bytes_limit_per_group_type=2199023255552

# 自适应回收开关在实例组级别通过 InstanceGroup.adaptive_reclaim_enabled 控制（默认 true，可通过 UpdateInstanceGroup 在线切换）。
# 首次本地退避（毫秒），必须为正且不超过下面的单次上限。
kvcm.cache_reclaimer.free_busy_initial_backoff_ms=50
# 单次本地退避上限（毫秒）。达到上限后仍可重试。后端可建议等待更久，整批启动重试的总时限为 30 秒。
kvcm.cache_reclaimer.free_busy_max_backoff_ms=5000
# 全进程共享的重试记录预留上限（字节），默认 1 GiB。首发也占预留。
kvcm.cache_reclaimer.free_busy_retry_memory_limit_bytes=1073741824

# 进程级未完成删除请求数和 bytes 上限。Future 终态前始终占用配额，credit 到期不返还。
kvcm.cache_reclaimer.pending_delete_handler_limit=1024
kvcm.cache_reclaimer.pending_bytes_limit=4398046511104

# 每个来源可独立设置 requests、locations、bytes。0 表示该维度不限。
# 下列为默认值。显式新值优先于对应旧键，原有 GC 和 Reclaimer 的等价进程上限会自动继承。
kvcm.delete_admission.reclaimer_requests=1024
kvcm.delete_admission.reclaimer_locations=0
kvcm.delete_admission.reclaimer_bytes=4398046511104
kvcm.delete_admission.gc_requests=32
kvcm.delete_admission.gc_locations=0
kvcm.delete_admission.gc_bytes=0
kvcm.delete_admission.trim_requests=32
kvcm.delete_admission.trim_locations=0
kvcm.delete_admission.trim_bytes=0

# leader 后台 metadata GC，默认开启。处理超过 grace 的 CLS_WRITING、
# MightExist 明确 missing 的普通 CLS_SERVING 以及 EventReport metadata 回收。
# 在支持幂等删除的后端上，残留 CLS_DELETING 回收还受实例组 gc_deleting_cleanup_enabled 控制（默认 true，可在线更新）。
kvcm.cache_gc.enabled=true
# active round 的 tick 间隔；每个 tick 最多推进一个 backend batch。
kvcm.cache_gc.scan_interval_ms=100
# 一个 full round 完成后的 cooldown，默认 5 分钟；0 表示下一 tick 可开始新 round。
kvcm.cache_gc.round_pause_ms=300000
# backend key 数 hint，同时限制单 tick 两类 action 合计的 Location target 数。
kvcm.cache_gc.scan_batch_size=256
# GC 和水位回收共用的孤儿 WRITING 保护期，从 Location 创建时算起，默认和最小值均为 1 小时。
# 关闭后台 GC 后，水位回收仍遵守该保护期。
kvcm.cache_gc.orphan_writing_grace_period_ms=3600000
# 普通删除与 EventReport metadata action 共用的 GC 在途硬上限，默认 32。
# 一个慢 action 只占一个槽位，全部槽位占满后暂停扫描。
kvcm.cache_gc.max_inflight_delete_requests=32
# 迁移期开关：由常规 GC round 基于 EventReportBackend 当前状态统一回收 metadata；
# 默认开启，但仍受 kvcm.cache_gc.enabled 总开关控制；总开关关闭时保留 legacy 路径。
kvcm.cache_gc.event_report_cleanup_enabled=true
# 是否允许 metadata Recover 期间提交 EventReport 清理；false 时等待该 Instance 恢复完成。
# 只控制统一 GC 的恢复期准入，不切回 legacy、不影响普通 GC；修改后重启生效。
kvcm.cache_gc.event_report_cleanup_during_recover_enabled=true
# 每个 GC tick 最多提交的 EventReport metadata Block key 数；Location 总数仍受 scan_batch_size 限制。
kvcm.cache_gc.event_report_action_batch_size=256

# 可选值有dummy，local，logging；若不配置或配置为空，默认使用local
kvcm.metrics.reporter_type=local

# 传递给metrics reporter的配置值
kvcm.metrics.reporter_config

# 统一监控指标名称前缀（独立于具体监控后端，对应环境变量 kvcm_metrics_prefix）；默认空。
# 未显式配置各后端专用前缀（如 kvcm.metrics.prometheus_prefix 或扩展后端自有前缀）时生效；
# 专用配置优先级高于该统一前缀。logging reporter 配置非空前缀后会按 <prefix>.<name> 输出。
kvcm.metrics.prefix=

# 公共环境变量 tag 映射，格式为 tag名=环境变量名，多个映射用逗号分隔；默认空
kvcm.metrics.env_tag_mappings=

# 若启用的metrics reporter有周期性report任务，指定该任务的唤醒间隔；默认20000
kvcm.metrics.report_interval_ms

# 是否启用元数据和选主 Redis 主动健康探测，默认true；关闭时不创建两类探测线程
kvcm.metrics.redis_health_probe_enabled=true

# 是否开启Prometheus metrics端点（GET /metrics），默认true
kvcm.metrics.enable_prometheus=true

# Prometheus metrics名称前缀；未配置时优先使用 kvcm.metrics.prefix，均未配置时默认 kvcm
kvcm.metrics.prometheus_prefix=kvcm

# Event publisher 配置。log 和 optimizer 默认开启；optimizer.enable=false 可禁用。
# log 默认使用 protobuf_zstd 二进制流式压缩落盘（event_publisher.pb.zst），
# 目录、单文件轮转上限（max_file_size）、保留个数（log_keep_count）、刷盘间隔（flush_interval）
# 与刷盘阈值（flush_threshold）直接复用 logger 配置中 alog.appender.publisherAppender.* 的通用参数；
# 如需临时回退旧的 alog 明文 JSON 模式（COMPAT(legacy-json-event-log)），可将 log.format 设为 "json"。
# - format: "protobuf_zstd"（默认）或 "json"（兼容回退）
# - file_path: 二进制文件路径，为空时自动与 alog.appender.publisherAppender.fileName 同目录并命名为 event_publisher.pb.zst
# - zstd_level: Zstd 压缩等级 1..19（默认 1，极低 CPU 开销）
# - include_event_id: 二进制格式是否写入 32B 随机 event_id（默认 false）
# optimizer.enable=true 时仍需活跃订阅者才采集查询事件，会在现有
# kvcm.service.rpc_port 上注册 OptimizerEventStreamService，不新增监听端口。
# 每个 publisher 的 queue_size 是它自己的发布队列上限；max_subscribers 是并发订阅数上限，
# subscriber_queue_size 是每个订阅者的独立缓冲上限；字段省略时使用下列默认值。
kvcm.event.event_publishers_configs={"log":{"enable":true,"queue_size":10000,"format":"protobuf_zstd","file_path":"","zstd_level":1,"include_event_id":false},"optimizer":{"enable":true,"queue_size":100000,"max_subscribers":4,"subscriber_queue_size":10000}}
```

### Metrics 公共环境变量 tag

`kvcm.metrics.env_tag_mappings` 是独立于 metrics 后端选择的公共配置。
启动时读取指定的环境变量，将实际的 tag key/value 提供给 reporter 和 exporter，
各后端决定如何输出。当前 Prometheus `/metrics` 将它们加入每条已导出指标的 label，
使用 `local` reporter 时也生效；其他后端已接收公共 tag，暂未适配输出。

例如，通过系统环境变量配置映射：

```bash
export APP_WORKSPACE=workspace_a
export APP_DEPLOYMENT=deployment_a
export kvcm_metrics_env_tag_mappings='workspace=APP_WORKSPACE,deployment_name=APP_DEPLOYMENT'
```

也可以在配置文件中设置
`kvcm.metrics.env_tag_mappings=workspace=APP_WORKSPACE,deployment_name=APP_DEPLOYMENT`，
或使用同名的 `-e` 启动参数。源环境变量的值（包括首尾空白）保持原样；
变量不存在或值为零长度字符串时跳过对应 tag。
未配置或配置为空时不添加公共 tag。映射中的 tag 名必须唯一，空名、缺少 `=`、
多余分隔符等语法错误会使配置解析失败。修改映射或源环境变量后需要重启进程。

公共 tag 不参与 MetricsRegistry 的指标标识、查找和删除，`/api/getMetrics`
继续返回 Registry 中的原始 tag。公共 tag 应使用 workspace、deployment_name 等部署维度，
名称经过具体后端转换后不要与已有业务 label 重名，以免使原本不同的序列变得相同。
Prometheus 公共 tag 名称转换后发生重名时，启动解析会输出 ERROR，
打印被覆盖的值和最终生效的值，服务继续启动。配置者应避免重名，不依赖冲突时的覆盖顺序。
Prometheus 的名称转换、冲突和保留 label 处理规则见
[Prometheus 文档](prometheus-zh_CN.md#公共环境变量-tag)。

### KVMeta 通用对象服务

`kvcm.kv_meta.enabled` 默认是 `false`。此时不会创建 KVMeta manager、写会话/Reclaimer 线程或 service adapter，主 gRPC
ServerBuilder 的注册集合也保持不变。设为 `true` 后，KVMeta 与固定 block MetaService 共用
`kvcm.service.rpc_port`，依靠不同的 protobuf service 全名路由，不创建第二个 listener。升主时主服务先完成原有
恢复并放流；KVMeta maintenance worker 在首轮 GC 前完成自身恢复，完成前仅 KVMeta 请求返回 not-ready。

KVMeta instance 应使用专用 Instance Group。group 必须配置 LRU `reclaim_strategy`、合法的
`used_percentage` 和单一 PACE storage tier；非 fallback 的 `CPS_ALWAYS_*` 必须匹配该 tier。
`used_percentage` 是异步回收目标，不是写入硬门槛；
`PutStart` 不锁容量或预留请求字节。KVMeta 按已提交对象的真实字节维护 usage，并由独立 Reclaimer 回收到目标水位。
普通 CacheReclaimer 和 Cache GC 只跳过带完整 KVMeta schema marker 的 instance，不改变普通注册、Admin 或
固定 block KVCache 写入逻辑。完整语义见
[KVMeta EMB Cache 设计](design/kv_meta_object_storage.md)。

### SchedulePlanExecutor 线程与迁移预算

`kvcm.schedule_plan_executor_thread_count` 是删除、系统任务和分层迁移共同使用的进程级线程池总大小；
`kvcm.schedule_plan_migration_worker_budget` 是该线程池内同时运行的 Migration Prepare、Copy 和 cleanup
任务上限，与其他后台任务共享线程池。服务启动时，线程池默认大小为 `64`。面向大节点排空期热块复制的高吞吐场景，
随包提供的 `default_server_config.conf` 与代码级迁移预算默认均设为 `16`（远小于 `64`，留足水位回收/系统任务 worker）。

排空副本复制（`kvcm.replication.*`）走同步 Copy，与常规迁移**共享**该迁移预算。`kvcm.replication.max_concurrency`
只控制副本任务的受理上限，实际并行度仍受 `kvcm.schedule_plan_migration_worker_budget` 约束：只调大前者而不同步
调大后者，多受理的副本会占着目标 GA 与 `CLS_WRITING` 元数据在底层排队，并阻塞常规冷热迁移。两者默认已按高吞吐预设
（`max_concurrency=16`、`migration_worker_budget=16`），调整时须联动，并保证 `migration_worker_budget < executor_thread_count`。
所需并发可按「去重热块数 × 单块拷贝耗时 ÷ 排空窗口」估算（复制量由去重后的热块数决定，不随读 QPS 线性放大）。

同步 Copy 合批使用以下环境变量。`MigrationManager` 构造时读取一次，不动态重载。点号形式优先；未设置时读取大写形式。非法值记录警告并使用默认值。

| 优先名称 | 备用名称 | 默认值 | 有效值 |
| --- | --- | ---: | --- |
| `kvcm.migration.copy_batch_max_uris` | `KVCM_MIGRATION_COPY_BATCH_MAX_URIS` | 64 | 1 至 64 个源 URI |
| `kvcm.migration.copy_batch_max_bytes` | `KVCM_MIGRATION_COPY_BATCH_MAX_BYTES` | 4 GiB（`4294967296` 字节） | 正整数，单位为字节 |

单个 location 超过任一上限时仍单独提交，不拆分该 location。详见[同步复制合批](design/copyga_batching.md)。

两个参数必须满足：

```TEXT
executor_thread_count > 1
0 < migration_worker_budget < executor_thread_count
```

迁移任务可能在 Backend Create、Copy 等存储操作中长时间占用 worker。任务优先级只能决定尚未运行任务的
出队顺序，无法抢占已经运行的迁移任务，因此 Migration budget 必须小于线程池总大小，确保至少有一个 worker
不会被迁移任务占用，可以继续处理水位回收和系统任务。这里不是把线程池静态切分为两部分：没有迁移任务时，
回收和系统任务仍可使用全部 worker。

该约束是进程级 Executor 的启动条件，与启动时是否已经配置 migration strategy 无关；instance group 可在运行期
新增迁移策略，因此不能根据启动时的策略状态放宽校验。`2/1`、`8/3` 是合法配置，`1/1`、`8/8` 和 `8/0`
会导致 `ServerConfig::Check` 或 `CacheManager::Init` 失败。已有单线程自定义配置需要至少调整为 `2/1`。

### GetHostCacheState metadata query executor

`kvcm.meta_query.*` 控制独立于 `SchedulePlanExecutor` 的进程级有界查询池，仅服务大规模
GetHostCacheState metadata read 和 host 投影/归约。线程不会按 instance 或请求创建：所有 MetaIndexer
共享一个 executor，RPC caller 始终参与工作，因此 `worker_count=4` 只创建 3 个后台线程。队列饱和时
请求由 caller 继续执行，不会无限堆积任务。

只有单一 `local` metadata backend 的大批 key 读取会并发；`redis`、`cached` 和其他 backend 保持原有
batch 调用。CPU 投影使用同一有界池。参数约束为：

```TEXT
1 <= worker_count <= 64
0 < chunk_size <= parallel_threshold
```

默认值是 `4/256/128`。`worker_count=1` 是线上回退开关；调大 worker 前应同时对比单请求和并发请求
p99、CPU 与 ReportEvent RT。设计、指标含义、测试命令见
[`design/report_event_performance.md`](design/report_event_performance.md)。

同一个 `migration_config` 中，`strategies` 的 `(source_storage_name, target_storage_name)` 组合必须唯一。
相同 source 迁移到不同 target、不同 source 迁移到相同 target，以及 `hot -> warm -> cold` 级联均可配置；只有
完全相同的 source/target route 会被拒绝。重复 route 无法明确选择各自的 threshold、method、retention 和 Mark
timeout，因此不会使用配置数组顺序作为隐式优先级。

### Leader 并行恢复与 Redis 建连

| 参数 | 默认值 | 范围 | 含义 |
|---|---:|---|---|
| `kvcm.cache_manager.recover_instance_concurrency` | `8` | `1..64` | 单轮同时恢复的 Instance 数，包含调用线程 |
| `kvcm.meta_async_redis.open_concurrency` | `8` | `1..64` | 单个 async Redis backend 内 consumer 连接创建的并发数 |
| `kvcm.redis_client.max_concurrent_connects` | `64` | `1..4096` | 普通 RedisClient 的进程级同时握手上限，包含首次建连、读池懒建及重连 |

这些参数直接读取进程环境变量，超出范围的整数记录告警并回退表中默认值。
下划线形式分别为 `kvcm_cache_manager_recover_instance_concurrency`、
`kvcm_meta_async_redis_open_concurrency`、`kvcm_redis_client_max_concurrent_connects`；也可使用同名带点的
环境变量，带点形式优先；带点形式未设置或无法解析时回退下划线形式，两者均未设置或无法解析时使用
表中默认值。这三项不经过普通 Server 配置文件或 `--env` 解析。
普通握手上限在首次普通 RedisClient 握手时固定，应在启动前配置；修改后重启。
单轮恢复并发在恢复轮次开始时读取，backend 内并发在 `Init` 时读取。
协调 RedisClient 使用独立的固定 4 个握手许可，不占用普通预算，也不受该参数调整。

例如设置恢复并发 8、backend 内并发 8、普通握手上限 32，会使两层 worker 的真实网络握手合计不超过 32。
握手许可等待最多该客户端 URI 的 `timeout_ms`，超时沿既有 Redis 重试策略处理；TCP 与各握手命令也使用
此超时，握手后恢复原有普通命令 I/O 超时设置。排队超时、网络超时和重试分别计时，不是端到端 deadline。
当前 hiredis 的同步 DNS 解析不受此超时限制，解析期间仍占用握手许可。
两类许可都在握手尝试返回时释放，不会在连接建成后一直占用。
主动健康探测直接使用 hiredis 独立连接，不经过 RedisClient，也不占用任一握手预算。

设置两层并发为 `1` 可回退逐 Instance、逐 consumer 建连；两类进程预算仍生效。
连接数与 `async_queue_count` 不因并行而减少，队列 FIFO、失败回收和服务就绪门禁沿用原语义。
首轮部分失败后仍沿用后台恢复重试；单个 Instance 的可传播异常不会阻断其他实例，已启动 worker 会被 join。
Searcher 构造异常后的重试可复用同一 Registry 注册对象、配置和有效直方图边界下已初始化的 Indexer，避免重复建连。
不会把未初始化 backend 发布给请求；底层既有 `noexcept` 函数内部终止行为不在异常恢复保证范围内。
详细顺序及故障边界见 [HA 恢复设计](design/ha_leader_elector.md#43-有界并行恢复)。

### 恢复阶段的 jemalloc arena 轮换（进程环境变量）

单线程恢复会将缓存对象集中分配到一个 arena，后续请求线程在其他 arena 分配更新对象时，旧 arena 中尚未完全空闲的 slab 难以释放、其中的空洞也难以被新分配复用，可能导致 key 数和业务缓存用量稳定而 RSS 持续上涨。

`KVCM_RECOVER_ARENA_ROTATION_ENABLED` 默认 `true`，设为 `false` 可关闭。
这是当前单线程恢复的过渡方案：按非空批次轮换 arena，以改善恢复对象的分配分布。
arena 数量自动读取；未使用 jemalloc、只有一个 arena 或启用 per-CPU arena 模式时不生效。
本功能不调整 arena 数量，也不整理已有碎片；后续共享业务线程池的演进方向记录在
[`MetaStorageBackendManager::AsyncRecoverTask`](../kv_cache_manager/meta/meta_storage_backend_manager.cc) 的 TODO 中。

## CacheManager Initial Config

`instance_group.empty_instance_idle_timeout_seconds` 为非负整数，单位是秒。创建组、读取启动配置和恢复旧注册表时，缺省为 `0`，关闭该组的静默回收。设为正数即可启用，支持热更新。通过 `kvcm_ops create_instance_group` 或 `update_instance_group` 的 `--empty_instance_idle_timeout_seconds` 参数配置。更新时省略参数将保留当前值，指定 `0` 将关闭。支持单进程内存协调，以及使用 Redis 选主并共享 Redis 注册表的主备部署。

Redis 主备沿用原有注册表目录格式。注册表快照不完整时，节点无法升主，也不会启动静默回收。升级后，旧记录缺少超时字段的组默认关闭回收，已保存的正数继续生效。所有组均关闭时，回收器跳过普通实例枚举，已提交的删除继续收尾。回退前先确认自动删除已完成。详见[灰度注意事项](design/idle_empty_instance_gc.md#61-灰度注意事项)。

主备模式下仅进入 Leader 业务层的访问参与续期。排队中的请求和发往 Follower 的 `GetClusterInfo` 无法保活。双层元数据恢复完成后只按内存索引判空，Redis 独有的 key 可能残留。生产环境建议采用天级静默窗口，为旧主异步写入留出时间。启用前请查看[部署要求](design/idle_empty_instance_gc.md#31-当前-pr-的启用条件)和[已知限制](design/idle_empty_instance_gc.md#62-known-issues)。

```TEXT
{
    "storage_config": {
        "type": "file", # 后端类型，可选值file,pace,pace_ssd,mooncake,hf3fs,vcns_hf3fs
        "global_unique_name": "nfs_01", # storage backend的名字，需要全局唯一
        "storage_spec": { # storage spec 需根据不同backend类型相应配置，TODO：具体每个type的spec配置文档
            "root_path": "/tmp/nfs/",
            "key_count_per_file": 8
        }
    },
    "instance_group": {
        "name": "default", # instance group的名字，需要全局唯一
        "empty_instance_idle_timeout_seconds": 0, # 默认关闭，设为正数时按秒计时
        "storage_candidates": [ # storage backend列表，用于指定写入cache数据的候选storage，即写入目标只会从这个列表指定的backend中选择
            "nfs_01"
        ],
        "global_quota_group_name": "default_quota_group", # 暂未使用
        "max_instance_count": 100, # 与该group绑定的instance数量上限
        "quota": { # 该instance group的用量quota配置，该配置与下列行为相关：写入行为，数据回收（逐出）时机
            "capacity": 30000000000, # 属于该instance group的所有instance可使用的总byte size上限，超过该值后会停止分配存储后端（除去EventReport）
            "quota_config": [ # 分storage type的quota值，同样由各个instance的用量累加得到，超过该quota后停止往该storage type的后端写入
                {
                    "storage_type": "file",
                    "capacity": 10000000000
                },
                {
                    "storage_type": "hf3fs",
                    "capacity": 10000000000
                },
                {
                    "storage_type": "pace",
                    "capacity": 10000000000
                },
                {
                    "storage_type": "pace_ssd",
                    "capacity": 10000000000
                }
            ]
        },
        "cache_config": {
            "reclaim_strategy": {
                "reclaim_policy": 1, # 控制reclaim策略，目前只支持1：LRU
                "trigger_strategy": {
                    "used_percentage": 0.8 # 控制数据用量水位，当用量达到或超过quota * percentage时将触发回收（逐出）
                },
                "delay_before_delete_ms": 1000, # 控制从提交删除请求到实际执行删除动作的间隔，类似于租约概念
                "group_lru_location_read_batch_size": 256, # Group LRU 初筛窗口的 key 数
                "max_slices_per_group": 32, # 单个 Local 实例采样分区数和 Group LRU 并行初筛路数的上限
                "instance_reclaim_budget_policy": 2 # 2=GROUP_LRU（默认，跨 Instance 按访问时间逐出）；0=USAGE_PROPORTIONAL；1=FIXED_PER_INSTANCE
            },
            # cache_prefer_strategy与storage candidates一起控制storage backend选择策略，可选值如下：
            # enum class CachePreferStrategy {
            # CPS_UNSPECIFIED = 0,
            # CPS_ALWAYS_3FS = 1, 只选择HF3FS类型的backend，否则写入报错
            # CPS_PREFER_3FS = 2, 优先选择HF3FS类型的backend，允许fallback到其他type
            # CPS_ALWAYS_MOONCAKE = 3,
            # CPS_PREFER_MOONCAKE = 4,
            # CPS_ALWAYS_TAIR_MEMPOOL = 5,
            # CPS_PREFER_TAIR_MEMPOOL = 6,
            # CPS_ALWAYS_VCNS_3FS = 7,
            # CPS_PREFER_VCNS_3FS = 8,
            # CPS_ALWAYS_TAIR_MEMPOOL_SSD = 9,
            # CPS_PREFER_TAIR_MEMPOOL_SSD = 10,
            # };
            "cache_prefer_strategy": 2,
            "meta_indexer_config": {
                "max_key_count": 1000000, # 单个meta indexer的key数量上限，同样影响reclaimer的逐出水位计算
                "mutex_shard_num": 16,
                "batch_key_size": 16,
                "meta_storage_backend_config": { # 元数据 backend，可选 local / redis / cached
                    # Redis示例：
                    # "storage_type": "redis",
                    # "storage_uri": "redis://your_auth_token@redis-host:6379/?db=3&client_max_pool_size=32"
                    "storage_type": "local",
                    "storage_uri": "local://?capacity=64",
                    "memory_primary": false # 默认关闭；仅 cached + local + async_redis 可开启
                }
            }
        },
        "user_data": "{\"description\": \"Default instance group for KV Cache Manager\"}",
        "version": 1
    }
}
```

`cached` 元数据后端默认使用本地缓存并异步写入 Redis。`--meta_storage_backend_config 'cached,redis://host:6379/?db=4&cluster_name=example'` 使用[元数据后端默认值](design/kvcm_env_startup_bootstrap.md#instance-group)。需要同步写入时，显式设置 `persistent_type=redis`。

`storage_uri` 中的 `client_max_pool_size` 限制每个元数据 Redis 后端的连接池大小。缺省或非正值使用 `32`，显式正值优先。`redis` 后端使用该池执行读写，`async_redis` 后端仅用它执行读取，异步写入使用独立连接。连接按需创建。后台回填与回收读取共享连接池，池满时请求会等待。回填线程数 `KVCM_RECOVER_WORKER_COUNT` 仍默认 `16`，实际线程数受池上限和 `32` 的共同限制。

#### 本地索引自动配置

`local` 和 `cached` 按实例组管理 Master 本地索引内存。组内每个实例有独立的 LRU，所有实例共享一份预算，不按实例数均分。空闲额度可由任一实例使用。可按组开启下述索引水位保护。纯 `redis` 后端不占这份预算。存储后端的数据容量仍由 `quota` 管理。

| 配置位置 | 参数及默认值 | 作用 |
| --- | --- | --- |
| Master 启动配置 | `kvcm.max_total_index_capacity_ratio=0.80` | 所有组预留的本地索引容量之和最多占内存基数的 80%。固定容量和自动容量都计入，每组只计一次。 |
| 实例组存储 URI | `capacity=auto` | 自动计算组容量并向下取整到 MiB，不足 1 MiB 时拒绝。也可指定固定的正整数 MiB。 |
| 实例组存储 URI | `group_index_capacity_ratio=0.75` | 自动组容量等于内存基数乘以此比例，计算时无需再乘总预算比例。固定容量时忽略此比例。 |
| 实例组存储 URI | `num_shard_bits=auto` | 新建 LRU 时按每片至少 2 MiB 选择最大的分片位数，容量不足 2 MiB 时使用一片。可固定为 0～19。 |
| 实例组存储 URI | `enable_index_watermarks=false` | 设为 `true` 时启用以下三个水位。组用量按组内各实例的 LRU 已用字节数求和。 |
| 实例组存储 URI | `index_reclaim_ratio=0.60` | 组用量达到组容量的 60% 时触发回收。 |
| 实例组存储 URI | `index_stop_write_ratio=0.90` | 组用量达到组容量的 90% 时暂停全组新增写入。 |
| 实例组存储 URI | `index_resume_write_ratio=0.80` | 停写后，组用量降至组容量的 80% 或以下时恢复写入。此时仍可能继续回收。 |

Master 恢复已保存的组时，会沿用旧参数 `index_capacity_ratio` 的值。新建组、修改存储 URI 或使用新版 `kvcm_ops` 从环境变量初始化时，请改用 `group_index_capacity_ratio`。这些入口会拒绝旧参数名。

**容量计算**

Master 总预算和自动组容量使用相同的内存基数，取 Linux cgroup v1/v2 的最小有限内存上限与 `/proc/meminfo` 中 `MemTotal` 的较小值。cgroup v1 同时检查 `memory.stat` 中的 `hierarchical_memory_limit`。各比例均为大于 0 且不超过 1 的十进制数，最多六位小数，须满足 `index_reclaim_ratio <= index_resume_write_ratio < index_stop_write_ratio`。容量和分片位数可独立省略，省略即自动计算。

Master 通过非空的 `KUBERNETES_SERVICE_HOST` 识别 Kubernetes 环境。读不到有限的 cgroup 上限时，非 Kubernetes 环境使用 `MemTotal`。在 Kubernetes 中，如果容器看不到内存控制器挂载，内核提供 `rich_container_enable` 接口（值为 1 或无读取权限），且 `MemTotal` 小于可见 NUMA 节点内存之和，Master 将 `MemTotal` 视为容器内存，按它计算自动容量并校验所有组的总预算。NUMA 节点的内存只用于比较。升级前请核对已有组的总额度，超出预算会导致恢复失败。

没有可用基数时，每个自动容量组使用 64 GiB，显式容量保持不变。Master 记录告警并跳过总预算比例校验。小容器或多组部署请显式设置合适的容量，避免各组预算之和超过可用内存。

例如内存基数为 100 GiB，总预算默认为 80 GiB。A 组使用 `local://?group_index_capacity_ratio=0.70`，建组时占用 70 GiB 预算。再创建 20 GiB 的 B 组会返回 `INVALID_ARGUMENT`。若 A 组两个实例合计只用了 20 GiB，可先将 A 组的 URI 更新为 `local://?group_index_capacity_ratio=0.60&enable_index_watermarks=true`，再创建 B 组。A 组此时的容量为 60 GiB，已启用索引水位。两个实例合计用到 36 GiB 时触发回收，达到 54 GiB 时停写，降至 48 GiB 或以下时恢复写入。

**创建和更新**

建组即预留额度，空组也计入预算，实际内存按需使用。固定和自动容量合并计算，更新时用新额度替换旧额度，允许恰好用完总预算。恢复时，配置与旧版内置模板完全一致的 `default` 组按 64 MiB 计入预算，注册表中的原配置保持不变。其他同名组沿用各自的容量策略。缩容前重新统计组内 LRU 用量，超过新额度时拒绝更新。配置保存成功后，新水位立即生效，已有实例的 LRU 容量上限同步调整为新组额度。删除本地索引组，或在本地索引与纯远端索引之间切换前，需要先移除实例并等待清理完成。

启用 [RocksDB 主备复制](design/metadata_replication.md) 时，热接管会将已有的本地索引纳入组预算，并在开放服务前刷新组用量。修改组的存储 URI 会影响接管时的配置校验。主备配置或复制指纹不一致时，接管会被拒绝，需按复制流程重建基线。

在线扩容和缩容使用相同的分配方式。每个实例保留现有分片数量和 Key 位置，用新组额度减去该实例 LRU 的总用量，把剩余字节均分到各分片，再加上各分片已用字节。除不尽的字节按分片编号依次分配。各实例仍共享同一份组额度。

调容本身不逐出索引。若保存配置期间的在途写入使某个 LRU 的用量超过新额度，则按各分片已用字节的比例分配上限，启用索引水位后会按更新后的组用量判断停写和回收。建议缩容时预留写入空间。若某个 LRU 已用完新额度，空分片可能分到零字节。其他分片释放的空间不会自动转给它，需再次调整容量才能重新分配。新建或重启时，空 LRU 按当时配置重新均分容量。

**回收和停写**

Master 约每 5 秒采样各实例的 LRU 用量并按组汇总。新组和升级恢复的存量组默认关闭索引水位。关闭时仍统计用量、校验容量预算、限制各实例 LRU 容量，并按原有存储和 Key 数量配额回收。多个实例的合计用量可能超过组额度。

在组的存储 URI 中指定 `enable_index_watermarks=true` 即可启用，例如 `local://?capacity=4096&enable_index_watermarks=true`。配置保存后立即按当前用量判断水位。关闭或移除开关会解除索引停写并停止新的索引回收，已经提交的异步删除仍会执行。

普通 KV Cache 组按以下顺序回收。KVMeta 使用独立的回收调度。

1. 组索引达到回收水位时，Reclaimer 优先从本地索引中选取可回收位置，删除相应后端数据及索引。每组每轮最多选取 10,000 个 Key，每个删除请求最多 1,000 个 Key。较小的 `del_batch_size` 仍然有效。实际数量受可用样本、策略和删除窗口限制。
2. 同组本轮异步删除完成后，只要有请求成功或部分成功，就重新采样该组，按实际用量判断是否恢复写入。仍达回收水位时继续回收。如果仅部分成功且用量没有下降，则等待下一次采样再试。其他组在此期间可独立推进。默认停写后降至 80% 即恢复写入，低于 60% 才停止索引回收。
3. 索引低于回收水位或本轮采样没有可删位置时，继续检查原有存储和 Key 数量配额。没有可删位置时，本组索引回收等下次采样再试。恢复期间，普通配额回收仍可从持久层采样。

请配置可用的 `reclaim_strategy`。Reclaimer 跳过上报端自主管理的位置。如果这些位置的索引持续占用预算，停写可能持续，需要通过删除上报、缩小全量快照或生命周期清理来释放空间。详见 [ReportEvent 快照](design/report_event_snapshot_uri_version.md)。

停写期间，需分配新位置的 `StartWriteCache` 返回 `REACH_MAX_ENTITY_CAPACITY`，KVMeta 的 `PutStart` 返回 `RESOURCE_EXHAUSTED`。纯命中、读取和已有写会话的完成不受此检查限制。`cached` 的后台恢复在批次间暂停回填，恢复写入后继续。

**监控与保护范围**

按 `instance_group` 标签查看 `cache_manager_group.index_capacity_bytes`（组额度）、`cache_manager_group.index_usage_bytes`（最近采样用量）和 `cache_manager_group.index_write_stopped`（1 表示停写）。用量不等于进程 RSS。写入只检查采样状态，不逐请求预留字节，采样间隔和在途请求会造成短时超限。请为线程、队列、分片等额外开销留出内存，水位不能保证避免 OOM。

**重启和升级**

在线改变容器限额不会自动重算。重启时按当时的内存基数重新核算各组。若各组容量之和超出总预算，注册表会拒绝整批恢复，Master 无法就绪。请在缩减内存前调小组容量，或先恢复足够的内存预算再启动。待删除实例会保留 ID，清理尚未绑定索引时可仅调小原组的 `capacity` 或 `group_index_capacity_ratio`。升级前请检查所有计入预算的组，包括空组和内置的 `default` 组。滚动升级时先升级所有 Master 再启用新参数。参见[环境变量初始化](design/kvcm_env_startup_bootstrap.md)。

新建组或修改存储类型、URI 时，上表各 URI 参数最多出现一次，参数名不可转义。恢复旧配置时忽略转义参数名，重复参数取最后一个值。旧记录中无法解析的容量或分片位数沿用旧默认值 65536 MiB 或 15，并告警。能解析但越界的值仍会阻止恢复。更新时保留 URI 中其余连接参数和后端选项。用 [get_instance_group](api/admin_service.md#get-instance-group) 查看组策略，用 [get_instance](api/admin_service.md#get-instance-info) 核对已有 LRU 的容量和分片位数。

`meta_storage_backend_config.memory_primary` 默认 `false`，保持原双写顺序。开启示例：

`local` 元数据后端可在 `storage_uri` 中单独设置 `num_item_mutex_shard_bits`（默认 16，最大 24）；
它不改变 LRU 的 `num_shard_bits`。锁数量为 `2^num_item_mutex_shard_bits`，每个 local backend 默认约需 3.5 MiB 的固定内存；提高位数会相应增加内存占用。

```json
{"storage_type":"cached","storage_uri":"redis://redis-backup:6379/?persistent_type=async_redis&cache_type=local&capacity=4096&async_max_size=102400","memory_primary":true}
```

启动保留 Redis Open 与辅助计数恢复；Init 完成后即可读写，全量回填异步进行。Recover 期间未回填 key 的读取及
Upsert/部分删除的写前补齐仍可能依赖 Redis；Recover 保持原有 Redis-first 条件双写和队列反压，Redis 写未接受时
不会更新 local。全量回填完成并进入 Running 后，普通写切换为 local-first，Redis 只做有界异步备份，队列满不等待、
丢弃新备份。
`async_max_size` 按每队列 key 操作数计量，metadata 占一个容量单位；不额外估算 payload 字节或维护 in-flight
字节额度。新模式不使用 `async_enqueue_timeout_ms` 等待 Running 阶段的备份容量；Recover 阶段的 Redis 主写
仍沿用该超时。Running 阶段备份入队失败不回退 local，也不改变普通写结果。物理删除与回滚复用原有锁外
`Sync` 和 RedisClient 有限重试，
不新增队列级粘性失败状态；`Sync` 不占用 MetaIndexer shard mutex。
观察 `async_dropped_key_count` 和 `async_dropped_metadata_count`；两者按采集周期清零。
普通写成功不承诺 Redis 持久化，重启可能丢新增、回退逻辑删除。无自动补齐/在线热切换；所有可接管服务和运维工具升级后才可开启。
开启或关闭前按 [设计文档](design/meta_memory_primary_async_backup.md) 执行停写、备份校准及重建。
kvcm_ops 的 CLI 参数为 `--meta_storage_backend_config 'cached,redis://redis-backup:6379/?persistent_type=async_redis,true'`，
旧的一段/两段参数仍可使用，GET→编辑→PUT 会保留该字段。

`instance_reclaim_budget_policy` 选择同一 Group 内如何逐出，Admin API 和 `kvcm_ops` 使用枚举名，Registry JSON 持久化整数：

| 模式 | 值 | 行为 |
|---|---|---|
| `GROUP_LRU` | `2` | 默认。各 Instance 提供候选，按访问时间统一排序，优先尝试删除最冷的 block |
| `USAGE_PROPORTIONAL` | `0` | 按当前超水位维度的用量分配预算，跨轮轮转执行，避免有预算的小 Instance 长期轮不到 |
| `FIXED_PER_INSTANCE` | `1` | 固定 per-instance 预算，按原注册表顺序执行 |

三种模式都在 Group/Type credit 已使水位恢复后停止，不以清空无流量 Instance 为目标。配置缺字段时进入 `GROUP_LRU`；已有显式 `0`、`1` 不会被默认值覆盖。GET→修改无关字段→UPDATE 应保留返回的模式。`GROUP_LRU` 仅允许 `reclaim_policy=POLICY_LRU` 或 `POLICY_UNSPECIFIED`，不支持与 LFU / TTL 组合。

容量比例模式中，服务级 `key_sampling_size_total` 和 `del_batch_size` 仍限制每个 Instance 的单次采样 / 删除预算，倾斜产生的超额份额留给后续轮次。Group LRU 则将两者作为单 Instance 基准，按有效 Instance 数 `N` 计算理论总量 `S*N`、`B*N`，在 Group 内统一选择 victim；一次请求仍不超过 `B`，同一 Instance 一轮可以收到多次请求。它不承诺每轮必须删满理论预算。

`cache_config.reclaim_strategy.max_slices_per_group` 按 InstanceGroup 限制单个 Local 实例的采样分区数（含迁移采样）和 `GROUP_LRU` 的并行初筛路数。取值为 `1` 到 `64`，缺省或 `0` 使用 `32`。实际并行度还受共享线程池、活跃组数和空闲 worker 数限制，向下取 2 的幂。例如配置 `6` 时最多用 4 路。Local 采样还会按样本量减少分区，每个分区至少分到 256 个采样名额才拆分。设为 `1` 时该组单个 Local 实例不拆分，初筛串行，同组多实例及 Redis 分批采样仍可并行。

`cache_config.reclaim_strategy.group_lru_location_read_batch_size` 按 InstanceGroup 设置 Group LRU 的 Location 初筛窗口。取值为 `1` 到 `65536`，缺省或 `0` 使用 `256`。采样分片、删除目标和提交复核批量保持不变。

例如将 `test_group` 的分片上限调到 8 路，初筛窗口调到 1024 个 key，其他组保持原值。

```bash
python3 -m kvcm_ops update_instance_group -n test_group --max_slices_per_group 8 --group_lru_location_read_batch_size 1024
```

这两项配置在调度器下次刷新组快照后生效，已排队和执行中的轮次沿用原快照。CLI 更新时省略参数会保留现值，传 `0` 恢复默认值。直接调用 `UpdateInstanceGroup` 时需传完整配置，旧客户端若丢失字段会恢复相应默认值。

多个 Instance 冷序交错、恢复期间需要回查 Redis 时，调大窗口可以减少串行请求，也会增加单批内存和末批多读的 key 数。可对比 `group_lru_eligibility_read_batch_count` 和 `group_lru_eligibility_read_key_count` 的增量。

Group LRU 及恢复期采样相关进程级参数（未特别注明时均须为正整数）：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `kvcm.cache_reclaimer.group_lru_max_sampling_size` | `65536` | 单个 Group 一轮的总采样名额上限；不足以覆盖全部 Instance 时按队列轮转采样子集 |
| `kvcm.cache_reclaimer.group_lru_min_sampling_ratio` | `4` | 采样 / 删除基准的最小倍数；新模式使用 `S=max(S_cfg, B_cfg*ratio)`，不改变旧模式的共享预算。显式设为 `1` 可用于低采样比例对照，但可能提前选中其他 Instance 的较新数据 |
| `kvcm.cache_reclaimer.group_lru_recover_sampling_ratio_pct` | `125` | 仅 Group LRU 生效：组内存在处于持久层异步恢复中（`Recover`）的有效 Instance 时，将单 Instance 采样预算封顶在 `ceil(B_cfg * pct / 100)`（默认 1.25 倍，如 `1000 → 1250`），避免恢复期高 RTT 过度抽样；`0` 表示关闭封顶，非零须 `>= 100` |
| `kvcm.cache_reclaimer.recover_key_sampling_size_per_task` | `250` | 对 Group LRU 与旧/Fair 模式均生效：当 `key_sampling_size_per_task > 0` 时，将处于异步恢复中（`Recover`）的 Instance 单采样任务 key 数封顶为 `min(per_task, 250)`，便于与 Redis `randomkey_batch_num`（默认 `250`，`randomkey_early_return_pct` 默认 `90`）对齐并提高采样并行度；`0` 表示关闭限制 |
| `kvcm.cache_reclaimer.group_lru_max_delete_requests_per_round` | `128` | 单个 Group 一轮尝试提交的非空删除请求数上限；Executor 拒绝的请求也计数 |

Group LRU 按实际采到并去重的 key 数计算本轮删除目标。采样裁剪、采样不足、重复和 Instance 收集失败会缩小目标，非空样本至少有一个名额。先按全局 LRU 排序，再从最冷端分批检查 Location，选满即停。合格率低时不再按合格数缩批，合格 key 可能全部入选。提交前仍复核副本状态、水位和额度。

单次 Instance 采样仍小于 `65536`。纯 Local 或 cached 恢复完成且实际采样后端为 Local 时，同一 Instance 使用一个采样任务，不因提高采样预算而并行拆分；纯 Redis、恢复中的 cached 保留有界任务拆分，不同 Instance 仍可并行。采样按“一半基础份额、一半按 key 数分配”扩大冷候选覆盖，不是严格全量 LRU。详见 [Group LRU 设计](design/cache_reclaimer_group_lru.md)。

升级和回滚需注意：缺字段的旧 Registry 数据会采用新默认值；希望保持旧模式的 Group 应提前明确配置 `0` 或 `1`。旧 proto3 客户端会省略隐式零值，若需显式选择 `USAGE_PROPORTIONAL`，应升级到支持该字段 oneof 存在性的客户端，或使用明确携带字段的 Admin JSON。旧二进制不保证识别 `2`，回滚前应把新模式切回旧模式并回读确认。历史 LFU / TTL 配置若缺少模式字段，也应先明确选择旧模式或切为 LRU。

### TairMempool

TairMempool DRAM 使用 `pace`（proto `ST_TAIRMEMPOOL`），LocalSSD 使用
`pace_ssd`（proto `ST_TAIRMEMPOOL_SSD`，同时要求 `media_type=5`）。两类 storage
仍使用 `pace://` 数据面 URI，但 quota、类型水位和迁移触发用量分别统计。旧的
`ST_TAIRMEMPOOL + media_type=5` 配置仍可读取，迁移到新类型后才能获得独立 SSD 水位。

HTTP 超时参数配置在 `storage_spec` 中（Admin API 对应 `storage.tair_mem_pool`）：

| 参数 | 用途 | 默认值 |
|---|---|---|
| `timeout` | 分配、删除、同步复制、容量和节点查询 | 必填，示例为 5 秒 |
| `health_check_timeout` | 健康探测 | 1 秒 |

`allocate_concurrency` 控制 PACE 批量分配的并行度，默认 `0`，表示自动使用可用 CPU 数的两倍，
通常无需配置。显式正数范围为 `1..64`，自动值不受 `64` 限制；DRAM 和 SSD 均适用。
后端先合并相同大小的请求，再使用共用线程池分波调用原有 `Create`；例如 20 个 spec 有 3 种大小，
成功路径只需 3 次 PACE 分配。每波最多提交实际并发度个任务，设为 `1` 即批内串行。
任一任务失败后不再提交后续波次，仍等待本波所有任务完成，返回已成功的 URI 供原有流程回滚。

分配池大小默认是可用 CPU 数的两倍；Linux 优先读取 affinity/cpuset，否则使用
`hardware_concurrency()`，无法读取时为 2 个线程。沿用 SDK 的 autil 线程池入队和关闭语义，
队列容量参数为 64；队列忙时提交可能等待，HTTP `timeout` 不含排队时间。
单一大小组的迁移批次仍直接调用 `Create`，不经过该分配池。多个大小组则通过一次 `CreateBatch` 提交。
非 PACE 后端若未覆盖 `CreateBatch`，按组串行分配，首个失败后不再分配后续组。

若 `W` 个 Prepare 同时对同一 PACE 目标调用 `CreateBatch`，单批每波的任务数上限取大小组数与
`allocate_concurrency` 实际值中的较小者。各批次相加，最坏为 `W` 乘以 `allocate_concurrency` 的实际值。
例如，若 `kvcm.replication.prepare_workers=4`、`allocate_concurrency=8`，且四个批次各有至少 8 个大小组，
排空 Prepare 最多有 32 个任务同时竞争分配池。
这是任务数上界，不是后端实测并发；池内同时执行的任务数还受分配线程数限制，其余任务可能排队或等待入队。

排空 Prepare 使用独立的 `kvcm.replication.prepare_workers`，默认 `1`，范围为 `1..16`；
`kvcm.replication.max_concurrency` 另行限制已受理的副本 location 数，不直接限制分配任务数。
后台分层迁移的 Prepare 受 `kvcm.schedule_plan_migration_worker_budget` 约束，与 Copy 和清理任务共享该预算。
估算对同一目标的压力时，应计入两路 Prepare、同步 Admin 迁移和普通写入。降低外层 Prepare 并发或
`allocate_concurrency` 可减少分配池竞争；设为 `1` 只使单个批次串行，不是目标后端的全局限流。

Registry JSON 的 `storage_spec.allocate_concurrency` 与 Admin API 的
`storage.tair_mem_pool.allocate_concurrency` 都允许省略或设置为 `0`，表示自动并发。
配置序列化保留 `0`，不写入当前机器计算出的并发度。`kvcm_ops` 的 `pace` / `pace_ssd`
子命令支持 `--allocate_concurrency`，更新时省略该参数会保留已有值，显式 `0` 恢复自动并发。

启用独立 SSD 类型时还需遵守以下配置约束：

- 使用 `kvcm_ops add_storage ... pace_ssd` 创建一个新的、全局唯一的 Storage；不要把已有
  `pace` Storage 原地更新为 `pace_ssd`。Storage 类型会写入 CacheLocation 和用量账本，
  服务端会拒绝同名 Storage 的类型变更。
- 显式分层时，`pace` 和 `pace_ssd` 可以分别设置分类型额度。

  类型水位只遍历这里显式出现的类型；缺少 `pace_ssd` 时不会形成 SSD 类型水位和容量上限，
  缺少迁移源 `pace` 时迁移规则不会触发。
- SSD 仅作为迁移目标时，不要求放入 `storage_candidates`；迁移规则按
  `target_storage_name` 精确选择它。若需要把普通新写入直接落到 SSD，则必须把 SSD Storage
  放入 `storage_candidates`，并使用 `CPS_ALWAYS_TAIR_MEMPOOL_SSD` 或
  `CPS_PREFER_TAIR_MEMPOOL_SSD`。
- `pace` 和 `pace_ssd` 的数据面 URI scheme 都是 `pace://`。`pace_ssd` 只用于配置、计量
  和选择，不能生成 `pace_ssd://` URI。

详细升级顺序和回滚限制见 [Breaking Changes](BREAK_CHANGE.md#tairmempool-ssd-独立-storage-type)。

### 按后端容量设置分类型额度

每个存储类型默认按 `capacity`（字节）限额。开启自动额度时显式设置
`mode: "auto"` 和 `ratio`（大于 0 且不超过 1），例如
`{"storage_type": "pace_ssd", "mode": "auto", "ratio": 0.5}`。额度等于 Group
关联的同类型后端总容量乘以该比例。后端需支持容量查询。透明分层取池内 DRAM 和 SSD
总量的较大值，显式分层分别计算 DRAM 和 SSD。Group 总额度 `quota.capacity=-1`
关闭总字节限制，各类型额度仍生效。

计算时只计入已注册的关联存储。某个类型没有已注册的关联后端，或其中任一后端尚未取得容量时，
该类型暂停新分配，并跳过按该类型额度触发的回收。
取得容量后，刷新失败的后端保留最近的有效值。Admin Get/List 的 `runtime_quota`
可查看当前有效额度，整对象回写时按 `quota` 更新配置。

## Logger Config

服务启动时读取环境变量 `kvcm_logger_access_log_payload_mode`，默认 `metadata`，只记录时间、客户端 IP、trace ID、request ID、接口、状态码和耗时。
设置为 `full` 时记录请求和响应，`ReportEvent` 和 `GetHostCacheState` 默认记录摘要。
`KVCM_REPORT_EVENT_FULL_ACCESS_LOG=true` 和 `KVCM_GET_HOST_CACHE_STATE_FULL_ACCESS_LOG=true` 分别启用对应接口的完整日志，包括全局为 `metadata` 时。
已有配置文件里的 `kvcm.logger.access_log_payload_mode` 仍可用，环境变量优先。
HTTP 回包仍使用完整的 protobuf JSON。

```TEXT
alog.rootLogger=INFO, rootAppender
alog.max_msg_len=20480

alog.appender.rootAppender=FileAppender
alog.appender.rootAppender.fileName=logs/kv_cache_manager.log
alog.appender.rootAppender.layout=PatternLayout
alog.appender.rootAppender.layout.LogPattern=[%%d] [%%l] [%%p:%%t] %%m
alog.appender.rootAppender.async_flush=true
alog.appender.rootAppender.flush=false
alog.appender.rootAppender.compress=false

alog.logger.access=INFO, accessAppender
inherit.access=false
alog.appender.accessAppender=FileAppender
alog.appender.accessAppender.fileName=logs/access.log
alog.appender.accessAppender.layout=PatternLayout
alog.appender.accessAppender.layout.LogPattern=%%m
alog.appender.accessAppender.async_flush=true
alog.appender.accessAppender.flush_threshold=100
alog.appender.accessAppender.flush_interval=100
alog.appender.accessAppender.compress=false
alog.appender.accessAppender.max_file_size=256
alog.appender.accessAppender.log_keep_count=20

alog.logger.metrics=INFO, metricsAppender
inherit.metrics=false
alog.appender.metricsAppender=FileAppender
alog.appender.metricsAppender.fileName=logs/metrics.log
alog.appender.metricsAppender.layout=PatternLayout
alog.appender.metricsAppender.layout.LogPattern=%%m
alog.appender.metricsAppender.async_flush=true
alog.appender.metricsAppender.flush_threshold=10240
alog.appender.metricsAppender.flush_interval=100
alog.appender.metricsAppender.compress=false
alog.appender.metricsAppender.max_file_size=512
alog.appender.metricsAppender.log_keep_count=10

alog.logger.publisher=INFO, publisherAppender
inherit.publisher=false
alog.appender.publisherAppender=FileAppender
alog.appender.publisherAppender.fileName=logs/event_publisher.log
alog.appender.publisherAppender.layout=PatternLayout
alog.appender.publisherAppender.layout.LogPattern=%%m
alog.appender.publisherAppender.async_flush=true
alog.appender.publisherAppender.flush_threshold=10240
alog.appender.publisherAppender.flush_interval=100
alog.appender.publisherAppender.compress=false
alog.appender.publisherAppender.max_file_size=256
alog.appender.publisherAppender.log_keep_count=20

alog.logger.console=INFO, consoleAppender
inherit.console=false
alog.appender.consoleAppender=ConsoleAppender
alog.appender.consoleAppender.layout=PatternLayout
alog.appender.consoleAppender.layout.LogPattern=[%%d] [%%l] [%%p:%%t] %%m
```
