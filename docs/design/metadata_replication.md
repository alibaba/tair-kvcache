# 元数据异步复制

同一组由一个主节点和 1 至 5 个热备组成。主节点处理读写，热备可选承接四类查询。每台机器都有独立的 Local 内存索引和本地 RocksDB。Redis 或 [Nacos](nacos.md#元数据主备复制) 协调选主与服务发现。复制默认关闭，开启后仅支持固定块元数据，与 KVMeta 变长对象接口互斥。

主节点的普通写请求无需等待备机。**主机故障时，已经返回成功但尚未复制的修改可能丢失。** 备机内存与磁盘分别记录进度，磁盘落后不妨碍健康内存接管。关于启动、选主和恢复，见[元数据故障切换与恢复](metadata_failover_recovery.md)。

## 1. 数据路径

```mermaid
flowchart TB
    caller["调用方"] -->|读写| primary["主 MetaIndexer / Local"]
    primary -->|成功的修改| snapshots["有界快照队列"]
    snapshots --> prepared["后台编码一次，共享字段字节"]
    prepared --> primarydisk["主 RocksDB 写队列"]
    prepared --> window["按通道编号的复制窗口"]
    window -. 批量 gRPC .-> receiver["备机复制入口"]
    receiver --> hot["备 Local 内存索引"]
    caller -. 可选只读查询 .-> hot
    hot -. 内存应用进度 .-> window
    hot --> disk["备 RocksDB 写队列"]
    disk -. 磁盘进度与备份质量 .-> receiver
```

1. 主机的普通查询直接读 Local。写操作在 MetaIndexer 分片锁内修改 Local，对成功项预留预算、构造快照并登记顺序。预留预算和入队分别获取一次队列锁，两次之间构造快照。读改写产生的临时位置表和属性表直接转交给编码任务，`Put` 保留原表供主机计数。快照通过共享指针保留已发布的 Location，后续修改须替换对象，避免改动已排队的快照。
2. 写入空队列时只唤醒对应的编码线程。`MetadataEncodingPipeline` 在分片锁外复用 `RedisLocationCodec` 编码 Location 与属性。复制窗口与本机 RocksDB 的 `SubmitPrepared` 共享同一份只读字段字节，各自完成网络或磁盘封装。
3. 发送线程按通道批量发送 `Put`、`Upsert`、`Delete` 和 `DeleteLocations`。备机直接应用已确定的字段变更，无需重新执行写会话、分配空间或触发回收。
4. `MetadataReplicaStore` 按本次新增、替换和移除的位置更新统计，仅在整条替换或整条删除时遍历全部旧位置。内存应用成功后推进进度，将批次中的有效变更直接交给 `SubmitReplicationBatch` 异步备份。即使磁盘队列已满，健康的内存复制仍可继续。

RocksDB 使用 Put 写完整字段、Merge 更新字段或删除指定位置、Delete 删除整条记录。备机把同批数据与源进度 `R/<lane>` 放入同一个 WriteBatch，后台完成后更新磁盘进度。

### 热备只读与 Proxy 接入

备机查询连续前缀时，遇到首个缺失或没有可用位置的 Key 即停止读取。普通批查和反向滑窗仍按各自语义执行。

开启复制后，节点必须成功监听 Meta 和 Admin 两个 HTTP 端口。任一端口启动失败，节点会在参与选主前退出。

通过各节点 Admin 端口的 [`POST /api/checkHealth`](../api/admin_service.md#check-health) 查询读写资格。复制模式下可按下表分流。发现接口 `GetManagerClusterInfo` 仍只公布 Ready 主节点地址，备机地址需要由部署配置或节点上报提供。已有客户端无需改变路由。

| `is_leader` | `read_ready` | Proxy 可以发送的请求 |
|---|---|---|
| true | true | 主节点读写，包括写会话、删除和管理操作 |
| false | true | 仅下列四个 MetaService 查询 |
| false | false | 暂停分流，重新发现可用节点 |

- HTTP 和 gRPC 共用白名单，包含 `GetCacheLocation`、`GetCacheLocationLen`、`GetCacheLocationsByBackend` 和 `GetCacheMeta`。同名的 Admin 接口仍按原权限处理。备机拒绝 `StartWriteCache`、`FinishWriteCache`、删除、注册和事件上报等请求，返回 `SERVER_NOT_LEADER`。
- 备机直接读取本机 Local，按 Instance 隔离，不更新 LRU、不访问底层存储、不触发清理。地址查询只返回可服务的位置，`GetCacheMeta` 可查看写入中的状态。EventReport 地址依赖主机维护的存活和版本信息，备机跳过这类地址，显式指定此类后端返回 `UNSUPPORTED`。
- 读请求使用本地状态。后台核对 Ready 来源、复制历史、被选副本及各实例的复制流。只有基线加载完成、复制已确认且近期仍收到有效批次或进度请求的热备才开放查询。任一流超过 `max(5 秒, 4 × RPC 超时, 4 × 重试间隔)` 没有联系，角色巡检会关闭读入口，竞选资格独立判断。来源授权到期、复制流失效、接管或恢复时也会停止读。响应前再次检查复制代次和资格，若已失效，清空结果并返回 `SERVICE_NOT_READY`。
- 复制有延迟。新写入可能暂时未命中，刚删除的位置也可能仍被返回。要求写后立即可见的查询应发主机。遇到旧地址读失败、`SERVER_NOT_LEADER` 或 `SERVICE_NOT_READY`，Proxy 可刷新路由并回主机查询。主机不可用时由调用方决定是否按缓存未命中处理。

`GetCacheLocationRequest.leader_only` 默认为 false。要求写后立即可见的客户端可以设为 true，避免切主后旧连接从备机读到尚未复制完整的位置。旧服务端会忽略这个字段，需先升级服务端再启用。

gRPC 服务端在分发前拒绝 `StartWriteCache` 时，随 `SERVER_NOT_LEADER` 返回尾部元数据 `kvcm-not-admitted=1`。客户端仅在收到该标记且未获得写会话时，才可在原请求剩余时间内换地址重试。超时、断连或缺少标记时，写入结果可能未知，不自动重放。

集成自定义上报或路由过滤器时，可用 `Server::ReadReady()` 单独上报读资格，用 `MetaServiceImpl::IsReplicaQuery(request)` 识别白名单。保留原来的主节点标记、代次校验、分区校验和写入路由。缺少读资格字段时保持只访问主节点。服务端不会主动把请求转发到备机。

## 2. 顺序与进度

每个 Instance 独立复制。一个 Key 通过 `HashKey(key) % lane_count` 固定分配到一个通道（lane）。通道数沿用 RocksDB 的 `async_queue_count`，主备须一致。同一通道由固定编码线程顺序处理，最多一个在途发送请求。不同通道可并行，跨通道没有原子提交保证。

| 位置 | 记录方 | 含义 |
|---|---|---|
| P | 主机 | 已完成编码并发布到复制窗口的连续序号 |
| M | 备机 | 已应用到 Local 的连续源序号，正常复制按此确认并释放窗口 |
| D | 备机 | 已同步 WAL 的连续覆盖位置，出现备份缺项后不再推进 |
| Q | 恢复中的备机 | 临时收件箱已接收的位置，仅供当前恢复会话释放窗口 |

例如 M 为 100、D 为 80 时，重发 91 至 110 只需应用 101 至 110。接收端拒绝跳过序号缺口。磁盘缺项后仍可能写入后续变更，所以 D 无法标识一份精确的磁盘快照。RocksDB 自身的 `S` 和 `S/i` 也不能用于推断复制完整性。

待编码的修改尚未计入 P。即使 P、M、D 相等，也可能仍有修改在编码队列中。计划交接会先排空在途请求和编码，再等待 M 追上目标位置。

## 3. 会话与资源限制

[复制协议](../../src/master/protocol/protobuf/metadata_replication.proto)通过 Meta 的 gRPC 监听端口提供内部 RPC。两端需使用兼容的复制协议。

- `OpenSession` 校验复制组、基线、源进程、租约代次、复制历史、Instance 代次、通道布局和哈希版本。首次建流时，备机须收到并校验通过该会话的首个 `ApplyBatch` 或 `GetProgress`，才能把新副本用于接管并记录磁盘恢复身份。主机在建流后立即查询进度，即使没有写入也能完成确认。已通过恢复流程安装的基线沿用恢复结果。
- `ApplyBatch` 传输一个 Instance 的单个通道上的连续变更。接收端检查会话和来源授权，丢弃重复前缀，拒绝缺口和旧会话。
- `GetProgress` 在没有新写入时也能查询内存进度、磁盘进度及备份质量。普通请求无需等待该 RPC。

编码队列对构造中、排队中和编码中的快照统一计费。复制窗口按 Instance 与通道分散到 64 个锁分片，各分片共享全局记录数和字节预算。单备按分片内的先后顺序回收。多备窗口耗尽时，各分片只检查队首至多 16 条记录，从各通道最早的记录里选择淘汰对象。先保护在途批次，再尽量减少需要重建的备机数量。两项条件相同时，优先回收积压较多的通道。在分片锁内复核后移除记录，锁外释放对象。若所需空间超过可回收的旧记录，仍可能有多个备机需要重建。编码队列、窗口、在途 RPC、恢复收件箱及 RocksDB 各有独立预算，不能用单个预算估算进程内存上限。

## 4. 异常处理

| 情况 | 行为 |
|---|---|
| 普通修改超出编码队列的记录或字节预算 | 保留 Local 结果，立即禁止该 Instance 导出快照。编码线程在 RocksDB 记下缺口后，在对应通道按顺序发布缺口。后续修改仍可进入窗口 |
| 已发布的修改被主机 RocksDB 写队列拒收 | 备机仍可接收该修改，主机禁止用缺少该修改的磁盘副本生成快照 |
| 无法可靠标记缺口，或编码、发布发生致命错误 | 标记当前复制历史失效，防止遗漏的修改被后续确认掩盖 |
| 网络中断 | 发送端退避重试。若进程、历史和窗口仍有效，按 M 续传。窗口缺口或进程重启触发恢复协商 |
| 复制批次收到 gRPC `RESOURCE_EXHAUSTED` | 若原 RPC 的剩余时间足够，发送线程等待 1 毫秒，复核会话后按原序号重试一次。备机跳过已应用的序号。再次失败时按原策略退避重连 |
| 备机内存应用失败 | 停止对应内存流，不能把部分应用视为成功 |
| 备盘不可用、写队列满或 I/O 失败 | 报告备份质量下降。内存已应用的批次仍可确认 |
| 运行时增删或替换 Indexer | 默认使当前复制历史失效。启用恢复的 Nacos 单备允许新增空实例，接入复制流失败时仍保留注册，原复制历史失效。单备开启恢复或多备时，按[实例删除规则](nacos.md#元数据主备复制)退役部分实例可以保留其余实例的复制历史 |

普通异步写允许丢失备份。对要求显式同步的删除或清理，`Sync(keys)` 先等待相关编码队列已接纳的工作完成本机提交，再执行本地同步。`SyncAll` 覆盖全部队列。无可用磁盘的热接管节点可继续处理普通内存读写和仅清理元数据的请求，但不能释放底层数据。这些操作均无需等待备机落盘。

排空队列只能确认已接收的任务完成，无法补回被拒收的修改。例如，删除只在 Local 成功时，从旧磁盘快照恢复可能让已删除的 Key 再次可见。编码线程会将缺口写入该 Instance 的 RocksDB（键 `G`）。带标记的数据库不能用作本机恢复基线，也不能导出或安装为快照。切换复制历史、重新挂接或重启均不会消除已落盘的标记。恢复需换用可信快照，或在正式退役该 Instance 后重新初始化。

NFS 和 HF3FS 每次分配都生成新文件路径，同一 Key 的迟到写入或删除仅作用于原路径。旧版 URI 仍可读取，缺少分配标识的文件需另行清理。由元数据节点负责物理回收时，主备须挂载同一共享目录并使用相同的用户 ID。仅 SDK 挂载时需另行回收文件。

多个块共用已创建的文件时，后端在同目录的 `.retired` 文件记录已回收的块，全部回收后才删除数据文件。部署前需确认共享挂载支持文件锁、按偏移读写和数据同步。若 SDK 可能在部分块回收后才创建文件，或挂载不支持这些操作，应配置 `key_count_per_file=1`，以免丢失回收进度。

## 5. 配置

同组节点使用相同的 `group_id`、`baseline_id` 和协调服务，各自设置独立的本地目录。不同组使用不同的 `group_id`。需配置一致的 Registry 和 Instance，初始索引使用 [Local 与 RocksDB 组合后端](local_rocksdb_metadata.md)，启用 `memory_primary`。以下示例为一主一备。

```properties
kvcm.meta_replication.enabled=true
kvcm.meta_replication.group_id=column-0
kvcm.meta_replication.baseline_id=empty-baseline-1
kvcm.meta_replication.peer_endpoint=127.0.0.1:6381
kvcm.meta_replication.replica_storage_uri=rocksdb:///var/lib/kvcm/meta?persistent_type=rocksdb&cache_type=local&capacity=1024
```

**一主多备**使用固定成员列表，删除上例的 `peer_endpoint`，保留其他设置，启用恢复并增加以下配置。所有节点的 `members` 顺序必须一致，`local_slot` 从 0 开始，对应本机公布的 Meta RPC 地址，与谁当主无关。`members` 填写 2 至 6 个地址（含主节点），`worker_count` 至少等于备机数。下例为一主三备。一主一备也可沿用上例的 `peer_endpoint`。请为新拓扑独立建组，不支持原地切换拓扑或动态增减成员。

```properties
kvcm.meta_replication.members=10.0.0.1:6380,10.0.0.2:6380,10.0.0.3:6380,10.0.0.4:6380
kvcm.meta_replication.local_slot=0
kvcm.meta_replication.worker_count=3
kvcm.meta_recovery.enabled=true
```

每条修改只编码一次，所有目标共享有界窗口，各自确认内存进度。正常退窗取仍有效的消费者中最慢的进度。超过窗口容量的副本单独重建；主机一次准备一个恢复会话，其他健康备机继续接收变更。按 `peer_slot` 区分各备机的复制指标。

当 `worker_count` 等于备机数时，主机对每台备机最多并发执行一个发送任务。若实例有多个复制通道，且写入高峰期间个别备机持续落后，可为并行发送预留额外线程。例如一主五备、`async_queue_count=4` 时，可以从 `kvcm.meta_replication.worker_count=7` 开始压测。额外两个名额由各备机共享，同一通道仍按顺序发送。

观察主机上各 `peer_slot` 的 `memory_lag_records` 和 `state`，同时检查 `buffered_records`、`buffered_bytes` 距离两项窗口上限还有多少余量。同一实例的窗口用量会出现在多个备机的指标中，统计时只计一次。如果短时积压耗尽窗口，缺少变更的备机会暂停读服务，直至重新获得读资格。若积压持续增长，增大窗口只能推迟溢出，还需排查发送能力、网络和备机的应用速度。

**首次创建复制组**时，若注册表已预置 Storage、InstanceGroup 和 Instance，节点直接加载这些配置，忽略本地启动文件。若注册表为空，各节点需通过 `kvcm.registry_storage.uri` 指向同一个注册表，并使用相同的 `kvcm.startup_config`。将下面的 `bootstrap_instance` 配置添加到文件中，与 `storage_config`、`instance_group` 同级。

```json
{
  "bootstrap_instance": {
    "quota_group_name": "quota",
    "instance_group_name": "replication-group",
    "instance_id": "replication-instance",
    "block_size": 128,
    "location_spec_infos": [{"name": "tp0", "size": 1024}],
    "model_deployment": {"model_name": "test-model", "dtype": "FP8", "pp_size": 1, "tp_size": 1, "dp_size": 1}
  }
}
```

该方式初始化一个存储、一个实例组和一个固定块实例。组名和配额组名必须匹配，实例组的唯一存储候选必须为配置中的存储，主索引目录须为空或不存在。候选只读检查配置和目录，获得租约并确认首次空基线后才写入 Registry，启动复制后再发布 Ready。备节点从共享 Registry 加载获选节点注册的实例。配置不完整、目录非空或已有基线标记时，不能按新集群初始化。

默认开启自动恢复，空备机可以在主机已有写入后加入并拉取快照。若关闭自动恢复，首次写入前需等待主备进入 Streaming，否则空备机无法直接加入。可运行 [FreshClusterTest](../../integration_test/meta_replication/server_recovery_fault_test.py) 验证这两种启动方式及接管。

| 配置后缀（前缀 `kvcm.meta_replication.`） | 默认值 | 用途 |
|---|---:|---|
| `enabled` | false | 启用复制 |
| `buffer_bytes` | 67108864 | 源复制窗口总字节预算 |
| `buffer_records` | 102400 | 源复制窗口最多保留的记录总数。与字节预算同时生效，初次启动和热接管使用同一设置。 |
| `kvcm.meta_recovery.spill_bytes` | 0 | 单次恢复可选的额外逻辑积压预算，也是压缩临时文件累计写入上限。启用时需显式配置绝对工作目录和至少 64 MiB 收件箱。Q 仅代表本次接收，不能跨进程续传。 |
| `max_batch_bytes` | 4194304 | 单次 RPC 的变更字节预算，不得超过 8 MiB、复制窗口或 `kvcm.service.grpc_max_receive_message_bytes` |
| `max_batch_records` | 4096 | 单批最多记录数 |
| `worker_count` | 2 | 固定成员模式为每台备机保留一个发送名额，剩余线程可并行发送不同通道。同一通道对同一备机仍按序发送。 |
| `rpc_timeout_ms` | 1000 | 单次复制 RPC 超时 |
| `retry_interval_ms` | 100 | 网络重试退避 |
| `handoff_timeout_ms` | 2000 | 计划交接的准备时间上限 |
| `restart_lease_file` | 空 | 可选的本机进程重启租约记录，使用节点独占的绝对路径 |

正常复制和恢复增量共用单批记录数与字节限制。窗口按内存容量计费，发送前按字段实际长度和协议头上界估计传输量。窗口满时，由一个发布线程协调淘汰和预留容量，避免同时发布的线程反复争用刚释放的空间。若单条变更超过窗口或单批预算，主机仍为它分配序号，并淘汰该通道截至此序号的记录。主机继续处理写入，后续变更仍可进入窗口。备机检测到缺口后需重新加载快照，再恢复增量复制。恢复收件箱另按 `kvcm.meta_recovery.inbox_bytes` 限制待应用数据的内存总量。

备机可在 `kvcm.meta_replication.replica_storage_uri` 末尾追加 `&replica_queue_wait_ms=1000`，取值为 0 至 5000 毫秒。省略或设为 0 时，队列满即放弃该次磁盘备份。正值适用于预写时接收复制的 B 和恢复回放、持续接收复制的 C。它不改变晋升后的主写路径。建议留出网络与处理时间，使等待上限低于 `rpc_timeout_ms`。

开启等待后，备机先推进内存进度 M。只有整批能放入空队列且当前队列暂满时，才在本通道等候可用空间，获得空间后重试一次磁盘提交。等待期间同通道的复制应答和后续应用可能延迟。超时后保留内存结果，记录一次 `backup_dropped_batches`，直到该通道再次成功入队才恢复等待。超大批次和不可用的磁盘直接按原有策略处理。该参数不能保证持续超过落盘吞吐时不丢批，也不会补齐历史缺口或重置 D。

RocksDB 存储 URI 参数 `async_max_batch_jobs` 控制每个异步队列一次最多合并多少个已入队任务，默认 64，可设为 1 至 1024。写线程不等待凑批，同时遵守 `async_max_batch` 的 Key 数上限及 16 MiB 合批预算。单个已接纳任务超出合批预算时仍单独执行。调大该值会增加单次写入的工作量，应结合队列积压、落盘时延和丢弃计数评估。

安装快照时，备机在复制源文件到临时目录的同时计算 SHA-256，再独立校验临时目录，验证通过后才打开并替换本地数据库。

## 6. 观测

以下指标使用 `meta_replication.` 前缀，由发送端按缓存实例发布。复制流停止后只保留停止状态，下一个采样周期移除过期的进度和积压值。节点角色、恢复结果、磁盘和 RocksDB 指标见[主备监控](metadata_failover_recovery.md#主备监控)。按 Instance 汇总的位置是各通道计数之和，不能直接当作全局序号。

- `state` 取 0 至 4，依次表示停止、连接中、复制中、需要重新同步、恢复传输中。
- `published_records`、`replica_memory_records`、`replica_durable_records` 分别对应 P、M、D。`memory_lag_records` 和 `durable_lag_records` 区分内存与磁盘滞后。
- `buffered_records`、`buffered_bytes` 反映复制窗口占用。
- `backup_quality` 取 0 至 5，依次表示未知、正常、落后、缺项、I/O 错误、不可用。配合 `backup_dropped_batches` 和 `backup_failed_batches` 排查备份异常。

## 7. 验证入口

在仓库根目录运行以下目标。[Nacos 切主测试](nacos.md#验证)使用独立的 Nacos 实例。下列 Redis 集成测试需要可执行的 Redis 或 Valkey，可通过测试环境变量 `REDIS_SERVER_BIN` 指定路径。

```bash
bazelisk test \
  //src/master/meta/test:metadata_encoding_pipeline_test \
  //src/master/meta/test:metadata_replication_test \
  //src/master/meta/test:metadata_replica_store_test \
  //src/master/service/replication/test:MetadataReplicationGRpcTest \
  //integration_test/meta_replication:server_replication_test \
  //integration_test/meta_replication:server_standby_read_test \
  //integration_test/meta_replication:server_network_test
```
