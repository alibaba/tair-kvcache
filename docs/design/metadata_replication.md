# 元数据异步复制

同一组的两个 KVCM 实例分别运行主节点和热备节点。客户端只访问已就绪的主节点。两台机器各有独立的 Local 内存索引和本地 RocksDB。Redis 协调选主与服务发现。复制默认关闭，开启后仅支持固定块元数据，与 KVMeta 变长对象接口互斥。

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
    hot -. 内存应用进度 .-> window
    hot --> disk["备 RocksDB 写队列"]
    disk -. 磁盘进度与备份质量 .-> receiver
```

1. 主机的普通查询直接读 Local。写操作在 MetaIndexer 分片锁内修改 Local，对成功项预留预算、构造快照并登记顺序。快照拥有属性和待删除 ID，通过共享指针保留已发布的 Location。后续修改须替换对象，避免改动已排队的快照。
2. `MetadataEncodingPipeline` 在锁外复用 `RedisLocationCodec` 编码 Location 与属性。复制窗口与本机 RocksDB 的 `SubmitPrepared` 共享同一份只读字段字节，各自完成网络或磁盘封装。
3. 发送线程按通道批量发送 `Put`、`Upsert`、`Delete` 和 `DeleteLocations`。备机直接应用已确定的字段变更，无需重新执行写会话、分配空间或触发回收。
4. `MetadataReplicaStore` 在内存应用成功后推进进度，非阻塞调用 `SubmitReplicationBatch` 提交本机备份。即使磁盘队列已满，健康的内存复制仍可继续。

RocksDB 使用 Put 写完整字段、Merge 更新字段或删除指定位置、Delete 删除整条记录。备机把同批数据与源进度 `R/<lane>` 放入同一个 WriteBatch，后台完成后更新磁盘进度。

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

编码队列对构造中、排队中和编码中的快照统一计费。复制窗口按 Instance 与通道分散到 64 个锁分片，各分片共享全局记录数和字节预算。回收时在分片内按先进先出顺序移除记录，跨分片轮转，锁外释放对象。编码队列、窗口、在途 RPC、恢复收件箱及 RocksDB 各有独立预算，不能用单个预算估算进程内存上限。

## 4. 异常处理

| 情况 | 行为 |
|---|---|
| 普通修改的快照无法接纳，或编码、发布失败 | 保留 Local 的结果，标记当前复制历史失效，防止遗漏的修改被后续确认掩盖 |
| 网络中断 | 发送端退避重试。若进程、历史和窗口仍有效，按 M 续传。窗口缺口或进程重启触发恢复协商 |
| 备机内存应用失败 | 停止对应内存流，不能把部分应用视为成功 |
| 备盘不可用、写队列满或 I/O 失败 | 报告备份质量下降。内存已应用的批次仍可确认 |
| 运行时增删或替换 Indexer | 当前复制历史失效，主机继续服务。需受控重建源历史，不能沿用旧窗口 |

普通异步写允许丢失备份。对要求显式同步的删除或清理，`Sync(keys)` 先等待相关编码队列已接纳的工作完成本机提交，再执行本地同步。`SyncAll` 覆盖全部队列。无可用磁盘的热接管节点可继续处理普通内存读写和仅清理元数据的请求，但不能释放底层数据。这些操作均无需等待备机落盘。

NFS 和 HF3FS 每次分配都生成新文件路径，同一 Key 的迟到写入或删除仅作用于原路径。旧版 URI 仍可读取，缺少分配标识的文件需另行清理。由元数据节点负责物理回收时，主备须挂载同一共享目录并使用相同的用户 ID。仅 SDK 挂载时需另行回收文件。

多个块共用已创建的文件时，后端在同目录的 `.retired` 文件记录已回收的块，全部回收后才删除数据文件。部署前需确认共享挂载支持文件锁、按偏移读写和数据同步。若 SDK 可能在部分块回收后才创建文件，或挂载不支持这些操作，应配置 `key_count_per_file=1`，以免丢失回收进度。

## 5. 配置

两端使用相同的 `group_id`、`baseline_id` 和 Redis 协调服务，各自设置对端 Meta gRPC 地址及独立的本地目录。不同组使用不同的 `group_id`。需配置一致的 Registry 和 Instance，初始索引使用 [Local 与 RocksDB 组合后端](local_rocksdb_metadata.md)，启用 `memory_primary`。以下示例仅列复制配置。

```properties
kvcm.meta_replication.enabled=true
kvcm.meta_replication.group_id=column-0
kvcm.meta_replication.baseline_id=empty-baseline-1
kvcm.meta_replication.peer_endpoint=127.0.0.1:6381
kvcm.meta_replication.replica_storage_uri=rocksdb:///var/lib/kvcm/meta?persistent_type=rocksdb&cache_type=local&capacity=1024
```

**首次创建复制组**时，若注册表已预置 Storage、InstanceGroup 和 Instance，节点直接加载这些配置，忽略本地启动文件。若注册表为空，两个节点需通过 `kvcm.registry_storage.uri` 指向同一个 Redis 注册表，并使用相同的 `kvcm.startup_config`。将下面的 `bootstrap_instance` 配置添加到文件中，与 `storage_config`、`instance_group` 同级。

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
| `max_batch_bytes` | 4194304 | 单次 RPC 的变更字节预算，不得超过 8 MiB、复制窗口或 `kvcm.service.grpc_max_receive_message_bytes` |
| `max_batch_records` | 4096 | 单批最多记录数 |
| `worker_count` | 2 | 后台发送并行度 |
| `rpc_timeout_ms` | 1000 | 单次复制 RPC 超时 |
| `retry_interval_ms` | 100 | 网络重试退避 |
| `handoff_timeout_ms` | 2000 | 计划交接的准备时间上限 |
| `restart_lease_file` | 空 | 可选的本机进程重启租约记录，使用节点独占的绝对路径 |

正常复制和恢复增量共用单批记录数与字节限制。窗口按内存容量计费，发送前按字段实际长度和协议头上界估计传输量。若单条变更超过窗口或单批预算，主机仍为它分配序号，并淘汰该通道截至此序号的记录。主机继续处理写入，后续变更仍可进入窗口。备机检测到缺口后需重新加载快照，再恢复增量复制。恢复收件箱另按 `kvcm.meta_recovery.inbox_bytes` 限制待应用数据的内存总量。

## 6. 观测

以下指标使用 `meta_replication.` 前缀。按 Instance 汇总的位置是各通道计数之和，不能直接当作全局序号。

- `state` 取 0 至 4，依次表示停止、连接中、复制中、需要重新同步、恢复传输中。
- `published_records`、`replica_memory_records`、`replica_durable_records` 分别对应 P、M、D。`memory_lag_records` 和 `durable_lag_records` 区分内存与磁盘滞后。
- `buffered_records`、`buffered_bytes` 反映复制窗口占用。
- `backup_quality` 取 0 至 5，依次表示未知、正常、落后、缺项、I/O 错误、不可用。配合 `backup_dropped_batches` 和 `backup_failed_batches` 排查备份异常。

## 7. 验证入口

在仓库根目录运行以下目标。集成测试需要可执行的 Redis 或 Valkey，可通过测试环境变量 `REDIS_SERVER_BIN` 指定路径。

```bash
bazelisk test \
  //src/master/meta/test:metadata_encoding_pipeline_test \
  //src/master/meta/test:metadata_replication_test \
  //src/master/meta/test:metadata_replica_store_test \
  //src/master/service/replication/test:MetadataReplicationGRpcTest \
  //integration_test/meta_replication:server_replication_test \
  //integration_test/meta_replication:server_network_test
```
