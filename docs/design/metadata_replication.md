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

- `OpenSession` 校验复制组、基线、源进程、租约代次、复制历史、Instance 代次、通道布局和哈希版本。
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

普通异步写允许丢失备份。对要求显式同步的删除或清理，`Sync(keys)` 先等待相关编码队列已接纳的工作完成本机提交，再执行本地同步。`SyncAll` 覆盖全部队列。关键提交失败时不得据此确认物理释放。这些操作均无需等待备机落盘。

## 5. 配置

两端使用相同的 `group_id`、`baseline_id` 和 Redis 协调服务，各自设置对端 Meta gRPC 地址及独立的本地目录。不同组使用不同的 `group_id`。需配置一致的 Registry 和 Instance，初始索引使用 [Local 与 RocksDB 组合后端](local_rocksdb_metadata.md)，启用 `memory_primary`。以下示例仅列复制配置。

```properties
kvcm.meta_replication.enabled=true
kvcm.meta_replication.group_id=column-0
kvcm.meta_replication.baseline_id=empty-baseline-1
kvcm.meta_replication.peer_endpoint=127.0.0.1:6381
kvcm.meta_replication.replica_storage_uri=rocksdb:///var/lib/kvcm/meta?persistent_type=rocksdb&cache_type=local&capacity=1024
```

| 配置后缀（前缀 `kvcm.meta_replication.`） | 默认值 | 用途 |
|---|---:|---|
| `enabled` | false | 启用复制 |
| `buffer_bytes` | 67108864 | 源复制窗口总字节预算 |
| `max_batch_bytes` | 4194304 | 单次 RPC 的变更字节预算 |
| `max_batch_records` | 4096 | 单批最多记录数 |
| `worker_count` | 2 | 后台发送并行度 |
| `rpc_timeout_ms` | 1000 | 单次复制 RPC 超时 |
| `retry_interval_ms` | 100 | 网络重试退避 |
| `handoff_timeout_ms` | 2000 | 计划交接的准备时间上限 |
| `restart_lease_file` | 空 | 可选的本机进程重启租约记录，使用节点独占的绝对路径 |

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
