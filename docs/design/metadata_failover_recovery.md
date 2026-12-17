# 元数据故障切换与恢复

主节点故障时，优先让已有热内存的备节点接管请求。旧主或替换节点在后台恢复，完成后作为备机加入。没有合格副本时，服务保持未就绪，避免把空索引或过期副本发布为当前主节点。

本文使用 A 表示原主、B 表示原备、C 表示替换节点。基础配置、复制顺序及 P、M、D、Q 的含义见[元数据异步复制](metadata_replication.md)。

## 1. 选主与请求准入

`Server` 通过 `ConfigureFencedElection` 启用带代次的选主。同组节点竞争 Redis 中的 `_TAIR_KVCM_LEADER_KEY/<group_id>`。每个进程有独立的持锁身份，每轮新租约都有新的代次（epoch）。**只有持有有效租约、激活 Ready 且已打开本地请求入口的主节点才能服务。**

- **首次启动**。候选节点核对 Registry、Instance 和存储目录。空目录初始化需要明确的 `baseline_id`。`ClaimEpochBootstrap` 在当前租约下原子绑定复制组、基线和首次来源。这个标记不会随租约过期。首次激活前崩溃、更换基线名称或换用空盘都不能重新初始化同一个组。
- **激活**。`PublishEpochReady` 校验持锁进程和 epoch，记录复制历史与基线。响应超时后按同一身份、代次和内容读回确认。`GetEpochReady` 只返回当前有效租约对应的记录。`GetLastEpochReady` 保留最后激活的历史，供恢复时排除过期副本，不能用来路由请求。
- **普通请求**。Meta 与 Admin 的主节点专属请求在准入和结束时检查本地 `ServingEpoch`。该检查无需访问 Redis 或获取选主状态锁。复制模式使用启动时钟计算保守截止时间，系统暂停也计入租期。同一代次成功续租只更新截止时间，避免并发查询因续租被误拒。
- **发现与诊断**。复制模式下，`CheckHealth.is_leader` 表示本机是否接受主节点请求。`GetManagerClusterInfo` 只返回当前租约已激活的 Ready 地址，查不到时返回 `SERVICE_NOT_READY`。Debug 请求与 Optimizer 单次调用参与主节点请求排空。事件订阅在取出事件或等待超时后检查代次，失主时结束订阅。计划交接无需等待阻塞在网络写入中的长连接。
- **复制请求**。备机根据同一次 Redis 查询返回的 Ready 和实际剩余租期（PTTL）缓存来源授权。截止时间按发出请求时的本地时刻加剩余租期、再减安全余量计算。每批检查来源、代次、历史和期限，授权失效时停止应用。
- **失去租约**。立即关闭主节点请求入口，撤销旧复制会话，再排空请求并停止回收、GC 和迁移任务。写会话及后台回调检查所属代次，旧任务不能在新代次提交。已经发给存储后端的 I/O 无法撤回。

**部署前提**。Redis 需要维持唯一有效的授权。若 Redis 自身故障切换丢失了已确认的续租，旧主的本地期限可能仍然有效，而备机已获新租约，存在双写风险。此类部署必须额外隔离旧主或保证租约不会回退。相关边界见[协调服务故障测试](../../integration_test/meta_replication/server_redis_failover_test.py)。

## 2. 热备接管

```mermaid
sequenceDiagram
    participant A as 原主 A
    participant R as Redis
    participant B as 热备 B
    participant C as 调用方
    A-->>B: 异步发送索引变更
    Note over A,R: A 故障，旧租约到期或被条件释放
    B->>R: 申请新租约
    R-->>B: 返回新 epoch
    B->>B: 核验上次激活历史和在任副本身份
    B->>B: 冻结旧接收，转交内存索引，建立新复制历史
    B->>R: 按持锁身份和 epoch 激活 Ready
    R-->>B: 确认激活
    B->>B: 打开请求入口
    C->>B: 发现新主后发起请求
    A->>B: 重启并从当前历史恢复为备机
```

备机在发起竞选和接纳结果时都要检查资格。取得租约后还需复核最后激活的复制历史、在任副本标识和注册目录。接管时，`MetadataReplicaStore::TakeHotRuntime` 关闭新批次准入，等待已进入的内存应用完成，禁止旧角色继续提交磁盘任务。已入队的备份沿原写队列完成。

`MetadataStoreRuntime` 把同一份 Local、可用的 RocksDB 句柄和 Key、Location、存储用量计数交给 MetaIndexer。热接管无需重开数据库、全量扫描、等待磁盘追平或等待下一台备机。B 建立新的复制历史，条件激活 Ready 后才开放读写。

完整接入热索引但尚未对外服务的候选若遇到临时超时，可保留 Local，在下一次取得租约时重新核验目录和最后激活历史。原主已对外服务过、仅接入部分实例、配置不匹配或历史已切换时，节点必须重新恢复。

### 进程重启与计划交接

- 配置 `kvcm.meta_replication.restart_lease_file` 后，新进程独占本机记录文件，核验系统启动标识、文件身份、锁名与旧进程记录，按旧持锁身份和 epoch 条件释放租约，并短暂延后自身竞选。这样 B 有机会在旧租约自然到期前接管。记录缺失、损坏、跨系统重启或仍被占用时，回退到正常租约到期流程。
- 调用 [Leader Demote](../api/admin_service.md#leader-demote) 发起计划交接。A 暂停新请求、写会话过期处理和调度队列取任务，等待已开始的请求和后台任务结束，再排空索引修改和编码任务。B 的内存追上目标位置且资格复核通过后，A 条件释放租约，无需等待备盘。准备超时且租约仍有效时 A 可恢复服务，继续处理暂停期间到期的会话和排队任务。释放结果未知时应重新发现 Ready。接口返回成功仅表示旧租约已释放。
- 请求工作线程全部占满、队列存在等待请求且持续一个租期没有出队时，A 探测 B 的资格和内存进度。B 可接管且阻塞仍持续时 A 释放租约，否则保留主权等待工作线程恢复。

调用方应按当前 Ready 地址访问主机。切换期间可能出现连接中断、超时、`SERVICE_NOT_READY` 或 `SERVER_NOT_LEADER`。应重新发现主节点，按请求的幂等性决定是否重试。服务端不会自动重放在途请求或透明恢复旧写会话。

## 3. 备机重启和新机恢复

后台恢复与角色监控分开运行。恢复节点不持有主锁扫描数据，也不接受客户端读写。当前主继续处理请求。备机先与主机协商增量起点，再加载基线，避免遗漏下载或扫描期间的新写入。

| 条件 | 基线与增量来源 |
|---|---|
| 当前主仍在，原备机身份、历史和本地备份可核验，各通道窗口可从上次确认的 M 续传 | 从本机 RocksDB 重建 Local，同时接收 M 之后的变更，包含离线期间仍保留在窗口中的修改 |
| 换机、本地库不可用、缺少匹配会话或窗口已逐出所需记录 | 从主机获取完整 RocksDB Checkpoint，恢复会话根据可用窗口协商起点。无法续传时使用准备恢复时的发布位置 P₀ |
| 没有 Ready 主机 | 只允许与最后激活历史、注册目录和副本身份相符的本机备份参与恢复。加载完成后再竞选，取得租约后再次核验 |

恢复通过[内部协议](../../src/master/protocol/protobuf/metadata_replication.proto)分四步完成。

1. **建立会话**。双方按 Instance 和通道确定起点，绑定恢复令牌、源身份、历史和接收端。接收端创建有界收件箱，后台并行拉取变更。主机只能按已发送且由该会话确认的 Q 释放恢复窗口。
2. **加载基线**。本机恢复读取固定的 RocksDB 快照。远端恢复按清单分块下载 Checkpoint，核对文件大小和 SHA256，校验后安装到本地，再扫描生成独立的 Local 并重算计数。Checkpoint 包含打开数据库所需的文件，可能包含 WAL。跨机增量通过字段变更传输。
3. **追平内存**。按通道重放收件箱，直到 M 达到主机为各通道约定的目标位置。Q 只表示临时接收。下载不完整、序号缺口、超时、超出预算或来源失效时取消本次恢复，丢弃未完成的状态后重试。
4. **登记在任备机**。接收端先发布内存恢复完成状态（`kComplete`），再通过 `FinishRecovery` 请求登记。在此期间恢复线程不会重复装载基线。主机按当前租约和 Ready 条件登记新副本标识，再切换正常推送。新备 C 未登记时不能自行接管。如果登记应答丢失，原主仍在线时，C 会核实所有实例是否已恢复传输，缺少确认时重新发起恢复。原主下线时，C 保留已恢复的内存，按最后激活记录核验接管资格。旧备 B 不能再用已被替换的身份接管。

本机 RocksDB 是尽力备份。M 之前已从主机窗口回收、却没有落到备盘的修改可能丢失。远端 Checkpoint 也无法补回源盘已经遗漏的历史修改。恢复完成表示已加载可用基线并应用约定范围内的增量，不保证所有已确认的写入都能找回。

## 4. 故障处理与验证入口

下列目标位于 `//integration_test/meta_replication`，可按场景显式运行。

| 场景 | 期望行为 | 测试目标 |
|---|---|---|
| 主机退出、长暂停或恢复后返回 | 健康备机接管，旧主拒绝过期请求，恢复后以备机身份重新加入 | `server_failover_test`、`server_recovery_test` |
| 主进程重启，旧租约尚未过期 | 可靠记录可加快释放，迟到记录不能释放新主租约 | `server_restart_lease_test` |
| 请求工作池停滞或计划交接 | 复核备机是否能接管，未达到交接条件时保留仍有效的主节点 | `server_worker_stall_test`、`server_handoff_test` |
| 取得租约后崩溃、激活或释放响应丢失 | 复核租约与激活结果，拒绝过时的主节点恢复服务 | `server_activation_fault_test` |
| 复制断链、窗口逐出、备机被替换 | 主机继续服务。按窗口续传或重建基线，只有在任副本具备接管资格 | `server_network_test` |
| 主备同时退出、备份损坏或全部丢失 | 只从可识别的有效备份恢复。全部丢失时保持关闭，明确放弃缓存后方可在隔离的新组初始化 | `server_recovery_fault_test` |
| 备盘慢或不可用、下载中断、收件箱溢出 | 保留健康内存服务。无法导出时新备等待重试，未完成的副本禁止接管 | `server_storage_fault_test` |
| 删除尚未复制、同 Key 重写、旧地址失效 | 文件后端隔离不同分配的路径。其他后端需独立验证对象身份和迟到操作的保护 | `server_file_payload_test` |

```bash
bazelisk test \
  //src/master/meta/test:metadata_hot_adoption_test \
  //src/master/meta/test:metadata_recovery_test \
  //src/master/service/replication/test:MetadataBootstrapTest \
  //src/master/service/test:ServerHotRetryTest \
  //src/master/manager/test:PrimaryEpochFencingTest \
  //integration_test/meta_replication:server_recovery_test \
  //integration_test/meta_replication:server_failover_test
```

## 5. 恢复配置与观测

| 配置后缀（前缀 `kvcm.meta_recovery.`） | 默认值 | 用途 |
|---|---:|---|
| `enabled` | true | 启用复制后自动执行本机和新机恢复 |
| `work_directory` | 系统临时目录 | 本机与远端恢复使用的临时目录，配置时须为绝对路径。建议放在 RocksDB 数据所在卷的独立目录，避免跨卷复制。每个实例装载后即清理对应的临时副本 |
| `inbox_bytes` | 268435456 | 每个 Instance 的收件箱字节上限，包含重放中的批次 |
| `timeout_ms` | 300000 | 单次恢复的总时间预算 |
| `retry_interval_ms` | 1000 | 恢复检查与重试间隔 |
| `max_snapshot_bytes` | 1099511627776 | 单个 Instance 的快照传输上限 |
| `chunk_bytes` | 1048576 | 下载分块上限，最大 4 MiB |
| `bytes_per_second` | 67108864 | 恢复下载限速 |
| `scan_batch_size` | 1000 | 每批扫描的 Key 数，最大 65536 |

以下节点指标使用 `meta_replication.` 前缀。

- `node_phase` 取 0 至 4，依次表示准备、热备、接管、服务、待恢复。
- `recovery_state` 取 0 至 3，依次表示空闲、恢复中、完成、失败。`local_recovered` 标记本地恢复状态。
- `campaign_eligible` 表示参与竞选的资格，`serving_epoch` 表示当前可服务的代次。恢复完成后仍需满足在任副本和授权检查。
