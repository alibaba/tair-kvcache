# 元数据故障切换与恢复

主节点故障时，优先让已有热内存的备节点接管请求。旧主或替换节点在后台恢复，完成后作为备机加入。没有合格副本时，服务保持未就绪，避免把空索引或过期副本发布为当前主节点。

本文使用 A 表示原主、B 表示原备、C 表示替换节点。基础配置、复制顺序及 P、M、D、Q 的含义见[元数据异步复制](metadata_replication.md)。

## 1. 选主与请求准入

`Server` 通过 `ConfigurePromotion(promote, publish)` 启用带代次的选主。同组节点在同一协调后端竞争 `_TAIR_KVCM_LEADER_KEY/<group_id>`。每个进程有独立的持锁身份，每轮新租约都有新的代次（epoch）。**只有持有有效租约、激活 Ready 且已打开本地请求入口的主节点才能接收写入。** 热备通过独立的 [只读资格](metadata_replication.md#热备只读与-proxy-接入) 承接部分查询。

- **首次启动**。候选节点核对 Registry、Instance 和存储目录。空目录初始化需要明确的 `baseline_id`。`ClaimEpochBootstrap` 在当前租约下原子绑定复制组、基线和首次来源。这个标记不会随租约过期。首次激活前崩溃、更换基线名称或换用空盘都不能重新初始化同一个组。
- **激活**。`PublishEpochReady` 校验持锁进程和 epoch，记录复制历史与基线。响应超时后按同一身份、代次和内容读回确认。`GetEpochReady` 只返回当前有效租约对应的记录。`GetLastEpochReady` 保留最后激活的历史，供恢复时排除过期副本，不能用来路由请求。
- **普通请求**。Meta 与 Admin 的主节点专属请求在准入和结束时检查本地 `ServingEpoch`。该检查无需访问协调服务或获取选主状态锁。复制模式使用启动时钟计算保守截止时间，系统暂停也计入租期。同一代次成功续租只更新截止时间，避免并发查询因续租被误拒。
- **发现与诊断**。复制模式下，`CheckHealth.is_leader` 表示本机是否接受主节点请求。`GetManagerClusterInfo` 只返回当前租约已激活的 Ready 地址，查不到时返回 `SERVICE_NOT_READY`。Debug 请求与 Optimizer 单次调用参与主节点请求排空。事件订阅在取出事件或等待超时后检查代次，失主时结束订阅。计划交接无需等待阻塞在网络写入中的长连接。
- **复制请求**。[Nacos 模式](nacos.md#元数据主备复制)使用本地观察剩余时间。Redis 模式下，备机根据同一次 Redis 查询返回的 Ready 和实际剩余租期（PTTL）缓存来源授权。截止时间按发出请求时的本地时刻加剩余租期、再减安全余量计算。每批检查来源、代次、历史和期限，授权失效时停止应用。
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

写入和要求最新结果的查询应发往当前 Ready 主机。热备开始接管时先关闭备机读入口，成为 Ready 主机后再开放读写。切换期间可能出现连接中断、超时、`SERVICE_NOT_READY` 或 `SERVER_NOT_LEADER`。应重新发现主节点，按请求的幂等性决定是否重试。服务端不会自动重放在途请求或透明恢复旧写会话。

### 多备组的接管规则

协调服务记录上次主槽位和各备机的进程、磁盘副本 ID 与登记版本。主机故障时，已确认的热备竞争同一租约；发布 Ready 时再次原子核对上一代、拓扑和副本资格。工作线程持续阻塞时，主机会先探测已登记的热备，确认可接管后才让出租约。

普通故障选举仅在无人持租时收集当前代已登记热备的内存进度。候选者将各通道已应用的序号求和，优先让总数最大的备机竞选，同分者共同竞选。收集窗口为选举轮询间隔限制在 50 至 250 毫秒后的两倍，所有在任备机报齐可提前结束。若优先候选未能接手，从首次上报起经过三个收集窗口后，其他合格备机可直接竞选。只有一个登记副本或指定交接目标时无需比较。这个排序无法保证每个通道都最新，故障切换仍可能丢失已应答写。

[Nacos 模式](nacos.md#元数据主备复制)按槽位跨任期保留资格，允许降级热副本原地切换复制来源。它不要求每个通道的进度都受新主继承位置限制，因此可能保留新主未继承的修改。下述补充竞选和重建规则适用于 Redis。

若新主刚发布 Ready 就再次故障，且尚无新热备登记，上一代其余热备可以参加一次补充竞选。候选必须保有同一份热内存，进程、副本、登记版本、来源历史、实例和通道都要匹配。各通道的进度可以落后，但不能超过新主接管时继承的位置，以免恢复新主未继承的写。候选按自己的实际内存进度参与上述限时优选。该名册不授权读写，不能用于冷启动，首个新热备登记或补充接管成功后立即清除。

例如 A 的进度为 100，B、C、D 分别为 99、98、97。B 接管后在登记新热备前故障，C、D 都可参选，同时上报时优先 C。若 C 也无法接管，D 在优选超时后仍能参选。C 接管只能恢复到 98，A 的第 99、100 条以及 B 接管后未复制的写都可能丢失。计划切主仍要求指定目标达到交接水位。

热备在移交内存前保存副本身份和各通道的进度。如果发布 Ready 失败且尚未对外服务，候选可以在重新获租后复用这份内存。重试时仍需检查当前登记、复制历史和交接水位。补充竞选还须匹配原登记版本和代次，资格被清除后不能继续重试。重试期间不开放读写。

这些热备先冻结旧复制流，等恢复源接纳请求、全部实例身份校验通过后再清空内存。协商期间发现主机代次变更或租约已失效时，停止向原地址重试，重新发现恢复源或核验竞选资格。进程重启后若旧租约仍指向自己的服务地址，则等待新的有效主机，不向自己拉取快照。

计划切主先绑定一个已追平的目标及其各通道位置。旧主释放后，Redis 首次观察到无人持租时开始计算保护期（`handoff_timeout_ms`）。保护期届满且仍无人持租，才撤销指定目标，退回普通异步故障接管。此时其他备机可能没有达到原交接位置。旧主无法确认指定操作结果时关闭入口并让出租约，不自行恢复写入。

全组重启时，节点持续观察不到 Ready 主机满一个租期，且没有指定交接目标，才尝试本机冷恢复。仅接受上次主槽的原主盘，或相同槽位最后登记的备机副本；先核验所有实例的注册信息、历史与身份，再加载索引并重新选主。没有合法副本时保持未就绪。主机已在线时，多备组的重启节点从当前主机获取 Checkpoint 并追赶增量，不复用单备模式的断点续传。

## 3. 备机重启和新机恢复

后台恢复与角色监控分开运行。恢复节点不持有主锁扫描数据，也不接受客户端读写。当前主继续处理请求。备机先与主机协商增量起点，再加载基线，避免遗漏下载或扫描期间的新写入。

| 条件 | 基线与增量来源 |
|---|---|
| 一主一备，当前主仍在，原备机身份、历史和本地备份可核验，各通道窗口可从上次确认的 M 续传 | 从本机 RocksDB 重建 Local，同时接收 M 之后的变更，包含离线期间仍保留在窗口中的修改 |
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
| `min_free_bytes` | 0 | 下载和安装快照后希望保留的可用字节数。0 仍检查能否容纳快照 |
| `chunk_bytes` | 1048576 | 下载分块上限，最大 4 MiB |
| `bytes_per_second` | 67108864 | 恢复下载限速 |
| `scan_batch_size` | 1000 | 每批扫描的 Key 数，最大 65536 |

### 快照空间检查

收到每个 Instance 的快照清单后，恢复节点先检查临时目录和 RocksDB 目标目录所在的文件系统。临时目录存放下载文件，安装时需要再复制一份到目标目录。两者在同一文件系统时，可用空间须覆盖两份快照和一份预留空间。分盘时，每个文件系统都要容纳一份快照并留下预留空间。下载校验完成后，安装前会再检查一次目标盘。目标目录尚未创建时检查最近的已存在父目录。

例如，快照 50 GiB，`min_free_bytes=10737418240`（10 GiB），同盘下载前至少需要 110 GiB 可用空间，分盘时各需 60 GiB。检查失败会中止本次快照恢复，清理临时副本并按原流程重试。恢复节点不能凭部分数据接管，当前主机继续服务。

空间检查只约束接收端快照下载和安装。本机直接复用已有 RocksDB 不需要第二份快照。从其他本机目录迁移时，先创建 Checkpoint，再检查能否安装。源端导出、其他进程写入、WAL 增长和 Compaction 都可能消耗空间。检查不会锁定磁盘配额，也不会为了腾空间主动删除有效索引。

### 主备监控

主备分别提供 Admin HTTP `GET /metrics`。接入步骤见 [Prometheus 主备监控](../prometheus-zh_CN.md#主备监控)。下表省略默认的 `kvcm_meta_replication_` 前缀。每个节点都带 `replication_group` 标签，Prometheus 的 `instance` 表示采集目标，`instance_id` 表示缓存实例。

| 指标 | 如何判断 |
|---|---|
| `node_phase` | 0 准备，1 热备，2 接管中，3 服务，4 待恢复 |
| `campaign_eligible` | 1 表示当前具备竞选资格。判断热备时还要看同一节点的 `node_phase=1` |
| `read_ready` | 1 表示主机或热备可接收白名单查询，与 `CheckHealth.read_ready` 对应。此项不授予写权限 |
| `serving_epoch`、`accepting_requests` | 正常主机处于阶段 3，服务代次大于 0 且接单开关为 1。计划交接暂停接单时，服务代次仍可能大于 0 |
| `leader_activations_total`、`leader_activation_failures_total` | 每个进程累计成功激活的次数和取得租约后未能进入服务状态的次数。首次激活也计入成功次数 |
| `leader_demotions_total{reason}` | 已激活主机降级的次数。原因分为 manual 手动交接、worker_stall 工作线程阻塞、shutdown 正常停机、lease_lost 其他失主 |
| `handoff_attempts_total`、`handoff_failures_total{reason}` | 手动交接调用次数和失败次数。失败原因包括 busy、not_leader、not_ready、release_unconfirmed、internal |
| `last_promotion_duration_ms`、`last_handoff_duration_ms` | 最近一次从接受租约到激活或失败的耗时，以及旧主处理手动交接的耗时。两者均不能直接当作客户端中断时间 |
| `recovery_state`、`local_recovered` | 0 空闲，1 恢复中，2 内存恢复完成，3 失败。后者标记无 Ready 主时成功加载本地基线的状态 |
| `recovery_attempts_total`、`recovery_failures_total`、`recovery_consecutive_failures` | 本机和远端恢复的累计尝试、累计失败、连续失败次数。成功清零连续失败。等待首次注册或等待有效来源、尚未开始尝试时，次数不会增长 |
| `recovery_last_failure` | 最近一次失败原因，重试期间保留，成功后清零。见下表 |
| `recovery_duration_seconds`、`recovery_last_success_timestamp_seconds` | 当前尝试已耗时或最近一次完成的耗时，上次成功的 Unix 秒时间戳。未成功过时为 0 |
| `recovery_downloaded_bytes`、`recovery_total_bytes` | 本次已下载字节与已知清单字节。按 Instance 累加，后续清单可使总量增加。本机复用时两者可均为 0 |
| `recovery_finishing`、`recovery_finish_unconfirmed` | 正在与源端确认恢复完成、源端最终确认未收到。内存恢复完成后仍需核验副本身份和竞选资格 |

| 失败码 | 含义 | 失败码 | 含义 |
|---|---|---|---|
| 0 | 无失败 | 6 | 基线加载或安装失败 |
| 1 | 无匹配的本机基线 | 7 | 增量拉取或重放失败 |
| 2 | 来源或授权失效、协商失败 | 8 | 超过恢复时限 |
| 3 | 快照导出或传输失败 | 9 | 恢复被取消 |
| 4 | 可用空间不足或无法确认空间 | 10 | 内部错误 |
| 5 | 清单或快照校验失败 | 11 | 接收增量的收件箱异常 |

进程被强杀时无法自行记录降级。正常停机事件也可能来不及被抓取。判断频繁切换时结合两端的激活次数、服务代次、接单情况和 `up`。一次成功交接只确认旧主释放租约，运维操作仍应按[交接流程](#进程重启与计划交接)核对新主 Ready 地址。监控采样不能用于选主或请求路由。

### 磁盘与 RocksDB

`kvcm_meta_replication_disk_` 下的 `probe_ok`、`total_bytes`、`available_bytes`、`usage_ratio` 分别表示采样成功、文件系统容量、服务可用字节和水位（1 减去可用比例）。`area=database` 跟随实际打开的库，`replica` 对应配置的备份根目录，`recovery` 对应恢复工作目录。同盘的读数不能相加。采样失败时只保留 `probe_ok=0`，防止上次的可用空间误导排障。

下表省略 `kvcm_meta_rocksdb_` 前缀。主备按缓存实例采集，热接管后继续观察转交的本地库。

| 指标 | 排查用途 |
|---|---|
| `stats_available`、`persistent_failure` | 属性采样成功、持久化路径失败或已无盘接管。内存可用和磁盘可用需要分别判断 |
| `total_sst_bytes`、`live_sst_bytes`、`estimate_live_data_bytes` | SST 总量、当前版本引用的 SST 和有效数据估算。磁盘水位另含 WAL、临时文件及同盘其他数据 |
| `pending_compaction_bytes`、`level0_files` | 待整理数据量估算及 L0 文件数。持续上升时检查写入速度、磁盘吞吐和剩余空间 |
| `max_background_jobs`、`max_subcompactions`、`running_compactions`、`compaction_pending` | 后台任务上限、单个合并任务的并行度上限、正在执行的 Compaction 数量和是否有待执行任务 |
| `write_stopped`、`delayed_write_rate`、`background_errors` | 停写状态、RocksDB 延迟写速率属性（字节/秒）和本次开库以来的后台错误数。重新开库后计数可能重置 |

RocksDB 自行调度 Flush 和 Compaction。若积压持续增长，先看磁盘 I/O、剩余空间与后台错误，再分别调整主备存储 URI 的 [`rocksdb_max_background_jobs` 和 `rocksdb_max_subcompactions`](local_rocksdb_metadata.md#configuration)。增大并发可能抢占前台资源。应提前预留工作空间，避免在空间紧张时强制做全量 Compaction。
