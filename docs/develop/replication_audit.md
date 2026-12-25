# 存储节点替换期间的复制诊断

> [English Version](replication_audit_en.md)

启用方式为在 KVCM 进程环境中设置 `kvcm.replication_audit.enabled=true`，且必须在替换发生**之前**完成设置，随后重启进程。`kvcm_replication_audit_enabled` 作为等价写法一并接受。该开关每个进程只读取一次，默认值为 false。日志留存范围应当覆盖排空开始之前直至节点退出后的读取窗口。INFO 级别日志必须处于启用状态；若未启用，则不会构造任何记录。

读取选点优先选择位于非排空 Provider 上、可读的 PACE 副本。仅当不存在此类可选副本时，才回退到可读的排空副本。storage 权重在选中的分组内仍然生效；排空状态不会使副本失效，也不会使其成为元数据清理的对象。当多个 location 贡献不同 spec 时，重名 spec 优先取自非排空 Provider，而仅存在于排空 Provider 上的 spec 仍然可读。普通查询与按后端查询都适用该偏好。分类依据是缓存的 Meta 节点状态，因此刷新延迟与已经下发的 URI 仍可能允许从原 Provider 读取。排空截止时间非零即表示该 Provider 正在排空（包含截止时间未知的 `-1`）；仅有截止时间到期并不证明节点不可达。

按定义，这些记录是逐 block 的诊断记录，不做采样，因此量可能很大。限定范围的方式为 `kvcm.replication_audit.instances`（等价写法 `kvcm_replication_audit_instances`），取值为逗号分隔的 instance 列表；留空表示覆盖全部 instance。此处过滤优于采样：该记录流按 `(instance_id, block_key)` 关联，一旦被采样丢弃，即与从未复制过的 block 无法区分。被过滤掉的 instance 完全跳过记录构造。实验结束后应当关闭该开关。

每一行 `replication_audit ` 日志包含一个 JSON 对象。`block_key` 与 `address` 均为字符串，以保留 64 位精度。URI 中的 userinfo 与未识别的查询参数一律省略。地址身份包含 storage、节点、介质/range、偏移与时间；同一地址可以被复用，因此不得仅凭地址进行关联。

事件类型与含义如下：

| 事件 | 含义 |
| --- | --- |
| `replica_candidate` | 观察到一个正在排空的源；包含完整的源 location（`source_specs`）、实际复制的子集（`moved_specs`）、截止时间与入队结果。 |
| `replica_skipped` | 包含因并发额度或剩余窗口检查而被拒绝的 block 与源地址。 |
| `replica_submit_rejected` | 其他副本提交错误；按 instance 与 block 同 candidate 记录关联。 |
| `copy_mapping` | 已分配的源到目标地址对（`address_pairs`）以及两端的 location ID。`spec_index` 是本次复制集合内的位置，不是源 location 的 spec 下标；`spec` 给出名称。该记录**不**表明复制已被受理或已完成。 |
| `copy_submitted` | 复制已被 executor 受理；目标尚未被证明可用。 |
| `copy_completed` | 数据复制成功。普通迁移还确认目标已提升。副本复制须按同一 block 与 `replica_publication_unconfirmed` 关联，再判断采纳与退休是否已确认。 |
| `replica_specs_adopted` | 记录交换证据：`adopted_specs`（名称与新地址）、`abandoned_specs`（名称与旧地址）、`rewritten_spec_count`、`source_spec_count`、`already_adopted`、`tombstone_bytes` 与 `retired`。修改器可在写入确认之前形成证据。 |
| `replica_target_retire_pending` | 退休尚未确认。包含 `src_location_id`、`tombstone_location_id`、`tombstone_bytes`，以及条件删除的 `error_code`，或 `reason=replica_swap_unresolved` 与 `hot_converged`。错误码并不证明该行仍然存在。 |
| `replica_swap_abandoned` | 因整个 instance 即将被移除而放弃未解决交换的围栏。包含 `src_location_id`、`tombstone_location_id` 与 `tombstone_bytes`。不改动任何元数据，也不释放去重标记：该 instance 及其 indexer 随后即被释放。 |
| `replica_publication_unconfirmed` | 采纳或退休尚未确认。`tombstone_retired` 指明退休是否已确认。数据复制仍按成功计数。 |
| `copy_failed` / `copy_rejected` | 终态失败或受理前拒绝，附带原因与 location ID。失败原因可能描述的是结果不确定的情形，并非物理数据缺失的证明。 |
| `lookup_result` | 来自 `GetCacheLocationsByBackend` 的诊断结果，取自异步清理之前：最终选中的 location、原始候选，以及 MightExist 返回 false 的确切 URI。 |

对于 `lookup_result`，`result=miss` 表示在所请求的后端/spec 选择条件下，该 **key** 没有选中任何 location。它既不代表 Prefill 请求的最终命中率，也不代表 transfer client 的读取失败。`hit_with_unavailable_location` 表示缺失或状态未知的候选与一个被选中的替代 location 同时存在，应当计入元数据查询命中。`storage_probe=unknown` 不得按确认缺失处理。`might_exist` 是后端给出的乐观存在性结果，并非物理读取成功的证明。被 mask 的 key 不会被查询，也不会被记为 miss。

排查节点退出后的 miss，步骤如下：

1. 按 `(instance_id, block_key)` 与实验时间窗口进行关联。
2. 查看 `confirmed_missing_uris`，不得假定一个缺失的多 spec location 中每个 spec 都不可用。同时查看被选中的替代 location。
3. 将每条 `copy_mapping` 与其终态记录关联，关联键除 instance 与 block 之外还须包含两端的 location ID。将缺失地址同源地址对与目标地址对分别比对；不得把已废弃的源地址误判为失败的副本。
4. 如果该 key 当前为 `metadata_result=no_entry`，则使用先前的 mapping 记录恢复其原有地址。当前的元数据 miss 本身无法重建已被清理的地址。
5. 检查 `replica_skipped` 与入队拒绝记录。缺少完成记录属于**结果未知**，并非未发生复制的证明：日志可能不完整，开关可能已被关闭，复制也可能仍在进行中。

从留存文件中提取记录的示例：

```sh
rg --no-filename 'replication_audit ' kv_cache_manager.log* |
  sed 's/^.*replication_audit //' > replication-audit.jsonl
jq -c 'select(.event == "lookup_result" and .result == "miss")' replication-audit.jsonl
jq -c 'select(.block_key == "BLOCK_KEY")' replication-audit.jsonl
```

这些诊断不改变查询选点、清理、复制并发、重试行为或排空截止时间，也不会追溯重建开关启用之前所执行替换的地址历史。

## 复制范围与源地址采纳

复制仅搬迁位于排空 Provider 上的 spec。按定义，同一 location 的各分片共享同一个 storage，但不共享 Provider；因此按整个 location 复制，会把分片分布在排空节点与健康节点上的 block 的全部分片一并搬迁。`replica_candidate` 中 `source_specs` 与 `moved_specs` 的数量之比即该放大倍数。

完成阶段把新地址采纳进源，而不是另行发布第二个 location。一次 targeted 读改写、在同一分片锁内交换两行的 spec 集合：源取得目标的新地址（仅限被搬迁的名字），目标取得源被放弃的旧地址。源保留其 location ID、create time、SERVING 状态、分片个数与分片顺序，因此写入前后源都单独覆盖整个 block。目标不被提升为 SERVING，而是成为 tombstone。该 block 最终以一个 location 结束，与复制之前一致。

不变量为：任意时刻每个已分配地址恰好被一行元数据引用。写入之前，源引用旧地址、目标引用新地址；写入之后，源引用新地址、tombstone 引用被放弃的旧地址。任何持久态都不会出现某个分配有两个引用者或零个引用者。

原语接受 WRITING 或 DELETING 的目标，仅为使已落地交换的重放能够通过入口检查。两种分类各自锁定状态与地址：PENDING 要求目标为 WRITING，DONE 要求目标为 DELETING。若不锁定状态，并发 trim 或整 key 删除把仍引用新地址的目标翻成 DELETING 之后，即会被判为 PENDING，把这些地址采纳进源，而那条删除流水线随后会释放源刚引用的地址。

目标缺失分支要求对每个被搬名字取得正面证明：该名字必须在源上恰好存在一次，且已不再引用旧地址。名字在源上整体缺失并不构成采纳的证据——无从证明它曾被搬迁，且源此时不覆盖整个 block。该分支因此失败，而不是报告 `already_adopted`。

强制收敛写入跳过分类，但不跳过校验。两行必须整体处于交换前的形状（目标为 WRITING 且引用新地址，源引用旧地址）或交换后的形状（目标为 DELETING 且引用被放弃的旧地址，源引用新地址）。被第三方改写的目标，以及已被合法写入更新到第三个地址的源，都不符合任一形状，一律拒绝：收敛绝不从他人改写的行采纳，也绝不覆盖更新的合法写入。

tombstone 在同一次写入中被置为 CLS_DELETING。该状态有两项作用。其一，触发 `requires_secondary_admission`：在 `memory_primary` 路由下据此经 `ForceUpsert` 强制入队持久备份（是否强制取决于 `force_deleting_async_enqueue` 开关），默认的持久主路由则按普通队列预留受理。其二，使该行被写存在性计数排除，因此 tombstone 绝不会让 block 看起来已缓存。

退休要求正面证明，而不是一个写入返回码。`Sync` 只等待已经入队的写；它不能证明入队，且只含 barrier 的批次即使前一批失败也报告成功。因此完成路径先调用 `Sync`，随后一次读回权威视图中的两行。只有该读回显示源引用新地址、且不再引用任何被放弃的旧地址，同时目标已不在或为一行恰好引用被放弃地址的 CLS_DELETING 记录时，才发起退休。必须一次读回而非分两次：持久写入单元是覆盖这两个 field 的一次更新，分两次读可能观察到撕裂的一对行。

`GetLocationsFromPrimary` 在两种配置下都是权威视图。默认路由读取持久后端。在 `memory_primary` 下它读取缓存，因为该模式下缓存本身即权威，持久备份是已文档化的有损尽力而为。

退休在元数据分片锁内将完整 tombstone 与快照比对，并且只删除目标元数据字段。tombstone 即使是热视图中的最后一行，持久视图中仍可能有其他行，因此退休不得删除整键。

如果持久视图是权威视图，退休须先读回确认目标字段不存在，再移除热视图中与快照匹配的行。`Sync` 不能证明字段不存在，因为此前的写入批次可能已经失败。若持久删除已经提交但未收到响应，仍可通过读回确认。成功移除匹配的热行时，仅扣减一次 location 计数和字节用量。若没有热镜像，未收到删除响应时不推定应当扣减。在 `memory_primary` 下，成功移除本地行即可结算，持久删除仍为尽力而为。若仅热视图缺少该行，则仍未确认退休。

退休路径不会提交已放弃地址的物理删除。存储后端可能已将这些地址分配给其他 block。

## 收敛与活跃围栏

两个视图可能朝任一方向分歧。默认异步路由下，主写入队即返回 `EC_OK` 并立即施加热镜像，因此稍后的 flush 失败会使热视图超前于持久视图。主写报告失败时镜像被跳过，则使热视图落后。按分类重放只能修复后一个方向：热视图已交换时分类为 DONE 而不写任何内容，持久侧因此永远得不到修复。

重放使用首次采纳的证据（`force_swap` 与 `replacement_specs`）。两个视图中的源、目标行均须符合交换前或交换后的形状。持久后端须确认两行仍与快照一致，才可更新。Redis 在同一条命令中完成比较和更新，因此重放不会重建新主已经删除的行。若记录缺失、读取未确认，或后端不支持条件更新，则不重放。完成路径在验证与条件重放之间交替，最多三轮。

未完全解决的交换保留 `kUnresolvedReplica` 任务条目及去重标记。该条目即围栏：热目标仍为 `WRITING` 时，围栏阻止回收或垃圾收集释放持久源已引用的地址。后台任务重新验证并重试交换，前五次间隔 200 毫秒，其后为 5 秒。同一 `(instance, block)` 同时只执行一次收敛。完全解决时释放任务条目和去重标记。若仅热视图已收敛，可以仅释放任务条目；如果采纳已经确认、尚待退休，则继续保留该条目。

如果 trim 删除原有两行，确认两行均不存在后仅释放任务条目。如果 trim 只删除目标，且两侧均显示原有源行仍为 `SERVING`、仍持有待迁移的旧地址，则按交换已中止处理，释放任务条目和去重标记。两种情况均在分片锁内验证，不记为采纳成功。围栏内的条目拒绝取消和重复的完成回调。

同一主节点任期内，所有未收敛交换共用一条后台扫描链；没有未收敛交换时即停止扫描。若任期已变更，排队任务不访问元数据；迁移停止时会等待已准入的收敛任务结束，再摘除索引器。

`RemoveInstance` 只在该 instance 的 indexer 摘除之后才放弃未解决的围栏。在此之前 reclaim 仍能取到该 indexer，而 reclaim 的 orphan-WRITING 判定没有宽限期，因此提前放弃围栏即开出一个活地址被物理释放的窗口；若随后的 registry 移除失败，该窗口即长期存在。有界 drain 等待忽略围栏内的条目：取消对它们返回 busy，等待其收敛会使移除超时。放弃发生在 detached trim 之前，因为 trim 走同一个受围栏约束的准入，围栏仍在会使这些行被跳过而泄漏。

按定义，`modifier_applied` 仅表示修改器已构造交换载荷，不表示存储已受理写入。此后若返回非 `EC_OK`，不论错误码为何，均进入收敛流程。部分错误发生在写入之前，另一些错误可能发生在某一视图已受理写入之后。不得仅凭错误码授权物理清理目标或释放去重标记。如果写入在派发前被拒绝，则重试交换，而不回滚已完成的数据复制。

若采纳在修改器构造载荷之前被拒绝，目标清理读取热视图。若改读权威视图，异步写入尚在队列中时可能查不到刚创建的目标行，导致其分配未清理。

若采纳已持久化、退休尚未执行时发生崩溃，则会遗留一个仅引用已放弃地址的 DELETING tombstone。退休在完成调用内重试临时错误。每次重试使用同一行快照；已被改写的行不是重试对象。

被放弃的旧地址不执行删除，由排空节点的退出予以回收。因此在节点退出之前，storage usage 会少计被搬迁的字节数；一旦排空被取消，这些地址即不再被任何 location 引用。

## 删除准入与源围栏

键标签刷新会重写完整的 location 行。除带缓存的异步 Redis 外，采用带缓存的持久主存储时，刷新在分片锁内比较热视图与持久视图中的完整 location 集合。若两者不一致，则跳过该键，避免刷新只提交副本交换中的一行。

采纳会就地改写 `SERVING` 源行的地址，而不改变 location ID。即使权威视图已换入新地址，陈旧的热行仍可能匹配删除期望值。仅凭权威预读不能关闭该窗口，因为采纳可能在预读之后提交。

除带缓存的异步 Redis 外，采用持久主存储时，普通删除在执行状态 CAS 的同一把分片锁内同步此前已受理的写入。若带本地缓存，删除还会拒绝写入与持久值不一致的行。此校验发生在写入前，不证明删除状态已经持久化。

采用带本地缓存、以异步 Redis 为持久主存储时，普通删除准入和标签刷新读取热视图，不在分片锁内额外等待队列或比较持久记录，因此可能无法识别持久视图中的分歧。在线 `Trim` 和副本收敛仍保留各自的持久校验。

容量回收与 GC 对每批扫描读取一次围栏快照，以筛选候选。删除准入在状态 CAS 之前，只取一次任务表锁，为选中的 block 重新获取快照；随后在锁外跳过受保护的行。其余行仍须通过元数据分片锁内的校验。

只有指定精确 location 的迁移清理请求携带所属复制任务的标识。即使执行器先于任务移除处理该请求，也能通过该任务自身的围栏；该标识不能绕过后继任务或未收敛交换的围栏。

在线 trim 使用独立的取消代次。采用带缓存的持久主存储时，trim 在分片锁内比对选中的热行与持久行；若另一个持久行仍引用其中任何一个地址，则拒绝删除。写入状态后，必须读回匹配的持久 `DELETING` 行，才准入物理释放。显式 `RemoveCache` 请求若遇到围栏，会在改写任何行之前拒绝整批并返回可重试的占用状态。成功响应表示准入成功，不等待物理删除。

读路径 prune 携带探测时的 location 快照作为删除期望值，其预读按权威视图进行。序列化只发生在确认缺失、即将被 prune 的 location 上，不发生在普通读取上。写路径 prune 携带相同期望值，两处 `FilterWriteCache` 站点均已覆盖。

prune 准入在有界的后台路径上执行，不在请求线程上执行。否则预读及其 `Sync` 会阻塞一次仅发现数据缺失的读或写，即使没有任何节点正在排空。`ReclaimerTaskSupervisor::SubmitDeferred` 把请求交给 system 类别的 worker，按 `(instance, block, location)` 对已在途的目标去重，并在在途 location 数超过 65536 时整批丢弃。丢弃是安全的：后续读写会重新收集同一批目标，垃圾回收每轮也会重扫。缺失清理的准入和释放操作仅在受理请求的任期内启动；降级使原任期的排队工作失效，并在摘除索引器前等待已准入的操作结束。

残留事项：若进程崩溃，`DELETING` tombstone 及其用量可能保留，目前没有通用清理流程。如果热视图已收敛，但采纳尚未确认，围栏可能移除，去重标记仍保留。后续的 `RemoveCache` 或 trim 可能提交已放弃地址的物理删除；退休本身不提交此类删除。若删除未收到响应，且没有匹配的热行可供移除，则相应用量可能尚未结算。完成路径通过 `replica_target_retire_pending` 记录未确认的退休。

## 受理重试与窗口

block 忙（`EC_EXIST`）与并发额度受限（`EC_OUT_OF_LIMIT`）导致的拒绝会保留源任务并重试，无需再发生一次业务读取，退避时间为 100 毫秒。队列容量把正在提交中的任务一并计入，因此新的读取不会挤占重试。清空排空队列时按 generation 使尚未完成的批次失效。已受理的副本保留其源标记；异步终态失败与取消会释放该标记，交换完全解决的完成终态同样释放该标记——完全解决指已在权威视图取得证明、热视图已收敛，且 tombstone 已退休。

`kvcm.replication.min_remaining_ms` 默认值为 10000（10 秒），在构造时读取一次，不支持动态重载。副本并发上限为 64，实际并发还取决于共享的迁移 worker 预算。已有的环境变量覆盖优先于默认值。去重键仍为 instance、block 与真实源 location ID 的组合，并携带准入代次，使旧代次的工作不会清掉新代次的标记。一旦完成的副本解决了其交换，该标记即被释放：源在两个视图中都已不再引用被放弃的旧地址，因此同一窗口内第二个节点进入排空时，必须能够产生新的任务。无论搬走部分还是全部分片，该结论都成立，因为两种情形下源都不再引用旧地址。源 create time 仍只用于复制完成的有效性校验，不作为触发器额外的去重维度。

`replica_deferred` 记录首次重试，包含源 specs 与原因 `block_busy` 或 `concurrency_limit`。
