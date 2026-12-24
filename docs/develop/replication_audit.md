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
| `copy_completed` | 复制成功，且终态元数据写已被受理。普通迁移是目标转为 SERVING；副本复制是新地址采纳进源、目标 tombstone 被退休，而非提升。本记录可能在发布未确认时发出，须按同一 block 与 `replica_publication_unconfirmed` 关联判断。 |
| `replica_specs_adopted` | 被搬迁 spec 的新地址已在一次 targeted 读改写中换入源。包含 `adopted_specs`（名称与新地址）、`abandoned_specs`（名称与旧地址）、`rewritten_spec_count`、`source_spec_count`、`already_adopted`、`tombstone_bytes` 与 `retired`。 |
| `replica_target_retire_pending` | 退休未完成。包含 `src_location_id`、`tombstone_location_id`、`tombstone_bytes`，以及 `reason` 与 `error_code` 中恰好一个。共三种可区分取值：`reason=replica_swap_unresolved`（交换尚未在权威视图取得证明，或热视图尚未收敛；同时携带 `hot_converged`）；`error_code`（退休 CAD 重试耗尽，行仍在）；`reason=retire_ambiguous_source_absent`（歧义 CAD 之后行已消失但源无法确认，因此仅字节计费未结算）。残留物为一行引用被放弃地址的 CLS_DELETING 记录，绝不涉及活分配。 |
| `replica_swap_abandoned` | 因整个 instance 即将被移除而放弃未解决交换的围栏。包含 `src_location_id`、`tombstone_location_id` 与 `tombstone_bytes`。不改动任何元数据，也不释放去重标记：该 instance 及其 indexer 随后即被释放。 |
| `replica_publication_unconfirmed` | 采纳已落地，但发布或退休未确认。tombstone 可能已退休也可能未退休，由 `tombstone_retired` 字段指明。按成功计数，不按失败计数。 |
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

随后以状态 fences 的比较并删除仅删元数据地退休 tombstone，并扣减其字节一次。本路径绝不提交其地址的物理删除：这些地址已被放弃，且节点可能已将其复用给其他 block。

## 收敛与活跃围栏

两个视图可能朝任一方向分歧。默认异步路由下，主写入队即返回 `EC_OK` 并立即施加热镜像，因此稍后的 flush 失败会使热视图超前于持久视图。主写报告失败时镜像被跳过，则使热视图落后。按分类重放只能修复后一个方向：热视图已交换时分类为 DONE 而不写任何内容，持久侧因此永远得不到修复。

因此收敛按首次采纳的证据无条件写出交换后的一对行（`force_swap` 与 `replacement_specs`）。该写入对已交换的视图幂等，对未交换的视图完成交换。完成路径在证明与强制写入之间交替，最多三轮。

未完全解决的交换保留活跃任务条目，状态为 `kUnresolvedReplica`，并保留去重标记。该条目即围栏：它阻止 reclaim 与垃圾回收把目标当作 orphan WRITING 行处理，从而物理释放持久采纳源所引用的地址。若在热目标仍为 WRITING 时移除该条目，即会发生上述释放。system worker 类别上的后台工作重新执行证明与强制写入，前五次间隔 200 毫秒，其后为 5 秒。收敛按 `(instance, block)` 单飞：两个并发 pass 退休同一个 tombstone 会重复扣减其字节。交换完全解决或热视图已收敛之后，该条目即被移除；去重标记只在完全解决时释放。取消对围栏内的条目返回 `kBusyCompleting`，而不是把它标记为可物理清理；重复的完成回调同样被拒绝。

`RemoveInstance` 只在该 instance 的 indexer 摘除之后才放弃未解决的围栏。在此之前 reclaim 仍能取到该 indexer，而 reclaim 的 orphan-WRITING 判定没有宽限期，因此提前放弃围栏即开出一个活地址被物理释放的窗口；若随后的 registry 移除失败，该窗口即长期存在。有界 drain 等待忽略围栏内的条目：取消对它们返回 busy，等待其收敛会使移除超时。放弃发生在 detached trim 之前，因为 trim 走同一个受围栏约束的准入，围栏仍在会使这些行被跳过而泄漏。

采纳写结果不确定时，绝不按「未生效」处理。即使写报告 `EC_ERROR`、`EC_TIMEOUT` 或 `EC_IO_ERROR`，原语仍保留 `modifier_applied` 与已采纳/被放弃分片的证据，因为丢回包可能意味着交换已提交。写被受理与写结果不确定两种情形都走收敛路径，都不授权物理清理目标。清理只在 modifier 从未被接受时到达，该情形意味着没有任何写入发生。

目标清理读取的是热视图，而非权威视图。它只在 modifier 从未被接受时到达，因此热视图与持久视图一致，按热视图读取不会释放活分配。若在此处改用权威读取，反而会在默认异步配置下让清理变成静默 no-op：持久视图可能尚未显示本进程刚创建的行，从而泄漏该分配。

如果两次写入之间发生崩溃，遗留的是一个仅引用被放弃地址的 DELETING tombstone。没有任何自动路径会选中 DELETING 行，因此不会释放活分配；残留物为一行元数据及其字节计费，由 `replica_target_retire_pending` 记录。退休在完成调用内重试；删除结果不确定时，通过读回两行加以判别：若 tombstone 已消失而采纳后的源仍在，则补偿扣减字节恰好一次。

被放弃的旧地址不执行删除，由排空节点的退出予以回收。因此在节点退出之前，storage usage 会少计被搬迁的字节数；一旦排空被取消，这些地址即不再被任何 location 引用。

## 删除准入与源围栏

采纳会就地改写源行的地址。在本特性之前，按定义，同一 location ID 的分片内容不可变，因此取自热视图的删除期望值不可能授权覆盖不同的内容。该前提已不再成立：与陈旧快照完全一致的陈旧热行会通过期望值校验，CAS 随即把旧地址以 CLS_DELETING 写回，覆盖已采纳的源。

仅靠权威预读不能关闭该窗口。预读与受锁比较是两次独立读取，在两者之间提交的采纳即可击败预读。受锁比较本身在带缓存的后端上读取热视图，既有的 maintenance 读取路由在该配置下同样校验热视图，因此不能被复用为持久比较。

改以活跃复制围栏作为门禁。`MigrationManager::HasActiveCopySourceLocation` 报告某个 location 是否为活跃复制任务的源，与既有的 `HasActiveCopyTargetLocation` 并列。删除准入在同一分片围栏下查询两者，并逐槽跳过被围栏的行。跳过不改动该槽的读取码，因此聚合结果仍为 `EC_OK`，兄弟行照常准入；若把被围栏的行改成硬读取错误，则会使整批失败并中止 trim 页。围栏在 `CacheManager` 装配期、任何 worker 启动之前设置一次，并以弱引用捕获 migration manager：manager 持有 executor，强捕获会构成引用环。

该条目自 preparing 占位起即存在，早于任何复制 I/O，并一直存续至 `kUnresolvedReplica` 之后热视图收敛为止。因此该窗口端到端处于围栏之内。收敛之后热源引用新地址，陈旧的 prune 期望值即无法通过比较；普通 reclaim 则把新地址以 DELETING 写下，属于正确的淘汰。

仅在自有收敛机制的拆除路径上豁免围栏。trim 自有 generation 与取消机制，对其施加围栏会搁死整页。`SubmitMetaDelete` 不是纯拆除路径——面向客户端的 `RemoveCache` 同样走它——因此它查询同一个围栏，并逐槽跳过被围栏的行。

读路径 prune 携带探测时的 location 快照作为删除期望值，其预读按权威视图进行。序列化只发生在确认缺失、即将被 prune 的 location 上，不发生在普通读取上。写路径 prune 携带相同期望值，两处 `FilterWriteCache` 站点均已覆盖。

prune 准入在有界的后台路径上执行，不在请求线程上执行。否则预读及其 `Sync` 会阻塞一次仅发现数据缺失的读或写，即使没有任何节点正在排空。`ReclaimerTaskSupervisor::SubmitDeferred` 把请求交给 system 类别的 worker，按 `(instance, block, location)` 对已在途的目标去重，并在在途 location 数超过 65536 时整批丢弃。丢弃是安全的：后续读写会重新收集同一批目标，垃圾回收每轮也会重扫。

残留事项：滞留的 DELETING tombstone 是一行元数据及其字节计费，目前尚无自动清扫。在热视图收敛但未取得持久证明时移除围栏，会遗留该 tombstone 与一个粘性去重标记；此后对该 key 的 `RemoveCache` 或 trim 即可能把 tombstone 引用的被放弃地址提交物理删除，而退休 CAD 绝不这样做。退休结果不确定时的补偿扣减，以权威读取显示「tombstone 已消失而采纳后的源仍在」为门槛；若 operator 的 trim 分批只删掉了 tombstone，或并发 reclaim 删掉了源，该笔计费仍可能结算错误。上述情形均由 `replica_target_retire_pending` 显式暴露，而非静默吸收。

## 受理重试与窗口

block 忙（`EC_EXIST`）与并发额度受限（`EC_OUT_OF_LIMIT`）导致的拒绝会保留源任务并重试，无需再发生一次业务读取，退避时间为 100 毫秒。队列容量把正在提交中的任务一并计入，因此新的读取不会挤占重试。清空排空队列时按 generation 使尚未完成的批次失效。已受理的副本保留其源标记；异步终态失败与取消会释放该标记，交换完全解决的完成终态同样释放该标记——完全解决指已在权威视图取得证明、热视图已收敛，且 tombstone 已退休。

`kvcm.replication.min_remaining_ms` 默认值为 10000（10 秒），在构造时读取一次，不支持动态重载。副本并发上限为 64，实际并发还取决于共享的迁移 worker 预算。已有的环境变量覆盖优先于默认值。去重键仍为 instance、block 与真实源 location ID 的组合，并携带准入代次，使旧代次的工作不会清掉新代次的标记。一旦完成的副本解决了其交换，该标记即被释放：源在两个视图中都已不再引用被放弃的旧地址，因此同一窗口内第二个节点进入排空时，必须能够产生新的任务。无论搬走部分还是全部分片，该结论都成立，因为两种情形下源都不再引用旧地址。源 create time 仍只用于复制完成的有效性校验，不作为触发器额外的去重维度。

`replica_deferred` 记录首次重试，包含源 specs 与原因 `block_busy` 或 `concurrency_limit`。