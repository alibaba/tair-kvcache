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
| `replica_target_retire_pending` | 退休未完成。包含 `src_location_id`、`tombstone_location_id`、`tombstone_bytes`，以及 `reason` 与 `error_code` 中恰好一个。共三处发射点、四种可区分取值：`reason=adopt_unconfirmed`（采纳写结果不确定且没有任何一次重放真正写过，因此刻意保留 tombstone）；`reason=adopt_sync_unconfirmed`（采纳已确认但其 flush 未确认）；`error_code`（退休 CAD 重试耗尽，行仍在）；`reason=retire_ambiguous_source_absent`（歧义 CAD 之后行已消失但源无法确认，因此仅字节计费未结算）。残留物为一行引用被放弃地址的 CLS_DELETING 记录，绝不涉及活分配。 |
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

完成阶段把新地址采纳进源，而不是另行发布第二个 location。一次 targeted 读改写、在同一分片锁内交换两行的 spec 集合：源取得目标的新 GA 地址（仅限被搬迁的名字），目标取得源被放弃的旧地址。源保留其 location ID、create time、SERVING 状态、分片个数与分片顺序，因此写入前后源都单独覆盖整个 block。目标不被提升为 SERVING，而是成为 tombstone。该 block 最终以一个 location 结束，与复制之前一致。

不变量为：任意时刻每个已分配 GA 恰好被一行元数据引用。写入之前，源引用旧地址、目标引用新地址；写入之后，源引用新地址、tombstone 引用被放弃的旧地址。任何持久态都不会出现某个分配有两个引用者或零个引用者。

tombstone 在同一次写入中被置为 CLS_DELETING。该状态有两项作用。其一，触发 `requires_secondary_admission`：在 `memory_primary` 路由下据此经 `ForceUpsert` 强制入队持久备份（是否强制取决于 `force_deleting_async_enqueue` 开关），默认的持久主路由则按普通队列预留受理。两种路由下 `EC_OK` 都意味着两行已被持久受理，但 `Sync` 本身不能证明入队，因此退休只在采纳取得 `EC_OK` 之后才发起。其二，使该行被写存在性计数排除，因此 tombstone 绝不会让 block 看起来已缓存。

随后以状态 fences 的比较并删除仅删元数据地退休 tombstone，并扣减其字节一次。本路径绝不提交其地址的物理删除：这些地址已被放弃，且 Provider 可能已将其复用给其他 block。

采纳写若已提交却报告歧义错误，热镜像会落后于持久视图，因为主写报告失败时镜像被跳过。完成路径按权威视图识别该情形，并重放采纳以收敛两个视图：热视图仍持有交换前的一对行时分类为 PENDING，重写同一对交换后的行（对持久视图幂等）；已收敛的视图分类为 DONE，不写任何内容。若不做这一收敛，退休会因状态 fence 读到陈旧热行而失败，且 reclaim 的 orphan-WRITING 淘汰与 prune 都会据该陈旧行授权 CAS 与物理释放，伤及持久采纳源所引用的分配。

如果两次写入之间发生崩溃，遗留的是一个仅引用被放弃地址的 DELETING tombstone。没有任何自动路径会选中 DELETING 行，因此不会释放活分配；残留物为一行元数据及其字节计费，由 `replica_target_retire_pending` 记录。退休在完成调用内重试；删除结果不确定时，通过读回两行加以判别：若 tombstone 已消失而采纳后的源仍在，则补偿扣减字节恰好一次。

被放弃的旧地址不执行删除，由排空 Provider 的退出予以回收。因此在 Provider 退出之前，storage usage 会少计被搬迁的字节数；一旦排空被取消，这些地址即不再被任何 location 引用。

读路径 prune 现在携带探测时的 location 快照作为删除期望值。采纳保留 ID、create time、分片个数与分片名，只改变地址；因此若 prune 不带期望值，一个持有采纳前快照的读取方在排空 Provider 退出后提交的 prune，即会删掉整个已采纳的行。序列化只发生在确认缺失、即将被 prune 的 location 上，不发生在普通读取上。

采纳写结果不确定时，绝不按「未生效」处理。即使写报告 `EC_ERROR`、`EC_TIMEOUT` 或 `EC_IO_ERROR`，原语仍保留 `modifier_applied` 与已采纳/被放弃分片的证据，因为丢回包可能意味着交换已提交。完成路径随后按权威视图读回两行并分类：源已不再引用旧地址即为已落地；源仍引用旧地址且目标仍为 WRITING 即为未生效；其余情形为不可判定。不可判定的结果走发布未确认尾部，该尾部绝不删除目标。

已落地但未确认的采纳，通过重放加以收敛，使热镜像与持久视图一致；主写报告失败时镜像会被跳过。只有「确实写过且返回 `EC_OK`」的重放才算确认——空操作的 `MA_SKIP` 同样返回 `EC_OK`，绝不允许它把被丢弃的持久备份洗成已确认的写。退休与去重键释放都以该确认加一次成功的 `Sync` 为门槛；否则保留 DELETING tombstone、标记保持粘性，并记录 `replica_target_retire_pending`。保留 tombstone 是安全的：它只引用被放弃的地址，而读取仍能从已采纳的源解析出整个 block。

目标清理读取的是热视图，而非权威视图。它只在交换未落地时到达——modifier 从未接受，或权威判别为未生效——因此热视图与持久视图一致，按热视图读取不会释放活分配。若在此处改用权威读取，反而会在默认 async-Redis 配置下让清理变成静默 no-op：持久视图可能尚未显示本进程刚创建的行，从而泄漏该分配。

prune 提交则确实按权威视图读取，因为探测快照取自热服务视图，必须与持久行比对；否则与陈旧快照完全一致的陈旧热行会通过期望值校验，CAS 又把热行内容写回持久视图，覆盖已采纳的源行。写路径 prune 与读路径 prune 携带相同期望值，两处 `FilterWriteCache` 站点均已覆盖。

残留事项：滞留的 DELETING tombstone 是一行元数据及其字节计费，目前尚无自动清扫。退休结果不确定时的补偿扣减，以权威读取显示「tombstone 已消失而采纳后的源仍在」为门槛；若 operator 的 trim 分批只删掉了 tombstone，或并发 reclaim 删掉了源，该笔计费仍可能结算错误。两种情形都由 `replica_target_retire_pending` 显式暴露，而非静默吸收。

## 受理重试与窗口

block 忙（`EC_EXIST`）与并发额度受限（`EC_OUT_OF_LIMIT`）导致的拒绝会保留源任务并重试，无需再发生一次业务读取，退避时间为 100 毫秒。队列容量把正在提交中的任务一并计入，因此新的读取不会挤占重试。清空排空队列时按 generation 使尚未完成的批次失效。已受理的副本保留其源标记；异步终态失败与取消会释放该标记，把新地址采纳进源的完成终态同样释放该标记。

`kvcm.replication.min_remaining_ms` 默认值为 10000（10 秒），在构造时读取一次，不支持动态重载。副本并发上限为 64，实际并发还取决于共享的迁移 worker 预算。已有的环境变量覆盖优先于默认值。去重键仍为 instance、block 与真实源 location ID 的组合，并携带准入代次，使旧代次的工作不会清掉新代次的标记。一旦完成的副本把新地址采纳进其源，该标记即被释放：源已不再引用被放弃的旧地址，因此同一窗口内第二个 Provider 进入排空时，必须能够产生新的任务。无论搬走部分还是全部分片，该结论都成立，因为两种情形下源都不再引用旧地址。源 create time 仍只用于复制完成的有效性校验，不作为触发器额外的去重维度。

`replica_deferred` 记录首次重试，包含源 specs 与原因 `block_busy` 或 `concurrency_limit`。