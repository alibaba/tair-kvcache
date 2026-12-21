# 存储节点替换期间的复制诊断

> [English Version](replication_audit_en.md)

启用方式为在 KVCM 进程环境中设置 `kvcm.replication_audit.enabled=true`，且必须在替换发生**之前**完成设置，随后重启进程。`kvcm_replication_audit_enabled` 作为等价写法一并接受。该开关每个进程只读取一次，默认值为 false。日志留存范围应当覆盖排空开始之前直至节点退出后的读取窗口。INFO 级别日志必须处于启用状态；若未启用，则不会构造任何记录。

按定义，这些记录是逐 block 的诊断记录，不做采样，因此量可能很大。限定范围的方式为 `kvcm.replication_audit.instances`（等价写法 `kvcm_replication_audit_instances`），取值为逗号分隔的 instance 列表；留空表示覆盖全部 instance。此处过滤优于采样：该记录流按 `(instance_id, block_key)` 关联，一旦被采样丢弃，即与从未复制过的 block 无法区分。被过滤掉的 instance 完全跳过记录构造。实验结束后应当关闭该开关。

每一行 `replication_audit ` 日志包含一个 JSON 对象。`block_key` 与 `address` 均为字符串，以保留 64 位精度。URI 中的 userinfo 与未识别的查询参数一律省略。地址身份包含 storage、节点、介质/range、偏移与时间；同一地址可以被复用，因此不得仅凭地址进行关联。

事件类型与含义如下：

| 事件 | 含义 |
| --- | --- |
| `replica_candidate` | 观察到一个正在排空的源；包含源 location/specs、截止时间与入队结果。 |
| `replica_skipped` | 包含因并发额度或剩余窗口检查而被拒绝的 block 与源地址。 |
| `replica_submit_rejected` | 其他副本提交错误；按 instance 与 block 同 candidate 记录关联。 |
| `copy_mapping` | 已分配的源到目标地址对（`address_pairs`）以及两端的 location ID。该记录**不**表明复制已被受理或已完成。 |
| `copy_submitted` | 复制已被 executor 受理；目标尚未被证明可用。 |
| `copy_completed` | 复制成功，目标已转为 SERVING，且元数据同步成功。 |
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