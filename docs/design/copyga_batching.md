# 同步复制合批

同步复制以 location 为准入和完成单位。执行器可将多个已完成准备的 location 合并为一次存储 `Copy` 调用。合批不改变每个 location 的完成结果，也不合并异步 `Copy`。

## 批次构造

`MigrationManager::BatchSubmit` 分配目标 URI，登记 `CLS_WRITING` location，并激活已预留的任务。随后，`SchedulePlanExecutor::SubmitCopyBatch` 在任务进入执行队列前，将同一提交中连续且兼容的任务合批。合批要求任务的 `instance_id`、执行存储和执行延迟相同；执行器不跨提交等待凑批。

一次存储调用按顺序接收源、目标两组一一对应的 URI。执行器记录每个 location 在批次中的起始下标和 URI 数量，并按原提交顺序为每个 location 返回独立的 future。合批使用一个执行线程名额，不改变副本并发或迁移执行线程的上限。

## 批次上限

| 环境变量 | 默认值 | 约束 |
| --- | ---: | --- |
| `KVCM_MIGRATION_COPY_BATCH_MAX_URIS` | 64 | 每批源 URI 数量；有效范围为 1 至 64。 |
| `KVCM_MIGRATION_COPY_BATCH_MAX_BYTES` | 4 GiB（`4294967296` 字节） | 每批源数据的总字节数；最小值为 1 字节。 |

如果一个 location 单独超过任一上限，执行器会提交单项任务，而不会拆分该 location。这两个值不限制单项复制的大小，也不构成全局在途配额。

例如，三个兼容的 location 分别包含 2、1 和 2 个源 URI。如果 URI 上限设为 3，且字节上限不构成限制，执行器会发出两个调用：第一个包含前两个 location 的 3 对 URI，第二个包含第三个 location 的 2 对 URI。

默认配置以每批 64 对 URI 为目标。按每个 spec 为 50 MiB 估算，64 个 spec 合计 3200 MiB，低于 4 GiB，可为 spec 大小波动留出余量。计算时使用该 location 中所有待复制 spec 的字节总量，而不是单个 spec 的大小。

## 结果与失败边界

如果后端返回的结果数与请求的 URI 对数一致，执行器按下标将结果分配给各 location。对于每个 location，只有其全部 URI 均复制成功，执行器才返回成功。某一 URI 的失败不影响同批中其他 location 的明确成功结果。

如果调用抛出异常或返回的结果数不符，批内任务的结果均为未确认。未确认的结果既不能用于发布成功，也不能证明目标可安全复用。执行器停止时，尚未执行的批次会为每个 location 返回错误。

## 排空副本的完成语义

`ReplicationTrigger` 只复制源 location 中位于排空节点的 spec，其余 spec 不参与复制。复制成功后，`MetaSearcher::BatchAdoptReplicaSpecs` 在一次原子元数据更新中将新 URI 换入原 location，并将被替换的旧 URI 移入目标 location。源 location 保留原 ID、创建时间、`CLS_SERVING` 状态以及 spec 的数量和顺序，仍独立覆盖整个 block。此操作不是裁剪源 location，也不会把目标发布为另一个可服务的副本。

目标 location 转为 `CLS_DELETING`，只持有被替换的旧 URI。迁移管理器在权威读取确认换入、且内存视图收敛后，方可移除该目标记录。如果无法确认换入或移除，迁移管理器会保留去重标记和活跃任务，等待后台收敛。
