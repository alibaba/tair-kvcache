# Delete 准入的锁外持久化校验

`RemoveCache` 的正常删除路径先把目标 Location 标记为 `CLS_DELETING`，再确认标记持久化，
最后提交后台物理删除。RPC 成功表示删除已获准并提交，不表示物理空间已经释放。

在 `cached + RocksDB`、`memory_primary=false`、`rocksdb_async=true` 配置下，
写入成功入队后即可更新内存视图。删除准入仍须核对持久化目标，防止用替换前的 URI 删除数据。
此前，准入在持有本批索引分片锁时执行 `Sync` 和持久化回读；同队列其他 Key 的落盘延迟也可能
延长持锁时间，阻塞使用同一分片的 StartWrite、FinishWrite 和其他修改。

## 正常运行的 cached 路径

每个索引批次按以下顺序执行：

1. 短暂获取本批分片锁，记录每个目标所在分片的修改代次，然后释放全部锁。
2. 在索引锁外 `Sync(batch_keys)`，再按目标 Location ID 批量回读持久化后端。
3. 重新加锁，读取当前内存视图。只有分片代次未被其他修改改变，且内存旧值与持久化快照
   匹配的目标，才可执行 CAS 并提交 `DELETING` 更新。
4. 释放索引锁。`SchedulePlanExecutor::SubmitMetaDelete` 仍对实际成功的目标执行
   `Sync(actual_task.block_keys)`，成功后才提交后台物理删除。

第 2 步不持有索引分片锁，包括 RocksDB 读前的队列进度等待。第 4 步的持久化屏障不可省略。
该优化不改变 WAL 同步策略、`memory_primary` 配置或 RPC 的准入语义，RPC 工作线程仍可能
等待持久化；它减少的是这些等待对其他索引操作的锁阻塞。

## 并发与失败处理

只比较内存 Location 不足以判定锁外快照有效：并发修改可能发生 ABA，或已经进入持久化队列
但随后更新内存失败。因此，每个修改临界区在获取分片锁后递增该分片的 64 位代次，包含失败的
修改尝试；读取快照的短临界区不递增。代次由对应分片锁保护，不增加全局原子计数器。

重新加锁后，代次只允许包含本次 CAS 自身的一次递增。其他变化导致该分片的目标返回
`EC_MISMATCH`，不调用 modifier，也不提交删除标记。同一批次中未冲突的分片仍可成功。
同片的不同 Key 也可能保守冲突，导致请求返回 `EC_PARTIAL_OK` 或 `EC_ERROR`。
服务端在这条路径上不自动重试，调用方可重新读取后重试。Sync 超时和异常回读均不得授权物理删除。

代次数组额外占用 `8 × mutex_shard_num` 字节：131,072 个分片约 1 MiB/Instance，
默认 1,024 个分片约 8 KiB/Instance。每个修改临界区对其持有的每个分片递增一次，
不按 Location/spec 次数增加共享计数。

恢复期可能回填内存，persistent-only 后端没有同步内存视图，两者保留原有锁内校验。
memory-primary 和 cached async Redis 继续使用各自既有的准入路径。Trim、后台 GC 的
持久化确认契约不因本次优化改变。

## 验证与性能边界

`meta_indexer_test` 中的 `CachedDeleteAdmissionTest` 用确定性回调验证 Sync 和持久化回读
期间索引分片可被其他线程获取，并覆盖并发修改、队列已接受但内存更新失败、超时、异常响应、
恢复期和不同主存储模式。`meta_indexer_rocks_recovery_test` 验证真实异步 RocksDB 的删除标记
经过 Sync 后可恢复；`SchedulePlanExecutorTest` 覆盖物理删除前的持久化屏障。

锁的行为测试不能替代持续混合负载压测。吞吐与尾延迟结论应在相同初态、版本、数据规模和
到达率下对比 Delete/StartWrite/FinishWrite 的成功率、延迟、冲突重试及锁等待；同时确认
RocksDB 队列和 RPC 工作池未成为新的瓶颈。不从历史采样直接推算优化收益。
