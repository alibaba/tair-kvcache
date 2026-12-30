# RemoveCache 的异步准入与锁外持久化校验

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
两步均沿用已配置后端的 `Sync` 语义，不改变 WAL 同步策略。

## 在线请求如何等待确认

本地 Meta gRPC 和 HTTP 的 `RemoveCache` 在 RPC 工作线程完成参数和实例校验，生成待删 Key。
随后 `SubmitRemoveCache` 记录当前主节点任期、删除代次和索引对象，把整个准入过程交给
`SchedulePlanExecutor` 的 `kSystem` 任务。RPC 工作线程可以继续处理其他请求。请求上下文、
响应、服务计数和传输层完成令牌保留到回调，回包前再次校验服务任期。

调度线程执行原有的预读、CAS 和最终 `Sync`。即使开启 `memory_primary` 跳过了持久化预读，
仍需确认实际写入的 `DELETING` 标记。成功的 CAS 持有删除租约，直到物理任务完成或取消。
只有最终确认成功且物理任务成功入队后，才允许向客户端返回成功。没有可删目标时可直接成功。
物理任务的结果继续由 `ReclaimerTaskSupervisor` 跟踪。Admin 同步接口、Trim 和后台回收
不经过这个 RPC 调度入口。

排队和执行中的在线删除准入合计最多 `max(1, 调度线程数 / 2)` 个请求，向下取整。
达到上限时，在写入任何标记前返回 `SERVICE_BUSY`。这个限制给物理删除和其他任务留出线程，
与 RocksDB 的写队列数独立。慢后端仍会延长删除请求的响应时间，调度线程仍需等待确认。

## 并发与失败处理

只比较内存 Location 不足以判定锁外快照有效：并发修改可能发生 ABA，或已经进入持久化队列
但随后更新内存失败。因此，每个修改临界区在获取分片锁后递增该分片的 64 位代次，包含失败的
修改尝试；读取快照的短临界区不递增。代次由对应分片锁保护，不增加全局原子计数器。

重新加锁后，代次只允许包含本次 CAS 自身的一次递增。其他变化导致该分片的目标返回
`EC_MISMATCH`，不调用 modifier，也不提交删除标记。同一批次中未冲突的分片仍可成功。
同片的不同 Key 也可能保守冲突，导致请求返回 `EC_PARTIAL_OK` 或 `EC_ERROR`。
服务端在这条路径上不自动重试，调用方可重新读取后重试。Sync 超时和异常回读均不得授权物理删除。

同一 Location 已有删除租约且读到 `DELETING` 时，显式删除返回 `EC_EXIST`。
若两个请求都读到可用状态，后一个 CAS 发生状态冲突，即使批次汇总为成功，也不能代替
仍在等待确认的请求报成功。混合批次中已赢得 CAS 的目标仍按原顺序确认并提交。
排队时取消、任期或删除代次失效、同名实例替换都会阻止旧任务继续操作新实例。
最终确认失败时保留已写入的标记供后续重试或回收处理，不在失败路径释放数据。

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
经过 Sync 后可恢复。`RemoveCacheAdmissionTest` 覆盖最终确认、重复请求、过载、切主、
实例替换和停服取消。`MetaServiceGRpcDispatchTest` 在仅有一个业务工作线程时阻塞最终确认，
验证另一个 RPC 可完成，原请求在确认结束前不会返回。HTTP 测试覆盖延迟回调与响应序列化。

锁的行为测试不能替代持续混合负载压测。吞吐与尾延迟结论应在相同初态、版本、数据规模和
到达率下对比 Delete/StartWrite/FinishWrite 的成功率、延迟、冲突重试及锁等待；同时确认
RocksDB 队列和 RPC 工作池未成为新的瓶颈。不从历史采样直接推算优化收益。
