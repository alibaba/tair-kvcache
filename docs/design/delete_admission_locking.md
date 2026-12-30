# RemoveCache 的异步准入与锁外持久化校验

`RemoveCache` 的正常删除路径先把目标 Location 标记为 `CLS_DELETING`，再确认标记持久化，
最后提交后台物理删除。RPC 成功表示删除已获准并提交，不表示物理空间已经释放。

在 `cached + RocksDB`、`memory_primary=false`、`rocksdb_async=true` 配置下，
写入成功入队后即可更新内存视图。删除准入仍须核对持久化目标，防止用替换前的 URI 删除数据。
此前，准入在持有本批索引分片锁时执行 `Sync` 和持久化回读；同队列其他 Key 的落盘延迟也可能
延长持锁时间，阻塞使用同一分片的 StartWrite、FinishWrite 和其他修改。

## 正常运行的 cached 路径

每个索引批次按以下顺序执行：

1. 短暂获取本批分片锁，按 Key 登记正在等待持久化校验的删除请求，然后释放全部锁。
2. 在索引锁外 `Sync(batch_keys)`，再按目标 Location ID 批量回读持久化后端。
3. 重新加锁，先撤销本批全部登记，再检查每个 Key 在锁外阶段是否被写过。只有未冲突、
   初次读取的目标仍匹配内存旧值、且内存旧值与持久化快照一致的目标，才可提交 `DELETING` 更新。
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

只比较内存 Location 无法识别 ABA，也无法识别已进入持久化队列但内存更新失败的写入。
每个修改临界区在拿到索引锁后，将同一 Key 的所有在途校验标记为冲突，包含失败的修改尝试。
写入同一分片的其他 Key 不影响本次校验。多个请求可同时登记同一 Key，登记和撤销均由原分片锁保护。
预读 Sync 失败也会重新加锁撤销登记，跳过回读和写入。

有冲突的 Key 返回 `EC_MISMATCH`，不调用 modifier，也不提交删除标记。即使恰好写回相同值，
也不能自动重试并授权删除新写入。混合批次中其余 Key 仍可成功。显式删除从首次读取起保留原始
Location，CAS 比较完整旧值，物理任务再次核对目标仍是同一条记录且状态为 `DELETING`。
这能阻止旧请求误删复用同一 ID 和状态的其他 URI。

同一 Location 已有删除租约且读到 `DELETING` 时，显式删除返回 `EC_EXIST`。
若两个请求都读到可用状态，后一个 CAS 发生状态冲突，即使批次汇总为成功，也不能代替
仍在等待确认的请求报成功。混合批次中已赢得 CAS 的目标仍按原顺序确认并提交。
排队时取消、任期或删除代次失效、同名实例替换都会阻止旧任务继续操作新实例。
最终确认失败时保留已写入的标记供后续重试或回收处理，不在失败路径释放数据。

每分片保留一个链表头。64 位环境下，131,072 个分片约 1 MiB/Instance，默认 1,024 个分片
约 8 KiB/Instance。每个在途校验 Key 额外约 32 字节，按批在加锁前分配，随批次释放。
普通写批未命中任何登记分片时，只在原加锁循环检查链表头。命中时按 Key 遍历所属分片的
在途登记，开销取决于该分片上的并发校验量。没有全局锁和按存量 Key 增长的版本表。

恢复期可能回填内存，persistent-only 后端没有同步内存视图，两者保留原有锁内校验。
memory-primary 和 cached async Redis 继续使用各自既有的准入路径。Trim、后台 GC 的
持久化确认契约不因本次优化改变。

## 失败原因监控

调度器使用固定的 `reason` 标签，按批汇总后在索引锁外更新 Counter。默认 Prometheus 指标如下。

| 指标 | reason | 统计口径 |
| --- | --- | --- |
| `kvcm_delete_admission_failed_keys` | `key_conflict` | 锁外校验期间，同一 Key 有并发修改尝试 |
| 同上 | `target_mismatch` | 持久化目标缺失或与内存旧值不符 |
| 同上 | `pre_sync` | 预读 Sync 失败或超时所影响的 Key |
| 同上 | `primary_read` | 持久化回读错误、结构异常或返回无效目标 |
| `kvcm_delete_admission_failed_requests` | `key_conflict`、`target_mismatch`、`pre_sync`、`primary_read` | 所有待校验 Key 均因同一种原因失败 |
| 同上 | `busy`、`owner_changed`、`missing_instance` | 调度准入达到上限、任期或实例变化、找不到实例 |
| 同上 | `conflict`、`partial` | 复制保护、重复删除或 CAS 目标变化等引发的冲突，或批次部分失败 |
| 同上 | `final_sync`、`other` | 最终 Sync 失败或超时，或其余准入失败 |

每次显式删除准入失败只计一次请求，按最终结果归类。Key 指标只细分上表所列的校验失败。
例如预读 Sync 超时导致整批 64 个 Key 失败，会增加 64 个 `pre_sync` 和 1 个 `pre_sync` 请求。
两者不可相加。`busy` 不表示 RocksDB 队列满。RPC 入口校验、物理删除结果及客户端重连有各自的
统计口径。默认导出器在指标首次写入后才展示该序列。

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
