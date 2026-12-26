# 自适应回收与反压退避设计

## 1. 目标与范围

KVCM 的目标是让回收速度随目标存储后端的处理能力变化。使用同一套配置，小规模后端从较小的回收量起步，大规模后端有余量时可以更快释放空间。后端过载时要及时降速，压力解除后也要能自动提速，避免长期按低速回收。

- **自适应调速决定接下来能接纳多少删除工作。** 支持自适应回收的 `DataStorageBackend` 通过 `GetReclaimCapacity()` 上报当前建议的基准在途负载容量（Location 数与字节数）；未上报的后端视为无动态基准限制（由配置的硬上限兜底）。实例组可在线通过倍率（`adaptive_reclaim_locations_scale` / `adaptive_reclaim_bytes_scale`）缩放基准容量，最高取配置的硬上限。后端因繁忙拒收时，KVCM 暂停新准入并收紧当前额度。冷却后，新接纳的任务获得第 3 节定义的成功反馈，额度才逐步恢复到当前容量对应的水平。[调速规则](#2-自适应调速如何决定在途额度)
- **退避重试负责本次被拒的 Free。** Meta 明确报告容量繁忙时，KVCM 延后重发受影响的批次。带原分配身份的批次也能处理部分下发后的 Provider busy。等待期间释放 worker，其他任务可以继续执行。[重试规则](#4-被拒的原批次如何重试)

各实例组由各 KVCM 进程的 `SchedulePlanExecutor` 统一管理水位驱逐、主动 GC 和运维 `TrimCache`。开启调速时，三路共享目标集群的额度，每个来源可单独封顶，不同集群独立调速。外部 `RemoveCache`、注销实例时的清理和写入/迁移回滚沿用普通删除入口。[额度与来源配置](#6-三路删除统一流控)

## 2. 自适应调速如何决定在途额度

候选筛选读取 Executor 当前额度，提交时在同一把锁内复核并占用来源、集群和重试记录预算。每个已接纳的逻辑任务占一个来源请求名额，包括宽限等待、实际 Free 和元数据收尾。Tair Mempool 协议批按 storage 完成时归还对应的 Location 和字节，任务 Future 收尾时归还请求名额及剩余额度。一次 Free 可以包含多个 Location 和更多 GA，配置值计量的是在途工作量。[准入与归还](../../src/master/manager/delete_admission.cc)

**按存储后端上报的基准负载能力起步。** 支持自适应回收的 `DataStorageBackend` 在内部维护自身负载容量观测（例如分布式内存池后端可在健康检查中按健康存储节点数计算基准负载容量并缓存），通过 `DataStorageBackend::GetReclaimCapacity()` 无阻塞地提供给 Executor。Executor 将后端基准容量乘以实例组配置的缩放倍率（默认 `1.0`），再分别以 `pending_location_limit_per_group_type`（默认 `300,000`）、`pending_bytes_limit_per_group_type`（默认 `2 TiB`）封顶。[存储后端抽象](../../src/master/data_storage/data_storage_backend.h) · [准入与归还](../../src/master/manager/delete_admission.cc)

后端容量与组倍率不变时，持续成功只会让已收紧的额度恢复到基准值。实际每秒完成量还取决于批大小、Executor 并发和后端耗时。

多个组访问同一存储时，按提交组的缩放后基准额度检查**该存储的总在途量**，各组共享冷却和恢复进度。假设后端基准容量为 1,800 个 Location，A 组倍率为 `1.0`（1,800），B 组倍率为 `100 / 1800`（100）。B 先提交 10 个 Location，A 再提交 1,190 个。此时若收到明确 busy（默认衰减系数 `0.95`），共享窗口按活跃基准乘以 `0.95` 平滑收紧，并在后续组检查准入时以各组最大倍率作为恢复目标上限。冷却后，A 受收紧后的共享有效窗口约束，B 仍要等总在途量低于自身上限 100。

后端明确上报 `max_inflight_locations = 0`（如健康节点数为 0）时，一次只放行 1 个 Location 探测。缩容后立即用较小的窗口控制新准入，已接纳任务继续执行。扩容时，正常状态可以立即使用新窗口，处于退避中的存储仍按下表逐轮恢复。

| 集群收到的反馈 | 对新准入的影响 |
|---|---|
| 尚未收到 busy | 使用后端上报容量经实例组倍率缩放后的基准额度，同时遵守硬上限、来源上限及重试内存预算 |
| 当前轮次的任务收到明确 busy | 当实例组 `adaptive_reclaim_decay_factor = 1.0` 时保持原窗口不降速；否则将当前有效窗口（首次从基准窗口起步）乘以 `adaptive_reclaim_decay_factor`（默认 `0.95`，范围 `[0.5, 1.0]`），最低衰减至初始基准窗口的一半（`max(1, baseline / 2)`）后不再继续下降。暂停新准入一个退避间隔，单次最长 30 秒 |
| 冷却到期 | 新任务能放进有效额度就接纳。此前已接纳的任务继续处理，被拒的批次沿用原额度重试 |
| 新轮次的任务收到成功反馈 | 冷却后再观察一个等长间隔。期满有成功反馈，后续准入检查将共享有效窗口除以 `adaptive_reclaim_decay_factor` 对称上调一步（至少前进 1），最高回到本轮恢复上限。期间收到本轮 busy 会清掉该成功反馈并再次按衰减系数收紧 |

**恢复上限。** 首次收紧时，以最近活跃组倍率与实际在途量对应倍率的较大值作为本轮恢复的起始倍率地板。后续准入检查将它与各组的缩放倍率逐项取最大值，再按后端最新基准容量和硬上限计算恢复上限。每个组仍受自身基准额度约束。任务回包不写回提交时的旧组配置。恢复完成或暂停准入时，清空本轮记录。

每次调额用单调时钟记录轮次边界。此前接纳的任务即使在宽限期后才发出 Free，它的回包也只决定本批重试和收尾。冷却结束且该集群已经排空时，允许一个超过临时字节额度的 Location 单独推进，前提是满足共享、来源和内存的硬上限。

## 3. KVCM 如何处理 Tair Mempool Free 回包

自适应回收是 `DataStorageBackend` 的可选能力（`SupportsAdaptiveReclaim()`）。未开启该能力的后端不占用动态存储桶、无需预留重试内存，无身份约束的 Location 直接走一次普通 `Delete(uris, trace_id, cb)`。后端支持该能力时，无论实例组是否开启调速，Executor 在 `DataStorageManager::WithRegisteredBackend` 读锁保护下调用结构化重载 `DataStorageBackend::Delete(uris, trace_id, options)`，逐 URI 获取 `kDeleted`、`kBusy`、`kRouteUnavailable`、`kFailed` 或 `kRetained`。常规回收在标记前发现只读时跳过该目标并保持可读。标记后，存储结果决定是否继续 Free。`kRetained`、后端注销或替换会终止物理释放，已接纳的原目标仍尝试条件删除元数据。回退到不支持身份释放的旧后端时，`SupportsOrdinaryDelete(raw_uri)` 会拦截携带身份参数的 URI，三路均跳过该 Location 的物理释放，报告失败并尝试清理元数据，同批其他 Location 继续处理。[存储后端接口](../../src/master/data_storage/data_storage_backend.h) · [准入](../../src/master/manager/delete_admission.cc) · [回收任务](../../src/master/manager/reclaim_delete_task.cc)

KVCM 将分配回包中的可选 `alloc_generation` 原样写入 URI。旧分配没有这个字段，仍发送 v1 裸 GA 请求。带该字段的分配使用条件 Free，按相同顺序发送三列 `ga`、`node_ids`、`alloc_generations`。同一 storage 内按有无身份分开组批，同一协议的多个节点一次提交给 Meta 分发，结果按输入顺序映射回各 URI。同一 Location 的全部有效 spec 都收尾后才能清理其元数据。分配回包中的身份非法时拒绝登记。已存 URI 的身份非法时跳过不安全的 Free，仍尝试清理原元数据。单个节点可能让整批条件 Free 未下发，最终 CAD 成功只表示逻辑配额已扣减，其他节点也可能有未释放的空间。

| Tair Mempool 回包 | KVCM 行为 |
|---|---|
| v1 返回 429 `FREE_BUSY_NOT_ACCEPTED`，确认整批零下发 | 收紧集群额度，延后重试这一批裸 GA。沿用 v1 协议头、版本和整批拒收校验 |
| 条件 Free 返回 429 `FREE_BUSY_NOT_ACCEPTED`，原因是 `meta_inflight` 或 `provider_busy` | 校验 `retryable=true`、`dispatch_state=none` 和 `accepted=false`，降额并用原身份重试整批 |
| 条件 Free 返回 429 `FREE_BATCH_PENDING`，原因是 `provider_busy` | 校验 `retryable=true` 和 `dispatch_state=started`，降额并用原身份重试整个条件子批。此前已释放的分配由 Provider 幂等确认 |
| 请求成功 | v1 按原规则清理元数据，仅 `provider_free_acknowledged=true` 提供恢复反馈。条件 Free 的 200 `status=success`、`free_semantics=conditional`、`completion_scope=logical_release` 同时确认逻辑释放并提供一次恢复反馈。同一批含失败的节点时不提供恢复反馈 |
| 400 `FREE_BATCH_TOO_LARGE` | 不拆分、不重发，报告失败并尝试清理原元数据 |
| 可重试的 `route_unknown` 且明确未下发 | 仅按原身份再试最多 2 次，不降额。耗尽后报错并尝试按原值清理元数据 |
| `FREE_INVALID_IDENTITY`、转发前的条件协议 400 或其他协议拒绝 | 不重发，报告 `protocol_rejected` 并尝试按原值清理元数据 |
| 条件 Free 返回 `internal_fault` 或 `rpc_unknown` | 不重发、不调额，报告 `release_unconfirmed` 并尝试按原值清理元数据 |
| 普通 429、网络超时及其他无匹配协议的错误 | 沿用已有错误和元数据收尾，不触发重发或降额 |

条件 busy 还要求 `free_semantics=conditional`、`status=busy`、`scope=whole_request`。服务器可用 `retry_after_ms` 建议等待时长。条件请求收到旧式成功回包时，按协议拒绝处理。表中调额和恢复反馈只在开启调速时生效。

**部署假设。** 带分配身份的 Free 经支持条件 Free 的 Meta 处理或转发。混部或回滚期间，旧 Meta 可能忽略分配代次，只按 GA 删除。

**数据面大节点号留待独立改造。** SDK 和普通存储读写沿用 16 位 `node_id`。后端条件释放内部使用独立的 32 位字段传回原分配身份，可处理已有 URI 中的完整节点号。新分配若返回超出 16 位的节点号，后端按已有流程回滚该分配。后续先将 SDK 和普通存储中两处 `GetParamAs<uint16_t>("node_id", ...)` 改为从目标字段推导类型，再扩宽读写和节点查找链路，并验证大节点号的分配、读写和回收。[SDK 地址结构](../../kv_cache_manager/client/src/internal/sdk/sdk_type.h)

## 4. 被拒的原批次如何重试

**裸 GA 的安全假设。** v1 的 Meta 返回 `FREE_BUSY_NOT_ACCEPTED` 时，整批尚未向任何 Provider 下发。KVCM 的重试假定 GA 仍对应原分配。若 Trim 读页时目标已经是 `DELETING`，或 `RemoveCache` 正好处理该目标，主动删除和原任务仍可能对同一 GA 发 Free。并发删除、Provider 重启或地址复用时的重试安全性，以及允许重发的时长，由双方另行确认。

**条件 Free 适配的已知边界。** Meta 重建编号分配器后，若新节点复用了旧 `node_id`，且 GA 和 `alloc_generation` 也与原分配相同，迟到的条件 Free 可能命中新分配。影响范围包括 30 秒重发期和截止前已发出、仍在途的 Free。本轮将其作为低频恢复风险记录，专项处理留待后续。

**保存和投递。** 首次删除在把 Location 标记为 `DELETING` 前检查任务的准入代次，已撤销的排队任务直接结束。CAS 成功后沿用原有 Sync 和读者宽限期。某个协议子批收到明确 busy 或可重试的路由错误时，只保留待重试的原 Location 快照和对应的 `(block_key, location_id)`。GC 同时保留各 spec 是否按后端策略跳过删除的标记，重试继续跳过已确认缺失的对象。其他 storage 继续执行。重试使用已有的 `SubmitTask` 让出 worker，每批最多挂一次，连续 busy 复用同一份记录。两种协议共用该 storage 的重试定时任务。已完成的子批不再下发，已完成的独立 Location 可先 CAD（按条件删除元数据）。每个 storage 批次独立收尾，原任务在最后一个批次结束时释放来源请求名额。[现有延迟执行与删除收尾](../../src/master/manager/schedule_plan_executor.cc)

**何时重发。** `kvcm.cache_reclaimer.free_busy_initial_backoff_ms` 设置首次本地退避时间，默认 50 ms。`kvcm.cache_reclaimer.free_busy_max_backoff_ms` 设置单次本地退避上限，默认 5000 ms。两个值都是正整数毫秒，起始值须小于或等于上限。同一批连续收到 busy 时，退避基数逐次翻倍。达到上限后仍可继续重试，每次本地等待加上抖动也不超过该上限。Meta 提供 `retry_after_ms` 时，实际等待取它与本地等待的较大值。若等到建议时间已超过本批重试期限，该批停止重发。集群冷却期取触发调额的等待时长，最多 30 秒，随后的观察期与冷却期等长。

允许启动重试的总时限为 30 秒，从原批次首次准备 Free 开始计时。延迟投递和回调使用同一截止时间。取得存储读锁后先检查代次和时限，取到 PACE 客户端并准备启动 HTTP 时再检查一次，覆盖等待连接池的时间。已经启动的请求按实际回包收尾。

**重试删除的并发上限。** 每个 KVCM 进程的所有实例组和 Tair Mempool 存储共享一组名额，限制三路收到明确 busy 或可重试的路由错误后同时执行的重试批数。按 `SchedulePlanExecutor::GetWorkerCount()` 返回的实际 worker 数 N 计算，联调起点取 `max(1, floor(N / 2))`。2 个 worker 最多同时重试 1 批，8 个最多 4 批。首次 Free 和其他任务共用原线程池，无需申请重试名额，也无需按部署规模另配参数。[Executor 的实际 worker 数](../../src/master/manager/schedule_plan_executor.h)

延迟回调到期后先检查取消和总截止时间，再尝试取一个名额。取到才开始核对元数据，Free 返回就归还。若整批无需重发，或因读取失败、取消而提前结束，退出时也归还名额。名额用满时，回调用原批次记录错开时间再投递，立即让出 worker。排队和退避期间不占重试名额，原 pending、内存预留和总截止时间继续沿用。等待本地名额不计作 Meta busy，不触发降额或下一档退避。

**重发哪些目标。** 等待期间对原 MetaIndexer 和后端只持有弱引用。重发前核对当前注册的仍是原实例和原后端，通过 `GetLocationsFromPrimary` 按 key 批读。只发送仍处于 `DELETING`、storage 和完整 URI 均与原记录一致的 Location。已消失或已变化的目标直接跳过，剩余为空就不发 HTTP。需要延后 CAD 时复用 `BatchDeleteLocations`，传入本次核对的 Location 期望值。[主存储批读](../../src/master/meta/meta_indexer.h) · [按期望值删除](../../src/master/manager/meta_searcher.h)

重读遇到超时、I/O 错误或后端通用读取错误时，每个 storage 批次有一次额外的读机会。Executor 归还名额，按初始退避间隔加抖动重新投递，沿用原截止时间。整批读完并核对身份后才发 Free。读取失败不会产生 Meta busy 反馈或增加 Free 重试次数。再次读失败、数据损坏或返回结构异常时停止重发，保留该批未核实的目标，记为 `primary_read`。

下表中，物理释放失败后尝试 CAD 的规则适用于未启用 GC 重放或无法确认幂等能力的目标。符合[GC 重放条件](cache_gc_deleting_location_cleanup.md#342-严格分离准入快照与最终-cad-快照)的目标在释放未确认时保留完整 `DELETING` 记录和逻辑配额，交给后续 GC 轮次处理。同一批次内已成功的分段不再重试，后续 GC 轮次会重新核对并重放该 Location 的全部分段。

| 该批最后得到的结果 | KVCM 如何收尾 |
|---|---|
| 本地身份非法或批次超限 | 停止 Free，报错并尝试 CAD |
| 协议拒绝、释放未确认、路由重试耗尽或 Busy 超期 | 报告存储失败，按原目标期望值尝试 CAD。已成功的分段不重发 |
| Free 已发出并成功 | 按条件删除对应的 Location 元数据 |
| Free 已发出，遇到网络超时、无匹配协议的 429/5xx 等普通错误 | 首发和重发都沿用已有错误及 CAD 规则。停止自动重发，记录可能未释放的 GA |
| 标记后预算补足失败、后端只读或失效、缺少客户端或重试投递失败 | 停止发送，按原值尝试 CAD |
| 降主或停机导致任务取消 | 停止后续 Free 和 CAD，归还任务名额和预留。取消回调不访问元数据，已经标记的目标可能保留在 `DELETING` |

退避超期时从主存储重读，只有仍匹配的目标才计入失败并尝试 CAD。已删除或已变化的目标直接跳过。截止前发出的 Free 在任务仍有效时按回包结果收尾。结构化删除的 CAD 超时或遇到临时读写错误时，只补试一次失败项的 CAD，不重发 Free。[现有 CAD 处理](../../src/master/manager/schedule_plan_executor.cc) · [GC 扫描范围](cache_garbage_collector.md)

### 重试记录的进程级内存上限

可选配置 `kvcm.cache_reclaimer.free_busy_retry_memory_limit_bytes` 以字节为单位，默认 **512 MiB**。每个 KVCM 进程按需预留，三路删除、所有实例组和 Tair Mempool 存储共用这份预算。

退避期间复用原 Location 的只读快照，重发时再解析 URI。预算沿用完整 URI 长度、记录关联、容器容量和每批固定开销的估算。

- **准入时预留。** 两种调速模式都在把目标标记为 `DELETING` 前按整批都可能被拒的情况原子预留额度。Reclaimer 和 GC 跳过本轮放不下的候选，后续扫描可再选。Trim 在调用线程等待可用预算，整页超过预算时按 Location 拆批。单个 Location 放不进总预算时，Trim 返回失败。
- **发送和重试。** 首次 Free 使用执行时核实的完整 URI。如果实际批次变大，先补足额度再发。补额失败时，该 storage 批次停止发送，按原值尝试 CAD 并归还预留。遇到明确 Busy 或可重试的路由错误时保留待重试 Location 的快照，供每次重发时核对。重试剔除已变更的 Location 后立即归还其预算，剩余目标继续退避。
- **收尾时归还。** 跳过的目标及时退还对应预留。每批结束时，释放这批的重试记录并归还剩余额度一次。原任务的 pending 在 Future 完成时统一释放。

在本机 arm64 macOS / libc++ 上，用项目的 URI 类型测了 10 万条合成记录的堆占用。每批 100 条，每条 URI 长 89 或 108 字节，含 `size`、`node_id`、`media_type`、`range_id`。每个 GA 配一个 64 位 block key 和一个 36 字符的 Location ID。范围覆盖两种 URI 长度以及容器预留、自然扩容两种方式。[URI 对象定义](../../src/master/common/standard_uri.h)

| 等待期间的保存方式 | 仅 URI 列表 | 含 Location 关联 |
|---|---:|---:|
| 完整 URI 文本 | 约 12–14 MiB | 约 20–22 MiB |
| 已解析的 `DataStorageUri` 对象 | 约 43–51 MiB | 约 51–59 MiB |

以上只计这批记录持有的堆内存。进程峰值还包含已有 pending、发送时的临时对象和分配器碎片。在途字节按 URI 的 `size` 累加后端待删数据量，一个 Location 也可以关联多个 GA。这些配额只能间接约束重试记录。[pending 字节计量](../../src/master/manager/delete_admission.cc)

Linux/libstdc++ 容器中的校准使用 8 字符 Location ID、30 字符实例名，每批 100 个 Location。用 90 字节 URI 时，2 万个单 spec Location 预留 29.1 MiB，20 spec 时预留 **117.5 MiB**。20 spec 的记录实际堆增量约 57.4 MiB。用分层存储集成测试中的 72–77 字节 URI 长度代入同一 20 spec 场景，预留为 103.1–107.1 MiB。按每个 Location 有 20 个 spec、每个 URI 长 90 字节估算，单个集群的 40,000 个在途 Location 约预留 235 MiB，低于 512 MiB 的进程上限。多个集群同时回收时，预留量累加。[Location ID 的生成](../../src/master/manager/meta_searcher.cc) · [预留公式](../../src/master/manager/free_busy.h)

早期仅水位驱逐的版本在同一 Linux 环境，使用真实删除执行器、本地元数据和始终成功的测试后端做了三轮对照。每轮删除 2 万个 Location、40 万个 GA，使用 8 个 worker 和 1 秒读者宽限期。从开始提交到所有 Future 完成，64 MiB 预算约需 2.17 秒，128 MiB 和关闭协议均约需 1.19 秒。128 MiB 在三轮中都没有等待预算。该对照衡量 KVCM 在此工作负载下的排空时间，线上端到端耗时还取决于 Meta 和 Provider。

## 5. 验收

实例组默认开启调速（`InstanceGroup.adaptive_reclaim_enabled = true`）。关闭调速仍使用后端支持的 Free 协议。灰度前应沿实际路由核对 HTTP 状态、协议字段和第 4 节的裸 GA 重发假设。

| 场景 | 应看到的结果 |
|---|---|
| 关闭调速，后端支持条件 Free 或回退至旧后端 | 支持时按固定额度预留重试内存，保留分配身份。旧后端不支持条件 Free 时仍由 `SupportsOrdinaryDelete` 拦截带身份的 URI |
| 运行中切换同一组的开关，另一组仍访问同一集群 | 开启组共享集群额度，关闭组按固定额度接纳，已接纳的批次仍按原配置重试 |
| 同一接入地址的两个组分别调大、调小单机额度 | 三路按最新组配置检查共享占用，已有批次继续执行。单项恢复默认不改变另一项，小额度组不会提前结束共享退避 |
| 两组共享 1,200 个在途 Location，额度为 100 的组先收到 busy | 共享额度按衰减系数收紧，不会因小额度组的准入检查被压到 100 |
| 组额度从 1,800 热更新到 100，在途的 80 个 Location 随后收到 busy | 共享额度按更新后的 100 窗口平滑衰减（不恢复旧的 1,800 窗口），后续成功反馈对称恢复到 100 后清空本轮记录 |
| 健康 Provider 从 4 个增至 40 个再缩容，同一接入地址有两个 storage | 正常集群随最新观测扩缩窗口。缩容后占用超额时等待已有任务收尾。两个 storage 共用最新观测，较旧回包不能扩大或缩小窗口 |
| 退避期间扩容，或健康节点数暂时未知 | 扩容保留当前冷却和已经收紧的额度，只有新轮次的成功反馈才能逐步放宽。超期观测退回单 Provider 基准，明确的空集群只允许一个 Location 探测 |
| 调整起始退避和单次上限，连续返回 busy | 本地等待从起始值加抖动，增长到配置上限后仍可继续重试。Meta 建议更长等待时取建议值，若下一次重试无法在 30 秒总时限内启动，则停止该批重试 |
| 带协议头的列表为空、含非法 GA、超限，或 Provider 已经开始执行但超时 | 空或非法列表无副作用。v1 的明确 busy 对应零次 Provider 下发。普通显式 Free 计入负载但仍可执行。已下发的超时与普通 429/5xx 均不会触发重试。用真实 spec 数确认空载时正常大小的批次可被接纳 |
| 空载超大批次，或 URI 中含零、溢出、非法路径 | 超大批次获 400 和专属码，零下发、无原样重试、按原值尝试清理元数据；非法 spec 可定位，空批零 HTTP，其他独立 Location 正常完成 |
| 同一集群多个任务跨越一次调额，读者宽限期大于冷却期 | 首个本轮 busy 只收紧一次。此前准入的任务稍后返回 busy 或成功，都不能再次衰减或提前放宽。压力解除后由新准入任务的实际成功逐轮对称恢复，受软字节额度阻挡的大 Location 可以单独推进 |
| 同一任务的 Location A、B 分属两个 storage，A 成功，B 明确 busy | A 及时 CAD。只重发 B 的原批次，原 pending 最后释放一次。若重发返回普通错误，按既有规则收尾并记录可能未释放的对象 |
| v1 首发或重发收到 200 success | 照常 CAD。只有 `provider_free_acknowledged=true` 产生成功反馈。全批缺路由、全批断连和旧 Meta 缺字段均保持当前额度 |
| 同一 Location 混合旧分配和带身份的新分配，仅一批 busy | 只重发 busy 子批。重发携带原 GA 和原有身份，已完成的独立 Location 先 CAD，混合 Location 最后只 CAD 一次 |
| 条件 Free 返回 `provider_busy`、`rpc_unknown`、`internal_fault`、`route_unknown` 或协议拒绝 | 只有容量 Busy 触发降额。明确未下发的临时路由错误单独重试。终止的存储失败计入异常并按原值清理 |
| 分别用 2、8 个 worker，让多组重试同时到期，并安排一批已就绪的首次 Free | 同时执行的重试最多分别为 1、4 批。重试名额占满时，空闲 worker 仍可执行首发。等待名额的批次只挂一次，Meta busy 计数和总截止时间不变，名额归还后可继续重试 |
| KVCM 重发前读到 RemoveCache、Trim 或 RemoveInstance 已处理同一目标 | 跳过已删除、已换 URI 或已注销实例的目标，无需对它再执行 Free 或 CAD。剩余为空时零次 HTTP |
| 主存储第一次重读超时，或连续读失败 | 超时后恢复时只重发核对过的目标。连续失败时不再执行 Free 或 CAD，名额和预留均归还 |
| 单个 storage 的首发预算补足失败，或同批两个 Location 中一个在退避期间换了 URI | 补额失败的批次零下发，尝试清理原元数据。重试批次在剔除已变更目标后只持有剩余记录的预算 |
| 首次 CAS 前撤销，或重试时在连接池等待期间撤销或到期 | 首次 CAS 前取消则保持可读。取消后停止清理。超期时仅对核对通过的原目标尝试 CAD。均无新增 HTTP 请求 |
| Meta 的建议等待时间超过剩余总时限，或延迟任务排队至截止、取消、停机切主、后端替换 | 停止重发，仍在等待重试的原目标可定位。截止前已发出的请求按实际结果收尾，重试内存预留和原任务 pending 各释放一次 |
| 分别使用默认内存预算和显式调低的字节上限，覆盖尚无 busy 和多组同时 busy | 各组预留总和始终在本进程的生效上限内。放不下的新候选保留原状态，已被拒批次复用原预留。归还后恢复准入，集群和来源硬上限始终有效 |

三路联调还应覆盖以下场景。

- 同一进程的两个 Trim 和 GC 同时访问同一接入地址的 DRAM、SSD。观察三路合计占用、Trim 共用的请求名额以及一个集群 busy 时另一个集群的进展。两份 Spectrum 配置只改 `timeout` 时应共用额度和冷却，改为另一个 `port` 时可独立准入。
- 一页 Trim 包含 100 个 Location。把有效额度压到 40，确认页内所有部分都收尾后接口才返回。只临时占用了部分额度时，确认能放进完整窗口的批次保持完整。单项超过硬上限时，确认 Trim 报错并跳过最终的残留清理。
- Trim 读页时 A 已经是 `DELETING`，原任务已停止。开启或关闭自适应回收，Trim 都能清理该残留。若原任务仍在执行，存在第 4 节所述的重复 Free 风险。
- Trim 读到 A、B 后，驱逐任务先把 A 标成 `DELETING`。Trim 跳过 A，只为 B 发 Free。B 删除成功、其余收尾也成功时，Trim 返回成功。若 B 的物理删除失败，Trim 按原规则返回错误。
- 让 Trim 在调用线程等额度后降主，确认等待被唤醒、已接纳任务按取消规则收尾。用普通 `RemoveCache` 对照三路满额时的提交行为。
- 让 GC 占满集群额度，再触发集群冷却。在本地内存元数据上检查两个可删冷 key 的访问时间和 LRU 顺序。额度恢复后两者同轮被采到时，先选访问时间更早的 key。单个 Location 超过硬上限时仍应让位。
- 同一组的最冷三个 key 都在冷却中的集群，后续样本位于健康集群，单轮预算为两个 key。Group LRU 应提交第 4、5 个 key，前三个保留访问时间和顺序。若一个 key 仍有可删的其他 Location，该 key 占一个名额。

原有协议联调用同一份水位驱逐负载对比开关前后的正常回收速度和过载超时数，再混入主动删除观察水位驱逐的让步。评估重试并发上限时，同时看首次 Free 从就绪到 worker 开始执行的排队时间，以及压力解除后积压批次的排空时间。只剩重试时也按同一上限执行，此时排空可能变慢。复用现有的 `pending_location_count`、`pending_delete_bytes` 和回收耗时。`free_busy_reject_count`、`free_busy_retry_attempt_count` 和 `free_busy_reserved_bytes` 分别观测 Meta 的明确拒收、重试尝试次数和进程预留字节数。

- `free_busy_budget_skip_location_count` 统计 Reclaimer 筛选或提交时因内存预留不足被挡住的 Tair Mempool 候选次数。同一 Location 下轮再次被挡会再计一次，这些候选保留原状态。
- `delete_admission.cluster_locations` 和 `delete_admission.cluster_bytes` 分别显示每个 mempool 的在途 Location 数和待删字节数。`cluster` 标签取记账用的 `endpoint/<接入地址>` 或 `storage/<存储名>`，`quota=used` 表示当前占用，`quota=effective` 在正常时显示最近检查的组对应的基准额度，退避时显示集群共享的收紧额度。单个组仍须满足自己的基准额度。冷却期间暂停新准入，已接纳的工作仍计入占用。
- `delete_admission.window_block_count` 按 `source=reclaimer|gc|trim` 统计本地准入受阻的检查次数。`reason=group` 表示组基准额度不足，`cooldown` 表示集群正在冷却，`recovery` 表示恢复中的共享额度不足。重复检查会重复计数，Trim 仅估算空窗口能放多少项时不计数。
- `delete_admission.trim_wait_count` 统计实际等待准入的 Trim 批次数，每批首次等待时加一。`delete_admission.trim_wait_us` 累计这些批次等待额度的微秒数，包括降主取消前的等待。两个计数均按进程汇总，观察一轮压测前后的增量，可估算每个受阻批次的平均等待时间。
- `free_busy_retained_location_count{reason}` 按 Location 统计因取消、主存储重读失败、原实例索引失效或等待 GC 重放（`pending_replay`）而停止清理的累计次数。当前残留须单独核实。
- `cache_reclaimer.delete_result_locations{outcome}` 和 `cache_reclaimer.delete_result_bytes{outcome}` 统计结构化删除的 CAD 结果。每个分段首次确认终止失败时计入 `cache_reclaimer.delete_failed_specs{reason}`，同一 Location 的其他分段退避期间不重复计数。每轮按存储和原因汇总告警，附一个 URI 样例。

## 6. 三路删除统一流控

### 按实例组在线切换

`InstanceGroup.adaptive_reclaim_enabled` 同时控制三路。设为 `true`（未设置时默认开启）启用自适应回收，`false` 使用固定额度，两种模式都保留条件释放和有界重试。用 [UpdateInstanceGroup](../api/admin_service.md#update-instance-group) 更新组配置即可生效，无需重启。

实例组顶层的 `adaptive_reclaim_locations_scale` 和 `adaptive_reclaim_bytes_scale` 可独立按倍率缩放后端上报的基准在途负载容量（省略或设为 `0` 时使用默认倍率 `1.0`）；`adaptive_reclaim_decay_factor` 控制每次收到明确 busy 时的乘性衰减系数（范围 `[0.5, 1.0]`，省略或设为 `0` 时使用默认值 `0.95`，最低衰减到初始基准窗口的一半，`1.0` 表示不降速）。服务端计算额度时分别按硬上限封顶，保留原配置值。关闭自适应回收时这三项不生效。

Reclaimer 筛选一批候选时读取开关和额度，GC 在扫描下一批前读取，Trim 在调用开始时读取一次。更新前已接纳的任务继续执行，一次 Trim 的所有页沿用同一份配置。调大额度也要遵守集群当前的退避限制。

关闭调速的组不占用集群共享动态额度，也不反馈窗口变化。支持结构化删除的后端仍需预留重试内存，实际 Free 仍产生后端负载。

| 来源 | 关闭后的限制 |
|---|---|
| 水位驱逐 | 按实例组和基础存储类型限制在途 Location 数和字节，进程上限沿用 `pending_delete_handler_limit` 和 `pending_bytes_limit` |
| 主动 GC | 沿用 `max_inflight_delete_requests` |
| TrimCache | 每次调用最多 `2 × worker 数` 批在途，同时受进程内固定来源上限和重试内存限制 |

两种模式复用 Executor 的来源计数，准入时按当前组的模式选择上限。

### 开启后的共享额度

Reclaimer、GC 和 `TrimCache` 各自按批提交并标明来源，由 **`SchedulePlanExecutor` 统一准入和调额**。三路竞争目标 mempool 的空闲额度。Executor 同时检查本批能否放进集群共享额度和该来源的剩余额度，接纳后记账一次。来源上限只限定这一路最多能同时占用多少。

| 适用范围 | 计量内容 | 默认策略 |
|---|---|---|
| 单个目标物理存储，三路合计 | 在途 Location 数、待删数据字节数 | 硬上限复用 `pending_location_limit_per_group_type`（默认 300,000 个 Location）与 `pending_bytes_limit_per_group_type`（默认 2 TiB）。开启调速时按第 2 节的基准容量和 busy 反馈决定实际窗口 |
| 单个删除来源 | 在途删除请求数、在途 Location 数、待删数据字节数 | 各项可独立封顶，数值 0 表示该项不限 |

来源的在途请求数按 Executor 已接纳、尚未收尾的逻辑删除任务计量。同一任务按 storage 拆批或因 busy 多次重试，在适用的来源请求数上限中只占一个名额，原任务收尾时归还。各批次收尾时归还对应的 Location 和字节额度。

每个 KVCM 进程独立记账。多个进程访问同一集群时，通过同一 Meta 的 busy 信号各自调整。关闭自适应回收或非自适应后端的水位驱逐按实例组和基础存储类型复用同一组硬上限（默认 300,000 个 Location 和 2 TiB）。

Reclaimer 和 GC 在筛选候选时查询 Executor。额度不足时，两者按各自的扫描方式重访候选。

- Reclaimer 筛选时，如果一个 key 因临时反压而整项落选，且其中有可删的 Tair Mempool Location 单独能放进空窗口，本地元数据保留它的访问时间和 LRU 位置。临时反压包括当前额度不足、重试内存暂满或集群冷却。Group LRU 用本轮样本中下一个最冷的 key 补这个名额，最多提交原定数量。单项超出硬上限或只有非 Tair Mempool Location 被挡住时，沿用原有维护性 touch。[候选筛选](../../src/master/manager/cache_reclaimer.cc) · [Group LRU 补位范围](cache_reclaimer_group_lru.md#72-执行和停止)
- GC 在扫描前发现自身额度已满时保留游标。若读完一批后才被目标集群挡住，已跳过的候选随游标前进，可能要等下一轮完整扫描才会重访。[GC 扫描与准入](../../src/master/manager/cache_garbage_collector.cc)

实际准入由 Executor 记账一次。来源上限按本进程的逻辑任务统计，混合存储任务也占来源名额。目标位于 Tair Mempool 时，同时占用该集群的共享额度。同一来源跨集群提交时共用该来源的进程上限。

Executor 按注册的存储唯一名（`storage/<unique_name>`）建立自适应流控桶并记账。[存储记账](../../src/master/manager/delete_admission.cc)

任一路收到 Meta 的明确 busy 后，Executor 从下一次准入起收紧该集群的额度。此前已接纳、尚未发 Free 的批次按原计划执行。被 Meta 明确拒收的原批次沿用已占额度，按退避时间重试。

### Executor 怎样取下一项任务

三个来源共用同一组 worker。每个空闲 worker 一次取一个已到执行时间的任务，一项物理删除任务可以处理多个 Location。每次取任务时，worker 都按以下顺序检查队列。

1. 先看 Reclaimer 和 GC 共用的 `kReclaim` 队列，队里有就绪任务就取一项。
2. 当 `kReclaim` 没有就绪任务时，再看 Trim 所在的 `kSystem` 队列。

同一队列按最早可执行时间排序，时间相同则先取先入队的任务。首次删除先标记 `DELETING` 并同步元数据，再把物理 Free 排到读者宽限期结束时执行。收到明确 busy 的批次把重试回调放回同类队列，到退避时间后，由可用的 worker 取出，拿到重试名额并核对目标后才重新发 Free。没有就绪任务时，若队里还有延迟任务，worker 用 `wait_until` 等待最近的到期时间。队列为空时只等通知。新任务入队会唤醒空闲 worker 重新选取。[任务类别与队内排序](../../src/master/manager/schedule_plan_executor.h) · [worker 取任务顺序](../../src/master/manager/schedule_plan_executor.cc)

例如，只有一个 worker，GC 的两批物理删除和 Trim 的一批物理删除都已就绪，期间也没有新任务加入。worker 会连续取 GC 的两批，再取 Trim 的一批。多个 worker 可以并行执行已经取出的任务。

### TrimCache 的运维额度

`TrimCache` 用于运维清理，后端有余量时应允许单次 Trim 更快推进。其在途 Location 数和待删字节数默认只受目标集群的共享有效额度约束，部署方仍可按需设置 Trim 来源上限。集群满额或因 busy 收紧时，三路继续竞争可用额度。

原先每次 Trim 调用最多有 `2 × Executor worker 数` 批在途。现在每个 KVCM 进程的所有 Trim 调用**合计最多 32 个已接纳、尚未收尾的批次**。单个 Trim 可以用足这 32 个名额，各批仍须满足目标集群的 Location 数和字节额度。在 Linux 集成环境分别运行单个大 Trim、多个并行 Trim，并与后台回收混跑，用 Trim 完成耗时、Meta busy 次数和超时次数验证 32 批的默认值。[Trim 提交与等待](../../src/master/manager/cache_manager.cc)

开启调速时，整批能放进当前有效上限、只是部分额度正被占用的情况下，Trim 提交方保留当前批，等可用额度足够时再提交。关闭调速时，按当前可用重试内存先提交页内能容纳的连续前缀，首个 Location 暂时放不下时等待。等待期间 Executor 的 worker 继续处理在途任务。整次 Trim 在所有批次完成且元数据收尾成功后返回成功。

**整页超过有效上限时按 Location 拆批。** Trim 每次扫描以 256 个 key 为一页的提示值。假设下一页有 100 个 Location，当前额度是 40 个，字节和其他上限均有余量。额度稳定时，Trim 依次提交 40、40、20 个。额度恢复后，剩余部分按新额度计算。未提交的目标暂存在当前页。单个 Location 超过临时字节额度时适用第 2 节的单独放行规则，超过硬上限时明确报错。已收到 Meta busy 的批次仍按原批重试。

每个子批按页内读到的 Location 申请额度，再按同一份值尝试标记为 `DELETING`。等待期间已消失或已变化的目标直接跳过。Trim 只对成功标记的目标执行删除，按实际删除结果收尾。若整批都跳过且元数据操作正常，这批直接成功。所有批次和元数据同步成功后，按原流程执行实例残留清理。

### 配置映射与硬上限复用

自适应存储桶与原有的按实例组 × 基础存储类型桶统一复用 `kvcm.cache_reclaimer.pending_location_limit_per_group_type`（默认 `300,000`）和 `kvcm.cache_reclaimer.pending_bytes_limit_per_group_type`（默认 `2 TiB`）作为在途硬上限。各删除来源的独立上限使用前缀 `kvcm.delete_admission.`，下表为默认值（bytes 单位为字节）：

| 作用范围 | 请求数 | Location 数 | bytes |
|---|---:|---:|---:|
| 单个物理存储 / 单 Group × BaseStorageType 硬上限 | — | `pending_location_limit_per_group_type=300000` | `pending_bytes_limit_per_group_type=2199023255552`（2 TiB） |
| Reclaimer | `reclaimer_requests=1024` | `reclaimer_locations=0` | `reclaimer_bytes=4398046511104`（4 TiB） |
| GC | `gc_requests=32` | `gc_locations=0` | `gc_bytes=0` |
| Trim | `trim_requests=32` | `trim_locations=0` | `trim_bytes=0` |

Reclaimer 的 `pending_delete_handler_limit`、`pending_bytes_limit` 分别映射到 `reclaimer_requests`、`reclaimer_bytes`。GC 的 `max_inflight_delete_requests` 映射到 `gc_requests`。显式的 `kvcm.delete_admission.*` 来源值优先，包括 `0`。关闭自适应回收的组使用原有来源上限与同一组 `pending_*_limit_per_group_type` 硬上限。[异步删除配置的计量范围](cache_reclaimer_async_delete.md)

### RemoveCache 走普通 Free

`RemoveCache` 通过原有入口向 Executor 提交删除任务，提交后接口即可返回，后台 worker 调用普通 Free。该来源跳过 KVCM 的共享额度、来源上限和 busy 重试，即使三路已经用完目标集群的额度，`RemoveCache` 仍可提交。[接口文档](../api/meta_service.md#remove-cache) · [删除任务提交与跟踪](../../src/master/manager/reclaimer_task_supervisor.cc)

`RemoveInstance` 使用已经摘除的 MetaIndexer 完成实例清理，保留每次调用 `2 × worker 数` 的窗口以及普通 Delete。

Meta 会把 `RemoveCache` 和 `RemoveInstance` 发来的显式 GA 列表计入 Free 负载。大量普通 Free 持续占满后端时，另外三路可能反复收到 busy，回收速度随之下降。
