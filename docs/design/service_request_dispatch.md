# MetaService Reactor 请求分发

MetaService 的 HTTP 与 gRPC 接口共用一个执行器。只有 `GetCacheLocation`、`GetCacheLocationLen` 和 `GetCacheMeta` 使用快速池。
其余 Meta 请求和全部 KVMeta gRPC 请求使用普通池。预检和提交按同一请求类型选择队列，队列各自有容量上限，队满后不转投另一条队列。
主 gRPC 监听器通过 `RegisterAsyncServices` 注册服务，在每个 poller 的独立 CompletionQueue 上同时接收普通 Meta 和已启用的 KVMeta 请求。
Admin、Debug、健康检查和 Optimizer stream 保持原执行路径。

```mermaid
flowchart LR
    G[gRPC CompletionQueue] --> R[Request]
    H[HTTP IO 协程] --> R
    R --> Q[按请求类型选择队列]
    Q --> N[普通 FIFO]
    Q --> P[快速 FIFO]
    N --> D[普通专属线程]
    P --> T[快速专属线程]
    N --> S[共享线程]
    P -->|优先| S
    D --> W[执行业务]
    T --> W
    S --> W
    W --> M[MetaServiceImpl / Leader 门禁]
    W --> F[gRPC Finish 或 HTTP Future]
    F --> I[网络响应]
```

gRPC 使用 AsyncService，每个 poller 独占一个 `ServerCompletionQueue` 及独立受理状态，消除多 poller 共享单 CQ 的锁争用；HTTP 先检查队列是否满/关闭，队满时直接返回
SERVICE_BUSY，避免在 IO 线程解析最终会被拒绝的大 JSON。检查通过后仍由 TrySubmit
原子决定入队，前置检查不预留槽位。非过载请求在 IO 解析 JSON 后挂起协程，Future 完成后回到原 IO executor 组装响应。
过载响应使用服务端生成的 request_id；未解析的非法 JSON 同样优先返回过载状态。
非拒绝请求由接入线程建立 RequestContext，捕获到达时间和客户端 IP；collector 查找、日志准备和业务执行均在 worker。
每条队列独立加锁，回调在锁外执行。专属线程只从本队列领取任务。每个已通知的专属等待线程会优先处理一个排队任务。共享线程只领取超出专属等待线程数的任务，每次优先查看快速队列，在获得普通队列锁后再次检查快速队列。已经开始的任务不会被抢占。共享线程可同时等待两个队列，休眠时使用独立条件变量。提交方在队列锁外通知，优先唤醒专属线程，积压超过专属等待线程数时再唤醒共享线程。FIFO 只约束领取顺序。

启动时每个 gRPC 方法为每个 CQ poller 预挂一个接收请求，受理后补回该槽。
protobuf 解码发生在接收 tag 返回前；多个接收槽避免一个慢解码串行阻塞同方法的所有请求。
受理锁仅保护门禁和 CallLease 建立，RequestX 在锁外调用，避免 gRPC 内部等待串行阻塞所有 poller。
尚未完成注册的 Call 已计入存活调用，停机会等待其注册及完成事件排空。
gRPC 在创建 RequestContext 前检查队满/关闭，先返回拒绝响应，再补接收槽，避免 RequestX 等待拖慢拒绝。
前置检查不预留槽位，非拒绝请求仍由 TrySubmit 原子决定入队；拒绝计数每请求只记一次。
固定 gRPC 版本的接收匹配先取已有 pending RPC，再发布空闲接收槽，避免新请求持续越过旧请求。
pending RPC 位于框架受理层，尚未进入有界业务队列。取消的 pending 调用会被清理，关闭时仍排空接收槽。
固定版本的 HTTP/2 写准备回调进入原 transport combiner 的普通 FIFO，而不等待 finally 队列排空。
这样持续到来的读/取消回调不能一直推迟已准备好的响应；后续写批次仍在本次写清理后排队执行。
沿用原写状态机和串行保护，不增加线程、调度器或业务队列。
解析新请求的相对 timeout 时刷新 ExecCtx 时间缓存，避免持续 transport 回调后用旧时间计算绝对 deadline，
使尚未到期的请求提前失败。已过期的普通请求仍跳过业务，已入队的 PutFinish 继续收尾。

Request 持有执行与停机丢弃回调，接受后恰好执行其一。线程池通过显式Init启动，参数错误、重复初始化或线程创建失败返回false；无效回调返回kInvalid。协议adapter负责把业务异常转为错误响应，回调不得向线程池抛异常。接收槽补注册不再提供内存不足重试；不可恢复的分配或transport异常不会被吞掉并假装请求已经完成。
CompletionToken 使停机排空覆盖 HTTP 协程恢复、响应序列化和 socket 写入。protobuf 与 ReportEvent Arena 随序列化作用域退出而释放，写入阶段仍持有令牌，响应写入超时为 30 秒。
gRPC Call 持有请求、响应、ServerContext 和 writer，最后 Finish CQ 事件释放后才能销毁。

## 配置

| 配置 | 默认 | 含义 |
|---|---|---|
| `kvcm.service.worker_thread_num` | `0` | 正数指定业务线程总数，0 自动取 `max(2, ceil(有效 CPU 核数 × 1.2))` |
| `kvcm.service.worker_queue_capacity` | `2048` | 普通池等待上限，不含运行中请求。显式 0 不限制 |
| `kvcm.service.fast_path_ratio` | `0.25` | 范围 [0, 1)，快速专属线程数为 `min(total - 1, ceil(total × ratio))`。总数为 1 或比例为 0 时单池 |
| `kvcm.service.fast_path_worker_queue_capacity` | `64` | 快速池等待上限，分池时必须为正数 |
| `kvcm.service.grpc_cq_thread_num` | `0` | CQ poller 数（每 poller 独立 1 个 CQ）；0 自动取 `clamp(hardware_concurrency() / 4, 2, 32)`，正数显式指定 |
| `kvcm.service.worker_shutdown_mode` | `discard_pending` | 也支持 drain |

支持配置文件、`-e key=value` 和将点替换为下划线的环境变量，重启生效。
有界队列的普通请求在等待数达到配置容量时被拒绝。`PutFinish` 用于提交或回滚已分配的写会话，按普通专属线程与共享线程总数额外预留等待位。
预检和最终入队都检查相同的上限。每个池独立按 FIFO 排队并遵循停机策略。
达到对应上限时，Meta 和 KVMeta 均返回 SERVICE_BUSY，消息为 `service request queue is full`。请求在节点停机时尚未进入业务处理，节点返回 SERVER_NOT_LEADER，支持故障切换的客户端可以重新发现 Leader 并重试。Proxy 停机时返回 SERVICE_NOT_READY。
受理阶段的拒绝通过聚合计数记录，并跳过业务 access log 和实例级指标采集。
普通池内的慢请求仍可能占用该池全部 worker。通过 `grpc.request_queue_full` 的 `rpc_service` 标签观察哪类 gRPC 请求因队满被拒绝，并结合队列深度和排队耗时评估容量。
gRPC transport 仍为 OK。两套 SDK 均将 SERVICE_BUSY 映射为 ER_SERVICE_BUSY。KVMeta 对象客户端仅对明确被拒的 PutFinish 在原会话时限内[有界重试](../api/kv_meta_service.md#5-putfinish)。
队列容量限制请求数。HTTP ReportEvent 另设 64 MiB 在途请求体预算，覆盖解析、排队和响应发送；预算耗尽返回 SERVICE_BUSY，也计入 rejected。该预算按原始 body 计量，不是进程 RSS 上限，也不限制其他请求。

当前版本接受 HTTP 全量快照的大小限制。单个请求超过 64 MiB 时，空载也会返回 SERVICE_BUSY，原样重试仍会被拒绝。全量快照低频上报，且协议要求一次提交完整快照。
grpc_max_threads 继续限制同步 Admin/Debug 和 Optimizer，不再为 Meta worker 提供回退值，不限制 Meta CQ。若其为正数且未显式指定业务线程总数，启动日志会提示迁移到 `kvcm.service.worker_thread_num`。
自动计算有效核数只用于业务线程。CQ 和 HTTP IO 的自动值仍按硬件并发数计算。小配额容器可分别设置 `kvcm.service.grpc_cq_thread_num` 和 `kvcm.service.io_thread_num`。
有效核数在启动时取硬件并发数、Linux CPU 亲和性与可见的 cgroup CPU 配额的较小值，分数核保留至向上取整。启用双队列时，普通专属线程数为 `min(total - fast, ceil(total / 8))`，其余线程共享。32 核默认总数 39，快速专属 10、普通专属 5、共享 24。慢写占住全部共享线程时，仍有 10 个快速专属线程。持续读压力下普通队列仍有 5 个专属线程。
FinishWriteCache 保留在普通池，避免写入完成和失败块回收准备占用 Match 的快速队列。普通池饱和时需观察写入重试。
异步 Meta 的队列反压不同于原同步线程耗尽时的 RESOURCE_EXHAUSTED。

## 指标

每个 metrics.report_interval_ms 周期先原子获取工作池快照，再调用 reporter；停机在周期线程退出后上报最终快照。
以下指标进入 MetricsRegistry，支持 Logging、Prometheus。
分池时 `service.request_*` 指标按池上报，标签为 `path=fast` 或 `path=normal`。单池时保持原有标签。

| 指标 | 口径 |
|---|---|
| `service.request_queue_capacity` | 配置容量，0 为显式无界 |
| `service.request_queue_length` | 快照时等待请求数，包含使用预留位置的 PutFinish，可能高于配置容量 |
| `service.request_queue_length_max` | 上次采样到本次采样的峰值 |
| `service.request_queue_length_avg` | 同窗口时间加权平均，队列每次变化累积面积后除以窗口时长 |
| `service.request_running` | 已领取尚未完成数 |
| `service.request_completion_tokens` | 已接受且尚未释放完成令牌的请求数，包括队列中、运行中和协议收尾中的请求 |
| `service.request_wait_time_us_max` / `avg` | 本窗口领取请求的最大/算术平均排队耗时，微秒，成功入队到领取 |
| `service.request_execution_time_us_max` / `avg` | 本窗口完成请求的最大/算术平均执行耗时，微秒，包含异常及回调收尾，不含排队及网络发送 |
| `service.request_completed` | 累计完成回调数，包括业务错误/异常及出队后跳过的过期 gRPC，不含拒绝/丢弃；不是业务成功数 |
| `service.request_rejected` | 满队列/关闭造成的累计拒绝数，包含 HTTP 解析前快速拒绝，每次请求只计一次 |
| `grpc.request_queue_full` | 选中的队列已满而拒绝的 gRPC 请求总数，`rpc_service` 为 `meta` 或 `kv_meta` |
| `service.request_discarded` | 停机丢弃累计数 |
| `service.request_queue_wait_seconds` | 启动以来累计等待 histogram，Prometheus 导出秒，registry 的 _sum 保存整数微秒 |

无相关样本的窗口 MAX/AVG 为 0；跨窗口执行在完成窗口统计。
拒绝和未执行即丢弃不计入等待/执行统计。累计 histogram 和计数器不随窗口重置。
这些指标描述本进程采样窗口，不是全服务聚合值或端到端 RPC 耗时。
网络接收、gRPC 接收匹配及 protobuf 解码发生在入队前，须结合客户端总耗时和传输错误检查。

三个 Match 接口的成功日志和 HTTP `GetCacheMeta` 入口日志使用 DEBUG 级别。排查单次调用时可按
`trace_id` 关联访问日志和错误日志。分池后仍共享日志输出，设置 `KVCM_LOG_TO_CONSOLE=1`
会让访问日志也走同步控制台，输出阻塞可能拖慢两个池。延迟测试建议沿用发布脚本加载的异步文件日志配置。

Logging 额外输出独立摘要行，避免全量 registry 因大量实例而被 logger 截断：

```bash
rg 'Report_Request_Executor_Metrics_By_Print' logs/metrics.log
```

## 生命周期

主节点只在承接写请求的普通队列的全部专属线程忙碌、队列积压满一个租约周期且没有出队进展时检查备机能否接管。确认备机可接管后，再复核普通池仍然停滞才让出任期。启用主备复制时，若仅快速池停滞，主节点定期告警并保留任期。未启用复制的单节点没有角色监视循环，可通过 `path=fast` 的队列深度、运行数和完成数判断是否停滞。

信号处理只写 lock-free 通知，由 CommandLine 主线程执行阻塞停机，避免 worker/网络线程 join 自己。
先停止 LeaderElector、关闭 Leader-only 门禁，再同时关闭两条队列的入队入口，等两条队列及其完成令牌全部排空。
discard_pending 在锁外回调尚未领取的请求并返回 SERVER_NOT_LEADER，drain 继续领取等待请求。
两者保留 worker、CQ、HTTP IO，等待已接受请求完成业务及协议交接后再关闭。
Leader 门禁在真正执行 ServiceImpl 时检查，降级后排队请求通常返回 SERVER_NOT_LEADER。
gRPC 接收时已过期的请求直接返回 DEADLINE_EXCEEDED，不占工作队列。worker 开始业务前检查 deadline 和 CQ 已观察到的取消。
已入队的 PutFinish 承载写会话的提交或回滚决定，worker 不会因 RPC 超时或取消丢弃它。业务层仍检查写会话和实例有效性。
执行中的业务不会被中断。HTTP 客户端断开没有新增撤销协议。

Worker 维护排空计数；异常只在协议边界转换，gRPC返回UNKNOWN，HTTP以failed结果返回原IO协程并设置HTTP 500，不再重新抛出异常。
接收槽补注册和Finish不重试不可恢复的分配/transport异常，避免丢失接收槽后继续运行或重复提交完成操作。

## 验证入口

- ServiceRequestExecutorTest：FIFO、默认 2048、容量、并发、窗口统计、异常及停机。
- MetaServiceGRpcDispatchTest：真实 socket、1/2/3/4/5 poller、满队列快速拒绝、持续 transport 回调下 BUSY 回包、陈旧时钟下的相对期限、取消/超时、门禁及停机。
- CoroHttpDispatchTest：单 IO 线程推进、恢复 IO、Arena/缓存 JSON 生命周期。
- ServerMetricsTest：窗口上报、空闲归零、累计计数、最终快照。
- LoggingMetricsReporterTest：指标进入实际 reporter。
- //integration_test/service_dispatch:service_dispatch_smoke：独立真实进程、HTTP/gRPC、Logging、混合并发及停机。
- //integration_test/meta_service:all：原有功能回归。

复用 feat/meta-service-request-dispatch 的异步接入及生命周期实现，新增默认容量、窗口 MAX/AVG、
独立 Logging 摘要及测试。v9 发布分支的实测范围和限制见
[2026-11-10 验证记录](../develop/reactor_validation_20261110.md)。

固定 gRPC 版本在首个端口绑定失败时跳过 Shutdown，导致 default quota resource user 未释放。
内外源均应用小补丁，在此失败路径调用 Shutdown；进程冲突场景也使用默认自定义 quota，
不关闭 ASAN/LSAN。内源 HF3FS Allocator 现场测试需要专用远端与挂载，不属于本次接入层验证。
