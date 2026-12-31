# MetaService Reactor 请求分发

HTTP 和 gRPC 的 Meta 请求共用一个执行器。仅 `GetCacheLocation`、`GetCacheLocationLen`、`GetCacheMeta` 进入快速队列。
其余请求（包括 GetCacheLocationsByBackend、StartWriteCache 和 FinishWriteCache）进入普通队列。HTTP 解析前预检、gRPC 受理预检和最终提交按同一规则选择队列。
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
同池的 worker 共享 FIFO，完成顺序不保证与到达顺序相同。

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
使尚未到期的请求提前失败。已经到期的请求仍按原规则跳过业务。

Request 持有执行与停机丢弃回调，接受后恰好执行其一。线程池通过显式Init启动，参数错误、重复初始化或线程创建失败返回false；无效回调返回kInvalid。协议adapter负责把业务异常转为错误响应，回调不得向线程池抛异常。接收槽补注册不再提供内存不足重试；不可恢复的分配或transport异常不会被吞掉并假装请求已经完成。
CompletionToken 使停机排空覆盖 HTTP 协程恢复、响应序列化和 socket 写入。protobuf 与 ReportEvent Arena 随序列化作用域退出而释放，写入阶段仍持有令牌，响应写入超时为 30 秒。
gRPC Call 持有请求、响应、ServerContext 和 writer，最后 Finish CQ 事件释放后才能销毁。

## 配置

| 配置 | 默认 | 含义 |
|---|---|---|
| `kvcm.service.worker_thread_num` | `0` | 正数指定总线程数。0 或未配置时取 `max(2, ceil(有效 CPU 核数 × 1.2))` |
| `kvcm.service.worker_queue_capacity` | `2048` | 等待请求上限，不含运行中请求，显式 0 不限制。分池后仅作用于普通池 |
| `kvcm.service.fast_path_ratio` | `0.25` | 范围 [0, 1)，快速专属线程数为 `min(total - 1, ceil(total × ratio))`。总数为 1 或比例为 0 时单池 |
| `kvcm.service.fast_path_worker_queue_capacity` | `64` | 快速池等待请求上限，分池时必须为正数 |
| `kvcm.service.grpc_cq_thread_num` | `0` | CQ poller 数（每 poller 独立 1 个 CQ）；0 自动取 `clamp(hardware_concurrency() / 4, 2, 32)`，正数显式指定 |
| `kvcm.service.worker_shutdown_mode` | `discard_pending` | 也支持 drain |

支持配置文件、`-e key=value` 和将点替换为下划线的环境变量，重启生效。
队列满时不等待空位、不执行业务，返回 SERVICE_BUSY。队列关闭或停机丢弃时，请求尚未执行业务，返回 SERVER_NOT_LEADER，使支持故障切换的客户端可以重新发现 Leader 并重试。
受理阶段的拒绝通过聚合计数记录，并跳过业务 access log 和实例级指标采集。
gRPC transport 仍为 OK；C++/Python SDK 将队满映射为 ER_SERVICE_BUSY，不自动重试。
队列容量限制请求数。HTTP ReportEvent 对达到 8 MiB 的原始请求体另设在途字节预算，覆盖解析、排队和响应生成。
预算默认随可用内存调整，范围为 64 MiB 到 1 GiB，也可通过 `kvcm.service.http_report_event_body_budget_bytes` 设置固定值。
当剩余预算不足以接收整个请求体时，预检返回 SERVICE_BUSY 并计入普通队列的 rejected。全量快照须在一次请求中提交。

grpc_max_threads 继续限制同步 Admin/Debug 和 Optimizer，不再为 Meta worker 提供回退值，不限制 Meta CQ。若其为正数且未显式指定业务线程总数，启动日志会提示迁移到 `kvcm.service.worker_thread_num`。
自动计算有效核数只用于业务线程。CQ 和 HTTP IO 的自动值仍按硬件并发数计算。小配额容器可分别设置 `kvcm.service.grpc_cq_thread_num` 和 `kvcm.service.io_thread_num`。
有效核数在启动时取硬件并发数、Linux CPU 亲和性与可见的 cgroup CPU 配额的较小值，分数核保留至向上取整。32 核默认总数 39，快速专属 10、普通专属 5、共享 24。普通专属线程取剩余预算和 ceil(total / 8) 的较小值。运行中总线程数不变。
FinishWriteCache 保留在普通池，避免写入完成和失败块回收准备占用 Match 的快速队列。普通池饱和时需观察写入重试。
异步 Meta 的队列反压不同于原同步线程耗尽时的 RESOURCE_EXHAUSTED。

## 指标

每个 metrics.report_interval_ms 周期先原子获取工作池快照，再调用 reporter；停机在周期线程退出后上报最终快照。
以下指标进入 MetricsRegistry，支持 Logging、Prometheus 和 KMonitor。
分池时每个池分别上报，标签为 `path=fast` 或 `path=normal`。单池时保持原有标签。

| 指标 | 口径 |
|---|---|
| `service.request_queue_capacity` | 配置容量，0 为显式无界 |
| `service.request_queue_length` | 快照时等待请求数 |
| `service.request_queue_length_max` | 上次采样到本次采样的峰值 |
| `service.request_queue_length_avg` | 同窗口时间加权平均，队列每次变化累积面积后除以窗口时长 |
| `service.request_running` | 已领取尚未完成数 |
| `service.request_completion_tokens` | 已接受且尚未释放完成令牌的请求数，包括队列中、运行中和协议收尾中的请求 |
| `service.request_wait_time_us_max` / `avg` | 本窗口领取请求的最大/算术平均排队耗时，微秒，成功入队到领取 |
| `service.request_execution_time_us_max` / `avg` | 本窗口完成请求的最大/算术平均执行耗时，微秒，包含异常及回调收尾，不含排队及网络发送 |
| `service.request_completed` | 累计完成回调数，包括业务错误/异常及出队后跳过的过期 gRPC，不含拒绝/丢弃；不是业务成功数 |
| `service.request_rejected` | 满队列/关闭造成的累计拒绝数，包含 HTTP 解析前快速拒绝，每次请求只计一次 |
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

信号处理只写 lock-free 通知，由 CommandLine 主线程执行阻塞停机，避免 worker/网络线程 join 自己。
先停止 LeaderElector、关闭 Leader-only 门禁，再同时关闭两条队列的入队入口，随后等待执行器排空。
discard_pending 在锁外回调尚未领取的请求并返回 SERVER_NOT_LEADER，drain 继续领取等待请求。
两者保留 worker、CQ、HTTP IO，等待已接受请求完成业务及协议交接后再关闭。
Leader 门禁在真正执行 ServiceImpl 时检查，降级后排队请求通常返回 SERVER_NOT_LEADER。
gRPC 接收时已过期的请求直接返回 DEADLINE_EXCEEDED，不占工作队列；worker 开始处理时再次检查 deadline，不启动已过期请求的业务。
gRPC worker 开始业务前也检查 CQ 已观察到的取消。执行中的业务不会被中断；HTTP 客户端断开没有新增撤销协议。

Worker 维护排空计数；异常只在协议边界转换，gRPC返回UNKNOWN，HTTP以failed结果返回原IO协程并设置HTTP 500，不再重新抛出异常。
接收槽补注册和Finish不重试不可恢复的分配/transport异常，避免丢失接收槽后继续运行或重复提交完成操作。

## 验证入口

- ServiceRequestExecutorTest：FIFO、默认 2048、容量、并发、窗口统计、异常及停机。
- MetaServiceGRpcDispatchTest：真实 socket、1/2/3/4/5 poller、满队列快速拒绝、持续 transport 回调下 BUSY 回包、陈旧时钟下的相对期限、取消/超时、门禁及停机。
- CoroHttpDispatchTest：单 IO 线程推进、恢复 IO、Arena/缓存 JSON 生命周期。
- ServerMetricsTest：窗口上报、空闲归零、累计计数、最终快照。
- LoggingMetricsReporterTest / KmonitorMetricsReporterTest：指标进入实际 reporter。
- //integration_test/service_dispatch:service_dispatch_smoke：独立真实进程、HTTP/gRPC、Logging、混合并发及停机。
- //integration_test/meta_service:all：原有功能回归。

复用 feat/meta-service-request-dispatch 的异步接入及生命周期实现，新增默认容量、窗口 MAX/AVG、
独立 Logging 摘要及测试。v9 发布分支的实测范围和限制见
[2026-11-10 验证记录](../develop/reactor_validation_20261110.md)。

固定 gRPC 版本在首个端口绑定失败时跳过 Shutdown，导致 default quota resource user 未释放。
内外源均应用小补丁，在此失败路径调用 Shutdown；进程冲突场景也使用默认自定义 quota，
不关闭 ASAN/LSAN。内源 HF3FS Allocator 现场测试需要专用远端与挂载，不属于本次接入层验证。
