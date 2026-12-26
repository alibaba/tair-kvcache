# Client SDK I/O 契约（超时预算 / 内部取消 / Buffer 生命周期）

## 1. 核心契约（一句话）

**旧读写接口不携带时间参数；SdkWrapper 在 Init 阶段把自身配置的静态超时预算
（`sdk_config.timeout_config` 的 get/put_timeout_ms）注入每个后端的
`SdkBackendConfig::timeout_config()`，后端从自身任务起点起算 deadline，
按各后端能力进行准入与超时收尾；超时返回不证明在飞 I/O 已停止访问 caller buffer。**

各后端按自身能力履约（见 §3 矩阵）。做不到"绝不碰"的后端必须如实声明为 soft 级。
hard/soft 描述后端已有能力，不能据此判断 wrapper 超时返回时 Buffer 是否安全。

`LoadKvCachesWithDeadline` / `SaveKvCachesWithDeadline` 接收本进程 `steady_clock` 绝对毫秒期限；
正值按 `min(调用方期限, 当前阶段起点 + get/put_timeout_ms)` 收紧预算，非正值沿用旧行为。
各分组继承该期限；自定义包装层须重写 WithDeadline 继续转发。
SDK 与调用方需使用配套头文件、动态库重编译。

## 2. 机制分层

| 层 | 职责 |
|---|---|
| SdkWrapper | 等待上限 = 入口 + 静态预算（有调用方期限时取较早者）；任务从线程池被拾起时做**准入检查**（已过预算的任务拒绝发起 I/O）；Init 时注入预算给后端 |
| 存储后端 | 从**自身任务起点**起算 deadline（有调用方期限时取较早者）；组级/逐 block/逐 key 准入；按后端能力处理超时 |

未传调用方期限时，后端起点晚于 wrapper 入口，差值为线程池排队等待 W_q。
预算配置应满足 `W_q + 后端内部耗时 ≤ wrapper 预算`，为排队等待留出余量。
传入期限时，各层继承较早的绝对期限，排队或分组不会重新起算这份预算。

**同步 Host GET** 仅在全部分组都支持时启用。此时从 `LoadKvCaches` 入口计算整批期限，
有更早的调用方期限时取较早值，再扣除各组中最长的排空宽限，得到所有分组共用的 I/O 截止时间。
任一分组读取失败、提交失败或到达 I/O 截止时间时，停止提交，取消仍在排队的分组，无需等它们出队，
这些分组之后也不会发起 I/O。所有已接手的分组共用剩余排空时间，不逐组追加等待。
在整批期限内排空时，按最早发生的失败或超时决定整批错误类型。
到整批期限仍有分组未完成时，立即返回 `ER_SDK_TIMEOUT`，后台继续排空，调用方须隔离目标缓冲区。
仅当返回 `ER_OK`、`ER_SDK_TIMEOUT_BUFFER_SAFE` 或 `ER_SDK_ERROR_BUFFER_SAFE`
时才可复用目标缓冲区。普通 GET 和 KVMeta 沿用各自原有的等待规则。

传入本次读取唯一的 `read_execution_id` 后，若同步 Host GET 返回普通超时或读错误，
可用同一 ID 调用 `QueryReadBufferSafety`。仍有分组在运行时查询直接返回 `false`。
全部完成且所有分组均已确认停写后才返回 `true`，并消费该记录。任一分组缺少所需回调时，
查询返回 `false`，无法通过该记录解除隔离。放弃跟踪时调用 `DiscardReadRecovery`，丢弃记录不代表停写。

**同步 Host PUT** 由后端显式启用。全部分组支持时，`SaveKvCaches` 从入口计算整批返回期限
`B`，有调用方期限时取较早值。沿用 GET 的最大排空宽限 `G`，只向后端传入 `D = B - G`。
任一分组失败后，SDK 取消未运行的分组。已运行的分组可继续提交到 `D`，由 PACE 负责停写、排空和任务回收。
SDK 等待已运行分组完成，按 GET 的 `decision_ms` 规则合并结果。到 `B` 仍有分组未完成则返回
`ER_SDK_TIMEOUT`，后台继续收尾。只在整批成功时发布 URI。`BUFFER_SAFE` 仅说明本地源 buffer 可复用，
提前回收并复用远端目标仍有脏写风险。预算不足或仅部分分组支持时整批拒绝提交。

**透明分层 PUSH PUT** 沿用普通并行等待上限。仅当普通 TransferClient 在提交前确认所有分组均为
TairMempool、纯 CPU 且分层模式为 `TRANSPARENT` 时，整批 `ER_SDK_TIMEOUT` 和 `ER_SDKWRITE_ERROR`
分别返回 `ER_SDK_TIMEOUT_BUFFER_SAFE` 和 `ER_SDK_ERROR_BUFFER_SAFE`。写入仍然失败，调用方必须丢弃此次写入。
调用方须保证源来自固定 MR 池，迟到的 CPU 拷贝、RDMA READ 或 TCP 发送结束前一直保留映射和注册，不能提前销毁持有注册的 SDK。
`BUFFER_SAFE` 仅允许复用池内空间，迟到的读取可能看到复用后的数据，不证明已排空。KVMeta 和 Range 接口不适用。
KVCM SDK、PACE Client 和 Consumer Sidecar 在同一 Pod 内配套发布。部署须排除纯内存 push-only 及 SSD 初始化失败的降级场景，Consumer 的模式值无法识别这两种情况。

## 3. 后端履约矩阵

| 后端 | 有界性 | 准入检查 | Buffer 级别 | 超时行为 |
|---|---|---|---|---|
| LocalFile / NFS | 逐 block | 组级 + 逐 block | hard | abort 路径 sync GPU stream（GpuStreamDrainGuard），排空已启动的 copy |
| HF3FS | hf3fs_wait_for_ios(abs_timeout) | 逐 block | hard | 数据先落自有 shm iov；超时不执行 CopyIovs；泄漏 iov/IOR 而不 free（free = UAF） |
| Mooncake | 逐 key 前置检查 | 逐 key | soft | 上游无取消语义；超时路径输出可归因日志（key/buffer/elapsed） |
| TairMempool (PACE) 普通路径 | 原有等待上限与调用方期限取较早者 | PACE 自管理 | 未确认完成时不保证安全 | 既有等待和重试消耗预算 |
| TairMempool (PACE) 透明分层 CPU PUSH PUT | 普通并行等待上限 | 提交前整批检查 | 仅允许复用固定 MR 池内的源槽位 | 超时与写错误返回对应的 `BUFFER_SAFE` 失败码 |
| TairMempool (PACE) 同步 Host PUT | SDK 最多等到 `B` | PACE 在 `D` 停止新提交与重试 | `BUFFER_SAFE` 只覆盖源缓冲区 | PACE 排空在途 I/O，必要时清退相关 QP 或关闭 TCP 连接 |

PACE 普通路径透传期限需支持 `PACE_HAS_TRANSFER_DEADLINE`。同步 Host PUT 需配套支持
`PACE_HAS_SYNC_HOST_WRITE` 的 PACE Client 与 Sidecar，适用于关闭分层的非 PUSH 纯 CPU 批次。
SDK 返回后 PACE 仍可能在收尾，超时不能代替缓冲区安全确认。

## 4. Known Limitations

1. **W_q 残留窗口（旧接口）**：未传调用方期限时，后端 deadline 仍从自身起点起算，
   排队可能使后端晚于 wrapper 预算完成。传入期限可收紧这些检查和等待，
   但不能强制中断已经启动的系统调用、GPU copy 或 DMA。
2. **ManagerClient / RTPLLMClient 层**：走 TransferClient 的既有路径，自动获得
   wrapper 预算，无额外配置。
3. **普通并行路径的等待上限**。`RunWithTimeoutParallel` 到达预算时返回，在途 I/O 可能仍在访问
   调用方缓冲区。若提前出错，SDK 先阻止排队分组发起 I/O，再等待已运行的分组完成或到达预算。
   同步 Host GET 和 PUT 的等待规则见 §2。
4. **HF3FS 超时泄漏 iov/IOR**：当 DeadlineExpired 导致 WaitIos 超时时，不释放已
   提交的 I/O 的 iov 缓冲区和 IOR（释放会导致 UAF）。泄漏规模 = 一次超时的读写
   调用涉及的 iov 大小。线上应在 WARN 日志中观测泄漏频率，若高频则需引入 3FS
   取消机制。
5. **Mooncake 为 soft 级**：超时后在飞的 DMA 无法取消；调用方在收到超时后立即
   复用相应 buffer 是文档化的数据竞争。逐 key 准入把暴露面从整批降到 ≤1 个在飞
   key。
