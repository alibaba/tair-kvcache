## 目录结构
* include: 头文件
* src: 源文件

## C++ MetaClient 写入接口

- 普通写入使用 `StartWrite`。保留原有的虚函数签名，调用方可以直接获取 `&MetaClient::StartWrite`。
- 只需指定分配亲和性时，使用 `StartWriteWithSession`（`KVCM_HAS_START_WRITE_WITH_SESSION`）。
- 同时传递每个键的元数据和会话时，使用 `StartWriteWithMeta` 的会话版本（`KVCM_HAS_START_WRITE_WITH_META_SESSION`）。

分配提示 `session_id` 最多为 1,024 字节。完成写入时仍使用服务端返回的 `write_session_id`。

## 元数据接口

`MetaClient::StartWrite` 的 `min_replica_count` 默认 0，由服务端按 1 解释；负数会返回参数错误。其后可选的 `storage_replica_requirement` 用于按指定存储类型补写，例如：

```cpp
StorageReplicaRequirement requirement{StorageType::ST_TAIRMEMPOOL, 1};
auto result = meta_client->StartWrite(trace_id, keys, tokens, spec_groups, 30, 0, requirement);
```

使用新参数时，旧 `min_replica_count` 必须为 0，新数量 `min_location_count` 必须大于 0。上述指定模式的类型不能是未指定、未知或 EventReport 类型。未传新参数时沿用旧路径。每次每个待写 key 最多返回一份新 Location，调用方继续按原流程写入并 Finish；数量是写入门槛，不保证并发上限或分散到不同后端。指定类型不能分配时返回既有服务错误，不跨类型回退。完整语义见[设计说明](../../docs/design/start_write_storage_replica.md)。

日常分层场景也可使用排除模式，保留范围内的 Mark 引导。指定类型和非空排除列表必须二选一，排除项不能是未指定或未知类型：

```cpp
StorageReplicaRequirement requirement{
    StorageType::ST_UNSPECIFIED, 1,
    {StorageType::ST_EVENT_REPORT_L1P5, StorageType::ST_EVENT_REPORT_L2}};
auto result = meta_client->StartWrite(trace_id, keys, tokens, spec_groups, 30, 0, requirement);
```

上述请求让非 EventReport 类型合计满足 1 份。数量已够但可执行的 Mark 目标尚未覆盖时，仍补到 Mark 后端；Mark 目标类型被排除时只忽略本次引导。SSD 已有副本时不会仅因 DRAM 被回收而补回热层。普通分配沿用 Group 策略并过滤排除类型，Finish 仍按实际成功后端判断是否清标。

指定或排除的类型指后端注册配置类型。VCNS 与普通 3FS 分别计数和筛选，但返回的 Location 仍沿用原协议类型，VCNS 可以返回 `ST_3FS`；客户端继续按原数据传输流程处理，不以请求类型与响应 `type` 字面相等作为分配成功的条件。

`MetaClient` 新增 `GetCacheLocationsByBackend` 和 `GetHostCacheState`，经 `GrpcStub` 调用真实 MetaService。
前者每次选择一个 backend，固定 `QT_BATCH_GET`，返回与输入 key 对齐的嵌套位置数组，保留 miss／mask 的空项及 storage type、spec size、URI；spec-name 筛选若非空，须每个 key 一个名称。
后者通过 `top_k_host_count` 限制计算远端命中的逻辑引擎数量，通过 `backend_types` 选择 TairMempool 和／或 Vineyard P2P；返回主机标识、本地连续命中块数及包含本地命中的全局连续命中块数。

新增或变更虚接口必须重新产出匹配的头文件和动态库，不能将新头文件覆盖到旧 RPM。

## C++ MetaClient 的 match / default 连接池与 RPC 超时

`meta_channel_config` 默认采用 `1+0`（`default_connection_num=1`、`match_connection_num=0`），所有 RPC 共用 1 条 TCP 连接。设置 `match_connection_num >= 1` 即可启用独立的 `match` 池。超时按 RPC 方法生效，共用连接时也可以单独设置 Match 超时。

| 字段 | 默认值 | 生效规则 |
| --- | --- | --- |
| `default_connection_num` | 1 | `default` 池总连接数，含首连，整数 0～32，0 按 1 处理 |
| `match_connection_num` | 0 | 整数 0～32，0 表示 Match RPC 共用 `default` 池，1～32 表示 `match` 池的独立连接数 |
| `call_timeout` | 100 | 写入、控制等 RPC 的默认超时（ms），0 按 100 ms 处理 |
| `match_call_timeout` | 0 | 4 个 Match RPC 的超时，整数 0～3600000 ms，缺省或为 0 时继承 `call_timeout` 的生效值 |

- `GetCacheLocation`、`GetCacheLocationLen`、`GetCacheLocationsByBackend`、`GetHostCacheState` 优先用 `match` 池的 READY 连接。没有可用连接时可借用 `default` 池的 READY 连接，仍用 Match 超时。
- `StartWriteCache`、`FinishWriteCache`、`RemoveCache`、`RegisterInstance`、`GetInstanceInfo`、`GetClusterInfo`、`GetCacheMeta` 只走 `default` 池，直接用 `call_timeout`。

上游保留 `call_timeout` 可兼容只识别共用超时的老客户端。调短 Match 超时前，先核对上游是否合并统计各类 RPC 错误，评估 Match 超时增多会不会提前触发客户端重建。

多连接须直连节点或使用仅转发到 Leader 的网关或 VIP。首连沿用 gRPC 全局连接池，注册成功后才为每条新增连接建独立通道。例如，配置为 `1+1` 时，每个 `MetaClient` 额外建立 1 条 Match 专用 TCP 连接。同一进程内 N 个同配置客户端连接同一节点时，共享 1 条首连，合计 `1+N` 条 TCP 连接。

首连最多尝试 `r = max(retry_time, 1)` 次，第 i 次等待 `i × max(10, connection_timeout / r)` ms（i 从 1 开始，整数除法）。扩连并行发起，共享一次 `max(10, connection_timeout)` ms 的等待预算。超时的连接仍入池，由 gRPC 重连，不影响注册结果。

分池的隔离范围到服务端完成队列（CQ）解码为止，后续业务仍共用 FIFO。排查 Match 延迟时结合 `service.request_queue_wait_seconds` 查看服务端排队时间。

## C++ memory registration

`TransferClient::Create` accepts a `SharedMemoryRegistration` for one host
shared-memory segment, `ClientMemoryRegistrations` for that segment plus GPU
memory, or a `std::vector<SharedMemoryRegistration>` (`+ optional
std::vector<GpuMemorySpan>`) for several host segments. The vector overload
registers every segment in submission order; an empty vector registers no host
memory. `ClientMemoryRegistrations` keeps its single `host` field because it is
part of the published `include/` ABI — do not add fields to it, add an overload.

The registration object owns neither the host mappings nor the GPU allocations;
callers must keep them alive until the `TransferClient` is destroyed.

Because several registration types are accepted by overloads, brace-only calls
that previously selected the host registration overload are ambiguous in
C++17. Name the intended type explicitly:

```cpp
auto disabled_host_client = TransferClient::Create(
    client_config, init_params, SharedMemoryRegistration{});

auto host_client = TransferClient::Create(
    client_config,
    init_params,
    SharedMemoryRegistration{host_base, host_size, host_fd});

ClientMemoryRegistrations registrations;
registrations.host = SharedMemoryRegistration{host_base, host_size, host_fd};
registrations.gpu.push_back(GpuMemorySpan{gpu_base, gpu_size, device_id});
auto gpu_client = TransferClient::Create(client_config, init_params, registrations);

std::vector<SharedMemoryRegistration> host_registrations{
    {host_base, host_size, host_fd}, {other_base, other_size, other_fd}};
auto multi_host_client = TransferClient::Create(client_config, init_params, host_registrations);
```

Do not pass an untyped `{}` or `{base, size, fd}` as the third argument. This
source-compatibility limitation does not affect calls that already pass a named
`SharedMemoryRegistration` object.
