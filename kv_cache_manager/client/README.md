## 目录结构
* include: 头文件
* src: 源文件

## C++ MetaClient 写入接口

- 普通写入使用 `StartWrite`。保留原有的虚函数签名，调用方可以直接获取 `&MetaClient::StartWrite`。
- 只需指定分配亲和性时，使用 `StartWriteWithSession`（`KVCM_HAS_START_WRITE_WITH_SESSION`）。
- 同时传递每个键的元数据和会话时，使用 `StartWriteWithMeta` 的会话版本（`KVCM_HAS_START_WRITE_WITH_META_SESSION`）。

分配提示 `session_id` 最多为 1,024 字节。完成写入时仍使用服务端返回的 `write_session_id`。

## 元数据接口

C++ `MetaClient` 的 `address` 数组可以填写同一集群的多个 gRPC 地址。初始化时按首次出现的顺序逐个尝试不同地址，连接失败、非主或服务未就绪时尝试下一项。如果所有地址都返回这三类错误，只要其中有一次连接失败，初始化就返回 `ER_CONNECT_FAIL`。

运行中遇到非主、未就绪、连接不可用或连续两轮 RPC 超时，后续请求改用下一地址。首次超时后已有的在途请求不会重复触发切换。候选地址超时则继续尝试下一地址。繁忙、参数错误以及热备可返回的读结果均不能确认主身份。

旧主可能在检查主身份之前就返回实例不存在。多地址客户端会在本次超时预算内向原节点查询集群信息，核对本机和主节点 ID。若本机 ID 非空且与主节点 ID 不同（包括退主后尚不知道新主），或服务明确返回非主或未就绪，后续请求才换址。原请求仍返回实例不存在，同一地址在本次选用期间每 100 毫秒最多探测一次。

初始化时若连接已建立，但注册 RPC 在收到回复前中断，服务端可能已经完成注册。此时初始化返回传输错误，客户端不会改向下一地址重复注册。

切换期间请求可能失败。SDK 不向另一个地址重放已经发出的请求。即使使用默认的 `retry_time=3`，也只有只读接口配置了 gRPC 的 `UNAVAILABLE` 重试。注册、开写、提交和删除均不配置这类重试。写入超时后，调用方需核实提交状态。新主能否命中原有缓存取决于集群的索引恢复方式。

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

## KVMeta 客户端（embedding / 变长对象）

业务接入优先使用 `include/kv_meta_object_client.h` 中的 `KvMetaObjectClient`。它把 instance 注册、exact-key
metadata 事务、exact-size 数据搬运和失败回滚组合成一个同步接口；普通固定 block `TransferClient` 不适用于
KVMeta 对象。完整配置和状态机见
[KVMeta EMB Cache 系统设计](../../docs/design/kv_meta_object_storage.md) 与
[KVMeta 通用对象 API](../../docs/api/kv_meta_service.md)。

### Python client（RTP-LLM producer）

`//kv_cache_manager/client/pybind:kvcm_py_client_lib_wheel` 同时发布 native binding 和
`kv_cache_manager.client.KvMetaObjectClient`。高层 client 不依赖 torch；它按 tensor protocol 接受具有
`is_contiguous()`、`data_ptr()`、`numel()`、`element_size()` 和 `device.type` 的连续 CPU/CUDA/MUSA tensor：

```python
from kv_cache_manager.client import KvMetaObjectClient, KvMetaObjectClientConfig

config = KvMetaObjectClientConfig(
    addresses=("127.0.0.1:6381",),
    instance_id="model-v1-embedding",
    instance_group="embedding-only-group",
    transfer_client_config=transfer_json,
    max_object_bytes=1024 * 1024 * 1024,
)

with KvMetaObjectClient(config) as client:
    client.save(["embedding", "position"], [embedding, position])
    client.load(["embedding", "position"], [embedding_out, position_out])
    client.remove(["embedding", "position"])
```

一次 Python 调用会校验 key、真实 byte size 和 buffer，再按 64 objects / 4 GiB 上限分批。它不自动重试 mutation，
也不回滚已经成功的前序 batch。CUDA/MUSA producer 在调用 `save` 前须同步对应 device stream。

示例中的 `remove` 仅展示接口；正常共享 key 不应每次读取后删除，容量淘汰交给 Reclaimer。

Python package、native extension 与 `kv_cache_manager_client.so` 必须来自同一次构建；client 会校验
`KV_META_OBJECT_API_VERSION`。mutation 遇到 transport error 时，异常的 `unknown_outcome=True`。
`remove` 的服务端错误也可能部分生效；`completed_items` 仅统计完整成功的批次，失败批次不可直接重试。
原始 SDK timeout 会使私有 native data-plane client drain 在飞任务并失效；`*_BUFFER_SAFE` 错误则允许复用已静止的本地 buffer/client，但不授权回收远端 allocation。带注册 GPU arena 的调用方不能在每次请求超时后重新分配、重新注册 client：应保留 arena/owner，确认 Close 与注销成功；无法确认 DMA/注销安全时隔离 transport 并重启 worker。CPU 或未注册 GPU arena 的独立调用方，在旧 client 安全关闭后才可显式创建替代 client。

需要自行编排控制面和数据面时，才直接使用下面的低层 `KvMetaClient`：

`include/kv_meta_client.h` 是独立于现有 `MetaClient` 的 exact-key 元数据客户端，随
`kv_cache_manager_client.so` 一起发布。它与原 MetaService 使用同一个
`kvcm.service.rpc_port`，由不同的 protobuf service 全名完成 RPC 路由。

```cpp
#include <kv_meta_client.h>

kv_cache_manager::KvMetaClientConfig config;
config.addresses = {"127.0.0.1:6381"};
config.instance_id = "model-v1-embedding";
auto client = kv_cache_manager::KvMetaClient::Create(config);

auto [ec, storage_config] =
    client->RegisterInstance("trace-register", "embedding-only-group", "");
auto [start_ec, write] =
    client->StartWrite("trace-put", {"key-a", "key-b"}, {1536, 4096}, 30);
// 仅写 write.key_mask=false 对应的 write.locations；每项使用自己的 value_size。
if (start_ec == kv_cache_manager::ER_OK && !write.locations.empty()) {
    // ...按紧凑 locations 完成 exact-size 数据写入...
    auto finish_ec = client->FinishWrite(
        "trace-finish", write.write_session_id, std::vector<bool>(write.locations.size(), true));
}
```

`StartWrite` 返回的 `locations` 仅对应 `key_mask=false` 的请求项。不同项可以有不同
`value_size`；该值必须作为数据面 IOV 的有效长度。一次会话采用整批失败语义，只要
`success_keys` 中存在 `false`，服务端就回滚整次会话；V1 不承诺多 key 对并发 `Get` 的线性化同时可见。
全部 key 已 committed 且尺寸一致时，`write_session_id` 和 `locations` 都为空，此时不能调用 `FinishWrite`。
非空 session 只有在确认全部远端写入已停止后才能调用 `FinishWrite`：全部成功时提交，安全失败时用 `false` 回滚。
超时、异常或其他不能确认远端 I/O 停止的错误，不发送 `FinishWrite`，等待 session 过期只清理 metadata，保留 allocation。
`*_BUFFER_SAFE` 只证明调用方 buffer 可以复用，不能作为回收远端 allocation 的依据。

`KvMetaClient` 只提供 metadata/allocation API。自行编排时，应配套使用 `KvMetaTransferClient`，按返回 URI 和
`KvMetaValueLocation.value_size` 搬运；不要复用根据普通 KV cache 定长 spec 校验 buffer 的 `TransferClient`。

### Exact-object CUDA arena registration

The isolated KvMetaObjectClient and KvMetaTransferClient expose
CreateWithMemoryRegistrations with KvMetaMemoryRegistrations, so variable-size
EMB objects can reuse the transport's pre-initialization GPU registrations.
The Python equivalent is KvMetaObjectClient(config, gpu_tensors=(arena,)).
The native capability flag KV_META_GPU_REGISTRATION must be True; existing
API-v2 CPU callers remain compatible.

Register only complete contiguous CUDA arena tensors rooted at native CUDA
allocation bases. Transfer views within an arena are permitted. Keep allocations
unchanged through Close and synchronize producer streams before saving. Python
owners survive native teardown, including GC; C++ callers retain their own
allocation ownership. Invalid or overlapping registrations fail before RPC.

This requests GDR eligibility, not a mandatory transport. PACE may stage when
registration or hardware capability is unavailable. Confirm actual direct
transfer and error counters on an RDMA consumer/provider pair before reporting
GDR success. Tensor-tree serialization is owned by the application.
