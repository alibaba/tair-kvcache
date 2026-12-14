# KVCM 分区 Proxy

Client 从 VipServer 发现 Proxy。Proxy 用 HTTP/gRPC 接收 MetaService 请求，使用内部 gRPC 连接 KVCM；Client 拿到 CacheLocation 后直接访问存储。Proxy 可以独立部署，也可以和 KVCM 在一个容器内以两个进程运行。

## 按操作选择路由

Bucket 的输入只有业务路由键。默认策略按 `Hash64(key, seed=0) % partition_count` 选列，列号从 0 开始。`instance_id` 保留实例命名空间，`instance_group` 选择实例组配置；两者都不参与哈希。不同实例使用相同业务键会选到同一列，各实例的数据仍按命名空间隔离。

| 操作 | 目标与结果 |
| --- | --- |
| 创建 instance（RegisterInstance） | 广播到本 Proxy 管理的每一列，每列仅发给唯一就绪的 Leader。全部成功后合并客户端存储配置 |
| 节点注册、心跳、下线 | role 0 处理全局生命周期。若上报 IP 的属列不同，role 0 成功后，原始批次交给该属列，以维护该列现有的 reporter 登记、快照及生命周期检查 |
| EventReport 写入 | 从请求的 `host_ip_port` 提取并规范化 IP 后选列。同一 IP 的不同端口、不同引擎编号（如 `IP:port@0`、`IP:port@1`）都在同一列。转发保留完整 reporter 标识。完整快照只在属列生效 |
| EventReport 查询 | `GetHostCacheState` 查询所有分区，按完整 reporter 端点合并 local 命中。跨列 Top-K 联合远端前缀仍需逐块证据，目前显式返回 UNSUPPORTED |
| 普通 KVCache | 查询、Start、Finish、按 key 删除携带同一业务 `session_id`。Start 返回的 `write_session_id` 仍标识后端写会话。缺少业务键返回 INVALID_ARGUMENT |
| EmbCache | `RouteKey::Embedding(emb_key)` 按对象键固定选列。MetaService 的按键操作也可携带 `emb_key`。独立 KVMeta 入口、跨列批写和子会话归并由接入方实现 |
| 独立 PACE allocate | `RouteKey::PaceAllocate()` 从有唯一就绪 Leader 的列中随机选一列。供独立 allocate 入口使用；普通 KVCache 写入仍按 session 选列 |
| 其他元数据操作 | GetInstanceInfo 去 role 0，实例级 TrimCache 广播，GetClusterInfo 由 Proxy 返回自身公共地址 |

广播先检查固定列数范围内的全部列。某列缺少唯一就绪 Leader 时返回 SERVICE_NOT_READY。子请求发出后若部分失败，调用方收到失败，已成功创建的实例会保留；可对相同配置重试。各列返回的存储配置按 `global_unique_name` 合并，同名配置或组的 `extra_info` 冲突会报错。

## 管控如何指定列号

配置了 `kvcm.proxy.discovery_uri` 的 Master 启动后等待分配。管控向每台 Master 的 Admin HTTP 端口发送 `POST /api/setPartitionTarget`，例如 `{"part_id":1,"part_count":2}`。同一配置可重试，不同配置返回 HTTP 409。未配置发现 URI 的 Master 仍直接选主。

- 首次分配在共享协调存储原子登记列数。已有集群升级前，须核实原列数，用该值初始化协调记录 `_TAIR_KVCM_PARTITION_COUNT/<cluster_name>`。使用 Redis 时，物理键为 `kvcm_<cluster_name>_kv:_TAIR_KVCM_PARTITION_COUNT/<cluster_name>`，值为十进制列数，无过期时间。
- Master 从协调 URI 读取 `cluster_name`，按 `_TAIR_KVCM_LEADER_KEY/<cluster_name>/<part_id>` 选主。Proxy 离线时仍可完成选主，Master 在恢复完成后上报 Leader 就绪。
- 每个主备副本向所有 Proxy 上报列号、总列数、进程标识、地址和就绪状态。上报周期约 2 秒，RPC 截止时间 1 秒，租约 10 秒。Proxy 固定已采用的列数；租约内任一副本上报不同列数时，哈希和广播返回 `SERVICE_NOT_READY`。
- 后端继续校验转发请求携带的路由协议版本、目标列和业务键。协议版本由代码提供。

**已有分区集群升级。** 先登记原列数，再把副本发现地址指向新 Proxy 的 RPC 端口。新 Master 省略了旧 Proxy 校验的两个字段，切换 Master 前需将流量移到已收到各列上报的新 Proxy。混用新 Proxy 和旧 Master 还要求旧 Master 配置的转发协议版本等于新代码的 `kRouteProtocolVersion`（当前为 1）；其他版本需协调切换。

## 配置与部署

### Redis 任期记录

分区租约继续使用原锁 key，任期计数使用与锁同槽的 key。抢锁、发号、续租和释放均由同槽 Lua 原子执行，任期计数没有过期时间。后端依据完整锁 key 的 hash tag 或哈希槽生成任期 key，覆盖空花括号和未配对花括号。

升级曾运行 `c3521f2f` 的分区集群时，先停止所有旧版分区 Master，再启动新版。新版首次创建任期计数时读取旧计数并从其后继续，旧计数保留。旧版和新版分区 Master 必须成套切换，混跑会产生两个独立计数器。

Proxy 进程：

```ini
kvcm.service.worker_type=proxy
kvcm.service.rpc_port=9100
kvcm.service.http_port=9101
```

KVCM 进程：

```ini
kvcm.service.worker_type=kvcm
kvcm.service.rpc_port=9200
kvcm.service.http_port=9201
kvcm.service.admin_rpc_port=9202
kvcm.service.admin_http_port=9203
kvcm.coordination.uri=file:///shared/kvcm-coordination?cluster_name=example
kvcm.proxy.discovery_uri=static://127.0.0.1:9100
```

以上地址用于单机联调。Proxy 在同一个 RPC 端口接收客户端请求和副本上报。两个 Worker 均支持 `kvcm.service.advertised_host`：非空时使用指定的对外地址，未配置或为空时自动选取本机 IP。该配置用于 KVCM 的节点发现、向 Proxy 上报的 RPC 地址，以及 Proxy 的 `GetClusterInfo` 返回地址；不改变监听地址和端口。多网卡或 NAT 部署应配置调用方可达的地址。

云上通过负载均衡向客户端暴露服务时，客户端访问的地址可能与服务进程探测到的本机 IP 不同。对外提供服务的普通 KVCM 或 Proxy 应将 `kvcm.service.advertised_host` 配置为客户端访问的负载均衡地址，避免发现接口返回客户端不可达的本机 IP。分区 KVCM 会使用该配置向 Proxy 上报转发地址，因此其地址需要能定向访问对应副本。

每列的 Registry、索引、GC 与配额需要按部署隔离，同一列的 Replica 则需共享协调后端及可恢复的元数据。

每台 Proxy 每 2 秒采样本机路由表，将首次采样及后续变化写到 `logs/proxy-routes-<rpc_port>/`，保留最近 5 份 JSON。文件包含当时有效的副本、就绪 Leader、列数冲突以及没有副本上报的列号范围。租约续期本身不会生成文件。

## 代码入口

| 模块 | 职责 |
| --- | --- |
| `service/worker.h`、`service/proxy_worker.cc` | 装配两种 Worker，注册客户端服务和副本上报服务 |
| `service/proxy/meta_route.h`、`meta_route.cc` | 从具体请求提取操作与业务键，HTTP 与 gRPC 共用 |
| `routing/routing_table.h` | 解析哈希、全列广播、role 0 或随机单选；按固定列数和有效租约取得目标 |
| `service/proxy/meta_forwarder.cc` | 异步转发、等待广播子请求、聚合响应，处理 role 0 与属列之间的生命周期操作 |
| `service/proxy/partition_reporter.cc` | 使用管控分配的列号、上报就绪状态并校验请求归属 |

切换 Proxy 后，Client 用相同的业务键和写会话 ID 可以继续向原 Leader 提交。KVCM 进程失效后，未提交的写会话可能丢失；Proxy 不自动重放结果未知的写入。
