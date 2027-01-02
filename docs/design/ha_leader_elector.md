# 高可用与选主机制设计

## 1. 概述

KVCacheManager 支持多节点高可用（HA）部署模式。多个 KVCM 实例以一主多备的方式运行，通过分布式选主（Leader Election）选出唯一的 Leader 节点提供数据面服务，其余节点作为 Follower 待命。当 Leader 故障时，Follower 自动接管，实现故障自动转移。

本文先介绍默认 HA 机制。启用元数据主备复制时，热备在取得租约并发布 Ready 后接管服务。需要从本机或远端恢复的节点在抢锁前加载基线并追赶增量，详见第 3.2.6 与 4.2.1 节。

核心设计目标：

- **自动选主**：无需人工干预，节点启动后自动参与选举。
- **故障转移**：Leader 故障或主动降级后，Follower 在租约过期窗口内自动接管。
- **Leader 发现**：客户端可向任意节点查询当前 Leader 地址，然后直连 Leader 进行数据面操作。
- **后端可扩展**：选主协调层支持多种后端（内存、文件、Redis、[Nacos](nacos.md)），适配不同部署场景。

## 2. 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                      推理引擎 (Client)                        │
│                                                             │
│  ① GetClusterInfo → 发往任意节点 → 获取 leader_endpoint      │
│  ② 直连 Leader 进行读写（数据面 + 管控面）                     │
│  ③ 若请求被拒绝（Leader 已变更），回到 ① 重新发现               │
└──────────┬──────────────────────────────────┬───────────────┘
           │                                  │
  ┌────────▼────────┐               ┌────────▼─────────┐
  │ Node (Follower)  │               │  Node (Leader)    │
  │                  │               │                   │
  │  不处理读写请求    │               │   可以处理所有请求   │
  │  仅提供:          │               │                   │
  │  · Leader 查询   │               │                   │
  │  · 健康检查       │               │                   │
  │  · 运维监控       │               │                   │
  │                  │               │                   │
  │  LeaderElector   │               │  LeaderElector    │
  └────────┬─────────┘               └────────┬──────────┘
           │                                  │
  ┌────────▼──────────────────────────────────▼──────────┐
  │              CoordinationBackend                      │
  │           (分布式锁 + KV 存储)                         │
  │           实现: Memory / File / Redis                  │
  └───────────────────────────────────────────────────────┘
```

数据面和管控面的读写请求均由 Leader 处理。Follower 不处理业务请求，仅提供 Leader 查询（GetClusterInfo）、健康检查（CheckHealth）和运维监控（GetManagerClusterInfo）等能力。客户端收到 Follower 的拒绝后，应重新通过 GetClusterInfo 发现当前 Leader，将请求发往正确的节点。

## 3. 核心组件

### 3.1 CoordinationBackend

协调后端是选主和节点信息存储的基础设施层，提供两类原子操作：

- **分布式锁接口（选主用）：** TryLock / RenewLock / Unlock / GetLockHolder
- **KV 存储接口（节点端点信息存储用）：** SetValue / GetValue

三种实现：

| 实现 | URI 格式 | 适用场景 |
|---|---|---|
| CoordinationMemoryBackend | `memory://` | 单进程测试 |
| CoordinationFileBackend | `file:///path/to/dir` | 单机开发/测试 |
| CoordinationRedisBackend | `redis://[auth_token@]host:port/?db=<index>[&params]` | 生产环境 |

Redis DB 只能通过 query 参数 `db` 指定，未配置时使用 DB 0；URI path（例如 `/1`）不会选择 DB。`db > 0` 要求 Redis 服务端支持 `SELECT`，因此不适用于 Redis Cluster。

### 3.2 LeaderElector

LeaderElector 是选主状态机的核心实现，负责竞选、续约、降级和状态转换。

#### 3.2.1 角色状态机

```mermaid
graph TD
    FOLLOWER -->|持锁，开始恢复| PROMOTING
    PROMOTING -->|恢复返回，本轮租约仍有效| LEADER
    PROMOTING -->|失锁或停止，等待恢复返回| DEMOTING
    LEADER -->|失锁、主动降级或停止| DEMOTING
    DEMOTING -->|清理回调返回| FOLLOWER
```

| 状态 | 含义 | 是否参与竞选 | 业务门禁 |
|---|---|---|---|
| `FOLLOWER` | 尚未开始恢复，或已完成清理 | 未持锁、未停止、未在释放锁且冷却期结束时参与 | 关闭 |
| `PROMOTING` | 执行 OnBecomeLeader 回调 | 否；本轮有效时继续续约 | 仅恢复成功路径通过租约校验后开放 |
| `LEADER` | 恢复回调返回后的主节点角色 | 否；继续续约 | 取决于恢复成功路径是否开放；失锁时立即关闭 |
| `DEMOTING` | 执行 OnNoLongerLeader 回调 | 否 | 关闭 |

角色、是否持锁、业务是否可服务有不同含义。`IsLeader()` 查询本地是否持锁；`GetLeaderNodeID()` 返回当前发现的锁持有者。恢复期间发现自身为锁持有者，不代表业务门禁已经开放。

#### 3.2.2 线程模型与状态收敛

LeaderElector 使用 3 个线程：

| 线程 | 职责 | 周期 |
|---|---|---|
| LeaderLock | 仅在干净的 FOLLOWER 阶段竞选；持锁时续约 | `loop_interval_ms` |
| LeaseCheck | 独立检查本地租约，避免协调请求阻塞时继续服务 | `loop_interval_ms` |
| StateTransition | 根据当前锁状态串行执行恢复及清理，无历史任务队列 | 条件变量唤醒 |

锁变化只更新当前事实并通知处理线程，不逐次排入 promote/demote 任务。工作线程开始恢复时记录本地持锁轮次 `lock_epoch_`；每次获得或撤销租约都会推进轮次，本地资格已撤销时的释放收尾也会推进轮次。恢复完成只能提交到同一轮有效租约，失锁事实不会因之后的通知被合并而消失。轮次仅用于本进程的生命周期与请求结果校验，不是存储层 fencing token。

持锁与角色不一致时处理线程继续收敛：FOLLOWER 持锁则开始恢复，LEADER 失锁则开始清理。恢复过程中失锁会先等待正在执行的回调返回，再直接执行清理，不经过可服务的 LEADER 状态。恢复尚未开始就失锁，无需执行恢复或清理。由此避免锁抖动造成任务积压以及遗漏必要的升主。

#### 3.2.3 失锁与业务门禁

确认失锁的条件为续约返回 `EC_NOENT` / `EC_MISMATCH`，或本地租约到期（保留提前一个循环间隔的检查余量）。普通续约错误在租约仍有效时只记录日志。

失锁处理在同一把状态互斥锁下撤销本地持锁状态、推进轮次，并通过 `SetLeadershipLostHandler` 同步关闭 Meta/Admin 业务入口。该快速回调只能关闭门禁，不得阻塞或重入 LeaderElector；请求排空、后台线程停止与清理留在 StateTransition 线程中执行。

恢复成功路径通过 `RunIfCurrentPromotionValid` 检查恢复轮次、本地租约及停止标记，再开放业务门禁。检查与开放入口使用失锁处理的同一把互斥锁，避免旧恢复在关闭入口后重新开放入口。此接口中的回调同样不得阻塞或重入。

Optimizer 的配置与订阅接口同时检查 `LEADER` 和 `IsStableState()`。本地失锁后，即使角色尚未进入 DEMOTING，也会拒绝新请求。恢复时启用订阅同样放在 `RunIfCurrentPromotionValid` 中；关闭已有订阅需要遍历并清理流，留在 `OnNoLongerLeader` 中执行。

失锁后的 PROMOTING、待清理的 LEADER 和 DEMOTING 都不参与竞选。只有清理回调返回、进入 FOLLOWER 后才允许再次竞选，并继续遵守现有 `forbid_campaign_time` 冷却配置。新一轮持锁重新执行恢复。

暂停竞选期间，LeaderLock 仍查询锁持有者并刷新发现信息，使旧节点能够返回其他节点的新主端点。只读查询不改变本地持锁状态、轮次或业务门禁；发起查询时若没有竞选资格，即使清理或主动释放在查询途中结束，也只能等下一轮查询后再尝试获得租约。Stop 后停止刷新，并丢弃在途查询结果。

释放收尾在同一个状态锁临界区内推进轮次并清理 self 发现缓存，与查询结果的检查和发布串行：旧查询先发布时，释放收尾随后清理；释放收尾先完成时，旧查询因轮次不符被丢弃。已发现的其他主节点信息保留。Redis Unlock 仍在状态锁外执行。

协调请求在发送前记录轮次，返回后重新校验。响应提交时必须在取得状态互斥锁之后读取当前时间，避免等待互斥锁期间租约已经过期，却按等待前的时间提交成功。迟到的抢锁结果或续约成功不能恢复已撤销的轮次，必要时按持有者校验释放锁。协调 I/O 不持有状态互斥锁，避免阻塞租约检查；主动释放锁期间也禁止新竞选。停止时先撤销业务资格，再停止选主/租约线程，处理线程完成已开始的恢复及必要清理后退出。

晋升返回失败或抛出异常时，选主器撤销本轮资格，释放仍持有的锁并串行清理。清理完成且退避结束后可重新竞选。业务入口仅在恢复成功且本轮租约仍有效时开放。复制模式的旧主转入 NeedsRecovery，不因退避结束便重新取得服务资格。

#### 3.2.4 节点端点信息

每个节点启动时将自身连接信息（node_id、host、各服务端口）写入 CoordinationBackend 的 KV 存储。任意节点获取到 leader_node_id 后，即可查询到 Leader 的完整连接方式，用于 Leader 发现。

#### 3.2.5 并发约束与锁顺序

竞选和续约由单个 LeaderLock 线程执行，恢复和清理由单个 StateTransition 线程串行执行。所有回调在 Start 前注册。

`transition_mutex_` 保护角色变更、轮次和释放标记，并将业务门禁开放、失锁处理、发现结果发布和释放收尾串行化。同时访问锁持有者字符串时，按 `transition_mutex_` → `current_lock_holder_mutex_` 的顺序获取，不反向获取。

两个快速门禁回调持有非递归的 `transition_mutex_`。回调中调用 `IsStableState()`、`WaitForStableState()`、`Demote()`、`Stop()` 或 `RunIfCurrentPromotionValid()` 会再次获取同一把锁，即使调用的是查询接口也会自锁。

#### 3.2.6 元数据复制模式的租约和 Ready

复制模式在 Redis 或 [Nacos](nacos.md#元数据主备复制) 上按复制组竞争同一租约，但主权与业务就绪分开：取得 epoch lease 先进入 PROMOTING，完成热接管并条件激活 Ready 后才开放请求。`SetCampaignEligibility` 在发起抢锁和接纳返回结果时复核 Server 的纯本地资格；predicate 不做 I/O、不重入选主器，也不否定已经持有租约的续租。

`EnableBootTimeLeaseClock` 使复制租约以 `CLOCK_BOOTTIME` 计算本地保守期限，计入系统暂停并避开墙钟调整。迟到的 Acquire/续租不能延长已经失效的主权；同进程丢失 Acquire 回复时，按原 epoch 续租后重新建立本地期限。`GetLeaseExpirationTime` 仍向 Admin 返回墙钟投影供展示，安全检查使用统一的 `GetLeaseClockTimeUs`。

`ServingEpoch` 不取得 `transition_mutex_`：它读取原子版本号、Ready epoch、当前 lease epoch、角色和本地期限，代次变化或角色切换中返回零。同一代次正常续租只延长截止时间，避免误拒绝并发请求。Meta/Admin 请求准入和完成时均检查同一 epoch；失主后的迟到响应改为 SERVER_NOT_LEADER。后台会话、回收、GC 和迁移回调同样检查 epoch。这个守卫不能撤回已发到底层的 I/O，也不替代存储对象身份和条件删除契约。

Redis 的 `PublishEpochReady` 原子校验 live lease 的持锁进程与 epoch，再发布本轮 history/baseline；重复同内容可对账重试，冲突内容拒绝。`GetEpochReady` 同时校验 Ready 所属 lease，并在同一脚本中返回真实 PTTL。来源监控用“请求发出前的 boot 时间 + PTTL - 余量”缓存授权，批次只读本地缓存；普通业务请求也不访问 Redis。

`ClaimEpochBootstrap` 原子建立无 TTL 的首次空基线来源标记，避免旧节点重启后从空数据抢主。只有该标记匹配的首次来源可以初始化空接收基线；热晋升的新历史不能让未恢复节点跳过非空基线恢复。

## 4. Server 集成

### 4.1 初始化流程

Server 启动时通过 `CreateLeaderElector()` 完成 HA 初始化：

```
Server::Init()
  └─ CreateLeaderElector()
       ├─ 1. 解析 coordination_uri
       ├─ 2. 确定 host（advertised_host > NetUtil::GetLocalIp()）
       ├─ 3. 生成 node_id（配置前缀或 host:admin_http_port，追加一次随机后缀）
       ├─ 4. 创建 CoordinationBackend 并 Init
       ├─ 5. 创建 LeaderElector
       ├─ 6. 注册回调: OnBecomeLeader / OnNoLongerLeader / 快速关闭业务门禁
       └─ 7. WriteNodeInfo 将本节点端点信息写入 CoordinationBackend
```

所有后端共用同一条身份生成路径。一个选主器在续约、退主和再次竞选时沿用同一 ID，重启后生成新 ID。锁持有者、节点注册与发现响应都使用完整 ID。需要稳定标签时可配置 `kvcm.service.custom_info`。

**Redis 升级注意事项**

- 旧版显式指定的 `node_id` 是固定值。依赖精确匹配该值的监控、脚本和客户端应改用发现接口返回的完整 ID。Redis 锁键、续约比较和端点 JSON 格式不变，新旧节点可以按锁值互相发现。旧版节点之间仍须使用不同的固定 ID。
- Redis 中的 `_TAIR_KVCM_NODE_INFO_<完整 ID>` 记录没有 TTL。显式指定前缀后每次重启也会留下记录，旧记录不会参与竞选。按当前锁值查找地址，不要用记录数推算存活数。清理前确认对应进程已经永久退出，保留所有运行中副本（包括备节点）的记录。
- 身份兼容不代表旧版能识别 Registry 初始化标记。升级前备份 Registry，避免旧版继续写入或重新补齐已删除的配置。

### 4.2 角色变更回调

以下首先描述未启用元数据复制的默认共享存储模式。

**OnBecomeLeader（晋升为 Leader）：**

1. 一次读取完整 Registry，校验存储、账号、实例组、实例索引和详情。损坏、必要引用缺失或写入隔离失败时拒绝晋升。
2. 根据 Registry 状态执行[首次初始化或中断续做](../configuration.md#registry-首次初始化与升级)。已完成的 Registry 不再读取启动文件。
3. CacheManager 数据恢复（重建缓存索引）
4. 恢复 CacheReclaimer（缓存回收线程）
5. 通过 RunIfCurrentPromotionValid 校验持锁轮次与租约后，启用业务请求

**OnNoLongerLeader（降级为 Follower）：**

1. 暂停 CacheReclaimer
2. 禁用数据面请求
3. 等待所有进行中的数据面请求完成（优雅关闭）
4. CacheManager 清理
5. Registry 清理

失锁时业务入口已经由快速回调关闭；OnNoLongerLeader 再次关闭入口并等待已有请求结束。`ServiceImplBase` 在需要主资格的请求完成时取得请求状态锁的 shared lock，递减计数并在归零时通知；排空等待取得同一把锁的 unique lock，保证谓词检查与进入等待之间不会丢失最后一次完成通知。

恢复与清理串行执行，清理回调返回后才恢复本节点竞选。Server::Stop 在服务与管理组件销毁之前停止 LeaderElector，等待生命周期回调完成。

优雅退出也会完成降级清理，将尚未完成的写会话按失败处理。模拟进程崩溃后孤立 WRITING 的集成测试使用 SIGKILL，并在崩溃前确认所需元数据已持久化；SIGTERM 用例单独验证退出前完成未完成写入的清理。

### 4.2.1 元数据复制模式：健康热备接管

Server 预加载配置并核对新空目录或合法热内存，冷节点不会先持锁扫描旧 RocksDB。B 的 Local 健康且来源、Instance 清单和必要配置齐全时具有竞选资格；磁盘失败、D 落后或没有备份对象不单独取消资格。

```mermaid
flowchart LR
    lease["取得新 epoch lease"] --> freeze["冻结旧接收 / 转交热 Local"]
    freeze --> attach["装配原生业务组件 / 新历史"]
    attach --> ready["Redis 条件激活 Ready"]
    ready --> serve["本地开放请求与本轮后台任务"]
```

接管时直接复用备机的内存索引，不重新 Open、扫描 Key 或等待 fsync，不等待新备机连接。Ready 网络发布在选主状态锁外进行；`RunIfCurrentPromotionValid` 只提交本地短门禁变更。ServingEpoch 要等晋升回调成功且角色切到 LEADER 后才非零。

失主快回调关闭门禁、撤销发送和接收，慢回调排空请求并停止主任务。后台启动与停止串行，避免失主收尾后重新启动旧任务。复制模式保留 Local，不执行普通 DoCleanup 的会话失败回调；旧 write_session 允许失效。原显式 Sync 与物理释放条件保持。

曾服务的旧 A 退出或重启后保持待恢复门禁，不恢复旧主权，也不把旧分支写进当前 B。B 的非空新历史不能在冷节点上直接建空副本；旧主或新节点在锁外恢复合法基线、追赶连续增量后重新成为热备；同 PID 旧主先停止并清理原业务组件，不复活旧主权。切换期间由调用方刷新主地址并按接口语义重试。服务端不会自动重放在途请求。

未服务候选若已经完整接入热内存，可保留 Local 重试；每轮新租约下先重新核验配置与最后激活历史。`GetLastEpochReady` 只读持久保留的激活记录，可以发现已经退出的中间主，不能用于主发现或授权。确认存在其他主的激活分支、部分接入或曾经服务时，不按未服务候选重试。

测试目标和运行方式见 [元数据复制验证入口](metadata_replication.md#7-验证入口)。

### 4.3 有界并行恢复

逐 Instance 恢复和单个 async Redis backend 的 consumer 建连分别使用有界 worker，默认并发度均为 8。
每次调用拥有独立 worker，调用线程也参与工作；父任务不会占用同一个线程池等待子任务。
元数据、Registry 等普通 `RedisClient` 共用进程级握手预算，默认 64，包含首次建连、读池懒建及重连。
协调 RedisClient 使用独立的固定 4 个握手许可，批量恢复不会占用协调预算。
两类预算只限制同时进行的握手，不限制已建立连接数、consumer 数或普通 Redis 命令的并发。
主动健康探测使用独立 hiredis 连接，不占用任一握手预算。

恢复步骤及约束：

1. 串行收集 Registry 的 Instance ID 快照，再有界分发。每个任务创建独立 `RequestContext`，在
   `metrics_lifecycle` 共享锁内重新确认实例仍存在，只创建 Searcher/Indexer，不重新注册快照实例。
   因此后台重试与 Admin 删除并发时，旧快照不会复活已删除的 Instance。
2. QueryExecutor 和指标等 Manager 配置在生产启动阶段完成；IndexerManager 的生命周期栅栏使配置与创建、清理互斥，
   QueryExecutor 配置还要求索引表为空。两个 Manager 均以同 ID 锁协调创建、提取和归还；
   慢 `Init/Open` 在全局 map 锁外执行，成功后才发布，不同 Instance 可并行初始化。
   Searcher 构造抛异常时保留已初始化的 Indexer；重试遇到 `EC_EXIST` 后，仅在 Registry 注册对象及所有权、
   配置、有效 histogram boundaries 均一致且后端仍可用时复用，补建 Searcher，不重复初始化或建连。
   Registry 晋升时一次恢复所有注册对象。仅运行时资源初始化可单独重试，清理后恢复或重新注册会创建新对象。
3. backend 内部各任务创建独立 RedisClient，预先分配结果槽位。有界执行器捕获任务和线程准备阶段异常，
   始终 join 已启动 worker；`Open` 本地异常边界还覆盖读池、队列和 consumer 创建。
   任一建连任务返回失败或抛异常，其他 worker 观察到
   失败标记后停止领取任务；已通过检查的 worker 仍可能启动任务。等待全部已启动任务结束后清理成功连接并返回 `EC_ERROR`。
   consumer 只在所有连接和队列就绪后启动；启动线程部分失败也会
   停止、join 并回收已启动的 consumer。每个队列仍独占原连接，FIFO、Sync barrier 和 Instance 隔离不变。
4. 进程级握手许可按该客户端的 `timeout_ms` 有界等待，超时沿原重试路径处理；许可不覆盖重试退避或普通命令。
   TCP 建连及握手命令使用原 `timeout_ms`，握手成功后恢复原有普通命令 I/O 超时设置，避免改变稳态大 pipeline
   的超时契约。排队、TCP 和各握手 I/O 分别计时，`timeout_ms` 不是整次恢复的端到端 deadline。
   当前 hiredis 的同步 DNS 解析不受此超时限制，解析时仍占用各自预算的许可。
5. `DoRecoverOnce` 等待所有已启动 Instance worker 返回；每个任务独立捕获异常、记录失败并继续其他实例。
   这些边界处理可传播到调用者的异常；底层既有 `noexcept` 函数内的终止行为不在此保证范围内。保留既有语义：
   首轮部分失败时，`DoRecover` 启动后台重试并返回 `EC_OK`，已成功实例可按 Server 原流程提供服务。
   不等待全量异步回填，不新增按 Instance 开门的协议。Cleanup 前由 Server 关闭并排空业务请求；
   CacheManager 停止并 join 恢复重试，再通过 `recover_run_mutex_` 等待整轮 worker 结束，随后调用 Manager Cleanup。
   SearcherManager Cleanup 仍以上层已完成排空为前提；IndexerManager 另有内部生命周期栅栏。
   Admin `RemoveInstance` 等待持有者、超时归还 retiring Searcher 及响应序列化都在请求计数内，
   Server 等请求完成才清理；删除 pending 状态阻止同 ID 重新注册。

Instance 完成日志包含 `completed/total` 与 elapsed 时间，便于区分同步恢复进度和后台回填。
恢复 worker 全部返回后，Server 仍通过 `RunIfCurrentPromotionValid` 校验本轮租约；恢复期间失锁不会让旧任务
重新打开门禁。续租由独立 LeaderLock 线程执行，恢复耗时超过 lease 时长本身不代表失租。

以 74 个 Instance、每个 32 条 consumer 连接、完整握手 162 ms 为例，原串行 consumer 建连约 384 秒。
8 个 Instance × 每个 8 路建连时，理想 consumer 建连等待约为 `ceil(74/8) × ceil(32/8) × 162ms = 6.48s`。
该值不包含 Registry、读池首连接、metadata 命令、调度和 Redis 负载，不能作为整体恢复 SLA。
配置见 [并行恢复与 Redis 建连](../configuration.md#leader-并行恢复与-redis-建连)。

## 5. Leader 发现

### 5.1 MetaService - GetClusterInfo

```protobuf
message GetClusterInfoResponse {
    CommonResponseHeader header = 1;
    string self_node_id = 2;       // 处理该请求的节点 ID
    string leader_node_id = 3;     // 当前 Leader 节点 ID
    NodeEndpoint leader_endpoint = 4; // Leader 的完整连接信息
}
```

- 任意节点均可处理。
- 适用于推理引擎等数据面客户端发现 Leader。

### 5.2 AdminService - GetManagerClusterInfo

```protobuf
message GetManagerClusterInfoResponse {
    CommonResponseHeader header = 1;
    int64 info_updated_time = 2;            // 信息更新时间
    int64 self_leader_expiration_time = 3;  // 自身租约过期时间（仅 Leader 有效）
    string self_node_id = 4;
    string leader_node_id = 5;
    NodeEndpoint leader_endpoint = 6;       // Leader 的完整连接信息
}
```

- 任意节点均可处理。
- 额外提供租约过期时间等运维信息。

### 5.3 NodeEndpoint 消息

```protobuf
message NodeEndpoint {
    string node_id = 1;
    string host = 2;
    int32 meta_rpc_port = 3;
    int32 meta_http_port = 4;
    int32 admin_rpc_port = 5;
    int32 admin_http_port = 6;
}
```

### 5.4 客户端 Leader 发现流程

```
1. 客户端持有任意节点的地址
2. 向任意节点发送 GetClusterInfo 请求
3. 从响应中获取 leader_endpoint
4. 使用 leader_endpoint 中的地址和端口直连 Leader
5. 若 Leader 变更（数据面请求被拒绝），重新执行步骤 2
```

客户端无需预先知道哪个节点是 Leader，可自主完成 Leader 发现和连接切换。

## 6. 配置参数

### 6.1 HA 相关配置

| 配置键 | 默认值 | 说明 |
|---|---|---|
| `kvcm.coordination.uri` | 空（单节点模式） | 协调后端 URI。为空时使用内存后端（单节点）。旧配置名 `kvcm.distributed_lock.uri` 向后兼容。 |
| `kvcm.leader_elector.node_id` | 自动生成 | 节点名前缀，默认取 host:admin_http_port。每次启动都追加下划线和 16 位随机串。 |
| `kvcm.leader_elector.lease_ms` | Nacos 10000，其他 30000 | 租约时间（毫秒）。Nacos 最小 6000，检查周期不超过租期的十分之一。 |
| `kvcm.leader_elector.loop_interval_ms` | 100 | 选主循环间隔。建议 < lease_ms / 10。 |
| `kvcm.service.advertised_host` | 空（自动检测） | 对外广告的主机地址。为空时使用 NetUtil::GetLocalIp()。 |

### 6.2 部署模式配置建议

**单节点（默认）：**

```
# 不配置 coordination.uri，使用内存后端
kvcm.leader_elector.lease_ms=600000
kvcm.leader_elector.loop_interval_ms=10000
```

**多节点 HA（文件锁，开发/测试）：**

```
kvcm.coordination.uri=file:///shared/lock/dir
kvcm.leader_elector.lease_ms=10000
kvcm.leader_elector.loop_interval_ms=100
```

**多节点 HA（Redis，生产）：**

```
kvcm.coordination.uri=redis://your_auth_token@redis-host:6379/?db=2&timeout_ms=5000&retry_count=3&cluster_name=kvcm_app_0
kvcm.leader_elector.lease_ms=10000
kvcm.leader_elector.loop_interval_ms=100
kvcm.service.advertised_host=10.0.0.1
```

Redis选主key通过`cluster_name`区分：`kvcm_<cluster_name>_lock:`/`kvcm_<cluster_name>_kv:`。

## 7. 故障场景分析

### 7.1 Leader 进程崩溃

1. Leader 停止续约，租约在 `lease_ms` 后过期。
2. Follower 的 LeaderLock 线程检测到锁未被持有，`TryLock` 成功。
3. 新 Leader 执行 OnBecomeLeader 回调，恢复数据后开始服务。
4. Redis 的剩余锁过期时间取决于上次续约。Nacos 备节点需连续观察同一版本至少 1.1 倍租期。重新竞选、恢复与重试也会影响切换耗时。

### 7.2 Leader 主动降级（Demote）

1. 调用 `LeaderDemote` 接口，立即撤销业务资格、通知状态处理线程并释放分布式锁。
2. StateTransition 线程执行 OnNoLongerLeader 回调（优雅清理）。
3. 可选配置 `forbid_campaign_time_ms` 防止原 Leader 立即重新竞选。
4. Follower 竞选成功后成为新 Leader。

### 7.3 协调后端（Redis）短暂不可用

1. Leader 续约失败，但锁可能尚未过期。
2. 若续约持续失败直到租约过期，Leader 自动降级。
3. Redis 恢复后，Follower 尝试竞选。
4. **建议**：`lease_ms` 应大于协调后端的预期最大不可用时间，避免不必要的主备切换。

### 7.4 网络分区

选主依赖单一协调后端提供锁的原子性和 TTL：

- 能连接到协调后端的节点可以正常竞选和续约。
- 不能连接的节点无法续约，自动降级。
- 协调后端正常履行锁约定时，同一时刻最多只有一个节点持有有效锁。

本地失锁会关闭新请求入口，已有请求仍按优雅降级约定排空。本地轮次不提供存储层 fencing，不能据此保证旧主的所有已接受操作与新主操作绝无重叠。

### 7.5 状态收敛测试覆盖

| 场景 | 验证的约束 | 用例位置 |
|---|---|---|
| 恢复开始前反复得锁、失锁 | 不积压历史回调；最终持锁后只恢复一次 | `config/test/leader_elector_reconcile_test.cc` |
| 恢复期间失锁、门禁发布与失锁并发 | 旧恢复不能重新开放门禁；清理返回后才允许竞选 | 同上 |
| 恢复、清理、主动释放或冷却期间发现新主 | 继续刷新持有者，锁消失后清空发现；查询不提升资格，不采用释放前读到的自持锁旧结果 | 同上 |
| 释放收尾与发现结果发布交错 | 旧 self 结果在释放后不能回填发现 ID 或自身端点；释放收尾保留已发现的其他主节点 | 同上 |
| 抢锁、查询锁持有者或续约响应迟到 | 轮次或租约已失效时拒绝结果；不删除其他节点的锁 | 同上 |
| 响应等待状态锁跨过租约期限 | 取得状态锁后重新读取时间，拒绝过期结果 | 同上 |
| 恢复开始前、发布门禁前、恢复返回时租约到期 | 尚未开始恢复时无需清理；已开始恢复时必须清理 | 同上 |
| 主动释放锁阻塞或失败、冷却期先于清理结束 | 释放期间不竞选；清理完后可重新恢复自持锁 | 同上 |
| 抢锁、恢复或清理期间停止 | 迟到结果不生效；已开始的生命周期回调完成后停止返回 | 同上 |
| 恢复/清理异常、租约内普通续约错误 | 晋升异常时释放并清理，保留租约内普通续约容错行为 | 同上 |
| 最后一个请求完成与排空等待并发 | 不丢完成通知；两类服务请求排空前不重新竞选 | `service/test/service_impl_base_test.cc` |
| 本地失锁、角色仍为 LEADER 且尚未关闭订阅 | Optimizer 配置与订阅 gRPC 接口拒绝新请求 | `service/test/optimizer_event_service_grpc_test.cc` |
| 优雅退出与进程崩溃后的未完成写入 | SIGTERM 等待写会话清理；SIGKILL 后孤立 WRITING 可由 GC/Reclaimer 回收 | `integration_test/cache_garbage_collector/cache_garbage_collector_test.py`、`integration_test/reclaimer/reclaiming_test.py` |
| 单节点主动降级后重新服务、双节点竞争与切主 | 通过 HTTP/gRPC 验证门禁和选主的装配行为 | `integration_test/admin_service/admin_interface_cases.py` |
| 真实 Redis 锁 key 在恢复期间被外部删除 | 真实续约返回 `EC_NOENT`；恢复和清理期间各 100 次锁循环均刷新发现但不抢锁；清理阻塞时可解析其他节点的新主端点；清理后重新恢复为 LEADER 并发布门禁 | `integration_test/redis_coordination/leader_lock_deletion_test_driver.cc`，由下述 Python 集成目标启动 |
| 外部连续删除真实 Redis 锁 key | 至少 10 次实际删除；停止注入后重新获锁、恢复 Meta/Admin 入口，并持续跨过 3 次后续续约 | `integration_test/redis_coordination/redis_leader_recovery_test.py` |
| Redis 连接反复中断、主节点网络隔离 | 单节点能重新恢复；双节点只有新主提供业务，旧主恢复连接后不重复升主 | `integration_test/redis_coordination/redis_leader_recovery_test.py` |
| Redis 已续约成功但响应丢失或迟到 | 客户端重连并重试同一命令；过期轮次不复活，补偿释放不删除新主的锁 | 同上 |
| Redis 停止后以空状态重启 | 本地租约到期关闭门禁；Lua 缓存丢失后自动重载，重新恢复两类业务入口 | 同上 |

单元测试使用受控后端精确安排状态转换的并发时序；Redis 集成测试复用 `RedisServer` 启动独立 Valkey/Redis，通过 TCP 代理关闭连接、丢弃或暂缓真实续约响应，并实际停止和重新启动 Redis 进程。选主故障测试使用本地注册表。额外的 Redis 注册表测试验证详情缺失、账号损坏、释放重选、修复后恢复及单存储不可用时的管理与接管。每个测试实例独立分配 Redis 端口及工作目录，CI 显式选择带 `manual` / `redis` 标签的 C++ 和集成测试。回调永久不返回仍遵循现有等待策略。

外部删锁用例使用独立 Redis 连接执行 `DEL`，验证锁 key 消失后的选主行为，不依赖容量驱逐的随机性。恢复窗口用例由 Python 启动同一私有 Redis 和 C++ 测试驱动，以条件变量控制恢复、清理回调；选主器仍使用真实 `CoordinationRedisBackend` 和 Lua 脚本，并额外验证后端在此时可以立即被其他持有者取得。进程级反复删锁用例不阻塞恢复，而是在停止注入后检查真实服务入口。两者均不增加生产代码测试钩子，不覆盖 Redis 内存策略或 OOM 行为。

## 8. 模块目录结构

```
kv_cache_manager/
├── config/
│   ├── coordination_backend.h            # 协调后端抽象接口
│   ├── coordination_memory_backend.h/cc  # 内存实现
│   ├── coordination_file_backend.h/cc    # 文件锁实现
│   ├── coordination_redis_backend.h/cc   # Redis 实现
│   ├── coordination_backend_factory.h/cc # 工厂类
│   ├── leader_elector.h/cc              # 选主核心逻辑
│   └── node_endpoint_info.h             # 节点端点信息
├── common/
│   └── net_util.h/cc                    # 网络工具（GetLocalIp）
└── service/
    ├── server.cc                        # Server 集成层
    ├── meta_service_impl.cc             # GetClusterInfo 实现
    └── admin_service_impl.cc            # GetManagerClusterInfo 实现
```

## 9. 待完善功能

- **获取所有节点的能力**：当前只能通过 Leader 发现接口获取 Leader 信息，尚不支持列出所有存活节点。后续需要支持获取全部节点列表，用于运维监控和管理场景。
- **节点信息的过期清理机制**：节点端点信息写入 CoordinationBackend 后无 TTL，节点下线后其信息会残留。后续需要引入过期或心跳机制，自动清理已下线节点的信息。
