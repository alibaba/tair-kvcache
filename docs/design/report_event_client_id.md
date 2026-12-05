# ReportEvent 按 client_id 隔离 v6d 重启前的缓存元数据

v6d 重启会丢失内存 KVCache。同一地址快速上线时，KVCM 可能把旧进程的位置继续作为命中返回，调用方实际读取时才发现缓存已丢失。首版为每次 v6d 启动分配一个 `client_id`。新进程注册接管后，查询立即跳过旧进程的位置，后台再回收那些元数据。

## 1. 改动范围与运行约束

进程身份隔离限于 v6d 的 `ST_EVENT_REPORT_L2` 上报，以及启用 ID 后涉及的查询、元数据写入和回收。适用场景是 v6d 上报进程和被上报的 `mem` 缓存同生命周期，进程换代后由新进程上报它实际持有的数据。L1.5 和无 ID 的旧 L2 Reporter 沿用现有路径，包括注册、快照、下线及 URI 解析。协议层只扩展 `ReportEventRequest`，持久化沿用当前位置结构，新增内容是 URI 标签。运行时复用已有的 Reporter 生命周期锁、按 block 的读改写和 EventReport GC。

1. **同一 Reporter 单活。** 对同一个 `(instance_id, storage_type, host_ip_port)`，部署侧保证旧 v6d 进程停止上报后，新进程才开始上报。这里的地址是 `ReportEvent.host_ip_port`。v6d 可以用 subscriber 地址生成该值，因此单活约束适用于上报身份。
2. **错开 v6d 换代与 KVCM 恢复窗口。** 计划内发布和维护把同一 Reporter 的 v6d 换代与 KVCM 重启或 Leader 切换串行安排。换代窗口涵盖旧上报仍可能送达的期间。KVCM 恢复活跃身份时，首条可建立身份的合法事件应来自当前 v6d。故障导致窗口重叠，且旧事件被送达恢复后的 Leader 时，活跃身份可能被误判。这一时序超出首版验收范围。

`client_id` 只做等值比较。KVCM 在当前 EventReport Backend 生命周期内识别已被取代的 ID。对此前从未被该 Backend 受理的 ID，首版以合法 REGISTER 作为接管依据。因此，旧进程未获受理的首次 REGISTER 若晚于新进程的注册生效，也超出首版乱序验收范围。

## 2. 上报协议和 URI

- `ReportEventRequest` 增加 `string client_id = 6`，省略字段与空字符串等价。有事件的请求携带非空 ID 时，在 `CacheManager::ValidateReportEventRequest` 校验 storage type 为 `ST_EVENT_REPORT_L2`，ID 为 36 字符小写 UUID v4 文本，包括格式、版本和 variant。非法值返回 `INVALID_ARGUMENT`。空事件请求沿用原有 no-op 行为。
- v6d 在实际运行上报的进程启动时生成一次随机 UUID v4。REGISTER、HEARTBEAT、ADD、DELETE、HOST_DOWN 及启用时的 SNAPSHOT 携带相同 ID。补注册、重试、连接重建及 KVCM Leader 切换沿用该值。Vineyard 的改动落在通用 `report_event()` 和单独组包的 `report_node_register()`。
- HTTP 的 `ReportEventJsonParser` 接收 `client_id` 和 `clientId`。gRPC 使用新增的 proto 字段，Python HTTP client 透传该字段，Java 客户端使用重新生成的 proto。实现时同步上报行为和接口说明。 [Proto 修改指南](../develop/proto_modification_guide.md) · [ReportEvent 行为](../api/report_event.md) · [MetaService 接口](../api/meta_service.md)
- KVCM 将 UUID 的 16 字节用无 padding 的 Base64url 无损编码为 22 个字符，存入带 ID 的 L2 LocationSpec 的 URI 参数 `c`。内存中的活跃标签和查询视图用定长值，逐位置查询时直接比较字节。带 ID 路径由 KVCM 写入标签，收到调用方自带的 `c` 则按非法 URI 处理。无 ID 路径沿用原有 URI 校验。
- 带 ID 的 ADD 和 SNAPSHOT 一次构造包含 `c` 和 `s_v` 的最终 URI，预留整条 URI 的容量。常规 URI 和兼容解析分支都在 EventReport 路径内处理。

**`client_id` 存在 spec URI 的参数 `c` 里。** A 和 B 各自上报 `client_id`，KVCM 保存元数据时写入对应的 `c` 标签。`location_id` 继续由存储类型、介质和上报地址组成，格式为 `kvs#<storage_type>#<medium>#<host_ip_port>`。这三项相同，换代前后就使用同一个位置键。

`GetHostCacheState` 按原 Reporter 地址规则汇总。`GetCacheLocationsByBackend` 的 V6D 策略从 spec URI 中提取实际 peer 地址。

| 表示 | 每条 URI 新增的字符串字节 |
| --- | ---: |
| `&client_id=<36 字符 UUID>` | 47 |
| `&c=<22 字符编码>` | 25 |

每个 spec 各存一份标签。以 1,000 万条有标签的 URI 为例，字符串内容增加约 250 MB，比完整文本形式少约 220 MB。用实际 spec 数和 URI 长度分布复测，按分配器的分配档位统计字符串容量变化，再计入 Reporter 状态增量。核对标签每条增加 25 字节，持有容量来自最终 URI 的分配，查询时读取活跃标签无需额外堆分配。写入和查询性能用现有基准做同负载对照。 [ReportEvent 性能基准](report_event_performance.md)

## 3. Reporter 接管与事件准入

L2 Reporter 的当前 ID 和已被取代的 ID 集合保存在 `EventReportBackend` 的 Reporter 生命周期状态中。ID 已确定后，HOST_DOWN 或超时清理仍保留该身份，节点存活按原有规则处理。

首版以 Backend 生命周期作为保留边界，确保在此期间能识别所有已知旧 ID 的迟到注册。每个被取代的非空 ID 只记录一次，随 Backend 销毁释放。同 ID 的心跳、写入和重注册沿用已有身份。总开销取决于该 Backend 管理的所有 Reporter 实际淘汰了多少个 ID。

单个 Reporter 淘汰 100 个 ID 时，22 字节的短 ID 合计约 2.2 KB。若包含容器和分配开销，按每条 100 字节粗估约为 10 KB。实际占用取决于容器和分配器。

| 当前状态 | 请求 ID 和事件 | 处理 |
| --- | --- | --- |
| 尚未建立身份 | 空 ID | 沿用原有路径，包括 HOST_DOWN 的处理 |
| 尚未建立身份 | 非空 ID | 按现有规则可建立节点状态的合法事件会记录该 ID。HOST_DOWN 返回 OK 并跳过 |
| 无 ID 模式 | 空 ID | 沿用原有存活、增量、快照和下线规则 |
| 带 ID 模式 | 等于当前 ID | 沿用当前进程的存活、增量、快照和下线规则，包括 tombstone 后的重注册 |
| 无 ID 或带 ID 模式 | 已被取代的非空 ID | 各类合法事件均返回 OK 并跳过，包括 REGISTER 和 HOST_DOWN |
| 无 ID 或带 ID 模式 | 此前未识别的非空 ID，有效 REGISTER | 接受新进程接管，适用于旧进程仍被认为在线或已经下线的情况 |
| 无 ID 或带 ID 模式 | 此前未识别的非空 ID，尚未通过 REGISTER 接管 | HEARTBEAT、ADD、DELETE、SNAPSHOT 返回 `NODE_NOT_REGISTERED`。HOST_DOWN 返回 OK 并跳过 |
| 带 ID 模式 | 空 ID，有效 REGISTER | 接受旧版 v6d 回滚。切回无 ID 模式后，后续空 ID 上报按原有规则生效 |
| 带 ID 模式 | 空 ID，尚未通过有效 REGISTER 切回 | 返回 OK 并跳过，保持当前身份 |

v6d 启动时先完成 REGISTER，再进入正常上报。KVCM 保持 `ReportEventProcessor` 的校验和逐项处理顺序。有效 REGISTER 才能切换已建立身份的 Reporter，排在它之前的 mutation 按当时的身份判定。

在现有临界区内先检查 ID，再刷新心跳、标记节点可用、合并 medium、创建 tombstone 或修改快照状态。通过准入的操作记录当时的 `node_generation_`，写入和快照提交复用原有代号检查。未准入的请求保持节点状态。

接管复用已有的生命周期写锁、`nodes_mutex_` 和 `state_mutex` 顺序。记录被取代的非空 ID 时，一并发布新身份并推进 `node_generation_`。在同一临界区按 REGISTER 初始化存活和 medium，释放旧的 committed 和 in-flight 快照 token，重置快照状态及 `last_commit_ms`，再唤醒等待者。新进程从 soft 模式开始。同 ID 重注册沿用原有快照处理。回落到无 ID 模式也执行身份切换。

因身份冲突而跳过的合法事件沿用 OK。一个请求内确认 ID 已被取代后，后续事件通过各自的参数校验即可跳过，省去重复的身份检查。空 ID 仍按当时的身份判定，允许请求中的有效 REGISTER 完成回滚。每个请求最多记录一条跳过汇总日志，`manager.report_event_skipped_event_count` 按事件类型和跳过原因累计。响应只在上报身份仍与当前身份一致时填充快照状态，避免旧请求带回新进程的 `committed_snapshot_version`。

例如，A 异常退出且未发 HOST_DOWN。B 用同地址发出 REGISTER，成功接管时 A 的位置即刻失效。后续处理 A 的旧 ADD、DELETE、HEARTBEAT、SNAPSHOT、HOST_DOWN 或 REGISTER 时，A 的 ID 已记录为被取代，均跳过状态修改。

## 4. 查询和元数据写入

`GetCacheLocation`、`GetCacheLocationsByBackend` 和 `GetHostCacheState` 复用现有 EventReport 可见性检查。对带 ID 的 L2 Reporter，将活跃 ID 加入现有 Reporter 状态和 GetHostCacheState 的请求级视图。Reporter 可用时，在选位置、合并 spec 或聚合 peer 之前，检查原始位置的每个 spec 是否都带着当前的 `c`，再应用 [已有的快照可见性规则](report_event_snapshot_uri_version.md)。缺失、非法、重复或混合身份的标签使该位置不可用。无 ID 的 Reporter 直接走原有可见性规则。

身份校验接到 MetaSearcher 的位置查询回调和 GetHostCacheState 的回调中。`GetCacheLocationLen` 通过同一个位置查询链路计数。`StartWriteCache` 的去重和最小副本数判定复用查询的身份检查，只有当前 ID 的位置可以计入副本。原始元数据查询 `GetCacheMeta` 仍读取索引记录。

soft 模式仅放宽同一 ID 内的快照版本匹配。B 接管以后获取 Reporter 状态的查询立即跳过 A 的位置，即使 A 的记录仍在 Redis 或内存中。已经读取 A 状态的在途查询可能仍带回旧候选，数据读取失败按 cache miss 处理。

带 ID 的 ADD、DELETE 和 SNAPSHOT 使用现有元数据写入入口，在对应 block 的读改写中执行下列规则。

| 事件 | 同一 block 和位置上的操作 |
| --- | --- |
| ADD | 位置的每个 spec 都有合法且匹配当前 ID 的标签时，按原有规则合并。其余情况用本次上报的 spec 替换该位置的整组记录，按新旧值更新用量 |
| DELETE | 只移除当前 ID 对应的 spec，旧 ID 和无标签位置留给 GC |
| SNAPSHOT | 替换的位置写入当前 ID，继续使用 `s_v` 对账和提交。同 ID 的判定与 ADD 相同 |

跨 ID 替换包括从旧无标签、混合标签或非法标签位置写入当前 ID。ADD 和 SNAPSHOT 都从本次上报构造新位置，重置 `create_time`。ADD 的单 spec 快路径和常规合并都按此规则使用本次上报的 checksum，省略时写为空。更新粒度是位置，同一 block 下的其他位置沿用原有处理。

## 5. 后台回收与 Recover

统一后台 GC 由 `CacheGarbageCollector` 周期扫描。对已注册且可用的带 ID L2 Reporter，`EventReportBackend::ProbeLocationsForMaintenance` 在判断快照 strict 状态前检查身份。即使当前进程一直处于 soft 模式，这项检查也能找出旧位置。

按身份整条删除需要满足两个条件。位置内所有 URI 及存在的标签均可解析，并且没有任何 spec 带当前 ID。合法的旧标签和无标签 spec 可以混在同一条待删记录中。如果混合位置里仍有当前 ID 的 spec，或标签异常导致无法确认归属，身份清理先保留这条位置，由后续上报刷新或下线清理。原有快照和下线回收规则照常运行。

身份清理使用独立的 `kStaleClientId` 原因。删除租约复核 Backend、Reporter 注册状态、扫描时的生命周期代号及活跃标签，适用于 soft 和 strict 两种状态。之后在 block 的 shard lock 内比较当前位置与扫描整值。扫描后 B 已经覆盖同一位置时，比较失败并跳过。删除范围仅限 KVCM 元数据。

新原因沿用 EventReport 扫描预算、异步执行器和 maintenance 条件删除，调度优先级与旧快照位置相同。在现有 GC 原因映射和结果统计中区分候选及删除结果。

### legacy 回收

关闭统一 EventReport GC 时，只有已建立身份的 Reporter 成功切换到新的非空 ID，才为旧身份提交 legacy 扫描。复用 `CleanupLocationsByPredicate()` 遍历该 Instance，按相同的身份删除条件筛出该 Reporter 的旧位置。在获取元数据锁之前等待生命周期共享租约，复核 Backend 可接收上报、Reporter 已注册、代号和活跃标签。整值确认后走原有的普通读改写。提交和执行沿用现有尽力回收语义。

KVCM 重启或切主后，首次恢复身份本身不触发 legacy 扫描。首条上报中的事件沿用原有处理，快照提交和下线事件仍可触发各自的 legacy 清理。已经隐藏但尚未回收的旧元数据可能暂时保留。

### KVCM 恢复身份与回填并发

KVCM 重启、Leader 切换或重建 EventReport Backend 后，通过当前 v6d 的首条合法上报恢复活跃 ID。恢复适用现有的 REGISTER、HEARTBEAT、ADD、DELETE 或 SNAPSHOT 懒初始化规则。同 ID 的历史位置可以继续参与查询，旧 ID 和无标签的位置继续隐藏。Reporter 尚未恢复时，查询沿用存活门槛，GC 沿用恢复宽限期。

统一 GC 在恢复期复用 [现有的 EventReport maintenance 路径](event_report_gc_during_recover.md)。待删位置尚未进入内存时，当前轮次跳过该位置。清理最后一个位置时登记整 key 删除标记，阻止 Recover 把 Redis 旧值回填。部分删除保留内存中的 key，后续回填使用 `PutIfAbsent`。新写入和删除的最终检查共用原有 shard lock。现有开关 `kvcm.cache_gc.event_report_cleanup_during_recover_enabled` 控制统一 GC 的恢复期候选准入。

回收范围以现有 maintenance 扫描视图为准。双后端模式扫描内存里的元数据，Redis 中尚未进入内存的旧位置需等它进入扫描视图再处理。单后端沿用该后端的扫描入口。

## 6. 兼容与发布

1. 先升级 KVCM 的所有可成为 Leader 的节点。旧 v6d 和 L1.5 Reporter 继续发送无 ID 的请求。
2. 再升级 v6d 并启用 `client_id`。同一个 Reporter 首次成功进入带 ID 模式时，旧的无标签位置立即从查询中隐藏，后续交给 GC。

同一 KVCM 集群可同时服务已升级和未升级的不同 Reporter。

- **v6d 回滚。** 部署侧按单活约束停止新版后，旧版通过有效空 ID REGISTER 切回无 ID 模式，后续上报正常生效。查询沿用旧版行为，尚未清理的历史记录可能再次成为命中候选。若升级前的空 ID REGISTER 迟到，KVCM 也可能把它当作回滚。这一乱序场景超出首版验收范围。
- **KVCM 回滚。** 回滚到本变更前的 KVCM 后，v6d 可继续携带 ID 上报，旧 KVCM 忽略该字段。旧版查询可能重新返回仍有残留的历史位置，旧版 ADD 也可能在同一位置留下带标签和无标签的 spec。再次升级 KVCM 后，身份检查会隐藏无标签或混合标签位置。受影响的缓存可通过后续上报恢复对应位置，重新上报前允许命中率暂时下降。

## 7. 验收与测试

| 场景 | 验收结果 |
| --- | --- |
| A 无 HOST_DOWN 强杀，B 在心跳超时前或清理宽限期内以同地址注册 | 接受 B，切换后的三个查询入口立即隐藏 A |
| A 主动下线或超时下线，后台清理未完成，B 同地址注册 | A 在 B 的 soft 模式下仍不可命中，旧清理无法影响 B |
| A 已被取代，旧 ADD、DELETE、HEARTBEAT、SNAPSHOT、HOST_DOWN 或重复 REGISTER 晚到 | B 的存活、快照和元数据保持正确。跳过的响应不返回 B 的快照版本。覆盖换代前已准入的旧写入，以及 A → B → C 后 A 的迟到事件 |
| A 已注册但不可用，B 的非 REGISTER 事件到达 | 旧节点未被恢复，medium、tombstone、快照状态和代号保持原样。合法 B 注册接管后，第一份快照按 B 的状态处理 |
| 旧 L2 和 L1.5 继续上报，同一 L2 Reporter 首次切到带 ID 模式 | 无 ID Reporter 继续走原流程。切换时隐藏同一 Reporter 的无标签历史记录，由统一 GC 回收。未通过有效 REGISTER 切回前，迟到的空 ID 上报无法修改 B |
| 带 ID 的 v6d 停止，旧版在同地址以空 ID 注册 | 注册切回无 ID 模式，后续上报能写入索引并被查询。新版已被取代的非空 ID 的迟到事件无法修改该 Reporter |
| KVCM 回滚旧版，v6d 继续携带 ID 上报，随后再升级 KVCM | 旧版能接收上报。再升级后混合标签位置暂时隐藏，收到 B 的重新上报后恢复可用 |
| B 用 ADD 或 SNAPSHOT 写入旧位置 | 只保留 B 本次上报的 spec，重置 `create_time`，用量正确。B 未上报 checksum 时，同名旧 spec 的 checksum 也被清除。B 后续 ADD 可合并自己的 spec |
| B 接管后对仍含 A 位置的 block 调用 `StartWriteCache` | 去重和最小副本数判定都跳过 A 的位置。有效副本不足时为该 block 分配写入位置 |
| B 持续处于 soft，GC 扫到旧标签或无标签位置 | 位置结构合法且没有当前标签时可回收，包括旧标签和无标签混合的位置。包含 B 的 spec 或标签无法解析时，身份清理保留位置 |
| GC 扫到 A，B 随后覆盖位置 | 两条清理路径都在条件校验后跳过 B。统一 GC 记录身份清理的候选及删除结果 |
| GC 在异步 Recover 期间删整 key 或部分位置 | 旧值回填受到标记或 `PutIfAbsent` 保护，B 在线写入仍可成功 |
| B 保持运行，KVCM 重启或切换 Leader，B 首条合法上报恢复身份 | 持久化的 B 位置可用，A 仍不可见。统一 GC 后续扫描回收 A。关闭统一 EventReport GC 时，验证多个 Reporter 的首次心跳恢复均不提交 legacy 身份清理扫描 |
| gRPC、HTTP 和 Python 上报，带 `c` 的 Vineyard P2P 数据读取 | 非法 ID、调用方自带标签以及无效 REGISTER 均无身份副作用，带标签的 URI 可用于真实读取 |
| 带 ID 和无 ID 的同负载内存对照 | 记录每个 block 的 spec 数、基础 URI 长度和分配容量变化。复核每条 URI 的 25 字节字符增量和查询时的定长标签读取 |

在现有 EventReport 协议、查询和 GC 测试中补齐上表场景，运行原有无 ID 上报和普通写入回归。Redis 集成测试复用现有 [KVCM 重启用例](../../integration_test/meta_service/test_report_event_restart.py) 与回填用例。Vineyard 跨仓测试在同地址停止 A 并拉起 B，验证实际 REGISTER、三类查询及两阶段读，并在测试环境完成端到端验证。

### 同负载性能对照

用同一份 Linux Release 二进制和纯 local 元数据，带 ID 和无 ID 各跑三轮独立进程。每块一个 spec，使用现有 HTTP 大批量 ADD 和 GetHostCacheState 基准。下表每格为无 ID / 带 ID，取三轮中位数，单位 ms。 [HTTP 基准](../../integration_test/meta_service/test_report_event_snapshot.py)

| 每批 block 数 | ADD 新建 | ADD 更新 | GetHostCacheState 串行 p50 | GetHostCacheState 16 并发 p99 |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 1.25 / 1.10 | 1.08 / 1.08 | 0.57 / 0.57 | 10.74 / 12.18 |
| 1,000 | 4.40 / 4.39 | 4.29 / 4.46 | 0.96 / 1.08 | 14.64 / 14.98 |
| 5,000 | 16.96 / 16.94 | 16.12 / 16.92 | 2.48 / 2.98 | 18.18 / 21.13 |
| 20,000 | 63.26 / 64.39 | 61.49 / 64.99 | 7.61 / 9.52 | 33.94 / 32.89 |

另测新增 262,144 个单 spec block，使用 33 字节且无 query 的 Vineyard URI。保存的 URI 从 46 字节增至 71 字节，`std::string` 容量与长度一致。该样本的分配器可用空间从 56 字节增至 72 字节。服务进程 RSS 增量的三轮中位数为 88.4 MiB / 101.8 MiB，包含请求处理和分配器的影响。其他 URI 长度和每块多 spec 的场景需按实际分布估算。
