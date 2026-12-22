# 后台扫描 GC 清理残留 `CLS_DELETING` Location 设计

关联：[后台扫描 GC](cache_garbage_collector.md)、[自适应回收与反压退避设计](free_busy_backpressure.md)、[Meta 内存主存储与 Redis 异步备份](meta_memory_primary_async_backup.md)、[性能指南](../develop/performance_guidelines.md)。

## 1. 背景与目标

### 1.1 问题背景

KVCM 中普通缓存副本（`CacheLocation`）的删除分两阶段完成：

1. **准入标记**：在 `SchedulePlanExecutor` 中读取元数据，将目标状态 CAS 更新为 `CLS_DELETING` 并执行 `MetaIndexer::Sync()` 持久化；
2. **延迟释放与收尾**：等待 `delay_before_delete_ms` 读者宽限期结束后，调用存储后端释放物理空间，最终执行条件删除（`CAD`）移除元数据并扣减逻辑配额。

当进程在 `CAS(→ CLS_DELETING)` 提交之后、最终 `CAD` 完成之前遭遇中断（例如 `Sync()` 超时失败、延迟任务投递失败、主备切换降级取消、进程重启，或退避重试期间主存储连续读失败），元数据中会留下无活跃任务持有的残留 `CLS_DELETING` Location。由于 `CLS_DELETING` 在最终 `CAD` 前仍占用 `MetaIndexer` 的逻辑容量与 key 计数，且可能持有底层存储分配的空间，若长期不清理会造成逻辑配额与物理空间泄漏。

在早期后台 GC（[cache_garbage_collector.md](cache_garbage_collector.md#12-当前已知的异常状态)）中，`CLS_DELETING` 被显式排除在自动恢复范围之外：当底层存储 URI 不携带分配版本身份时，无法区分“物理空间尚未释放”与“物理空间已释放甚至已被新对象重用”，盲目重发物理 `Delete()` 存在误删重分配地址（UAF）的风险。

允许重放的后端必须能识别原始分配，例如用 `node_id` 和 `alloc_generation` 区分相同地址上的不同分配。只要存在历史元数据，分配身份就必须保持唯一，条件删除在进程重启、节点退役和地址复用后也必须保持幂等。无法满足这两个前提的后端应关闭重放。

### 1.2 设计目标与边界

本设计在保持最小变更、保持正常读写成功路径和水位驱逐策略不变的前提下，支持后台 GC 安全回收已存在的残留 `CLS_DELETING` Location：

1. **单入口由后台 GC 统一发起**：
   - `CacheGarbageCollector` 在 Leader 上常驻按游标全量巡检，不受水位阈值限制，高低水位均能主动收敛残留 `CLS_DELETING`；同时单向游标推进 + 轮间休眠（`round_pause_ms`）天然不存在针对同一冷 key 的紧循环重试问题。
   - **不修改 `CacheReclaimer`**：水位驱逐的采样、Group LRU、水位 credit、分层保留及本地维护性轮转（`TouchKeysForMaintenance`）保持不变。
2. **Backend + URI 级幂等能力与同存储约束门控**：默认所有存储后端不支持幂等重放（fail-closed）；仅当 Location 的所有 spec 归属同一 `storage_unique_name`（host）、后端非只读且明确声明各 URI 均支持幂等物理删除时，GC 才允许对其发起清理；旧版无身份裸地址及非幂等存储后端一律跳过。
3. **两状态分片在途表（零冲突重试状态机）、完整读者宽限期等待与禁止裸地址降级**：
   - **两状态在途表**由 `SchedulePlanExecutor` 持有。对 `CLS_SERVING / CLS_WRITING` 只登记 `preparing_count`，交给元数据 `CAS` 仲裁。胜出方在同一分片锁内将登记转为 `deleting_count`。对已处于 `CLS_DELETING` 的目标仅在两个计数均为零时允许独占接手，冲突时按来源跳过或返回部分失败。
   - **完整读者宽限等待**：前序任务结束（如 `CAS(→ CLS_DELETING)` 后 `Sync()` 失败提前退出，或切主前刚写入 `CLS_DELETING`）并不代表原读者宽限期已满。GC 拾取残留 `CLS_DELETING` 后单独组批，在重新准入、持久化确认成功后重新等待完整的 `InstanceGroup` `delay_before_delete_ms`（定时队列等待，不占 worker）；
   - **禁止带身份 URI 降级为裸地址删除**：非自适应删除分支（`DoLocationDelTask`）遇到 `!backend->SupportsOrdinaryDelete(raw_uri)` 的带身份 URI 时，统一调用结构化条件释放重载 `Delete(uris, trace_id, DataStorageDeleteOptions)` 并按明确结果映射规则收尾，绝不丢弃 `alloc_generation` 退化为裸 offset 删除。
4. **分离准入/CAD 快照、`memory_primary` 持久层确认与 `Accepting(generation)` 降主停写**：
   - **分离准入快照与最终 `CAD` 快照**：最终 `CAD` 统一使用物理删除前已校验通过的 `CLS_DELETING` 对象快照（`CacheLocationConstPtr`）执行 `BatchDeleteLocations`，避免误传 `CAS` 前 `CLS_SERVING` 快照；`FreeBusy` 重试同步校验完整原始对象；
   - **`memory_primary` 持久层确认**只用于 `stale_deleting` 重放。`Sync()` 后批量复核 Redis 中对应记录的完整快照，避免在备份仍为 `CLS_SERVING` 时释放物理空间。
   - **全在线任务 `Accepting(generation)` 护栏**：所有非 `detached` 在线删除在首次投递前捕获 `generation` 并通过 `DeleteAdmission::Accepting(generation)`（`!paused_ && generation == Generation()`）门控，覆盖降主清理期新触发的回滚任务与延迟唤醒任务；
   - 完全遵循存储后端只读降级（`InReadOnlyMode()` / `!Writable()`）停止发送 Free 的既有机制，执行删除再次失败时沿用现有有界重试 + 强制 `CAD` 元数据收尾逻辑。

---

## 2. 总体设计

```mermaid
flowchart LR
    GC["CacheGarbageCollector (LoopThread)"] -->|"1. 发现 CLS_DELETING<br/>校验同 host + 幂等 URI + 非只读"| CheckActive["2. 预查 IsLocationDeleteActive == false"]
    CheckActive -->|"3. 独立 deleting_request<br/>delay = group.delay_before_delete_ms"| Admit["SchedulePlanExecutor::PrepareDeleteTaskImpl"]
    Admit -->|"4. Accepting(gen) + 主存储快照复核 + Lease::Acquire<br/>CAS(CLS_DELETING->CLS_DELETING) + Sync(含 memory_primary 持久层复核)"| Delay["5. 定时队列等待完整 delay_before_delete_ms"]
    Delay -->|"6. 条件幂等 Free + Busy 重试<br/>基于 CLS_DELETING 对象快照的 BatchDeleteLocations"| Done["PromiseCompletion (RAII 释放独占与配额)"]
```

| 模块 / 文件 | 改动职责 |
|---|---|
| [`data_storage_backend.h`](../../src/master/data_storage/data_storage_backend.h) / [`dummy_backend.h`](../../src/master/data_storage/dummy_backend.h) | 新增默认返回 `false` 的 `SupportsIdempotentDelete(std::string_view raw_uri) const`。扩展后端按 URI 声明支持，`DummyBackend` 提供单测开关 |
| [`meta_storage_backend_manager.h`](../../src/master/meta/meta_storage_backend_manager.h) / [`meta_indexer.h`](../../src/master/meta/meta_indexer.h) | 仿照既有 `SyncDeletedLocations` 增加 `SyncDeletingLocations`，供 `memory_primary` 下 `stale_deleting` 在 `Sync()` 后批量确认持久层确为预期 `CLS_DELETING` 快照 |
| [`active_delete_tracker.h`](../../src/master/manager/active_delete_tracker.h) / [`schedule_plan_executor.cc`](../../src/master/manager/schedule_plan_executor.cc) / [`reclaim_delete_task.cc`](../../src/master/manager/reclaim_delete_task.cc) | 分片登记删除任务，独占接手 `CLS_DELETING`，区分普通和条件删除，检查在线任务代次及完整对象快照 |
| [`cache_garbage_collector.h`](../../src/master/manager/cache_garbage_collector.h) / [`cache_garbage_collector.cc`](../../src/master/manager/cache_garbage_collector.cc) | `GetNextMaintenanceBatch` 与 `BuildDeleteActions` 支持按剩余请求槽位切分并单独构造携带 `delay = group.delay_before_delete_ms` 的 `stale_deleting` 物理删除请求 |

模块间的依赖方向保持 `manager → meta → config → data_storage → common` 单向不变，不新增组件依赖边。

---

## 3. 详细设计

### 3.1 存储层幂等删除能力与多 spec 同存储约束

在 `DataStorageBackend` 基类中新增只读能力查询接口，默认 fail-closed 返回 `false`：

```cpp
class DataStorageBackend {
public:
    // 当 URI 对应的 Location 已处于 CLS_DELETING 时，是否允许安全重发 Delete()
    // 而不会误释放已被重分配给新对象的底层存储空间。
    virtual bool SupportsIdempotentDelete(std::string_view raw_uri) const {
        (void)raw_uri;
        return false;
    }
};
```

各后端行为约束：

- **支持条件释放的扩展后端**应按物理删除使用的协议校验 URI，包括存储名、地址、节点身份和分配代次。历史裸地址、缺字段、无效值及无法保证幂等的记录均返回 `false`。
- **未声明能力的生产后端**沿用默认值。启用后台 GC 不会为这些后端开启历史删除重放。
- **测试后端（`DummyBackend`）**：默认返回 `false`（保持全部既有单测语义不变），提供 `SetSupportsIdempotentDelete(bool)` 供单元测试验证幂等回收闭环。

**多 spec Location 准入条件**：一个 `CacheLocation` 只有同时满足以下条件，才具备 `stale_deleting` 回收资格：
1. `location.SpecCount() > 0`，且 `location.type()` 为有效的非 `EventReport` 存储类型；
2. **同一 `storage_unique_name`（host）约束**：Location 内所有 spec 解析出的 `host` 必须非空且完全相同（与 `RunReclaimDeleteTask` / `DoLocationDelTask` 对单 Location 归属单一存储实例的执行器不变量保持一致，避免跨 host 异常记录在执行器侧跳过物理释放而直接按失败 `CAD`）；
3. 该 `host` 对应的存储后端当前已注册、`backend->GetType() == location.type()`、未处于只读降级态（`!backend->InReadOnlyMode()`）；
4. Location 内**每一个 spec** 均满足 `backend->SupportsIdempotentDelete(spec_uri) == true`（若混有旧裸 GA spec 与带身份的新 spec，整体按不支持处理，不拆分重放）。

批内校验通过局部 `host -> backend` 映射缓存后端指针，不在逐 spec 循环中重复获取 `DataStorageManager` 注册表锁。

### 3.2 进程内两状态在途表、对既有链路影响边界与非自适应结构化删除

#### 3.2.1 64 分片两状态在途表（`ActiveDeleteTracker`）

在固定块缓存链路中，全进程只有 `SchedulePlanExecutor` 的两个入口会发起 Location 删除：`PrepareDeleteTaskImpl`（覆盖 `CacheReclaimer`、`CacheGarbageCollector`、`TrimCache`、写入失败回滚）与 `SubmitMetaDelete`（覆盖 `RemoveCache`、`RemoveInstance`）。

之所以需要进程内在途表，是因为本次允许 `CAS(CLS_DELETING → CLS_DELETING)`，且既有 `TrimCache` / `RemoveCache` 也允许直接处理 `CLS_DELETING`，对于已经处于 `CLS_DELETING` 的记录，元数据状态跳变本身不再具备天然互斥性；而对于尚处于 `CLS_SERVING / CLS_WRITING` 的记录，`MetaIndexer` 底层的 `CAS(CLS_SERVING/CLS_WRITING → CLS_DELETING)` 本身已经是原子互斥的。如果在 `CAS` 前对 `CLS_SERVING / CLS_WRITING` 也强制互斥拒单，当前任务一旦 `CAS` 失败退出，就可能导致并发的 `TrimCache` / `RemoveCache` 无故漏删或被迫引入复杂的延迟重试状态机。

因此，在 `SchedulePlanExecutor` 内部维护一个 **64 分片两状态在途表（`ActiveDeleteTracker`）**，将“正在尝试 `CAS` 进入 `CLS_DELETING`”与“已处于 `CLS_DELETING` 并执行后续删除流程”拆分为两个精确状态：

- **分片与紧凑存储结构**：
  - 复用 `#545` 的 `instance_id -> block_key -> inline-1 BlockLocations` 两级哈希布局，按 `Hash(instance_id, block_key) & 63` 路由到 64 个独立分片，每分片一把 `std::mutex`；
  - 每个 Location 槽位存储 `id` 和两个初始为零的 `uint32_t` 计数 `preparing_count`、`deleting_count`。单副本直接内联保存首个槽位，多副本使用 `extra` 持有地址稳定的槽位。
  - 持久分片 `std::unordered_map` 不做逐批 `reserve()`，避免稳态桶边界附近的重复缩桶重哈希（见[性能指南](../develop/performance_guidelines.md#4-常见坑与经验提示)）。当 `preparing_count == 0 && deleting_count == 0` 时立即擦除对应槽位、空 `block_key` 与空 `instance_id`；
  - 只读查询 `IsLocationDeleteActive(instance_id, block_key, location_id)`：当且仅当槽位存在（`preparing_count > 0 || deleting_count > 0`）时返回 `true`。
- **按读取到的当前状态走两条准入路径（Happens-Before 保证）**：
  1. **路径一：读到的状态为 `CLS_SERVING` 或 `CLS_WRITING`（并发登记 `preparing_count`，由元数据 `CAS` 仲裁）**
     - `ActiveDeleteTracker::Lease::Acquire` 按分片批量加锁，所有此类目标均可递增 `preparing_count`。
     - 并发任务各自调用 `BatchCASLocationStatus(→ CLS_DELETING)`。同一副本的同一次状态转换由元数据 CAS 仲裁。一方因快照不匹配等原因失败时，其他调用方仍可参与竞争。
     - `FillActualTask` 后，`Lease::RetainSuccessful` 按分片处理结果。在同一把分片锁内对胜出项执行 `--preparing_count` 和 `++deleting_count`，避免 GC 在交接时观察到空槽。失败项只撤销登记。
     - `PromiseCompletion` 持有 `ActiveDeleteTracker::Lease`，覆盖同步、延迟、物理删除、退避与 CAD。每个持有者结束或取消时仅扣减自己的计数。一个存储批次可能已完成 CAD，而同一任务的其他存储还在退避。若同名副本被重建并再次成功进入删除流程，旧任务退出时仍需保留新任务的登记，因此 `deleting_count` 使用计数而非布尔值。
  2. **路径二，目标已是 `CLS_DELETING`**
     - `Lease::Acquire` 仅在槽位不存在时独占获取，创建槽位并令 `deleting_count = 1`。CAS 或持久层复核未通过的项释放登记。
     - 冲突只能说明目标存在登记。此前的任务仍可能因 CAS、同步失败或降主而退出。GC 后续轮次会再次检查符合条件的残留。

#### 3.2.2 `CLS_DELETING` 独占冲突处理与对既有链路的影响边界

进程内独占只针对读到 `CLS_DELETING` 的目标。各入口沿用已有的异步完成方式，不额外安排冲突重试。

| 请求来源 | `CLS_DELETING` 独占冲突时的处理 |
|---|---|
| **`CacheGarbageCollector`** | 跳过该在途 Location；若当前持有者最终未能删掉元数据，后续 GC 轮次自然重新扫描收敛 |
| **`CacheReclaimer`** | 本身不处理 `CLS_DELETING`（扫描与准入阶段直接跳过），不触发该冲突 |
| **`TrimCache` / `RemoveInstance`（`detached_indexer`）** | 跳过冲突项。该批其他操作成功时任务返回 `EC_PARTIAL_OK`。上层按既有错误路径处理，`TrimCache` 汇总后返回 `EC_ERROR` |
| **`RemoveCache`** | 跳过在途的 `CLS_DELETING`，按批记录冲突。保留对外异步提交语义 |
| **写失败回滚** | 正常回滚目标为当次会话创建的 `CLS_WRITING`（走路径一）；若极端并发下已处于在途 `CLS_DELETING`，直接跳过即可 |

**对既有代码链路的影响边界**：

1. **正常读写成功热路径（零改动、零开销）**：`GetCacheLocation`、`StartWriteCache`、`FinishWriteCache` 成功路径、`ReportEvent` 等完全不触碰 `ActiveDeleteTracker`；`CacheReclaimer` 扫描采样阶段也不查该表，继续使用其单线程无锁 `PendingLocationIndex`。
2. **常规删除 `CLS_SERVING / CLS_WRITING`** 通过分片登记进入元数据 CAS。登记不拒绝并发主动删除。每个阶段每个涉及的分片只加锁一次，完成登记后释放锁，再执行元数据或存储操作。
3. **主动清理 `CLS_DELETING`** 仍可处理空闲目标。遇到在途目标时遵照上表处理，避免重复发送物理删除。
4. **内存占用边界**：仅在 `SchedulePlanExecutor` 执行期分片级批量更新与 `GC` 扫到 `CLS_DELETING` 时单分片只读查询（无临时字符串分配）；无在途删除任务时有效条目数归零（`size() == 0`），仅保留 64 分片空哈希表壳。

#### 3.2.3 非自适应路径禁止带身份 URI 裸地址降级及结构化结果映射

`RemoveCache`、写失败回滚与 `RemoveInstance` 经由 `DoLocationDelTask` 的非 `is_reclaim_task` 分支执行物理删除。为防止普通 `Delete` 丢失分配身份误删复用同一地址的新对象，在 `DoLocationDelTask` 非自适应分支内对每个 `storage_unique_name` 按 `backend->SupportsOrdinaryDelete(raw_uri)` 将待删 URI 拆分为两类子批并按原始下标归并结果：

1. **普通子批（`SupportsOrdinaryDelete(raw_uri) == true`）**：调用原有 `backend->Delete(ordinary_uris, trace_id, nullptr)`，返回 `std::vector<ErrorCode>`，既有语义与统计不变。
2. **带身份子批（`SupportsOrdinaryDelete(raw_uri) == false`）**检查 `Writable()`，调用 `backend->Delete(conditional, trace_id, DataStorageDeleteOptions{can_send})`，保留原分配身份。每个存储批次通过 `GetDataStorageBackend` 持有后端的共享引用，释放注册表锁后发起 I/O，派发前与 `can_send` 中复核任务归属和后端注册身份。仅支持条件删除的非自适应后端也按此规则执行 GC 重放。`MooncakeBackend` 在删除批次中保留客户端引用，`Close()` 后停止派发剩余的按 key 删除。
3. **结构化 `DataStorageDeleteResult` 映射与统计规则**：
   - **返回形状不匹配**（`reply.items.size() != conditional.size()`）或后端不可写/缺失：该子批全部视为物理释放失败，任务整体置 `result.status = EC_PARTIAL_OK`，**零项**计入物理删除成功统计，输出单条按存储批次聚合的 `WARN` 日志；
   - **逐项结果判定**：
     - 仅当 `item.outcome == DataStorageDeleteOutcome::kDeleted && (item.error == EC_OK || item.error == EC_NOENT)` 时视为物理释放确认完成；其中仅 `item.error == EC_OK` 计入 `physical_deleted_locations` 与 `physical_deleted_bytes`（与普通子批口径一致）；
     - `kBusy`、`kRouteUnavailable`、`kRetained`、`kFailed`，以及 `kDeleted` 但 `item.error` 非 `EC_OK / EC_NOENT` 的项：在 `DoLocationDelTask` 直接路径中不做额外退避重试，**不计入** `physical_deleted_locations` / `physical_deleted_bytes`，累计失败数并将任务置为 `EC_PARTIAL_OK`，按存储批次输出聚合 `WARN`（含 `instance`、`storage`、`failed/total`、首个失败 URI、`outcome`、`retain_reason` 与 `error`）；
   - **元数据收尾**：只要未因降主取消，物理阶段结束后沿用既定强制收尾策略，对已准入候选执行 3.4.2 的完整快照 `CAD` 清理元数据。

### 3.3 重新等待完整 `delay_before_delete_ms` 与 GC 独立请求构造

#### 3.3.1 为什么残留 `CLS_DELETING` 必须重新等待完整的 `delay_before_delete_ms`

前序删除任务已经结束（不在 `ActiveDeleteTracker` 中）**并不等价于**原有的读者宽限期已经走完。典型时序如下（设 `delay_before_delete_ms = 1000ms`）：

| 时刻 | 事件 |
|---|---|
| `0ms` | 客户端通过 `GetCacheLocation` 获取 Location 并开始远端读取 |
| `10ms` | `CacheReclaimer` 将该 Location `CAS` 更新为 `CLS_DELETING` |
| `20ms` | `MetaIndexer::Sync()` 超时失败（或二次 `SubmitRaw` 失败），任务提前结束并释放在途表，元数据保留 `CLS_DELETING` |
| `100ms` | `CacheGarbageCollector` 扫到该空闲 `CLS_DELETING` Location |

若 GC 在 `100ms` 以 `delay = 0` 直接执行物理释放，将在 `1010ms` 读者宽限期届满前提前回收底层空间。主备切换前旧主刚写入 `CLS_DELETING` 即崩溃的场景同理。

因此，GC 拾取的残留 `CLS_DELETING` **统一在重新准入并完成持久化确认后，重新等待一次所属 `InstanceGroup` 完整的 `delay_before_delete_ms`**：

- 若 `InstanceGroup` 配置对象缺失（`group == nullptr`），无法确认该组读者宽限期，fail-closed 跳过该批 `CLS_DELETING`；
- 否则取 `delay_ms = (group->cache_config() && group->cache_config()->reclaim_strategy()) ? std::max<int32_t>(0, reclaim_strategy->delay_before_delete_ms()) : 0`，令 `stale_deleting` 请求的 `delay = std::chrono::milliseconds(delay_ms)`；
- 延迟等待复用 `SchedulePlanExecutor` 现有的定时任务队列（`wait_until`），等待期间**不占用 worker 线程**；同时天然覆盖主备切换遗留与准入中断遗留两类场景，无需维护切主启动时间栅栏。
- **关于在线调小 `delay_before_delete_ms` 的约定**：通过 `AdminService::UpdateInstanceGroup` 在线调小 `delay_before_delete_ms` 属于运维显式缩短该组全局读者宽限窗口，GC 与 `CacheReclaimer` 保持一致，直接按当前最新生效的组配置执行，不额外维护历史配置版本状态。

#### 3.3.2 批次切分与 `deleting_request` 独立提交

由于同一次扫描切片中：
- `orphan_writing` 与 `storage_missing` 无需读者宽限等待（`delay = 0`）；
- `stale_deleting` 需要携带 `delay = std::chrono::milliseconds(delay_ms)`；
- `EventReport` 走独立的 metadata-only 请求；

`CacheGarbageCollector` 将三类动作解耦为独立的请求槽位管理：

1. **`GetNextMaintenanceBatch` 按剩余请求槽位切片**：将原本的 `bool single_action` 泛化为 `size_t max_actions`（取 `RemainingRequests(DeleteSource::GC, adaptive)` 与 `3` 的较小值）。请求槽位不足三类时，先排除在途或不支持重放的 `CLS_DELETING`，避免它们切碎扫描批次。切片遍历 `buffered_scan` 时统计当前切片已覆盖的动作类别掩码（普通 `delay=0` 物理删除、`CLS_DELETING` 延迟物理删除、`EventReport` 元数据清理）；若纳入下一个 Location 会使动作类别数超过 `max_actions`，则停止本 tick 切片，剩余快照保留在 `buffered_scan` 中由后续 tick 继续消费，不丢失候选、不推进后端游标。
2. **`BuildDeleteActions` 候选筛选与优先级**：
   - 新增 `CandidateReason::kStaleDeleting`（指标标签 `"stale_deleting"`）；
   - 对 `location->status() == CLS_DELETING` 的条目依次检查：`group != nullptr` → 不在 GC 本地 `pending_locations_` → `!schedule_plan_executor_->IsLocationDeleteActive(instance_id, block_key, location_id)` → 满足 3.1 的同 host、幂等 URI 与非只读条件；
   - 同一切片的三类请求共同累计需求量，按优先级使用剩余额度，再分别预留和派发（最多 `scan_batch_size` 个目标）：
     `orphan_writing (0) > storage_missing (1) > stale_deleting (2) > event_report_down_host (3) > event_report_recovery_absent_host (4) > event_report_stale_snapshot (5)`；
   - 选中的 `stale_deleting` 目标写入独立的 `actions.deleting_request`，设置 `replay_deleting = true`、`authoritative_read = true` 与完整宽限时间，`expected_location_values` 保存完整 `location->ToJsonString()`，`confirmed_missing_uris` 为空。
3. **`RunOneTick` 按序提交**：依次尝试提交非空的 `executor_request`（`delay=0`）、`deleting_request`（`delay=delay_ms`）和 `event_report_request`；后序动作提交前再次核对 `RemainingRequests(DeleteSource::GC, adaptive)`，槽位耗尽时记录 `cache_gc.candidate_dropped_count{reason, cause="inflight_limit"}`。

### 3.4 Executor 准入、`memory_primary` 持久层确认、快照 `CAD` 与降主停写

#### 3.4.1 `PrepareDeleteTaskImpl` 放行 GC 幂等 `CLS_DELETING` 与 `memory_primary` 持久层确认

在 `SchedulePlanExecutor::PrepareDeleteTaskImpl` 中：

- 仅允许带 `DeleteSource::GC` 预留、`replay_deleting`、`authoritative_read` 及扫描快照的请求走重放分支。
  1. 从当前主存储重读目标，要求状态仍为 `CLS_DELETING`。
  2. `CanReplayDelete` 复核第 3.1 节条件，并核对自适应后端与预留时的注册实例一致。
  3. 校验主存储重读出的当前值与 GC 扫描快照 `expected_location_value` 完全一致；
  4. 以 `CLS_DELETING` 为预期状态和目标状态构建 CAS 任务，交由 `Lease::Acquire` 独占筛选。
  5. 执行 `BatchCASLocationStatus(..., authoritative_read=true)`，锁外调用 `SyncDeletingLocations`。
- `Trim` 按第 3.2.2 节处理在途冲突。`CacheReclaimer` 仍跳过 `CLS_DELETING`。

**`memory_primary` 模式下 `stale_deleting` 的持久层确认（防止恢复出悬空 `CLS_SERVING`）**：

在 `memory_primary=true` 的 Running 阶段，`GetLocationsFromPrimary` 读取本地内存，且 `Sync()` 的队列 barrier 不提供逐 `WriteOp` 的 Redis 执行成功回执（见 [meta_memory_primary_async_backup.md](meta_memory_primary_async_backup.md#81-锁外-sync) §8.1）。若原删除任务的异步 Redis 备份失败（Redis 仍保留 `CLS_SERVING`），随后 GC 重放时的异步备份再次失败而后续空 barrier 返回成功，一旦直接释放底层物理空间并在最终 `CAD` 落盘前进程崩溃重启，重启恢复将重新暴露物理空间已被释放（甚至已被其他请求重分配覆写）的 `CLS_SERVING` 记录——即使存储侧 `alloc_generation` 保护了条件 Free，客户端数据面按旧 URI 的 `offset` 直接远端读取仍可能读失败或读到跨请求数据。

仅 GC 重放通过 `SyncDeletingLocations` 请求持久层复核。`MetaStorageBackendManager` 在 `memory_primary_` 为真时额外执行步骤 2 至 4。

1. 先执行 `Sync(keys)` 排空对应队列屏障前的异步写；
2. 再通过 `persistent_backend_->GetLocationsForMaintenance` 批量读取本次 `stale_deleting` 目标在 Redis 持久层中的实际值；
3. 持久层返回 `EC_OK` 且完整 `CLS_DELETING` 快照一致，或者返回 `EC_NOENT` 且对象为空时，才允许该目标进入延迟释放。
4. 若持久层仍为 `CLS_SERVING`、快照不一致或读取失败，则将该目标从 `actual_task` 中剔除并释放其 `ActiveDeleteTracker` 占坑，跳过本次物理释放，留待后续轮次重试。有部分目标通过时，在进入延迟队列前按保留项缩减 Location、字节和重试内存预留。该复核不改动全局异步备份协议，也不影响 `CacheReclaimer` 常态驱逐热路径。

#### 3.4.2 严格分离准入快照与最终 `CAD` 快照

现有 `CacheLocationDelRequest` 中的两类准入快照语义不同：
- `expected_location_values` 在 `FillActualTask` 中已被改写为 `CAS` 后的 `CLS_DELETING` JSON 字符串；
- `expected_locations`（如 `Trim` 与 `CacheReclaimer` 自适应目标）在 `FillActualTask` 中保留的是 **`CAS` 前的 `CLS_SERVING` 原始对象指针**，且 `CacheReclaimer` 混合存储批次中非自适应后端槽位为 `nullptr`；
- `SubmitMetaDelete`（`RemoveCache`）在准入阶段不携带输入快照。

由于 `MetaSearcher::BatchDeleteLocations` 对 `CacheLocationConstPtr` 默认执行包含 `status` 在内的精确相等比较（`ignore_status = false`），绝不能直接将 `task.expected_locations` 原样传给最终 `CAD`，否则普通后端 `Trim` 会在物理删除成功后因 `CLS_DELETING != CLS_SERVING` 报 `EC_MISMATCH` 而永久残留 `CLS_DELETING`。

因此将两阶段快照严格分离：

1. **准入与物理删除前校验快照**：保持使用 `task.expected_location_values` 与 `task.expected_locations`（`DoLocationDelTask` 物理删除前重读校验继续使用 `ignore_status = true` 比对 `task.expected_locations`），用于确认目标自扫描/准入以来未被替换。
2. **最终 `CAD` 快照（统一取物理删除前已校验通过的 `CLS_DELETING` 对象）**：
   - 在 `DoLocationDelTask` 物理删除前筛选 `cad_candidates` 时，直接把已确认 `status() == CLS_DELETING` 且通过准入快照校验的非空 `iter->second`（`CacheLocationConstPtr`）保存在 `PendingCadCandidate` 中；
   - 物理删除结束后，按实际进入 `CAD` 的 `cad_candidates` 子集 1:1 构造非空 `expected_deleting` 二维数组，统一调用 `MetaSearcher::BatchDeleteLocations(..., &expected_deleting)` 完成条件删除（无需额外 JSON 序列化或对象拷贝，同时自动为 `RemoveCache` 等原本无输入快照的路径补齐“物理删除期间未被同名替换”的快照保护）。
3. **`FreeBusy` 自适应路径（`reclaim_delete_task.cc`）对齐**：
   - `DoLocationDelTask` 移交给 `adaptive_locations` 的 `iter->second` 本身即为已校验通过的 `CLS_DELETING` `CacheLocationConstPtr`；
   - `Batch::ReadTargets` 在退避重读时校验完整对象相等，防止同 URI 但其他元数据字段已变更的新记录被当作旧记录继续操作；
   - `Batch::Cad` 在首次释放及重试后都以保存的 `CLS_DELETING` 对象调用 `BatchDeleteLocations`。

#### 3.4.3 复用 `DeleteAdmission::Accepting(generation)` 覆盖降主全过程停写

仅比较 `*expected_generation == delete_admission_->Generation()` 无法拦截**降主过程中才新创建的任务**。现有降主链路存在以下真实路径：

```text
Server::OnNoLongerLeader()
  ├─ CacheManager::PauseReclaimer()
  │    └─ DeleteAdmission::SetPaused(true)   // paused_ = true, generation 从 N 递增为 N+1
  └─ CacheManager::DoCleanup()
       ├─ WriteLocationManager::DoCleanup()
       │    └─ SessionIdMap::DropAll()
       │         └─ FinishWriteCache(写入失败) -> 提交写失败回滚删除任务（此时捕获到 N+1，且旧 indexer 尚未清理）
       └─ MetaIndexerManager::DoCleanup()
```

此外，`SubmitNonBlocking` 若延迟到 worker 闭包执行时才捕获 `generation`，还可能错误捕获到重新升主后的新代次。

为此，统一复用现有的 `DeleteAdmission::Accepting(uint64_t generation)`（`!paused_ && generation == Generation()`）实施四条约束：

1. **首次投递前捕获代次**。在线删除入口在入队前同步捕获代次。暂停期间异步入口返回未接收，`SubmitNonBlocking` 返回 `false`，同步任务通过结果报告 `EC_SERVICE_NOT_LEADER`。暂停和恢复的状态切换均递增代次，避免重新升主后复用旧任务。降主期间无法回滚的 `CLS_WRITING` 交给新主 GC 的 `orphan_writing` 规则处理。
2. **复用 `reservation` 代次**：已持有 `DeleteReservation` 的任务（`CacheReclaimer`、`GC`、`TrimCache`）直接复用 `reservation->generation`。
3. **执行边界复核归属**。在 CAS 前、延迟任务唤醒后、物理删除派发和最终 CAD 前检查 `Accepting(generation)` 及当前实例索引身份。条件不再满足时停止后续派发。支持 `can_send` 的后端在实际发送前再次检查。
4. **`RemoveInstance` 例外保持不变**：仅显式传入已摘除索引的 `Submit(const CacheMetaDelRequest &, std::shared_ptr<MetaIndexer> detached_indexer)` 标记为 `detached` 任务，不绑定在线 `Accepting(generation)` 与注册表索引身份检查。

---

## 4. 分布式故障、只读降级与 HA 收敛分析

| 场景 | 行为与收敛保障 |
|---|---|
| **删除再次失败** | GC 游标单向推进，每轮扫描后休眠。自适应路径对 Busy 和路由暂不可用沿用既有有界退避。执行期终止错误仍可能触发强制快照 CAD。任务结束时释放在途登记与预留 |
| **前序任务 `Sync()` / 投递失败提前退出** | 元数据虽留在 `CLS_DELETING` 且在途表已释放，但 GC 拾取后在持久化确认成功基础上重新等待完整的 `group.delay_before_delete_ms`，保证此前已获取 URI 的客户端拥有完整读者宽限窗口。 |
| **多入口并发** | `CLS_SERVING / CLS_WRITING` 由 CAS 仲裁，`CLS_DELETING` 按第 3.2.2 节独占处理。退避重读与最终 CAD 均比对完整快照，保留同名但已变化的记录 |
| **Redis 超时、切换及异步备份失败** | 权威重读、同步或持久层复核失败时停止本次重放。`memory_primary` 下仅对备份确认通过的项继续。恢复后按当前主存储视图重新发现残留。持久层确认只代表查询时的结果，跨故障的数据持久性依赖 Redis 的复制与故障切换保证 |
| **存储后端只读或暂不可用** | GC 扫描和准入阶段跳过此类重放目标，等待后续轮次。已准入的条件删除在派发时复核可写性，执行期失败沿用现有收尾策略 |
| **存储节点重启、扩缩容或退役** | 条件删除只操作原分配身份。只有后端协议能确认原对象已释放或不存在，才可视为幂等成功。不得按地址去释放新对象 |
| **KVCM 主备切换** | 停止在线准入并推进代次。新主恢复索引后，孤立写记录按既有写会话规则处理，符合条件的 `CLS_DELETING` 由 GC 重新等待完整宽限期。最终 CAD 成功后按现有规则扣减逻辑容量和 key 计数 |

### 已知边界

- 代次检查无法撤销已经发出的网络请求。跨进程重放依赖后端的分配身份和幂等契约。
- `FinishWriteCache` 在极窄的并发窗口内仍可能将 `CLS_DELETING` 改回 `CLS_SERVING`。本次未修改写会话状态机。
- 物理释放未确认时，既有强制 CAD 可能使逻辑配额收敛但留下物理分配。元数据已清除后 GC 无法再重放该记录。
- GC 关闭、后端不支持重放或依赖持续不可用时，无法承诺残留清理的时间上界。单次任务沿用已有超时、退避和资源限制。

---

## 5. 可观测性与测试方案

### 5.1 可观测性

全部复用既有低基数指标族与聚合日志，不引入 key / location / URI 等高基数标签，不在扫描或重试循环中逐条输出日志：

- `cache_gc.candidate_count{reason="stale_deleting"}`：GC 扫描识别出的可安全清理残留 `CLS_DELETING` 数量；
- `cache_gc.candidate_dropped_count{reason="stale_deleting", cause="total_budget|inflight_limit"}`：因单批上限或 GC 流控窗口满而顺延至后续轮次的候选数；
- `cache_gc.delete_target_count` / `cache_gc.delete_result_count{status}`：实际提交数与任务终态统计；
- `cache_reclaimer.free_busy_retained_location_count{reason}` 区分 `delete_in_progress`、`replay_backend_unavailable`、`replay_sync_failed` 和 `backup_unconfirmed` 等保留原因。
- 每轮实例扫描结束时汇总 `stale_deleting` 数量。物理释放失败使用按存储批次聚合的告警和 `cache_reclaimer.delete_failed_specs{reason}`。

### 5.2 测试覆盖清单

1. **幂等门控与同存储 host 约束测试**：
   - 开启幂等支持的后端上，残留 `CLS_DELETING` Location 被 GC 识别为 `stale_deleting`，等待完整 `delay_before_delete_ms` 后触发后端 `Delete()` 并通过完整快照 `CAD` 完成元数据、逻辑容量与 key 数扣减（验证场景包括 `local`、`redis`、`local_and_redis` 与 `memory_primary`）；
   - 默认不支持幂等的后端、无 `alloc_generation` 的旧裸 GA URI、参数非法 URI、多 spec 混合幂等与非幂等 URI，以及多 spec 跨不同 `storage_unique_name`（host）的 `CLS_DELETING` Location，GC 均静默跳过，不触发后端 `Delete()` 且不删除元数据。
2. **完整读者宽限等待、`Sync()` 失败恢复与 `memory_primary` 持久层确认测试**：
   - 模拟前序删除 `CAS(→ CLS_DELETING)` 后因 `Sync()` 失败提前结束（在途表已释放），GC 随后扫到该残留 `CLS_DELETING` 时，严格等待 `group.delay_before_delete_ms` 到期后才发出后端 `Delete()`；同批的 `orphan_writing` / `storage_missing` 仍以 `delay = 0` 独立执行；
   - 验证剩余请求槽位为 `1` 或 `2` 时，`GetNextMaintenanceBatch` 按动作类别切分缓存批次，不丢弃后续候选；
   - 在 `memory_primary=true` 下构造本地为 `CLS_DELETING` 但持久层 Redis 仍停留在 `CLS_SERVING`（模拟备份持续失败）的场景，验证 `SyncDeletingLocations` 拦截物理 Free，防止释放后崩溃恢复出悬空 `CLS_SERVING`。
3. **两状态在途表互斥与结构化 `Delete` 结果映射测试**：
   - `CLS_SERVING / CLS_WRITING` 允许多个任务同时登记。验证一方失败退出不会阻止另一方成功，交接期间 GC 不能独占。同名副本被重新创建后，前一批次释放自己的登记不会使新任务失去保护。
   - `CLS_DELETING` 独占冲突时不重复下发物理删除，`TrimCache` 批次报告 `EC_PARTIAL_OK`。
   - `DoLocationDelTask` 混合普通裸 URI 与带 `alloc_generation` URI 时，验证分别路由至普通 `Delete` 与结构化条件 `Delete`，且 `kBusy` / `kRouteUnavailable` / `kRetained` / `kFailed` / 返回长度不匹配均返回 `EC_PARTIAL_OK`、不计入 `physical_deleted_locations/bytes` 统计。
4. **分离准入/`CAD` 快照、只读降级与降主全过程停写测试**：
   - 验证普通后端与自适应后端的 `TrimCache`、`CacheReclaimer` 混合存储批次在 `CLS_SERVING → CLS_DELETING` 正常流转后，基于 `CLS_DELETING` 对象快照的最终 `CAD` 正常删除元数据、无 `EC_MISMATCH` 误判；若物理删除期间同 ID 被重建为新快照（含同 URI 不同属性），`ReadTargets` 与最终 `CAD` 均能识别并保留新记录；
   - 后端 `InReadOnlyMode() == true` 时，GC 扫描期与 Executor 准入期均跳过 `CLS_DELETING`、零 Free 请求发出；恢复可写后下一轮正常清理；
   - 降主 `SetPaused(true)` 后，验证：① 降主前已在途的在线延迟任务（含 `Reclaimer`、`GC`、`Trim`、`RemoveCache`、`SubmitNonBlocking`）唤醒后立即停写；② 降主清理期 `WriteLocationManager::DoCleanup()` 触发的写失败回滚任务在投递入口即被 `!Accepting(generation)` 拦截停写；③ `RemoveInstance` 的 `detached_indexer` 清理路径不受影响。
