# CacheReclaimer 多线程并行回收设计

| 项目 | 内容 |
|---|---|
| 状态 | 设计草案（Draft） |
| 更新时间 | 2026-12-28 |
| 代码基线 | `606df871` |
| 涉及模块 | `manager`、`meta`、`service`、`docs` |
| 关联文档 | [异步删除设计](cache_reclaimer_async_delete.md)、[Group LRU 设计](cache_reclaimer_group_lru.md)、[Group LRU 按需资格检查](cache_reclaimer_group_lru_lazy_eligibility.md)、[自适应回收设计](free_busy_backpressure.md)、[性能指南](../develop/performance_guidelines.md) |

本文档描述将 `CacheReclaimer` 的单线程主控执行体改造为**“跨 `InstanceGroup` 无屏障多线程并发 + 单 `InstanceGroup` 内两段式 Shard 分区并行（并行采样预排 → 全局冷序归并 → 必查冷前缀并行初筛 → 保序拆批提交）”**的方案。设计目标是同时提升**单大 `InstanceGroup` / 单大 `Instance`** 与**多 `InstanceGroup`** 场景下的回收吞吐，保持轻量与最小改动范围，**严格保留 `GROUP_LRU` 跨 Instance 全局冷热淘汰语义与按需初筛“选满即停”特性**。

---

## 1. 背景与现状瓶颈

### 1.1 现有线程分工

并行化前的回收链路包含三类线程角色：

1. **单线程主控 `reclaimer_`（执行 `ReclaimCron()`）**：
   每轮串行执行 `HandleDelRes()`（收割已完成删除 Future、释放 `pending_locations_` 与水位 credit），随后 `for (const auto &group : instance_groups)` **逐个 Group 串行调用 `TryReclaimOnGroup()`**。
2. **内部辅助线程池 `workers_`（基线版本默认 `16` 线程，`kvcm.cache_reclaimer.worker_size`）**：
   仅用于异步执行 `SampleReclaimCandidates` 采样子任务。
3. **进程级执行线程池 `SchedulePlanExecutor`（默认 `64` 线程）**：
   在删除请求提交（`SubmitAsync`）后，并行执行 `Get / CAS DELETING / Sync → 定时等待 delay_before_delete_ms → 物理存储 Delete（含 FreeBusy 重试）→ 最终 CAD`，以及异步执行 `Migration Prepare / Copy`。

### 1.2 单线程主体的三个吞吐咽喉

1. **采样之后的全流程全部回落到 1 条线程串行执行**：
   采样返回后的**去重合池（主线程逐元素插入 `std::map` 红黑树）、全局 `std::sort`（最高 65,536 key）、按窗口读取 Location 初筛（`FilterLocIDImpl` + `TouchKeysForMaintenance`）、拆批复核与 `SubmitDelReq`、以及 `TryMigrateOnGroup`** 全部在 `reclaimer_` 单线程上串行完成。在 Redis / 恢复期场景下，初筛阶段按 256 窗口读 Location 退化为单连接串行等待网络 RTT。
2. **稳态 Local 采样源下，单 Instance 采样也被锁死为单线程**：
   `MetaLocalBackend` 没有全局 Instance 级 LRU 链表，而是按 `2^num_shard_bits`（默认 `2^15 = 32,768`）切分为独立 LRU 分片，每次采样通过 `SelectColdestShards` 挑出尾节点最老的 Top-R 个分片（默认 `sample_times = 1024`）无副作用读取链表尾。由于未按分片划分区间，多个任务并发采样同一 Instance 会读回完全相同的冷尾 key，因此现有代码通过 `PreferSingleTaskReclaimSampling() == true` 强制每个 Local Instance 只生成 **1 个采样任务**：
   - 在 `GROUP_LRU` 下，若单个大 Group 只有 **1 个大 Instance**，16 个 `workers_` 中同时只有 **1 个线程**工作；
   - 在 `USAGE_PROPORTIONAL` / `FIXED_PER_INSTANCE` 与 `TryMigrateOnGroup` 下，连多 Instance 之间也是串行采样。
3. **跨 `InstanceGroup` 串行阻塞（慢组拖死快组）**：
   单个慢 Group（如处于 Redis 恢复期或慢后端超时，默认收集预算 `future_timeout_ms = 60s`）会阻塞后续所有健康 Group 的回收与水位恢复。

---

## 2. 设计目标与非目标

### 2.1 目标

1. **单 Group 与多 Group 吞吐同步提升**：打通**单大 Local Instance 分片并行采样**、**连续内存并行去重预排序**、**必查冷前缀并行读取 Location 初筛与 TouchKeys**、以及**跨 `InstanceGroup` 多线程并发驱动**，覆盖 `1 Group × 1 大 Instance`、`1 Group × 512 小 Instance` 与 `多 Group` 全部拓扑。
2. **严格保持 `GROUP_LRU` 跨 Instance 全局冷热淘汰与保序早停语义**：不同 Instance 的候选必须在 Group 级合并比较访问时间，保证本轮 victim 允许 100% 来自同一个最冷 Instance；临界水位仅需少量请求即可恢复时，严格从全局最冷前缀开始提交。
3. **保持按需资格检查（Lazy Eligibility Check）“选满即停”不退化**：并行初筛仅在当前剩余缺口 `need = target - selected.size()` 对应的必查冷前缀范围内并发读取，不投机多读较热候选。
4. **Local 与非 Local 统一并存与分片对齐**：在稳态 Local 采样路径下利用 2 的幂分区保证同一拆分实例的 `LRUCacheShard` 不交叉，并在并行初筛与 `PendingLocationIndex` 分片上统一采用 `kDefaultMetaShardHashSeed` 低位对齐；在 Redis / 恢复期路径下多连接并行隐藏采样与初筛 `HGETALL` 的网络 RTT；在 RocksDB 下防止全表水塘抽样读放大。
5. **跨 Group 独立调度**。驱动线程和 worker 有余量时，健康 Group 可连续推进。每轮读取正式 usage 前先收割已完成的 Future，释放对应 credit。`GROUP_LRU` 的共享 `deadline` 限制候选收集，Group 槽位在 `TryReclaimOnGroup()` 完整退出时释放。
6. **单向投递与配置回退**。保留 `TryReclaimOnGroup*` 线性控制流，驱动线程将采样和并行初筛任务单向投递至 `workers_`。`cron_thread_count = 1` 且 `max_slices_per_group = 1` 时保留既有同组多实例并行采样能力。

### 2.2 非目标

- 不改变 Instance 隔离语义与 `CacheLocation` 状态机。
- 不改变 `SchedulePlanExecutor` 的异步删除生命周期、`delay_before_delete_ms` 宽限期语义与 Tair Mempool 自适应流控协议。
- 不改变既有请求级近似水位 credit 结算粒度（不引入 `SchedulePlanExecutor` 在 FreeBusy 部分 Location 先行 CAD 时的增量 credit 回调结算，既有部分 CAD 在途窗口与 `credit_deadline_` 超期后的近似记账边界保持不变）。
- 不对同一个 `MigrationManager` 的单个 `(instance_id, source, target)` 路由并发提交多个碎 `AsyncMigrationPrepareJob`。
- 不扩展 `LeaderElector` 租约失效到 `OnNoLongerLeader() -> PauseReclaimer()` 之间的服务级窗口控制，也不改变已进入 `SchedulePlanExecutor` 的在途异步删除任务自身生命周期（本次 HA 代次隔离聚焦于 `Pause -> DoCleanup -> DoRecover -> Resume` 期间的旧轮次与在途 worker 隔离）。

---

## 3. 总体架构与核心权衡

### 3.1 线程模型：`M` 个 Group 驱动线程 + `workers_` 单向投递（逻辑轮次与物理任务解耦）

```mermaid
flowchart TD
    subgraph drivers["reclaim_threads_ (M 个常驻 Group 驱动线程，默认 4)"]
        harvest["每轮派发前 HandleDelRes()<br/>同步结算已就绪 Future credit"]
        claim["Group 单飞调度表 (Per-Group Single-Flight)<br/>抢占就绪且未 in_flight 的 InstanceGroup"]
        harvest --> claim
    end

    subgraph group_pipeline["单 InstanceGroup 轮次内流水线 (驱动线程主控，阶段 1–3 共享收集 deadline)"]
        p1["阶段 1：并行采样 + worker 本地 vector 去重预排<br/>大 Local 实例按 2^m Shard 分区；多/小实例与 Redis 按任务并发"]
        p2["阶段 2：全局冷序归并<br/>丢弃分片失败的整实例，整数 instance_rank 归并并确定目标 T"]
        p3["阶段 3：网格对齐必查冷前缀 K 路并行初筛 + TouchKeys<br/>按缺口 need = T - selected 动态缩窗，凑满 T 立即早停"]
        p4["阶段 4：保序拆批复核 SubmitDelReq + TryMigrateOnGroup<br/>复用 prefetched_locations (零 Meta I/O)，逐批复查水位早停"]
        p1 --> p2 --> p3 --> p4
    end

    workers["共享 workers_ 线程池 (默认 32 线程)<br/>独立执行阶段 1 与阶段 3 叶节点任务，占用真实物理 in-flight 计数"]
    exec["SchedulePlanExecutor (默认 64 线程)<br/>异步 Get/CAS/Sync -> delay -> Delete -> CAD / Migration"]

    claim --> p1
    p1 -->|"全部采样任务，含单任务"| workers
    p3 -->|"仅并行波次，所有分片单向投递"| workers
    p4 -->|"迁移候选采样"| workers
    p4 -->|"SubmitAsync / SubmitAsyncMigrationPrepare"| exec
```

1. **跨 Group 层（`reclaim_threads_`，默认 `M = 4`）**：
   将原先单条 `reclaimer_` 升级为 `M` 条常驻 Group 驱动线程，从共享的 `GroupScheduleSlot` 表中抢占就绪的 `InstanceGroup`。**同一个 `InstanceGroup` 同一时刻最多由 1 条驱动线程执行逻辑轮次（Per-Group Single-Flight）**，不同组之间无需等待整轮结束。驱动线程共享一次 Registry 刷新得到的就绪队列，按 `next_run_time` 从早到晚稳定排序。队列耗尽后再刷新，跳过仍在执行的组。
2. **组内采用单向投递，取消 Caller-Participates**。`reclaim_threads_` 负责调度和汇总，`workers_` 只执行叶节点任务，禁止向同一线程池嵌套投递并等待。
   - **采样**。即使只有一个任务，也交给 `workers_` 执行。驱动线程通过 `wait_until(deadline)` 等待回收采样结果。这样即使第 0 片阻塞在 Redis I/O，驱动线程也能到期停止等待。首波无空闲 worker 时直接退避，跨波次等待沿用原有截止时间（见第 4.1 节）。
   - **初筛**。阶段 3 的并行波次将全部分片（含第 0 片）投递给 `workers_`。`K == 1` 和网格尾窗沿用驱动线程串行初筛，两种路径均由驱动线程按全局冷序选取候选。
   - **轮次收尾**。采样到期可停止等待，迟到结果直接丢弃，任务仍占用物理名额。已投递的初筛任务须全部返回或取消后才能释放本波缓冲区。驱动线程完成保序提交和迁移检查，退出 `TryReclaimOnGroup()` 后才释放 Group 槽位。HA 降主和停机仍须排空物理任务（见第 8 节）。
   - **白盒测试**。未调用 `Start()` 时，测试调用线程充当驱动线程，使用构造时启动的 `workers_`，执行相同的投递和等待逻辑。

### 3.2 快慢 Group 解耦与请求级近似 credit 边界

每个 `InstanceGroup` 在调度表中维护独立状态槽：

```cpp
struct GroupScheduleSlot {
    bool in_flight{false};
    std::chrono::steady_clock::time_point next_run_time{};
};
```

1. **快慢组互不阻塞**：假设 Group A 处于慢 Redis 恢复期（单轮耗时数秒），占用 1 条驱动线程和部分 worker。其余 worker 可用时，高速 Local 的 Group B 在另一条驱动线程上 1~2 ms 完成一轮后，若 `made_progress == true` 则 `next_run_time = now`，**无需等待 Group A** 即可连续执行下一轮直至水位恢复；若超水位但 `made_progress == false`，仅 Group B 自身退避 `max(sleep_interval_ms, 1ms)`。
2. **请求级近似 credit 边界与读水位前已终态销账**：
   水位计算沿用既有公式 `effective_usage = official_usage - credited_delete_bytes`。该机制本身为请求级近似记账：同一请求在 FreeBusy 重试期间若部分 Location 先完成 CAD 扣减 `official_usage` 而整笔请求 `Future` 尚未 `ready`，已完成部分在 `Future` 收尾前会被短暂双重扣减（低估水位）；请求超过 `credit_deadline_` 被 `DisableCredit` 后若最终成功，实际累计删除量也可能超过单个 batch。

   同一 Group 由单个驱动线程串行准入并逐批复查水位，避免多个线程同时提交导致重复回收。**每个驱动线程在认领就绪 Group、读取该组正式用量开启新一轮前，必须先执行一次 `HandleDelRes()`**，结算扫描时已 `ready` 或已超期的请求 credit。即使所有 Group 空闲，只要仍有在途 `delete_handlers_`，驱动线程也会按周期唤醒执行 `HandleDelRes()` 并刷新指标。

**已知问题（Known Issue）｜并发销账可能短暂高估水位**

按第 7.2 节的锁粒度，驱动线程 A 先在锁外读取 `official_usage`，再加锁读取 credit。若两次读取之间 Executor 完成删除，另一驱动线程 B 又通过全局 `HandleDelRes()` 为该组销账，A 就会用删除前的用量减去销账后的 credit。例如用量从 110 GB 降至 90 GB，credit 从 20 GB 降至 0，A 算出的有效用量仍为 110 GB，在 100 GB 的回收阈值下可能多提交删除请求。

本次误判不会造成终态计数偏差。删除和销账完成后，重新读取的水位会反映实际用量，但已提交的额外删除仍可能生效。本次保留分开读取和逐批复查的做法，不增加同步。

### 3.3 方案权衡：为什么不在分片内独立选 victim 并各自提交？

一种看似更彻底的做法是“拆成 `K` 个独立 Slice，每个 Slice 采完自己的数据后不汇合，直接独立排序、选出 `B/K` 个 victim 并各自调 `SubmitDelReq`”。本设计**明确不采用该做法**，原因是在 `GROUP_LRU` 下会导致两类实质性语义退化：

1. **多小 Instance 场景下退化回按份额淘汰热数据**：
   为避免将数百个小 Instance 切碎成 `500 × K` 次微小元数据请求，小预算 Instance 只能按整实例分配给单个工作单元。例如 4 个等权 Instance（A、B、C、D），每个采样 256 个候选，总淘汰目标 256，`K = 4`，其中 A 的全部数据远冷于 B/C/D：
   - 若 4 个 Slice 各自独立选 `256 / 4 = 64` 个 victim，分到 B、C、D 的 3 个 Slice 看不到 A 的冷数据，会各自从 B、C、D 中删掉 64 个热 key（**75% 的淘汰名额误删了热数据**），违背 `GROUP_LRU`“允许本轮 victim 100% 来自同一个最冷 Instance”的核心要求。
2. **临界水位下的并发提交抢跑**：
   即使所有 Instance 都拆入 `K` 个 Slice，当水位仅超出一小截（只需 1 个请求即可恢复水位）时，`K` 个线程并发竞争 `SubmitDelReq` 会让最先完成的线程（如混合组内响应更快的热实例分片）抢先耗尽水位 credit，删除较热数据而留下更冷数据。
3. **Redis 随机采样重 key 在仅靠 Location 级去重时会误把 `keep_both` 冷热副本同轮双删**：
   若允许两个 Slice 独立处理同一个 `(instance_id, block_key)` 并仅在 Location 层抢占去重：当某 block 同时持有 DRAM 热副本 `H` 与完整覆盖其 specs 的 SSD 冷副本 `C`（总水位超限时按 `keep_both` 规则应删 `H` 保 `C`），Slice 0 先选中 `H` 并记入 `pending_locations_`；随后 Slice 1 复核同一 block 时因忽略已在途的 `H`（见 `FilterLocIDImpl` 冷热共存判定），会误判该 block 仅剩 `C`，进而在同一轮把冷副本 `C` 也一并提交删除，同时两边都拿不到完整 key 的 `predicted_deleted_keys` credit。

阶段 2 在初筛前按 `(instance_id, block_key)` 去重，保留最新访问时间。阶段 4 复用阶段 3 的 `prefetched_locations`，按冷序提交。这样同一轮内每个 block 只有一个处理者，最冷的 Instance 可以用完整组预算。归并与准入的实际耗时取决于候选数、分片数及请求拆批情况。

---

## 4. 并发度配额与 2 的幂分片锁对齐范围

### 4.1 三层并发度配额计算

所有 Group 共享进程内的 worker 池。每个 Group 独立配置分片上限，实际并行度 `K` 随可用资源和采样预算调整。

1. **进程全局硬上限**：驱动线程池 `M = cron_thread_count`（默认 `4`）+ 工作线程池 `W = worker_size`（默认 `32`）。
2. **单个 Local 实例的分区上限与阶段 3 的初筛路数**。从本轮 Group 快照读取 `cache_config.reclaim_strategy.max_slices_per_group`（默认 `32`）。令 `G` 为已认领且尚未退出的 Group 数，`W_avail` 为空闲 worker 数。开始拆分实例采样任务和进入初筛时分别计算 `K_worker`。
   ```text
   limit    = min(W / max(1, G), W_avail, max_slices_per_group)
   K_worker = floor_pow2(max(1, limit))
   ```
   `W_avail` 扣除排队中、执行中及超时未退出的任务。驱动线程不计入并行度。分片上限在一轮内固定，实际 `K_worker` 可随资源变化。`W_avail = 0` 时计算结果为 `1`，投递仍需空闲 worker。派发前在 `schedule_mutex_` 内复核余量并登记计数（见第 8.2 节）。

   首波没有拿到 worker 时直接退避。若实例已经完成部分采样分片，下一波的空位被其他组占用，驱动线程通过 `cv_idle_` 等待空位，沿用采样开始时的 `deadline`。暂停、停机或任期失效时退出等待。`GROUP_LRU` 若已有完整且非空的实例样本，则直接用它们继续初筛，不为其他实例的剩余分片等待空位。

   对阶段 1 中单个 Local 实例 `i`（采样预算 `S_i`），其实际拆分分区数为 `K_i = floor_pow2(min(K_worker, max(1, S_i / kMinSamplesPerSlice)))`（`kMinSamplesPerSlice` 默认 `256`）：
   - 单组单个大实例，`G = 1, W = W_avail = 32, S_i = 4000`。组上限设为 `6` 时，`K_worker = K_i = 4`。使用默认上限 `32` 时，`K_worker = 32`，每片最少 256 个样本的要求使 `K_i = 8`。
   - 默认配置下 4 个 Group 同时回收，`W = 32, G = 4`，每组计算出的 `K_worker` 最多为 `8`。该值只限制单 Local 实例的分区数和初筛路数，多实例及 Redis 采样仍共享全局 worker 池。
   - 小预算实例（`S_i < 512`）或 `max_slices_per_group = 1`：`K_i = 1`（单个 Local 实例不拆多 Shard 分区），但**同一个 Group 内的多个 Instance 以及非 Local 实例的 `per_task` 分片仍继续在 `workers_` 中按既有的单实例公平在途份额 `max(1, available_at_start / plan.items.size())` 并行采样**。

### 4.2 2 的幂分区下的底层分片锁哈希来源与对齐边界

当前代码中，Local / `cached` 元数据链路涉及的多层分片锁并非全部共享同一个哈希种子：

| 分片锁 / 索引 | 分片基数（2 的幂） | 实际哈希来源 | 对齐范围 |
|---|---|---|---|
| `MetaLocalBackend` 的 `LRUCacheShard::mutex_` | `2^15`（默认 `32,768`） | `Cache` 实例自身的 `hash_seed_` | 阶段 1 按 `shard_id` 步长分区采样时，**同一拆分 Local 实例各分区的 `LRUCacheShard` 严格不交叉** |
| `MetaLocalBackend` 的 `item_mutexes_`（`ItemMutex`） | `2^16`（默认 `65,536`） | 固定常量 `kDefaultMetaShardHashSeed`（`HashKey(key)`） | 与 `Cache` seed 独立；阶段 3 按 `HashKey(key) & (K - 1)` 分桶时低位严格对齐 |
| `MetaIndexer::mutex_shards_` | `2^m`（如 `64` / `256`） | 纯 `local` 模式复用 `Cache` 的 `hash_seed_`；`cached`（如 `local + redis`）稳态模式使用 `kDefaultMetaShardHashSeed` | `cached` 稳态模式下与阶段 3 的 `HashKey(key) & (K - 1)` 分桶低位对齐 |
| `PendingLocationIndex::shards_`（本次分片化） | `2^6`（`64`） | 统一使用 `HashKey(key) & 63`（`kDefaultMetaShardHashSeed`） | 阶段 3 按 `HashKey(key) & (K - 1)`（`K <= 64`）并行查重时低位严格对齐 |

基于上述源码事实，约束 `K` 取 2 的幂的作用与承诺边界明确如下：
- **明确承诺不交叉的范围**：阶段 1 同一拆分 Local 实例内部按 `for (s = p; s < num_shards; s += K_i)` 扫描时，`LRUCacheShard` 集合严格不相交；阶段 3 中 Local 实例的并行初筛按 `HashKey(block_key) & (K - 1) == p` 分桶（与 `PendingLocationIndex` 共用 `kDefaultMetaShardHashSeed`），使组内初筛线程在 `PendingLocationIndex`、`ItemMutex` 以及 `cached` 稳态模式 `MetaIndexer::mutex_shards_` 上按低位隔离。
- **不承诺跨层全部零交叉的范围**：由于 `Cache` 自身 `hash_seed_` 与 `kDefaultMetaShardHashSeed` 不同（本次不改动 `meta` 层既有哈希种子机制），阶段 3 中 `TouchKeysForMaintenance` 访问的 `LRUCacheShard` 以及纯 `local` 模式下的 `MetaIndexer::mutex_shards_` 仍依靠各自的分片基数（如 `32,768` 个 `LRUCacheShard`）打散，实际锁竞争开销通过 11.2 节基准测试验证。

---

## 5. Local 与非 Local 采样源的统一并存设计

### 5.1 `meta` 层采样分区接口扩展

在 `src/master/meta/types.h`新增轻量分区参数，默认 `{0, 1}` 表示全分片不分区，所有既有调用方零改动兼容：

```cpp
struct ReclaimShardPartition {
    uint32_t index = 0;
    uint32_t count = 1;
};
```

`MetaIndexer::SampleReclaimCandidates` 与 `MetaStorageBackendManager::SampleReclaimCandidates` 接受默认参数 `ReclaimShardPartition partition = {}`。单分区仍走原有后端接口。多分区调用 `SampleReclaimPartition`，由 `MetaLocalBackend` 按分区限制扫描范围。后端通过以下方法声明是否允许拆分采样任务。

```cpp
virtual bool SupportsParallelReclaimSampling() const noexcept { return true; }
```

### 5.2 大/小 Instance 与不同元数据后端的任务切分

采样源由回收原因决定。索引水位超限时，Recover 期间也从常驻 Local 索引分片采样、更新访问时间，单组每轮最多 10,000 个 Key，单请求最多 1,000 个 Key。普通容量回收在 Recover 期间仍从持久层采样。并行能力检查和实际采样传递相同的 `index_only` 标志。

对于本轮 `GroupLruPlan`（或 `FairReclaimPlan`）覆盖的每个 Instance `i`（采样预算 `S_i`）：

| 场景 / 后端类型 | 阶段 1 采样任务切分方式 | 底层行为与优势 |
|---|---|---|
| **Local 大预算实例**（`PreferSingleTaskReclaimSampling() == true` 且 `K_i > 1`） | 拆分为 **`K_i` 个分片任务**（`p = 0 .. K_i-1`），每个任务采样 `S_i / K_i`（余数补齐），携带 `ReclaimShardPartition{p, K_i}`。 | `MetaLocalBackend::SelectColdestShards` 按步长 `for (s = p; s < num_shards; s += K_i)` 仅扫 `1/K_i` 分片，并将单任务 `sample_times` 缩放为 `max(1, ceil(sample_times_ / K_i))`。各分区返回的 key 集合互不重叠。 |
| **Local 小预算实例**（`K_i == 1`，如单组数百个小实例或 `max_slices_per_group = 1`） | **单实例不拆多片**，整个 Instance 作为 **1 个任务**（`partition = {0, 1}`）投入 `workers_`，**同组多个实例继续按既有轮流调度在 `workers_` 中并行采样**。 | 避免将几十个 key 的小采样切碎放大调用开销，同时保留既有同组多实例并行采样能力；采回后统一进入阶段 2 全局归并池比冷热。 |
| **Redis / AsyncRedis 恢复期实例**（`PreferSingleTaskReclaimSampling() == false` 且 `SupportsParallelReclaimSampling() == true`） | 沿用既有 `per_task`（恢复期受 `recover_sampling_size_per_task = 250` 约束）拆分为多个独立任务，受单实例在途分片上限 `max(1, available_at_start / plan.items.size())` 约束在 `workers_` 并行执行。 | 慢实例不能占满健康实例释放的 worker；各 worker 从连接池借独立连接并发执行 `RANDOMKEY` + `HMGET BP#lru_time`（恢复期叠加本地热缓存时间），阶段 2 统一去重。 |
| **RocksDB 持久采样实例**（纯 `rocksdb` 或 `cached + rocksdb` 恢复期，`SupportsParallelReclaimSampling() == false`） | `MetaRocksBackend` 返回 `false`（因其 `RandomSample` 为全表 `ListKeys` 水塘抽样），该实例整块作为 **1 个任务**采样一次。 | 防止 `K` 个线程同时全表扫 RocksDB 造成 `K` 倍读放大；`cached + rocksdb` 恢复完成后自动切回 `MetaLocalBackend` 分片并行。 |

**已知问题（Known Issue）｜Local 等额分区采样可能漏掉较冷的候选**

单个 Local Instance 拆成 `K_i` 个分区后，各分区均分采样名额。若冷数据集中在某个分区，该分区用完名额后，剩余的冷 key 就无法参与全局归并，本轮可能淘汰其他分区中较热的 key。本次保留等额分配，不跨分区调剂名额。

---

## 6. 单 Group 四阶段执行与按需早停协调

### 6.1 阶段 1：`K` 路并行采样与 Worker 内连续内存去重预排

1. 每个采样任务在 worker 线程内拿到 `ReclaimCandidateVector` 后，**直接在 worker 本地连续内存 `ReclaimCandidateVector` 上完成规范化、去重与预排序**：
   - 将非正时间戳归一化为 `0` 并统计 `invalid_time_count`；
   - 若同一 Instance 拆了多个随机采样子任务（Redis 模式），在合并该 Instance 分片结果时用连续 `vector` 按 `(block_key, lru_time_us desc)` 排序后线性扫描去重（保留最新时间），**完全移除原主线程对最多 65,536 个 key 逐个 `std::map<int64_t, int64_t>::emplace` 的红黑树节点堆分配**；Local 分片任务因 key 严格不重无需跨分片去重；
   - 每个任务退出前已按 `(lru_time_us, instance_rank, block_key)` 升序排好序（其中 `instance_rank` 为本轮计划中按 `instance_id` 字典序预计算的整数序号，消除排序比较器内高频 `std::string` 比较）。
2. **严格保持既有局部失败、共享绝对 `deadline` 与物理 in-flight 语义**：
   - **采样分片局部失败整实例丢弃**：无论同一 Instance 拆分为 `K_i` 个 Local 分片还是多个 Redis `per_task` 分片，均在阶段 1 收集齐全后才进入阶段 2；只要其中任一分片失败（`ec != EC_OK`），立即将 `state.failed` 置为 `true`、取消该 Instance 后续未开始分片并丢弃其全部已采样本，由阶段 2 按剩余健康 Instance 重算 `GroupLruBatchSize`（完全保持 `TestGroupLruFailedShardDiscardsWholeInstanceAndShrinksBatch` 契约）。
   - **共享收集截止时间**。阶段 1–3 共用 `deadline = collect_start + future_timeout_ms_`。收集器按单实例在途上限轮流派发，任一任务完成即可继续派发健康实例的分片（`TestGroupLruSlowInstanceDoesNotBlockHealthySamplingFragments`）。
   - **采样到期**。驱动线程停止派发和等待，跳过合池、全局排序、初筛及删除提交，仍完成轮转和指标统计。保留上次 `group_lru_sort_duration_us`，不新增 `timed_out_instance`。未退出任务继续占用 `in_flight_sampling_tasks_`，直至释放闭包引用（`TestGroupLruSamplingDeadlineStopsReadsAndRetainsRealInflightCount`）。初筛到期按第 6.3 节处理。

**已知问题（Known Issue）：同步 Redis I/O 可能超过收集截止时间**

当前 [RedisClient::DoConnect](../../src/master/common/redis_client.cc#L251) 在握手完成后清除普通命令的 I/O 超时。采样（`RANDOMKEY`、`HMGET`）与初筛（`HGETALL`）都可能阻塞在 [redisGetReply](../../src/master/common/redis_client.cc#L302)。`future_timeout_ms_` 只能在检查点限制后续工作，无法中断正在执行的同步 I/O。

采样到期后驱动线程可以停止等待。串行初筛和已启动的并行初筛仍需等同步 I/O 返回，因此整个 Group 轮次可能超过收集截止时间。慢任务占满 `workers_` 时，其他 Group 也可能因无空闲 worker 而退避。HA 降主 `WaitForIdle()` 和进程停机排空都要等物理任务释放 `MetaIndexer` 引用，慢 I/O 可能延长本节点降主清理和重新参选时间。

本次保留共享收集截止时间和现有采样超时处理，不拆分阶段预算。普通命令的 I/O 超时留待 RedisClient 层单独评估。

### 6.2 阶段 2：按 `(instance_id, block_key)` 唯一化与全局冷序轻量归并

驱动线程在合并同一 Instance 的多个采样子任务结果时，统一按 `block_key` 唯一化去重并**保留最新（最大）有效 `last_access_time_us`**（避免后来已变热的重复采样项按旧时间被误淘汰），随后对各有序候选段执行多路归并，生成全组唯一的全局冷序数组 `samples[0 .. U-1]`，并按实际唯一采样数 `U` 计算全局淘汰目标 `T = GroupLruBatchSize(plan, U)`。

- **同轮 `(instance_id, block_key)` 唯一处理者不变量**：经过阶段 2 去重后，任意 `(instance_id, block_key)` 在 `samples[0 .. U-1]` 中至多出现一次，阶段 3 与阶段 4 绝不会有两个并发任务同时对同一 block 执行冷热副本（`keep_both`）过滤与准入。跨轮时，`PendingLocationIndex` 仅防止重复提交同一个在途 Location。
- **归并开销**。设有序段数为 `R`，多路归并使用大小不超过 `R` 的最小堆。每次取出全局最冷的候选，并从对应段补入下一项，耗时为 `O(U log(R + 1))`。

**已知问题（Known Issue）｜同一 block 的冷热副本删除请求可能跨轮同时在途**

现有串行回收也可能出现这种情况。总水位超限时，第一轮按 `keep_both` 规则提交热副本 `H` 的异步删除，保留冷副本 `C`。若扣除在途删除 credit 后总水位仍超限，且下一轮在 `H` 删除完成前再次选中该 block，[FilterLocIDImpl](../../src/master/manager/cache_reclaimer.cc#L1719) 判断冷热副本是否共存时会跳过在途的 `H`，此时 `C` 也可能获准删除。

并行化可能缩短同一 Group 的轮次间隔，增加两笔请求重叠的机会。冷副本提前不可读可能导致缓存未命中和 KV 重算。持续超限时，即使等到 `H` 删除完成，仍处于冷序前列的 `C` 也可能被正常淘汰。本次保留同轮 block 去重和跨轮 Location 去重，不增加跨轮 block 级互斥。

### 6.3 阶段 3：与“先查最冷、选满即停”协同的网格对齐分波并行初筛

为同时保留 [Group LRU 按需资格检查](cache_reclaimer_group_lru_lazy_eligibility.md) 的严格读取上界与多线程 Location 读取吞吐，采用**“必查前缀并行 + 网格对齐尾窗收尾”**的分波初筛算法，保证在固定目标、无读取失败条件下**总读取 key 数严格不大于（`<=`）原单线程串行方案**。

1. **抽屉原理与原串行网格窗口边界**：
   - **必查前缀**：设当前已选出 `selected.size()` 个合格 block，距离目标 `T` 还缺 `need = T - selected.size()` 个。要凑够 `need` 个合格项，全局冷序中接下来的前 `need` 个候选 `[pos, pos + need)` 即使在单线程逐个检查模式下也 **100% 属于必查范围**（`need` 个位置至多产出 `need` 个合格项，串行停机位置 $i^*$ 恒满足 $i^* \ge \text{pos} + \text{need} - 1$）。
   - **避免尾波未对齐越界**：原串行方案始终沿 `window_size`（默认 `256`）的固定网格边界 `W, 2W, 3W, ...` 推进窗口。若尾波从任意 `pos` 直接重新开启一个未对齐的完整 `window_size`（如 `pos = 1000, need = 1` 时直接读 `[1000, 1256)`），就会越过原第 4 个网格窗口终点 `1024`，比原串行方案多读 `232` 个 key。
2. **网格对齐分波规则**：
   设基础窗口为 `W = window_size`（默认 `256`），当前位置 `pos` 所在原串行网格窗口的剩余尾窗长度为：
   ```text
   aligned_tail   = min(candidates.size() - pos, W - (pos % W))
   mandatory_span = min({candidates.size() - pos, need, K * W})
   ```
   每轮迭代按 `need` 与 `aligned_tail` 的关系二选一：
   - **分支 A：必查前缀并行波次（当 `need > aligned_tail` 时）**：
     取 `wave_span = mandatory_span`（严格不超过 `need`），将 `[pos, pos + wave_span)` 分给 `K` 个线程并行读取初筛，`pos` 推进至 `pos + wave_span`。因 `wave_span <= need`，本波读取的每一个 key 都严格位于串行停机点之前，**0 多读**。
   - **分支 B：网格对齐尾窗收尾（当 `need <= aligned_tail` 时）**：
     此时剩余缺口已落入当前对齐网格尾窗 `[pos, pos + aligned_tail)`（长度 `<= W`）之内，直接以 `window_end = pos + aligned_tail` 复用原单窗口按 Instance 按需读取与 `prioritize_location_waiter` 早停逻辑：
     - 例如单 Instance、`U = 4000, T = 1000, W = 256, K = 4` 且仅第 1 个候选不合格：第 1 波（`need = 1000 > 256`）并行读 `[0, 1000)` 得 999 个；第 2 波（`pos = 1000, need = 1 <= aligned_tail = 24`）进入分支 B，仅读取对齐尾窗 `[1000, 1024)` 的 **24 个 key**，总读取 `1000 + 24 = 1024` 个，与原串行 4 窗口完全一致；多 Instance 交错时若 `[1000]` 命中即停，还会跳过 `[1001, 1024)` 中尚未触发读取的其他 Instance。
     - 例如均匀 **60% 合格率**（`U = 4000, T = 1000, W = 256, K = 4`）：
       - 第 1 波（`pos = 0, aligned_tail = 256, need = 1000 > 256`）：并行读 `[0, 1000)`（1000 个）→ 得 600 个（累计 600）；
       - 第 2 波（`pos = 1000, aligned_tail = 24, need = 400 > 24`）：并行读 `[1000, 1400)`（400 个）→ 得 240 个（累计 840）；
       - 第 3 波（`pos = 1400, aligned_tail = 136, need = 160 > 136`）：并行读 `[1400, 1560)`（160 个）→ 得 96 个（累计 936）；
       - 第 4 波（`pos = 1560, aligned_tail = 1792 - 1560 = 232, need = 64 <= 232`）：读对齐尾窗 `[1560, 1792)`（232 个，产出约 139 个 `>= 64`）即凑满 `1,000` 停止，总读取 `1000 + 400 + 160 + 232 = 1792` 个（恰好等于原串行 7 个 256 窗口 `7 × 256 = 1792`，后续 `[1792, 4000)` 共 2,208 个较热 key 全部免读）。
3. **并行波次内的无锁分桶执行**：
   在分支 A 的 `[pos, pos + wave_span)` 内（当 `K > 1` 时投递至 `workers_` 并行执行，`K == 1` 时直接在驱动线程按既有顺序执行）：
   - **Local 实例**：按 `(instance_index, HashKey(block_key) & (K - 1) == p)`（使用 `kDefaultMetaShardHashSeed`）分入至多 `K` 个任务，由 `workers_` 并行调用 `FilterLocIDImpl(eligibility_only=true, maintenance_read=true)`（含 `GetLocationMapsForMaintenance` 与无可删副本 key 的 `TouchKeysForMaintenance`），在 `PendingLocationIndex`、`ItemMutex` 及 `cached` 模式 `MetaIndexer::mutex_shards_` 上按 2 的幂低位对齐（见 4.2 节）；
   - **Redis / 非 Local 实例**：按 `(instance_index, 子批)` 分发给 `K` 个线程，通过连接池多连接并发执行 `HGETALL` pipeline；
   - 各线程将各自负责位置的合格标记与预取的 `CacheLocationMap` 写入预分配数组 `eligible[offset]` 与 `window_locations[offset]` 的**独立下标槽位**（下标互不相交，写入全程无锁）；
   - 收齐本波结果后，驱动线程先按 Instance 汇总各子批状态。任一子批读取失败或返回长度不符时，剔除该 Instance 的本波结果及此前在 `selected`、`overflow` 中的候选，只扣减一次该实例的样本数，沿用 `trim_selection` 重算目标。随后按全局冷序收集 `selected`，保留可供 `refill` 复用的已读结果。
4. **初筛截止时间与轮转**。每个子批在调用 `FilterLocIDImpl` 前检查截止时间，返回时立即记录是否超时及成功检查的 key 数。到期后停止发起新读取。驱动线程按各子批实际返回时间汇总，避免慢分片使整波结果被判超时。
   - 已正常选满的结果可继续提交。初筛因到期中断时，仅保留截止前已完整检查（`checked == sampled`）且无失败的 Instance，按剩余样本重算目标，复用已读结果。暂停或停止时放弃未提交结果。
   - 仅当回收器仍在运行且未暂停时，才对截止前发起、返回时已到期的初筛读取设置 `rotation.timed_out_instance`。同波多个实例超时时，按超时子批在全局冷序中的首个位置选一个。下一轮仍采样，若另有完整非空样本才让出一次。

### 6.4 阶段 4：保序拆批提交与分层迁移收尾

1. **保序拆批复核与 `SubmitDelReq`**：
   全组共用阶段 2 按唯一采样数 `U` 计算的单一 block 预算 `T = GroupLruBatchSize(plan, U)` 与单一 Group 级请求尝试上限 `max_delete_requests_per_round`（不按分片拆分取整或保底；每次非空请求尝试均递增 `attempted_requests`，`SchedulePlanExecutor` 拒绝亦计入尝试次数，保持既有请求上限契约）。驱动线程沿 `selected` 全局冷序按连续同 Instance 段拆批，调用 `FilterLocIDImpl(eligibility_only=false)`（直接复用阶段 3 预取的 `prefetched_locations`，**零元数据读取 I/O**），调用 `SubmitDelReq` 异步入队 `SchedulePlanExecutor`，每成功接纳一批立即复查 Group 水位，水位恢复或触发范围变化即刻停止——保证最冷前缀优先淘汰，且不因并行化引入同组并发重复准入造成的额外超调（保持与原单线程一致的请求级近似 credit 收敛语义）。
2. **顺次执行 `TryMigrateOnGroup`**：
   回收准入完成后，驱动线程按既有条件调用 `TryMigrateOnGroup`。即使回收采样超时或没有删除请求获准，仍检查迁移策略。迁移候选采样也单向投递至 `workers_`，单任务走相同路径。驱动线程按实例、路由组装完整的 `AsyncMigrationPrepareJob`，快照排除取快照时仍在途的 Location。其他驱动线程可能已收割本轮中提前完成的删除，已销账的 Location 不再出现在快照中。

### 6.5 `USAGE_PROPORTIONAL` 与 `FIXED_PER_INSTANCE` 的并行化

两种策略都只在当前 Instance 内并行采样。Local 按 shard 分区，Redis 按 `per_task` 拆分请求。驱动线程合并分片后按 `block_key` 去重，保留最大的 `last_access_time_us`，再按冷序选出本实例的 Top-B，过滤 Location 并提交。各实例独立选取候选，不跨实例比较时间戳，也不提前采样后续实例。

- `USAGE_PROPORTIONAL` 按用量分配预算，依照 `PrepareFairExecutionOrder` 生成的顺序逐个处理实例。每次尝试后将该实例移至队尾，即使本次没有提交删除请求。水位恢复或触发范围变化时停止本轮。
- `FIXED_PER_INSTANCE` 按实例列表顺序使用固定预算，在处理每个实例前复查水位，水位恢复时停止本轮。

---

## 7. 共享状态并发设计与锁粒度分析

对标 [性能指南](../develop/performance_guidelines.md) 强制要求 1（**禁止在逐 key / 逐 location 循环内反复争抢全局锁**），在跨 Group 多驱动线程并发下，对 `CacheReclaimer` 内部共享状态做如下最小同步改造，**保留原有核心成员变量名以兼容既有单元测试**。

### 7.1 `PendingLocationIndex`：64 个缓存行对齐（`alignas(64)`）哈希分片桶

`PendingLocationIndex` 被多个并发 Group 驱动线程、组内并行初筛 worker 以及 `HandleDelRes()` 共同读写，将其从单张无锁 `unordered_map` 改造为 `64` 个独立分片桶：

```cpp
struct alignas(64) PendingShard {
    mutable std::mutex mutex;
    std::unordered_map<std::string, BlockMap> by_instance;
};
std::array<PendingShard, 64> shards_;
std::atomic<size_t> total_count_{0};  // 每个批次只更新一次
```

- **分片寻址**：统一使用 `HashKey(block_key) & 63`（`kDefaultMetaShardHashSeed` 低 6 位）选桶。由于 `64` 为 2 的幂，同一 Local Instance 在阶段 3 按 `HashKey(block_key) & (K - 1)`（`K <= 64`）分片并行初筛查询 `Contains` 时，不同 worker 线程访问的 `PendingShard` 桶严格错开，**组内初筛查重零撞锁**。
- **批级分组加锁**：`InsertBatch`、`EraseBatch`、`SnapshotPendingLocations` 及初筛批量查重均先按 `0..63` 桶号归组或逐桶短持锁，不在内层 spec 循环反复加解锁。
- **`alignas(64)` 消除伪共享**：每个 `PendingShard` 独占整数条 64 字节 CPU 缓存行，避免相邻分片锁落入同一 Cache Line 引起多核缓存失效颠簸。

### 7.2 `state_mutex_` 与 `metrics_mutex_`：批级短锁、锁外聚合与锁外指标上报

为兼容既有白盒单测对成员变量名的直接访问并避免全局锁成为瓶颈，使用 `std::mutex state_mutex_` 仅在**批级低频边界**保护以下内存账本（单次持锁仅做定长数组/整数加减与链表指针摘挂，锁内**零 I/O、零 `MetaIndexer` 遍历、零 `MetricsRegistry` 访问**）：
- `delete_handlers_`（受 `pending_delete_handler_limit` 默认 `1024` 封顶）、`pending_delete_handler_count_`、`pending_delete_bytes_`
- `credited_delete_bytes_by_group_`、`predicted_deleted_keys_by_group_`、`pending_quota_by_group_type_`
- `index_rounds_` 按组的索引预算对象登记。驱动先占一个计数，每批获准删除随 `DeleteHandler` 一起登记并加一，驱动提交结束后释放自己的计数。提前完成的请求不会提前结束整轮。超时只结算一次索引任务，硬额度与待删记录仍等删除终态释放。

最后一个计数归零后，在锁外刷新或延后索引回收，完成后才在锁内移除轮次，避免重复使用旧水位。组的索引回收仍在途时，驱动仍检查迁移条件。

另设独立的 `std::mutex metrics_mutex_` 专门保护 `reported_group_type_metric_keys_`、`reported_group_metric_keys_` 及向 `MetricsRegistry` 的带标签 Gauge 上报，使其与水位读取和任务提交解耦。

锁内外职责切分：
1. **`GetWaterLevelExceed()`**：`GetGroupUsageData()`（`O(Instance 数 × Storage Type 数)` 遍历 `MetaIndexer` 与 `MetaIndexerManager` 共享锁汇总正式用量）**完全在 `state_mutex_` 锁外并行执行**；仅在扣减本组在途 credit 时短拿 `state_mutex_` 拷贝本组 `BytesByStorageType`（10 个 `uint64_t`）与 `predicted_deleted_keys` 后立即解锁，不同 Group 之间的水位计算互不串行化。
2. **`SubmitDelReq()`**：锁外完成请求构造、`DeleteAdmission::TryReserve` 与 `sched_plan_executor_->SubmitAsync`。当 `accepted == true` 时，**严格固定操作顺序**：① 先在 `state_mutex_` 锁外调用 `pending_locations_.InsertBatch()` 完成待删 Location 登记；② 再短拿 `state_mutex_` 将 `DeleteHandler` 挂入 `delete_handlers_` 并累加 `credit / pending_quota / pending_delete_handler_count_ / pending_delete_bytes_`；③ 释放 `state_mutex_` 后执行日志与 `EventManager::Publish`。该顺序保证任意其他线程在 `HandleDelRes()` 中观测到该 `DeleteHandler` 并执行 `EraseBatch()` 必然发生在 `InsertBatch()` 完成之后（严格 happens-before），即使 Executor 在 `SubmitAsync` 返回前已快速完成 `Future`，也不会出现先 `EraseBatch` 后 `InsertBatch` 的残留 `pending` 泄漏，且 `accepted == false` 时无需回滚。
3. **`HandleDelRes()`**：不使用 `try_to_lock` 跳过（避免另一线程正在扫描链表前半段时当前线程跳过收割，导致已 `ready` 任务的旧 credit 与已下降的 `official_usage` 叠加扣减），而是持 `state_mutex_` 执行非阻塞扫描：对 `PollAsyncDeleteStatus == ready` 的节点非阻塞取出结果（若异常非终态则仅 `DisableCredit` 并保留节点；若正常终态则扣减 `credit` / `pending_quota` 等内存账本并摘入局部变量 `completed` 队列），同时处理超期节点的 `DisableCredit`；**释放 `state_mutex_` 后**，遍历局部 `completed` 队列依次执行 `reservation_->Finish()`、`pending_locations_.EraseBatch()`、完成/失败日志输出，以及锁外 `UpdateAsyncDeleteMetrics()`。
4. **`UpdateAsyncDeleteMetrics()`（锁内拷快照，锁外写 `MetricsRegistry`）**：先用 `metrics_mutex_` 串行化各次上报，避免旧快照覆盖新值。短拿 `state_mutex_` 将标量汇总值及当前活跃 `(group, storage_type, credit, quota)` 拷贝为扁平局部 `std::vector` 快照后立即释放 `state_mutex_`；随后在 `metrics_mutex_` 保护下完成 `reported_*_metric_keys_` 差集清零、`MetricsTags` 字符串构造与 `metrics_registry_->GetGauge(..., tags)` 写入，避免在 `state_mutex_` 内执行红黑树分配和 `MetricsRegistry` 访问。

**轮转状态与调度槽位共用 `schedule_mutex_`**。该锁保护 `fair_rotation_by_group_` 和 `group_lru_rotation_by_group_` 两张外层表的查找、插入与删除。驱动线程独占本组轮转状态，结束所有访问后才清除 `in_flight`。`PruneFairRotationStates()` 仅使用通过第 8.2 节代次复核的完整 Registry 快照，在锁内检查并清理快照中缺失的 Group。**若 `slot.in_flight == true`，保留槽位和轮转状态，待下次刷新时重新判断。**

### 7.3 其余并发安全与热路径锁优化

1. **消除 `FilterLocIDImpl` 每批获取 `RegistryManager` 全局读锁**：驱动线程和工作线程在执行期间绑定只读 `RoundContext`，`FilterLocIDImpl` 复用其中的 Group 快照，省去每批初筛/复核开头调用 `registry_manager_->GetInstanceGroup()` 产生的 `RegistryManager::mutex_` `shared_lock` 争抢。
2. **`CacheReclaimer::GenTraceID()` 线程安全**：将函数内非线程安全的 `static std::mt19937_64 rng` 改为 `thread_local`。
3. **30 秒限频告警原子化**：将 `next_group_lru_timeout_warning_` 改为 `std::atomic<int64_t>`（存储 `steady_clock` 微秒时间戳，通过 `compare_exchange_strong` 抢占日志输出权）。

---

## 8. HA 降主排空、任期代次隔离与进程停机生命周期

### 8.1 真实 HA 降主调用链与跨任期 ABA 风险

需要注意，**HA 降主路径不会调用 `CacheReclaimer::Stop()`**（`Stop()` 仅在进程退出、`CacheManager::~CacheManager()` 析构时调用）。`Server::OnNoLongerLeader()` 的实际调用链为：

```text
Server::OnNoLongerLeader()
  -> RequestStopCacheGarbageCollector() & RequestStopIdleInstanceReclaim()
  -> PauseReclaimer()                      // 非阻塞：Deletes().SetPaused(true) + reclaimer_->Pause()
  -> DisableLeaderOnlyRequests() & WaitForAllLeaderOnlyRequestsToComplete()
  -> JoinCacheGarbageCollector()
  -> WaitReclaimerIdle()
  -> StopReplicationTrigger() & JoinIdleInstanceReclaim() & StopMigrationManager()
  -> CacheManager::DoCleanup()             // 清理 MetaSearcherManager / MetaIndexerManager
  -> RegistryManager::DoCleanup()
```

若仅靠 `Pause()` 置 `pause_flag_ = true` 而不在 `DoCleanup()` 前排空在途轮次、也不绑定任期 `generation`，多线程并发下会暴露跨任期 ABA 问题：
- 旧任期某个驱动线程或协作 worker 正在执行慢后端（如 Redis）读取，尚未走到 `DeleteAdmission::TryReserve`；
- 节点发生 `Pause -> DoCleanup` 并快速重晋升为 Leader 执行 `DoRecover -> Resume`（`pause_flag_` 重新变回 `false`）；
- 旧任务从慢读取返回，仅检查 `IsPaused() == false` 会误判仍处于活跃状态，进而拿着旧任期的陈旧候选去申请新任期的 `DeleteReservation`（现有 `DeleteAdmission::generation` 只能使已签发的旧 Reservation 失效，无法拦截尚未申请 Reservation 的旧候选）。

### 8.2 两阶段暂停排空（`Pause` + `WaitForIdle`）与暂停期 Future 收割

对称对齐 `CacheGarbageCollector` 的 `RequestStop() + Join()` 两阶段设计，在 `CacheReclaimer` 与 `CacheManager` 增加显式的排空接口（保持 `Pause()` 本身非阻塞，兼容回调钩子内调用及 `OnNoLongerLeader` 首部快速关门）：

1. **`Pause()`（非阻塞发信号 + 推进代次）**：
   - 持有 `schedule_mutex_` 时设置 `pause_flag_ = true`，同时递增 `reclaim_generation_`。每次 `Pause()` 或 `Stop()` 都推进一次代次。
   - 调用 `cv_job_state_.notify_all()` 并唤醒所有等待采样或初筛结果的线程，使其及时检查暂停状态。已进入同步 I/O 的任务仍需等待调用返回（见第 6.1 节）。
2. **`WaitForIdle()`（在 `DoCleanup()` 前无豁免排空全部在途轮次与 worker 引用）**：
   - 在 `Server::OnNoLongerLeader()` 的 `JoinCacheGarbageCollector()` 之后、`CacheManager::DoCleanup()` 之前调用 `cache_manager_->WaitReclaimerIdle()`（并在 `CacheManager::DoCleanup()` 入口幂等调用 `PauseReclaimer() + WaitReclaimerIdle()` 兜底）；
   - **取消超时采样 worker 的排空豁免**：`MetaIndexer::~MetaIndexer()` 析构时会调用 `SaveMetaData()` 将 `key_count`、`location_count`、`storage_usage_data` 无任期校验地写回 Redis 同名 metadata key；若允许旧任期超时 worker 持有最后一个 `shared_ptr<MetaIndexer>` 跨过 `WaitForIdle()` 并在新任期 `DoRecover()` 之后才析构，旧实例的 `SaveMetaData()` 会覆盖新任期的统计数据。因此 `WaitForIdle()` 的完成条件严格定义为：
     ```text
     !refreshing_ && active_driver_rounds_ == 0 && in_flight_sampling_tasks_ == 0 && active_filter_tasks_ == 0
     ```
   - 驱动线程在认领 Group 前就会解锁调用 `ListInstanceGroup()`。这段时间由 `refreshing_` 标记。若返回时因暂停或代次失效而丢弃快照，清除标记后唤醒排空等待者和其他驱动线程。
   - **协作任务入队前计数，闭包销毁后减计数**。排空计数覆盖排队中、执行中以及超过收集截止时间仍未返回的采样和初筛任务。任务完成、取消或入队失败时，先在锁外销毁闭包（`task = nullptr`）并释放捕获的 `MetaIndexer` 引用，再减计数并通知 `WaitForIdle()`。计数更新与排空条件检查共用 `schedule_mutex_`。
3. **代次捕获、快照使用与 Group 认领**
   - **读取快照前**，驱动线程在 `schedule_mutex_` 内检查 `job_state_flag_ && !pause_flag_`，通过后在同一临界区捕获 `{reclaimer_gen, admission_gen}`，解锁后调用 `ListInstanceGroup()`。`Resume()` 也在该锁内清除暂停标志，避免驱动线程在暂停期间捕获新代次并读取旧配置。恢复后的首次调度与启动时一样等待一个 `sleep_interval_ms`，避免唤醒所有驱动线程立即抢在本地回填前按恢复期预算发起回收。回填时间仍可能超过该间隔，此时沿用原恢复期预算。
   - **刷新调度表、清理轮转状态或认领 Group 前**，在 `schedule_mutex_` 内复核运行状态、暂停标志、`reclaim_generation_ == reclaimer_gen` 和 `Deletes().Accepting(admission_gen)`。复核失败即丢弃快照。复核与相应操作在同一临界区完成，认领时同时设置 `slot.in_flight = true` 并递增 `active_driver_rounds_`。
   - `TryReclaimOnGroup()` 完整退出时（含迁移检查），在同一锁内清除 `slot.in_flight`、递减 `active_driver_rounds_` 并通知 `WaitForIdle()`。Registry 查询和后端 I/O 均在锁外执行。
4. **暂停期间持续收割已完成 Future**：
   - `IsPaused() == true` 期间，驱动线程不认领任何 `InstanceGroup`、不发起新采样或删除提交，但仍按 `sleep_interval_ms` 周期调用 `HandleDelRes()`，确保暂停前已提交到 `SchedulePlanExecutor` 的在途 `DeleteHandler` 在完成或经 Executor 取消收敛后及时释放 `pending_locations_`、`credited_delete_bytes_by_group_` 与 `pending_quota` 并刷新指标。

### 8.3 双层 `generation` 绑定与 HA 保证边界

为彻底消除 `Pause -> Cleanup -> Recover -> Resume` 的 ABA 窗口，每轮 Group 回收将认领前捕获的双层代次快照 `{reclaimer_gen, admission_gen}` 贯穿全链路：

1. **全阶段代次门禁替代单纯 `!IsPaused()` 检查**：
   采样、归并、初筛波次前后、每批 `SubmitDelReq` 及 `TryMigrateOnGroup` 统一检查：
   `IsRunning() && !IsPaused() && reclaim_generation_.load() == reclaimer_gen && Deletes().Generation() == admission_gen`；任一代次变化立即放弃当前轮次所有未提交候选。
2. **`DeleteAdmission::TryReserve` 原子校验期望 `generation`**：
   为 `DeleteAdmission::TryReserve` 增加 `expected_generation` 可选参数（默认兼容旧调用），在 `DeleteAdmission::mutex_` 锁内原子校验 `!paused_ && expected_generation == Generation()` 才签发 `DeleteReservation`。即使某个旧线程在检查门禁后与 `SubmitDelReq` 之间跨越了一次完整的降主再晋升，`TryReserve` 也会在锁内因 `admission_gen != Generation()` 原子拒收，杜绝旧任期候选消耗新任期删除额度。
3. **本次 HA 安全保证的范围说明**：
   `LeadershipLostHandler` 关闭业务入口并暂停回收。`OnNoLongerLeader()` 再次暂停，等待组列表刷新、驱动和 worker 退出本轮，随后清理旧任期。晋升时，`OnBecomeLeader()` 在 `RunIfCurrentPromotionValid()` 内调用 `ResumeReclaimer()`。除轮次和准入代次外，`IsPaused()` 检查可用主节点任期，`GROUP_LRU` 在选取候选时记录任期，提交前再次校验。已接纳的异步删除仍由 Executor 按主线的取消和限时排空流程处理。

**已知问题（Known Issue）｜降主时已标记删除的副本可能保留**

如果旧主已把 Location 标为 `CLS_DELETING`，但执行延迟删除前失权，原有 Executor 会取消该批任务并保留目标。Future 终态会释放本地 pending、credit 和重试内存，无法据此判定共享元数据及物理副本已经清理。新主正常回收会跳过这些 Location。开启后台 GC 和组级 `gc_deleting_cleanup_enabled` 后，支持幂等删除的后端可由 GC 按既有规则补偿清理。跨任期接管或回滚属于[异步删除 V1 的非目标](cache_reclaimer_async_delete.md#22-v1-非目标)，需单独设计。

### 8.4 进程退出 `Stop()` 强排水

进程停机调用 `Stop()` 时，持有 `schedule_mutex_` 设置 `job_state_flag_ = false` 并递增 `reclaim_generation_`，解锁后唤醒全部 `reclaim_threads_` 并依次 `join()`，等待剩余物理任务退出后清理轮转与调度表。析构时再停止并 `join()` 全部 `workers_`。

---

## 9. 配置与兼容性

| 配置项 | 默认值 | 作用域 | 说明 |
|---|---:|---|---|
| `kvcm.cache_reclaimer.worker_size` | `32` | 进程，重启生效 | 所有组共享的 `workers_` 线程数。 |
| `kvcm.cache_reclaimer.cron_thread_count` | `4` | 进程，重启生效 | 常驻 Group 驱动线程数，取值 `1–32`。设为 `1` 时跨组顺序调度。 |
| `cache_config.reclaim_strategy.max_slices_per_group` | `32` | InstanceGroup，可热更新 | 取值 `1–64`。限制单个 Local 实例的采样分区数和 `GROUP_LRU` 并行初筛路数。设为 `1` 时保留同组多实例及非 Local `per_task` 并行采样能力。 |
| `client_max_pool_size` | `32` | 每个元数据 Redis 后端，初始化时读取 `storage_uri` | 同步 Redis 的读写连接池上限或异步 Redis 的读连接池上限。后台回填也会借用连接，32 路初筛同时回查 Redis 时仍可能等待。 |

- **配置来源**。`CacheReclaimStrategy` 的 Proto 字段 10 与 Registry JSON 同名。缺省或 `0` 归一化为 `32`，超过 `64` 拒绝。Registry 已保存的有效非零值保持不变。只在组策略中配置该上限，无同名进程配置或环境变量。
- **在线更新**。`UpdateInstanceGroup` 替换组配置。`ReclaimCron` 下次通过 `ListInstanceGroup()` 刷新快照后，新轮次使用新值，已排队和执行中的轮次沿用原快照。`GROUP_LRU` 在候选池中保留上限，供采样、初筛和补选使用。其他回收策略和迁移采样从同一轮次快照取值。
- **客户端兼容性**。直接用 HTTP 或 gRPC 更新需提交完整配置。旧客户端若丢失该字段，上限恢复为 `32`。`kvcm_ops update_instance_group` 省略 `--max_slices_per_group` 保留现值，传 `0` 恢复默认值。
- **监控大盘兼容性**：本设计**不删除、不重命名任何既有监控指标**。阶段耗时与年龄 Gauge 反映最近一次上报的轮次，多个驱动线程可交替更新。

---

## 10. 代码改动清单（最小范围）

| 模块 | 文件 | 改动内容 |
|---|---|---|
| `meta` | `src/master/meta/types.h` | 定义 `ReclaimShardPartition { index, count }` |
| `meta` | `src/master/meta/meta_storage_backend.h`、`meta_indexer.h/.cc`、`meta_storage_backend_manager.h/.cc` | `SampleReclaimCandidates` 增加默认参数 `ReclaimShardPartition = {}`，新增 `SupportsParallelReclaimSampling(bool index_only = false)` |
| `meta` | `src/master/meta/meta_local_backend.h/.cc`、`meta_rocks_backend.h` | `MetaLocalBackend::SelectColdestShards` 按 `partition` 步长扫描并按 `1/K` 缩放 `sample_times`；`MetaRocksBackend::SupportsParallelReclaimSampling()` 返回 `false` |
| `manager` | `src/master/manager/cache_reclaimer.h/.cc`、`cache_reclaimer_group_lru.cc`、`delete_admission.h/.cc` | 1. `reclaim_threads_` 多驱动线程 + Per-Group 单飞无屏障调度 + 逻辑轮次与物理任务解耦；<br>2. `Pause()` 代次递增 + `WaitForIdle()` 排空 + 双层 `generation` 门禁（含 `DeleteAdmission::TryReserve` 锁内 `expected_generation` 原子校验）+ 暂停期持续 `HandleDelRes()`；<br>3. 阶段 1（2 的幂分片/多实例向 `workers_` 单向投递，移除 `DoKeySamplingWithSize` 单任务直接采样分支 + worker 内 `vector` 去重预排 + 保持既有整实例失败丢弃与共享 `deadline` 语义）；<br>4. 阶段 2（整数 `instance_rank` 全局冷序归并，全组共享单一 block 预算与 `max_delete_requests_per_round` 请求预算）；<br>5. 阶段 3（网格对齐必查前缀 `K` 路按 `HashKey` 分桶并行初筛）；<br>6. `PendingLocationIndex` 64 个 `alignas(64)` 分片桶、`state_mutex_` 批级短锁 + `metrics_mutex_` 锁外指标上报、消除 `FilterLocIDImpl` 的 `RegistryManager` 读锁、`GenTraceID` `thread_local` 与超时告警原子限频 |
| `service` / `manager` | `src/master/service/server_config.h/.cc`、`server.cc`、`src/master/manager/cache_manager.h/.cc`、`docs/configuration.md` | 注册并透传 `cron_thread_count`，在 `Server::OnNoLongerLeader()` 与 `CacheManager::DoCleanup()` 接入 `WaitReclaimerIdle()` |
| `config` / `protocol` / `service` / `kvcm_ops` | `cache_reclaim_strategy.h/.cc`、`admin_service.proto`、`manager_message_proto_util.cc`、`package/kvcm_ops/kvcm/instance_group/` | 按 InstanceGroup 校验、持久化并透传 `max_slices_per_group`，支持在线更新 |
| `test` | `src/master/meta/test/meta_local_backend_test.cc`、`src/master/manager/test/cache_reclaimer_test.cc` | 分区采样不重叠与深度对齐单测、`GROUP_LRU` 跨小实例精确淘汰回归、临界水位单批保序恢复、网格对齐动态缩窗零多读验证、多 Group 快慢隔离、HA 降主 `Pause + WaitForIdle` 排空与 `Pause -> Resume` 跨任期 `generation` 防 ABA 提交单测 |

---

## 11. 验证与测试计划

### 11.1 单元测试

1. **`MetaLocalBackend` 分区采样正确性**：
   - 验证 `K_i = 2, 4, 8` 时，各分区 `0 .. K_i-1` 返回的 key 集合两两交集严格为空，且所属 LRU `shard_id & (K_i - 1) == p`；
   - 在 `S_i = 4096`、`sample_times = 1024` 且各分区有足够多的非空 shard、每个 shard 至少有 4 个 key 时，验证各分区合计采样 1024 个 shard、每个 shard 取 4 个 key，与 `K_i = 1` 对齐，且采样全程保持 no-touch。
   - 在同一 Local Instance 内构造冷数据分布均匀和集中两种场景，固定总采样预算，对比 `K_i = 1` 与 `K_i = 4` 的冷候选覆盖率和最终淘汰集合。
2. **`GROUP_LRU` 跨小 Instance 全局冷热淘汰精度与 Group 请求预算回归（防独立 Slice 退化）**：
   - 构造 4 个等权小 Instance（A、B、C、D 各采样 256 个候选，`B_cfg = 64, K = 4`），A 全部候选冷于 B/C/D：验证本轮 256 个淘汰目标 **100% 选自 A，B/C/D 淘汰数为 0 且不触发多余初筛读取**；
   - 构造临界超水位场景（仅需 1 个请求 batch 即可恢复水位）：验证开启 `K = 4` 后始终淘汰全局最冷前缀，不存在较热实例抢先耗尽 credit；
   - `TestParallelGroupLruRejectedRequestConsumesOnlyAttempt` 覆盖 `K = 4` 且 `max_delete_requests_per_round = 1`，即使首个非空请求被 Executor 拒绝，全组也不能再尝试第二个请求。
3. **按需初筛（Lazy Eligibility）网格对齐动态缩窗与零多读验证**：
   - 100% 合格场景（`U = 4000, T = 1000, K = 4`）：验证 1 波并行完成初筛，`group_lru_eligibility_read_key_count == 1000`，后 3,000 个较热 key 零读取；
   - 首项不合格边界回归（`U = 4000, T = 1000, W = 256, K = 4`，仅 `samples[0]` 不合格）：验证第 1 波读 `1000` 个、第 2 波按网格对齐尾窗仅读 `24` 个（`[1000, 1024)`），总读取严格等于 `1024`（不越界多读至 `1256`）；
   - 部分合格与多实例交错场景：验证在固定目标、无读取失败条件下，总读取 key 数严格不大于（`<=`）原单线程串行方案，且不可删前缀正常完成 `TouchKeysForMaintenance`。
4. **单大 Instance 多分片并行、Redis 重复采样 `keep_both` 保护与 RocksDB 防读放大**：
   - `TestGroupSliceLimitChangesOnNextRegistrySnapshot` 让 A 组在采样期间从 `1` 更新到 `6`，当轮继续串行初筛，下轮按 4 个分区采样并启用并行初筛。B 组两轮均用 2 个分区。另覆盖 JSON、Proto、CLI 和 Registry 重启恢复的默认值与显式值。
   - 构造 `1 Group × 1 大 Local Instance`，开启 `max_slices_per_group = 4`，验证阶段 1 与阶段 3 均拆分为 4 路并行完成且无重复提交；
   - 模拟 Redis 多采样任务对同一 `keep_both` 双副本 block（热副本 `H` + 冷副本 `C`）返回重复 key 且携带不同访问时间：验证去重后保留最新访问时间，且单轮仅淘汰热副本 `H`、完整保留冷副本 `C`（覆盖 `GROUP_LRU` 与 `USAGE_PROPORTIONAL` / `FIXED_PER_INSTANCE`）；
   - 验证 `SupportsParallelReclaimSampling() == false`（RocksDB）时单轮每 Instance 仅触发 1 次 `SampleReclaimCandidates`。
5. **单向投递、局部失败、共享 `deadline` 与 `1/1` 回退**
   - 记录驱动线程和 worker 的线程 ID。验证单任务采样、迁移采样及并行初筛的全部分片均在 `workers_` 执行。线程池饱和时驱动线程不接手采样，仍有空闲 worker 时健康 Group 可连续回收并正常销账。
   - 验证分片失败整实例丢弃并缩批、慢实例不阻塞健康实例分片派发、采样到期停止等待且保留真实在途计数（`TestGroupLruFailedShardDiscardsWholeInstanceAndShrinksBatch`、`TestGroupLruSlowInstanceDoesNotBlockHealthySamplingFragments`、`TestGroupLruSamplingDeadlineStopsReadsAndRetainsRealInflightCount`）。
   - 同波初筛中让 A 跨过截止时间，B 在截止前查完全部样本。验证仅按 B 重算目标并提交，A 的迟到结果不入选。分别阻塞初筛和 `TryMigrateOnGroup()`，验证同组在本轮退出前不会被再次认领。
   - 验证 `cron_thread_count = 1, max_slices_per_group = 1` 时，同组多个 Instance 仍在 `workers_` 中并行采样，初筛按原顺序串行执行。
6. **分层迁移协同、`InsertBatch / EraseBatch` 并发顺序与暂停期 Future 收割**：
   - 验证 `TryMigrateOnGroup` 快照包含本轮已准入且仍在途的 Location；
   - `TestImmediateDeleteCompletionDuringConcurrentHarvestLeavesNoPendingState` 模拟 `SubmitAsync` 立即返回已完成的 Future，另一线程并发循环调用 `HandleDelRes()`。收尾后检查 pending、credit 和预留配额均已释放。
   - 验证 `IsPaused() == true` 期间，暂停前已提交的 `DeleteHandler` 完成后仍能被 `HandleDelRes()` 正常收割并释放 `pending_locations_` 与 credit；
   - 高并发运行中反复调用 `Pause() / WaitForIdle() / Resume() / Stop()`，配合 ASAN / TSAN 验证无数据竞争、无死锁。
7. **HA 降主慢 worker 无豁免排空与 `MetaIndexer` 引用释放**：
   - 在首次 `ListInstanceGroup()` 返回前暂停，验证 `WaitForIdle()` 等到查询返回并丢弃快照后才放行，无需等待下一轮回收。
   - 构造慢采样 / 慢初筛 worker 持有 `shared_ptr<MetaIndexer>` 阻塞在后端读取（含超过收集 `deadline` 场景），触发 `Pause()` 后调用 `WaitForIdle()`：验证在慢 worker 实际返回且闭包销毁释放 `MetaIndexer` 引用（`use_count` 下降）之前，`WaitForIdle()` 绝不提前放行。
   - 让驱动轮次先退出，保留一个已入队但尚未执行的采样任务。验证 `WaitForIdle()` 持续等待，直到任务执行完毕或取消并释放闭包引用。
8. **跨任期重晋升 `expected_generation` 与预取快照防 ABA 准入**：
   - 验证 `Pause -> Resume` 后 `DeleteAdmission::TryReserve` 拒绝旧 `expected_generation`，且暂停前读取的旧快照不能用于刷新调度表、清理轮转状态或认领 Group。
   - 在驱动线程通过外层检查、尚未加锁捕获代次时触发 `Pause()`，验证暂停期间不会调用 `ListInstanceGroup()`，恢复后重新获取快照。
9. **并发清理时保护在途 Group**
   - 同一代次内，线程 A 取得仅含 X 的快照，随后新增 Y 并由线程 B 认领。验证 A 用旧快照清理时保留 Y 的槽位及轮转状态，待 B 退出且后续完整快照确认 Y 已移除后再清理。

### 11.2 性能对比基准

在隔离测试环境下（覆盖 `1 Group × 1 大 Instance`、`1 Group × 64 Instances`、`4 Groups` 及恢复期模拟 RTT 场景），对比 `1/1`（基线）与 `4/4`、`4/8` 配置下的：
- 每秒成功准入并完成回收的 Location / block 吞吐（ops/s）；
- 单轮 `Reclaim` 各阶段耗时（采样归并、初筛读取、准入提交）；
- 跨 Instance 冷热淘汰准确率、初筛免读比例、过度逐出比例及 CPU 占用。
