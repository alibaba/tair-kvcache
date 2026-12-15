# WriteLocationManager 锁分片设计与方案权衡

## 1. 背景与问题

`WriteLocationManager` 在内存中跟踪当前 Leader 进程所有在途的写入会话（`StartWriteCache` → `FinishWriteCache` / 超时回调），并维护一张从 `location_id` 到引用计数的倒排索引 `location_id_index`，供后台 `CacheReclaimer` 在遇到 `CLS_WRITING` 状态块时通过 `HasLocationId()` 判断其是否属于当前活跃写（防止误淘汰活跃写，同时回收进程重启后残留的孤儿 `CLS_WRITING` 块，参见 commit `7d5e62d3` / `#107`）。

改造前，`WriteLocationManager::SessionIdMap` 使用**单把全局 `std::mutex`** 保护全部三张表：

- `session_id_map_impl_`（`write_session_id -> expire_point`）
- `unit_map_`（`expire_point -> ExpireUnitPtr`）
- `location_id_index_`（`location_id -> refcount`）

在 32~128 核高并发写入场景下，所有 worker 线程的 `Put` / `GetAndDeleteForFinish` 与后台 `ExpireLoop` / `HasLocationId` 全部串行竞争同一把全局锁，同时在单锁内执行批量 `O(N)` 的 `unordered_map` 增删，导致多核吞吐上限受限并放大高并发尾延迟。

---

## 2. 当前实现：双层独立分片

### 2.1 分片结构与默认配置

当前实现将原单锁拆分为两层独立、缓存行对齐（`alignas(64)`）的分片数组：

```mermaid
flowchart LR
    P["StartWriteCache / Put(sid, locs)"] --> L["LocationShard[hash(loc) & mask] (默认 512)"]
    P --> S["SessionShard[hash(sid) & mask] (默认 128)"]
    F["FinishWriteCache / GetAndDeleteForFinish(sid)"] --> S
    F --> L
    R["CacheReclaimer / HasLocationId(loc)"] --> L
    E["ExpireLoop / DropByExpirePoint"] --> S
    E --> L
```

- **`SessionShard`（默认 `128` 片）**：每片独立持有 `mux`、`session_id_map_impl`、`unit_map` 与 `std::atomic<size_t> size`（在 `mux` 内以 `release` 更新，供 `Size()` / `Empty()` 无锁读取，消除全局 `total_size_` 单缓存行热点）。
- **`LocationShard`（默认 `512` 片）**：每片独立持有 `mux` 与 `location_id_index`，保证 `HasLocationId()` 保持严格 `O(1)`（单分片查表）。
- **配置与归一化**：
  - 配置项：`kvcm.write_location_manager.session_shard_count`（默认 `128`）、`kvcm.write_location_manager.location_shard_count`（默认 `512`），合法范围 `[1, 4096]`，支持环境变量 `kvcm_write_location_manager_*` 覆盖，修改需重启生效。
  - 非 2 的幂会在 `Configure()` / `NormalizeShardCount()` 内部向上对齐到最近的 2 的幂（如 `37 -> 64`、`100 -> 128`），热路径统一使用位掩码寻址并做 `h ^ (h >> 32)` 混洗。
  - 随包发布的 `package/etc/default_server_config.conf` 不显式固化这两个键，由 `UpdateDefaultConfig()` 提供默认值并在 `docs/configuration.md` 文档化，避免将内部默认分片数暴露为长期运维调参面。

### 2.2 并发不变量

1. **会话与 unit 同分片**：`session_id_map_impl` 与 `unit_map` 位于同一个 `SessionShard`，`GetAndDelete*` 中的两表一致性与 `assert(unit_it != unit_map.end())` 在分片后保持不变。
2. **`HasLocationId` 零假阴性（不会误判活跃写为孤儿）**：
   - 插入（`Put`）：先 `AddToLocationIndex` 递增引用计数，再锁 `SessionShard` 发布会话；
   - 移除（`GetAndDelete*` / `DropByExpirePoint` / `DropAll`）：先锁 `SessionShard` 摘除会话，再 `RemoveFromLocationIndex` 递减引用计数。
   - 满足「会话存在 $\Rightarrow$ 倒排索引项存在」。极端并发窗口下 `HasLocationId` 仅可能偏保守返回 `true`（本轮跳过回收），方向安全。
3. **无死锁**：任何路径均不同时持有 `SessionShard::mux` 与 `LocationShard::mux`，且 `LocationShard` 逐条短持锁，不存在嵌套锁。
4. **引用计数严格配对不下溢**：`ExpireUnit` 在 `SessionShard::mux` 内从 `unit_map` 摘除后才归属调用方，`GetAndDelete*`、`DropByExpirePoint`、`DropAll` 并发时同一 unit 至多被一方摘除并递减一次；`DropAll` 按摘除的 unit 逐条递减，不再像原 `clear()` 那样误清并发 `Put` 已预登记的条目。
5. **契约说明**：
   - `ExpireSize()` 为跨分片无锁累加，在并发写入下是近似值，仅用于观测指标（`write_location_expire_size` gauge），不参与同步决策。
   - `Configure()` 仅允许在单线程启动前调用，并检查 `SessionShard` 与 `LocationShard` 两张表均为空；参数合法性校验统一收敛在 `Configure()` 与 `ServerConfig::Parse/Check`。

---

## 3. 实测性能数据

测试环境：Intel Xeon 6982P-C，单 Socket，16 物理核 / 32 超线程，每核 48 KiB L1d / 2 MiB L2，504 MiB 共享 L3，`-c opt` / `g++ -O3 -std=c++20`。

### 3.1 端到端 `bench_meta_service` 压测（`origin/main` vs PR `#518`）

使用仓内 `//tools/bench_meta_service:bench_meta_service` 压测真实 `StartWriteCache + FinishWriteCache` 全链路（3FS `touch_file_when_create=false` + `local` metadata 16 GB 容量 + `worker_thread_num=32` + `grpc_cq_thread_num=8`，每组 2s warmup + 8s 采样，全部 0 失败）：

| `keys_per_request` | 并发线程 | Baseline QPS | PR `#518` QPS | QPS 变化 | Pair Avg (ms) | Pair P99 (ms) | Pair P999 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **8** | 1 | 4,424.6 | **4,561.3** | +3.1% | 0.224 → **0.217** | 0.325 → **0.282** | 0.432 → **0.343** |
| **8** | 8 | 19,524.2 | 19,385.4 | -0.7% | 0.403 → 0.406 | 0.566 → 0.566 | 0.665 → **0.648** |
| **8** | 32 | 30,104.0 | **30,351.8** | +0.8% | 1.056 → **1.047** | 1.481 → **1.461** | 2.043 → 2.278 |
| **8** | 128 | 36,478.6 | **36,730.0** | +0.7% | 3.500 → **3.476** | 4.792 → **4.722** | 6.527 → **5.631 (-13.7%)** |
| **64** | 1 | 1,416.1 | 1,405.5 | -0.7% | 0.700 → 0.705 (+5 us) | 0.822 → 0.824 | 0.925 → 0.962 |
| **64** | 8 | 8,397.1 | 8,352.1 | -0.5% | 0.938 → 0.944 | 1.235 → 1.251 | 1.490 → 1.566 |
| **64** | 32 | 15,604.4 | 15,426.6 | -1.1% | 2.031 → 2.056 | 3.248 → 3.252 | 4.478 → **4.134 (-7.7%)** |
| **64** | 128 | 17,385.0 | **18,553.6** | **+6.7%** | 7.337 → **6.876 (-6.3%)** | 10.789 → 10.893 | 13.485 → **13.253** |

**端到端结论**：
- **低并发无劣化**：即便在 `k = 64`（`1 + 64` 次加解锁）的 1 线程场景下，端到端 `StartWrite + FinishWrite` 平均耗时仅差 `+5 us`（`0.700 -> 0.705 ms`，处于测量噪声内），不会对低并发场景造成可观测退化。
- **高并发现收益**：同机 16 物理核下 gRPC + `MetaIndexer` + 压测客户端本身占掉 90%+ CPU；到达 `k = 64, 128T`（端到端约 `1.19M` 新 location/s）时全局单锁成为瓶颈，双层分片带来 **+6.7% 端到端吞吐 / -6.3% 平均延迟**（`StartWrite` `3.845 -> 3.639 ms`，`FinishWrite` `3.492 -> 3.236 ms`）；`k = 8, 128T` 下 P999 降低 **13.7%**。在独立 32~128 核服务端节点或叠加后台 `CacheReclaimer` 扫描时收益会更显著。

### 3.2 `WriteLocationManager` 隔离微基准

隔离 `Put + Take`（每对含 `BatchN` 个 `location_id`）纯内存吞吐（单位：`k pairs/s`，括号内为换算后的新 location 写入速率）：

| `BatchN` | 线程 | Baseline (单锁) | PR `#518` (`128 / 512`) | 相对基线 |
|---:|---:|---:|---:|---:|
| **1** | 1T | 7,067 k (7.1M loc/s) | 5,454 k (5.5M loc/s) | 0.77× |
| **1** | 4T | 765 k (0.8M loc/s) | **8,137 k (8.1M loc/s)** | **10.6×** |
| **1** | 16T | 429 k (0.4M loc/s) | **12,335 k (12.3M loc/s)** | **28.7×** |
| **1** | 32T | 422 k (0.4M loc/s) | **8,202 k (8.2M loc/s)** | **19.4×** |
| **8** | 1T | 1,800 k (14.4M loc/s) | 1,519 k (12.2M loc/s) | 0.84× |
| **8** | 32T | 310 k (2.5M loc/s) | **1,649 k (13.2M loc/s)** | **5.3×** |
| **32** | 1T | 486 k (15.5M loc/s) | 416 k (13.3M loc/s) | 0.86× |
| **32** | 32T | 258 k (8.3M loc/s) | **1,274 k (40.8M loc/s)** | **4.9×** |
| **64** | 1T | 257 k (`4.21 us/pair`) | 211 k (`4.58 us/pair`) | 0.82× (`+0.37 us`) |
| **64** | 4T | 170 k (10.9M loc/s) | 212 k (13.6M loc/s) | 1.25× |
| **64** | 16T | 153 k (9.8M loc/s) | **427 k (27.3M loc/s)** | **2.78×** |
| **64** | 32T | 141 k (9.0M loc/s) | **585 k (37.5M loc/s)** | **4.14×** |

**关于 `BatchN = 64` 下 1T → 2T → 4T 非线性现象的物理根因**：
- 对照实验表明：如果每线程只打私有 shard，1T → 8T 接近完美线性（`225k -> 443k -> 877k -> 1,702k`）；但真实随机哈希下，1 次 `Put + Take` 会向 512 个 `LocationShard` 散射写 128 次，每个 shard 涉及 3 条缓存行（`mux`、`unordered_map` 头部、bucket 数组）。
- 1T 时 64 KB 表全部常驻单核私有 L2（~3 ns 命中）；2T~4T 时即使几乎零锁排队，跨核写同一 `LocationShard` 仍触发大量 **MESI RFO 跨核缓存行失效**（~60–100 ns/次），导致单核效率下降、2T/4T 出现阶段性平坦。
- 尽管如此，`BatchN = 64, 32T` 极限仍达 **`3,750 万` 新 location/s**（折算每 100 万新 location/s 仅消耗约 `0.43` 个物理核），且 1T 绝对增量仅 `+0.37 us/pair`（单次 `StartWriteCache` 约 `+0.18 us`）。

### 3.3 `location_shard_count` 默认值拐点实测（为什么选 `512`）

固定 `S = 128, BatchN = 64`，对比不同 `L` 在纯 WLM 极限与贴近真实 RPC 占空比（每次 RPC 模拟 `100 us` 外部处理耗时）下的表现：

| `location_shard_count` (`L`) | 内存占用 | 1T 纯 WLM | 32T 纯 WLM | **32T 真实占空比（100 us 外部耗时）** |
|---:|---:|---:|---:|---:|
| `256` | 32 KB | 219.4 k | 491.7 k | 158.6 k pairs/s (10.2M loc/s) |
| **`512`（默认）** | **64 KB** | **220.3 k** | **620.2 k** | **184.7 k pairs/s (11.8M loc/s)** |
| `1024` | 128 KB | 222.0 k | 747.5 k | 176.5 k pairs/s (11.3M loc/s) |
| `2048` | 256 KB | 218.7 k | 929.5 k | 174.0 k pairs/s (11.1M loc/s) |
| `8192` | 1 MB | 187.3 k | 1,303.7 k | —（已开始挤占单核 2 MiB L2，1T 退化 -15%） |
| `32768` | 4 MB | 135.8 k | 1,545.4 k | —（溢出 L2，1T 暴跌 -38%） |

- `256 -> 512` 在真实 32T 占空比下有 **+16%** 提升；
- `512 -> 1024 / 2048` 仅在 100% 饱和纯 WLM 压测下继续抬高天花板，在真实占空比下因锁争用已基本消失、反而多占用 L1/L2 cache，无额外收益；
- 因此 **`512`（64 KB）** 是真实负载下的性能与内存拐点，极端写突发场景可通过配置调大至 `1024` / `2048`。

---

## 4. 备选架构方案对比与后续演进参考

在确定采用双层独立分片之前，我们完整原型并实测了多套备选方案。这里保留各方案的实测数据与取舍理由，方便后续单机写入规模再上一个量级时直接参考演进。

### 4.1 备选方案详解

#### 方案 A（当前采用）：双层独立分片（`SessionShard(128)` + `LocationShard(512)`）
- **特点**：按 `write_session_id` 与 `location_id` 各自独立分片；零跨模块耦合，不改动 `CacheLocation::id()` 与 `CacheReclaimer`。
- **优势**：`HasLocationId` 保持严格 `O(1)`，即使在 32 写线程满载并发下，后台 `HasLocationId(miss)` 仍稳定在 **`0.14 ~ 0.22 us`**（比原版单锁的 `10.5 ~ 35.4 us` 快 **80× ~ 130×**）。
- **代价**：`Put` / `Take` 需锁 `1 + N` 次并在多核下产生跨核缓存行乒乓；纯 WLM 极限下 `BatchN = 64, 32T` 吞吐为 `585 k pairs/s`（`37.5M loc/s`），低于同片方案。

> **注：按 `LocationShard` 分组批量加锁（`GroupedDualSharded`）已实测否定**。实测 `BatchN = 64` 时 64 个随机哈希的 `location_id` 仍会分散命中 32 片中的 ~28 片、64 片中的 ~40 片，叠加排序与分组开销后吞吐反而跌至 `118 ~ 366 k pairs/s`（比逐条加锁的 `585 k pairs/s` 更慢）。

#### 方案 B：单层同片（`Colocated`）+ `HasLocationId` 扫描全 shard
- **思路**：去掉 `LocationShard`，把 `location_id_index` 直接放入每个 `SessionShard`（如 `S = 32` 或 `64`），`Put` / `Take` 严格 **1 把锁**，彻底消除 `1 + N` 锁放大与跨核缓存行乒乓；`HasLocationId` 先读每片无锁 `atomic size == 0` 跳过空片，再逐片查 `location_id_index`。
- **写路径优势显著**：1T 零退化（`261 k/s`），32T 纯 WLM 达 **`1,442 ~ 1,917 k pairs/s`**（比双层快 **2.5× ~ 3.3×**）。
- **核心短板（未采用原因）**：
  - 空载时 `HasLocationId(miss)` 仅 `0.91 us`（`S=32`）~ `1.76 us`（`S=64`），**但在 32 线程并发写入下，每次 miss 必须串行排队等待 32~64 把正执行 `O(N)` 增删的忙锁**：
    - 32T 真实占空比（100 us 外部耗时）：`Has(miss)` 飙升至 **`38.3 us`**（比原版单锁 `12.9 us` **慢 3×**，比方案 A `0.15 us` **慢 255×**）；
    - 32T 极端满载：`Has(miss)` 飙升至 **`264.9 us`**（比原版单锁 `27.1 us` **慢 10×**，比方案 A `0.21 us` **慢 1,260×**），反向违背了 `#107` 引入二级索引保护后台扫描的初衷。
- **两个变体实测评估**：
  1. **给 `CacheReclaimer` 增加批量 `HasLocationIds`**：可将锁次数从 `S × K` 降为 `S` 次，但每个 key 仍需探 `S` 张哈希表，且单次调用仍受制于串行等 `S` 把忙锁，需连带改造 `CacheReclaimer`。
  2. **叠加无锁原子计数过滤（`std::atomic<uint32_t>[256K]`，占 1 MB）**：`Put` 前 `fetch_add`、`Take` 后 `fetch_sub`（保证零假阴性），`HasLocationId` 先查对应桶为 0 直接零锁返回 `false`。实测 16,000 活跃 location + 32T 真实占空比下 94% miss 被零锁拒掉，`Has(miss)` 降至 **`3.77 us`**，32T 写吞吐 **`1,385 k/s`**；但多占 1 MB 内存，1T 纯 WLM 因 64 次 `fetch_add` 仍有 `-20%`，且真实 hit 与碰撞仍退化为扫全 shard。

#### 方案 C：`location_id` 携带 `SessionShard` 路由前缀（同片对齐）
- **思路**：类比 `MetaIndexer` 复用 `LRUCache::GetHashSeed()` 对齐两层分片边界（`src/master/meta/meta_indexer.cc`）：
  1. `CacheManager::StartWriteCache` 本就在 `BatchAddLocation` 之前生成 `write_session_id`；
  2. `WriteLocationManager` 暴露 `MakeLocationIdPrefix(write_session_id)`，返回 4 字节路由前缀（如 `w<2位hex>_`，支持最多 256 片）；
  3. `StartWriteCache` 将该可选前缀透传给 `MetaSearcher::BatchAddLocation`，生成的 `location_id` 为 `<4字节前缀> + 8位随机`（总长 12 字节，仍落在 `std::string` 15 字节 SSO 缓冲区内，无额外堆分配）；
  4. `WriteLocationManager` 采用单层 `SessionShard`，`Put` / `Take` 严格 **1 把锁**；`HasLocationId(loc_id)` 从前缀解码 `shard_idx`，**严格 `O(1)` 只查那 1 个 shard**；
  5. 不带匹配前缀的旧格式或单元测试构造的任意 `location_id` 落入 `untagged_loc_idx_` 兜底表，配 `atomic<size_t> untagged_size_`（生产恒为 0，零锁跳过）。
- **兼容性核对**：
  - 存量 `CLS_SERVING` 不进 `WriteLocationManager`，无影响；
  - 重启 / HA 切主前残留的旧 8 字节 `CLS_WRITING` 本就不在当前内存表中，无论走 `untagged`（空）还是碰巧撞前缀查单分片，均准确返回 `false` 正常淘汰；
  - 仓内（含内源）无固定 8 字节长度校验（`KvMetaManager`、`EventReportBackend` 已使用带前缀的 `location_id`），版本回滚同样兼容。
- **性能预期**：写路径与方案 B 一致（1T 零退化 `261 k/s`，32T `1,591 k/s`，内存仅 ~8 KB），且 `HasLocationId` 严格只查 1 片（32T 真实负载下约 `~1 us`，无 32× 扫描）。
- **当前未采用的原因**：会在 `CacheLocation::id()` 生成路径（`CacheManager` → `MetaSearcher`）与 `WriteLocationManager` 内部分片策略之间引入新的跨模块依赖。在当前业务量级下，方案 A 的 `37.5M loc/s`（`0.43 核 / 1M loc/s`）已有极高余量，不值得为了微基准上的上限差距提前打破模块边界。

### 4.2 方案横向总览

| 维度 | Baseline (单锁) | **方案 A：双层独立分片（当前）** | 方案 B：单层 `Colocated(32)` | 方案 B+：单层 + 256K 无锁过滤 | 方案 C：同片 + `location_id` 路由前缀 |
|---|---:|---:|---:|---:|---:|
| `Put/Take` 锁数 | 1 | `1 + N` | **1** | **1** (+ N 原子) | **1** |
| 1T 纯 WLM (`BatchN=64`) | 257 k (`4.21 us`) | 211 k (`4.58 us`, `+0.37 us`) | **266 k (0 退化)** | 216 k | **261 k (0 退化)** |
| 32T 纯 WLM (`BatchN=64`) | 141 k (9.0M loc/s) | 585 k (37.5M loc/s) | **1,479 k (94.7M loc/s)** | 1,385 k (88.6M loc/s) | **1,591 k (101.8M loc/s)** |
| 32T 真实并发 `Has(miss)` | `10.5 ~ 12.9 us` | **`0.14 ~ 0.15 us`（最快）** | `38.3 us`（退化 3×） | `3.77 us` | `~1 us` |
| 32T 满载并发 `Has(miss)` | `27.1 ~ 35.4 us` | **`0.21 ~ 0.22 us`（最快）** | `264.9 us`（退化 10×） | `23.6 us` | `~8 us` |
| 额外内存占用 | — | ~64 KB | ~4 KB | ~1 MB | ~8 KB |
| 跨模块耦合 | 无 | **无** | 无（批量需改 Reclaimer） | 无 | 需透传 `location_id_prefix` |

### 4.3 后续演进触发条件

当以下条件之一出现时，可优先按 **方案 C（`location_id` 路由前缀同片对齐）** 演进：
1. 单机持续新写入吞吐超过数百万~千万级 `location/s`，且 perf 火焰图确认 `AddToLocationIndex` / `RemoveFromLocationIndex` 的跨核缓存行乒乓（MESI RFO）进入 Top CPU 热点；
2. 需要进一步大幅压缩 `WriteLocationManager` 内存占用或消除 `BatchN >> 64`（如单请求数百~上千 block）下的 `O(N)` 加解锁开销。
