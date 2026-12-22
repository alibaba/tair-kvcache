// Manual benchmark for admission throughput and mutex wait at 600 keys per read.
//
// 运行（tags=manual，需显式指定 target）：
//   bazelisk test //kv_cache_manager/manager/test:ReplicationDedupBenchmark --test_output=all
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/data_storage/data_storage_manager.h"
#include "kv_cache_manager/data_storage/dummy_backend.h"
#include "kv_cache_manager/manager/migration_manager.h"
#include "kv_cache_manager/manager/replication_trigger.h"
#include "kv_cache_manager/meta/cache_location.h"
#include "kv_cache_manager/metrics/metrics_registry.h"

using namespace kv_cache_manager;

namespace {

constexpr char kBenchStorage[] = "pace_bench";
constexpr char kBenchInstance[] = "replication_bench_instance_01";
constexpr int64_t kKeysPerRequest = 600;
// 截止时间给足，避免窗口预检把候选提前挡掉，测不到去重本身。
constexpr int64_t kFarDeadlineMs = 4102444800000; // 2100-01-01

// 只覆盖排空判定，其余沿用 DummyBackend：打标路径不会调用 Create/Delete。
class DrainingDummyBackend : public DummyBackend {
public:
    explicit DrainingDummyBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
        : DummyBackend(std::move(metrics_registry)) {}

    bool Available() override { return true; }
    bool HasDrainingNodes() const override { return true; }
    bool SupportsGetDrainingDeadlineMsSpecs() const noexcept override { return true; }
    std::vector<int64_t> GetDrainingDeadlineMs(const std::vector<std::string_view> &uris) override {
        return std::vector<int64_t>(uris.size(), kFarDeadlineMs);
    }
    std::vector<int64_t> GetDrainingDeadlineMsSpecs(const std::vector<const LocationSpecStorage *> &storages) override {
        std::size_t total = 0;
        for (const LocationSpecStorage *storage : storages) {
            total += storage != nullptr ? storage->SpecCount() : 0;
        }
        return std::vector<int64_t>(total, kFarDeadlineMs);
    }
};

std::string BenchUri(int64_t block_key) {
    return "dummy://" + std::string(kBenchStorage) + "/" + std::to_string(block_key) + "?size=1024&node_id=3";
}

// 结果自带当时的机器负载：主机上可能有其他构建任务，负载高的样本不可用于对比。
double LoadAvg1m() {
    std::FILE *file = std::fopen("/proc/loadavg", "r");
    if (file == nullptr) {
        return -1.0;
    }
    double load = -1.0;
    if (std::fscanf(file, "%lf", &load) != 1) {
        load = -1.0;
    }
    std::fclose(file);
    return load;
}

struct Sample {
    double total_seconds = 0.0;
    std::int64_t calls = 0;
    std::vector<double> call_us;
};

void Report(const char *name, int threads, const Sample &sample) {
    std::vector<double> sorted = sample.call_us;
    std::sort(sorted.begin(), sorted.end());
    const auto pct = [&sorted](double p) {
        if (sorted.empty()) {
            return 0.0;
        }
        const std::size_t idx = std::min(sorted.size() - 1, static_cast<std::size_t>(p * sorted.size()));
        return sorted[idx];
    };
    const double keys_per_sec =
        sample.total_seconds > 0 ? static_cast<double>(sample.calls * kKeysPerRequest) / sample.total_seconds : 0.0;
    const double calls_per_sec =
        sample.total_seconds > 0 ? static_cast<double>(sample.calls) / sample.total_seconds : 0.0;
    std::printf(
        "%-34s threads=%d calls=%-6lld keys/s=%-12.0f req/s=%-9.1f mean=%8.1fus p50=%8.1fus p99=%8.1fus load=%.1f\n",
        name,
        threads,
        static_cast<long long>(sample.calls),
        keys_per_sec,
        calls_per_sec,
        sample.calls > 0 ? sample.total_seconds * 1e6 / static_cast<double>(sample.calls) : 0.0,
        pct(0.50),
        pct(0.99),
        LoadAvg1m());
    std::fflush(stdout);
}

// 直接量化「竞争者要等多久」：一个探针线程周期性尝试拿同一把锁，记录获取耗时。
// 这才是「独占锁持有过久」的直接判据；每次探测之间小睡，避免探针本身把锁打满。
void ReportProbe(const char *name, std::vector<double> &wait_us) {
    std::sort(wait_us.begin(), wait_us.end());
    const auto pct = [&wait_us](double p) {
        if (wait_us.empty()) {
            return 0.0;
        }
        const std::size_t idx = std::min(wait_us.size() - 1, static_cast<std::size_t>(p * wait_us.size()));
        return wait_us[idx];
    };
    std::printf("%-34s probes=%-6zu lock-acquire p50=%8.1fus p99=%8.1fus max=%8.1fus load=%.1f\n",
                name,
                wait_us.size(),
                pct(0.50),
                pct(0.99),
                wait_us.empty() ? 0.0 : wait_us.back(),
                LoadAvg1m());
    std::fflush(stdout);
}

} // namespace

class ReplicationDedupBenchmark : public TESTBASE {
public:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        data_storage_manager_ = std::make_shared<DataStorageManager>(metrics_registry_);
        backend_ = std::make_shared<DrainingDummyBackend>(metrics_registry_);
        data_storage_manager_->storage_map_[kBenchStorage] = backend_;
        migration_manager_ = std::make_shared<MigrationManager>(nullptr, nullptr, data_storage_manager_);
        trigger_ = std::make_shared<ReplicationTrigger>(migration_manager_, data_storage_manager_, metrics_registry_);
        trigger_->running_.store(true, std::memory_order_release);
        trigger_->RefreshDrainingSnapshot();

        for (int64_t i = 0; i < kKeysPerRequest; ++i) {
            keys_.push_back(100000 + i);
            auto location =
                std::make_shared<CacheLocation>("loc_" + std::to_string(i),
                                                CLS_SERVING,
                                                DataStorageType::DATA_STORAGE_TYPE_DUMMY,
                                                1,
                                                std::vector<LocationSpec>{LocationSpec("TP0", BenchUri(i))});
            location->set_create_time(1);
            locations_.push_back({location});
        }
    }

    void TearDown() override {
        if (trigger_ != nullptr) {
            trigger_->Stop();
            trigger_.reset();
        }
        data_storage_manager_->storage_map_.clear();
    }

    void Serve() { trigger_->OnCacheLocationBatchServed(kBenchInstance, keys_, locations_, "bench"); }

#ifdef KVCM_BENCH_SHARDED
    std::size_t ShardIndexOfFirstKey() {
        const auto key =
            ReplicationTrigger::MakeDedupKey(kBenchInstance, keys_.front(), locations_.front().front()->id());
        return ReplicationTrigger::ShardedKeySet::ShardIndex(key);
    }
#endif

    // 往去重表里塞入无关键，制造真实规模的缓存压力（默认容量 1e6）。
    void PrepopulateMarks(std::size_t count) {
        const auto snapshot = trigger_->GetSnapshot();
        for (std::size_t i = 0; i < count; ++i) {
            snapshot->admission->marks.insert(
                ReplicationTrigger::DedupKey{std::string(kBenchInstance) + "_other_" + std::to_string(i % 64),
                                             static_cast<int64_t>(i),
                                             "pad_" + std::to_string(i)});
        }
    }

    // steady：600 个 key 全部已标记，只走预筛，是排空持续期的常态。
    // cold：每次调用前清空，600 个 key 全新，走预筛 + 深拷贝 + 登记入队。
    Sample Run(int threads, int iterations_per_thread, bool cold, bool clear_before_each) {
        if (!cold) {
            Serve(); // 先标记一遍，之后都是重复读
        }
        std::vector<Sample> per_thread(threads);
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([this, t, iterations_per_thread, clear_before_each, &per_thread] {
                Sample &sample = per_thread[t];
                sample.call_us.reserve(iterations_per_thread);
                for (int i = 0; i < iterations_per_thread; ++i) {
                    if (clear_before_each) {
                        trigger_->ResetDrainingState();
                        trigger_->RefreshDrainingSnapshot();
                    }
                    const auto begin = std::chrono::steady_clock::now();
                    Serve();
                    const auto end = std::chrono::steady_clock::now();
                    sample.call_us.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                    ++sample.calls;
                }
            });
        }
        for (auto &worker : workers) {
            worker.join();
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        Sample merged;
        merged.total_seconds = wall;
        for (const auto &sample : per_thread) {
            merged.calls += sample.calls;
            merged.call_us.insert(merged.call_us.end(), sample.call_us.begin(), sample.call_us.end());
        }
        return merged;
    }

    // 一个服务线程持续打标，一个探针线程周期性抢锁，测竞争者的等待时长。
    // probe_shard=false 抢队列锁；true 抢一个服务键必然命中的分片锁——分片后热路径
    // 已不再走队列锁，只测队列锁会把「锁不再被使用」误读成「持锁变短」。
    std::vector<double> RunWithLockProbe(int serving_iterations, bool probe_shard) {
        Serve(); // 全部标记，进入 steady
#ifdef KVCM_BENCH_SHARDED
        const auto snapshot = trigger_->GetSnapshot();
        std::mutex &target =
            probe_shard ? snapshot->admission->mutexes[ShardIndexOfFirstKey()] : trigger_->queue_mutex_;
#else
        (void)probe_shard; // 旧版本没有分片锁，热路径锁就是队列锁
        std::mutex &target = trigger_->queue_mutex_;
#endif
        std::atomic<bool> stop{false};
        std::vector<double> wait_us;
        std::thread probe([&target, &stop, &wait_us] {
            while (!stop.load(std::memory_order_acquire)) {
                const auto begin = std::chrono::steady_clock::now();
                { std::lock_guard<std::mutex> lock(target); }
                const auto end = std::chrono::steady_clock::now();
                wait_us.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
        for (int i = 0; i < serving_iterations; ++i) {
            Serve();
        }
        stop.store(true, std::memory_order_release);
        probe.join();
        return wait_us;
    }

protected:
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<DataStorageManager> data_storage_manager_;
    std::shared_ptr<DrainingDummyBackend> backend_;
    std::shared_ptr<MigrationManager> migration_manager_;
    std::shared_ptr<ReplicationTrigger> trigger_;
    KeyVector keys_;
    LocationsPerKey locations_;
};

TEST_F(ReplicationDedupBenchmark, Throughput600Keys) {
    std::printf("\n=== replication marking, %lld keys/request, %zu candidates/request, shards=%zu ===\n",
                static_cast<long long>(kKeysPerRequest),
                kKeysPerRequest,
#ifdef KVCM_BENCH_SHARDED
                ReplicationTrigger::kDedupShardCount
#else
                static_cast<std::size_t>(1)
#endif
    );
    std::printf("scenario                           concurrency  throughput                 per-call latency\n");

    // 预热：避开首轮页错误与分配器冷启动。
    Run(1, 20, /*cold=*/false, /*clear_before_each=*/false);

    Report("steady/small-dedup", 1, Run(1, 400, /*cold=*/false, /*clear_before_each=*/false));
    Report("cold/small-dedup", 1, Run(1, 100, /*cold=*/true, /*clear_before_each=*/true));

    PrepopulateMarks(200000);
    Report("steady/200k-marks", 1, Run(1, 400, /*cold=*/false, /*clear_before_each=*/false));
    Report("steady/200k-marks", 4, Run(4, 400, /*cold=*/false, /*clear_before_each=*/false));
    Report("steady/200k-marks", 8, Run(8, 400, /*cold=*/false, /*clear_before_each=*/false));
    // cold 场景每次调用前清表，会连填充键一起清掉，因此只在小表下测 cold。

    auto queue_probe = RunWithLockProbe(800, /*probe_shard=*/false);
    ReportProbe("steady/200k + queue-lock probe", queue_probe);
#ifdef KVCM_BENCH_SHARDED
    auto shard_probe = RunWithLockProbe(800, /*probe_shard=*/true);
    ReportProbe("steady/200k + shard-lock probe", shard_probe);
#endif
}