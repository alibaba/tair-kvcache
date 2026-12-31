#include <filesystem>
#include <fstream>
#include <thread>

#include "src/master/common/cache/advanced_cache.h"
#include "src/master/common/cgroup_memory.h"
#include "src/master/common/env_util.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/meta_local_backend.h"

namespace kv_cache_manager {
namespace {
constexpr uint64_t kMiB = 1024 * 1024;

class MetaCacheSizingTest : public TESTBASE {
protected:
    void Write(const std::string &name, const std::string &value) {
        const auto file = root / name;
        std::filesystem::create_directories(file.parent_path());
        ASSERT_TRUE(std::ofstream(file) << value << '\n');
    }

    const std::filesystem::path root = std::filesystem::path(GetTestTempRootPath()) / GetCurrentTestName();
};

TEST_F(MetaCacheSizingTest, UnifiedParentAndNamespaceRoot) {
    Write("proc/self/cgroup", "0::/pod/child");
    Write("proc/self/mountinfo", "1 2 0:3 / /sys/cgroup rw - cgroup2 cgroup rw");
    Write("sys/cgroup/pod/child/memory.max", "max");
    Write("sys/cgroup/pod/memory.max", "2147483648");
    EXPECT_EQ(2048 * kMiB, DetectCgroupMemoryLimit(root));
    Write("sys/cgroup/pod/child/memory.max", "1073741824");
    EXPECT_EQ(1024 * kMiB, DetectCgroupMemoryLimit(root));
    Write("sys/cgroup/pod/child/memory.max", "invalid");
    EXPECT_FALSE(DetectCgroupMemoryLimit(root));
    Write("proc/self/cgroup", "0::/");
    Write("sys/cgroup/memory.max", "max");
    EXPECT_FALSE(DetectCgroupMemoryLimit(root));
    Write("sys/cgroup/memory.max", "536870912");
    EXPECT_EQ(512 * kMiB, DetectCgroupMemoryLimit(root));
}

TEST_F(MetaCacheSizingTest, LegacyHybridMount) {
    Write("proc/self/cgroup", "0::/\n7:cpu,memory:/tenant/service");
    Write("proc/self/mountinfo",
          "1 2 0:3 / /unified rw - cgroup2 none rw\n2 3 0:5 /tenant /cg\\040legacy rw - cgroup none rw,cpu,memory");
    Write("unified/memory.max", "1024");
    Write("cg legacy/memory.limit_in_bytes", "9223372036854771712");
    Write("cg legacy/service/memory.limit_in_bytes", "9223372036854771712");
    EXPECT_FALSE(DetectCgroupMemoryLimit(root));
    Write("cg legacy/memory.limit_in_bytes", "1073741824");
    EXPECT_EQ(1024 * kMiB, DetectCgroupMemoryLimit(root));
}

TEST_F(MetaCacheSizingTest, LegacySubtreeRespectsHiddenAncestor) {
    Write("proc/self/cgroup", "5:memory:/pod/worker");
    Write("proc/self/mountinfo", "1 2 0:3 /pod/worker /mem rw - cgroup none rw,memory");
    Write("mem/memory.limit_in_bytes", "8589934592");
    Write("mem/memory.stat", "cache 8192\nhierarchical_memory_limit 2147483648\ntotal_cache 16384");
    EXPECT_EQ(2048 * kMiB, DetectCgroupMemoryLimit(root));
    Write("mem/memory.limit_in_bytes", "1073741824");
    EXPECT_EQ(1024 * kMiB, DetectCgroupMemoryLimit(root));
    Write("mem/memory.limit_in_bytes", "9223372036854771712");
    EXPECT_EQ(2048 * kMiB, DetectCgroupMemoryLimit(root));
    Write("mem/memory.stat", "hierarchical_memory_limit 9223372036854771712");
    EXPECT_FALSE(DetectCgroupMemoryLimit(root));
    Write("mem/memory.limit_in_bytes", "8589934592");
    Write("mem/memory.stat", "hierarchical_memory_limit 1024junk");
    EXPECT_EQ(8192 * kMiB, DetectCgroupMemoryLimit(root));
}

TEST_F(MetaCacheSizingTest, HiddenCgroupRequiresEvidenceOfContainerScopedMemTotal) {
    ScopedEnv kubernetes("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc");
    Write("proc/self/cgroup", "0::/");
    Write("proc/self/mountinfo", "1 2 0:3 / /proc rw - proc proc rw");
    const auto probe = [&](uint64_t total) { return DetectContainerMemoryLimit(total, root); };
    constexpr uint64_t view = 1024 * kMiB;
    Write("sys/devices/system/node/node0/meminfo", "Node 0 MemTotal: 786432 kB");
    Write("sys/devices/system/node/node1/meminfo", "Node 1 MemTotal: 786432 kB");
    EXPECT_FALSE(probe(view));
    Write("proc/sys/kernel/rich_container_enable", "0");
    EXPECT_FALSE(probe(view));
    Write("proc/sys/kernel/rich_container_enable", "invalid");
    EXPECT_FALSE(probe(view));
    Write("proc/sys/kernel/rich_container_enable", "1");
    EXPECT_EQ(view, probe(view));
    {
        ScopedEnv bare_metal("KUBERNETES_SERVICE_HOST", nullptr);
        EXPECT_FALSE(probe(view));
        EXPECT_EQ(view, CacheMemoryLimitBytes(probe(view), view));
    }
    Write("proc/self/mountinfo", "");
    EXPECT_FALSE(probe(view));
    Write("proc/self/mountinfo", "1 2 0:3 / /proc rw - proc proc rw");
    EXPECT_FALSE(probe(0));
    EXPECT_FALSE(probe(1536 * kMiB));
    EXPECT_FALSE(probe(2048 * kMiB));
    const auto control = root / "proc/sys/kernel/rich_container_enable";
    std::filesystem::permissions(control, std::filesystem::perms::none);
    EXPECT_EQ(view, probe(view));
    EXPECT_FALSE(probe(1536 * kMiB));
    std::filesystem::permissions(control, std::filesystem::perms::owner_all);
    Write("sys/devices/system/node/node1/meminfo", "Node 1 MemTotal: invalid kB");
    EXPECT_FALSE(probe(view));
    Write("sys/devices/system/node/node1/meminfo", "Node 1 MemTotal: 786432 kB");
    Write("proc/self/mountinfo", "1 2 0:3 / /sys/cgroup rw - cgroup2 cgroup rw");
    Write("sys/cgroup/memory.max", "max");
    EXPECT_FALSE(probe(view));
    Write("sys/cgroup/memory.max", "0");
    EXPECT_EQ(0u, probe(view));
    Write("sys/cgroup/memory.max", "536870912");
    EXPECT_EQ(512 * kMiB, probe(view));
}

TEST_F(MetaCacheSizingTest, AutoAndManual) {
    const auto probe = []() -> std::optional<uint64_t> { return 512 * 1024 * kMiB; };
    const StandardUri both("redis://host:6379?cache_type=local&capacity=auto&num_shard_bits=auto");
    auto resolved = ResolveMetaCacheSizing(both, probe);
    ASSERT_TRUE(resolved);
    EXPECT_TRUE(resolved->capacity_auto);
    EXPECT_EQ(393216u, resolved->capacity_mib);
    EXPECT_EQ(17, resolved->shard_bits);
    EXPECT_TRUE(ResolveMetaCacheSizing(both, probe));
    auto fixed = ResolveMetaCacheSizing(StandardUri("local://?capacity=auto&num_shard_bits=5"), probe);
    ASSERT_TRUE(fixed);
    EXPECT_EQ(5, fixed->shard_bits);
    EXPECT_EQ(393216u, fixed->capacity_mib);
    const auto defaults = ResolveMetaCacheSizing(StandardUri(), probe);
    ASSERT_TRUE(defaults);
    EXPECT_TRUE(defaults->capacity_auto);
    EXPECT_TRUE(defaults->num_shard_bits_auto);
    EXPECT_EQ(resolved->capacity_mib, defaults->capacity_mib);
    EXPECT_EQ(resolved->shard_bits, defaults->shard_bits);
    const auto large = []() -> std::optional<uint64_t> { return 8ULL << 40; };
    for (const auto &[capacity, bits] : {std::pair{1, 0}, {3, 0}, {4, 1}, {409600, 17}, {4194304, 19}}) {
        auto sizes = ResolveMetaCacheSizing(
            StandardUri("local://?capacity=" + std::to_string(capacity)), large);
        ASSERT_TRUE(sizes);
        EXPECT_EQ(bits, sizes->shard_bits);
    }
}

TEST_F(MetaCacheSizingTest, RejectsInvalidLimitsAndNumbers) {
    const StandardUri uri("local://?capacity=auto&num_shard_bits=auto");
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, []() -> std::optional<uint64_t> { return kMiB; }));
    for (const auto *arg : {"capacity=", "num_shard_bits=", "capacity=0", "capacity=-1",
                            "capacity=18446744073709551615", "capacity=autoX", "num_shard_bits=20",
                            "num_shard_bits=-1", "num_shard_bits=-0", "num_shard_bits=32"}) {
        EXPECT_FALSE(ResolveMetaCacheSizing(StandardUri(std::string("local://?") + arg))) << arg;
    }
}

TEST_F(MetaCacheSizingTest, RejectsDuplicateAndEncodedPolicyKeysBeforeParsing) {
    for (const auto *arg : {"capacity=auto&capacity=128", "capacity=&capacity=auto",
                            "group_index_capacity_ratio=1&group_index_capacity_ratio=1",
                            "num_shard_bits=auto&num_shard_bits=0",
                            "%63apacity=auto", "num%5Fshard_bits=3", "group_index_capacity%5fratio=0.2",
                            "max%5Ftotal_index_capacity_ratio=0.8"}) {
        std::string error;
        EXPECT_FALSE(ValidateCapacityQuery(std::string("local://?") + arg, error)) << arg;
        EXPECT_FALSE(error.empty());
    }
    std::string error;
    EXPECT_TRUE(ValidateCapacityQuery(
        "redis://host?capacity=auto&group_index_capacity_ratio=0.5&num_shard_bits=auto&x=1&x=2", error));
}

TEST_F(MetaCacheSizingTest, RejectsObsoleteRatioOnInputAndAmbiguousStoredRatios) {
    std::string error;
    EXPECT_FALSE(ValidateCapacityQuery("local://?index_capacity%5Fratio=0.05", error));
    EXPECT_NE(std::string::npos, error.find("group_index_capacity_ratio"));
    EXPECT_FALSE(ParseSizingPolicy(StandardUri("local://?index_capacity_ratio=0.05"), error));
    EXPECT_FALSE(ParseStoredSizingPolicy(StandardUri("local://?index_capacity_ratio=bad"), error));
    const StandardUri mixed("local://?index_capacity_ratio=0.05&group_index_capacity_ratio=0.2");
    EXPECT_FALSE(ParseSizingPolicy(mixed, error));
    EXPECT_FALSE(ParseStoredSizingPolicy(mixed, error));
}

TEST_F(MetaCacheSizingTest, StoredQueryAllowsDuplicateKeysButRejectsMasterSettings) {
    std::string error;
    const std::string duplicate = "local://?capacity=1&capacity=auto&group_index_capacity_ratio=0.5"
                                  "&group_index_capacity_ratio=0.4&num_shard_bits=0&num_shard_bits=auto";
    EXPECT_TRUE(ValidateCapacityQuery(duplicate, error, true));
    EXPECT_TRUE(error.empty());
    EXPECT_FALSE(ValidateCapacityQuery("local://?max_total_index_capacity_ratio=0.8", error, true));
}

TEST_F(MetaCacheSizingTest, StoredQueryIgnoresEscapedKeysWithoutOverridingLiteralKeys) {
    const std::string escaped = "local://?%63apacity=64&num%5Fshard_bits=0&group_index_capacity%5Fratio=0.4"
                                "&max%5Ftotal_index_capacity_ratio=0.8";
    std::string error;
    ASSERT_TRUE(ValidateCapacityQuery(escaped, error, true));
    const auto defaults = ParseStoredSizingPolicy(StandardUri(escaped), error);
    ASSERT_TRUE(defaults);
    EXPECT_TRUE(defaults->capacity_auto);
    EXPECT_TRUE(defaults->num_shard_bits_auto);
    EXPECT_DOUBLE_EQ(0.75, defaults->group_index_capacity_ratio);

    const std::string mixed = "local://?capacity=24&%63apacity=auto&num%5Fshard_bits=0&num_shard_bits=3";
    ASSERT_TRUE(ValidateCapacityQuery(mixed, error, true));
    const auto fixed = ParseStoredSizingPolicy(StandardUri(mixed), error);
    ASSERT_TRUE(fixed);
    EXPECT_FALSE(fixed->capacity_auto);
    EXPECT_EQ(24u, fixed->capacity_mib);
    EXPECT_EQ(3, fixed->shard_bits);
    EXPECT_FALSE(ValidateCapacityQuery(mixed, error));
}

TEST_F(MetaCacheSizingTest, StoredPolicyRetainsDefaultsAndLastValuesOnlyForRecovery) {
    std::string error;
    for (const auto *arg : {"capacity=&num_shard_bits=", "capacity=123bad&num_shard_bits=bad",
                            "capacity=bad&num_shard_bits=1.5", "capacity=18446744073709551616",
                            "num_shard_bits=2147483648", "num_shard_bits=-2147483649"}) {
        const StandardUri uri(std::string("local://?") + arg);
        EXPECT_FALSE(ParseSizingPolicy(uri, error));
        const auto recovered = ParseStoredSizingPolicy(uri, error);
        ASSERT_TRUE(recovered);
        EXPECT_EQ(65536u, recovered->capacity_mib);
        EXPECT_EQ(15, recovered->shard_bits);
    }
    const StandardUri duplicate(
        "local://?capacity=auto&capacity=24&num_shard_bits=4&num_shard_bits=0&group_index_capacity_ratio=");
    const auto fixed = ParseStoredSizingPolicy(duplicate, error);
    ASSERT_TRUE(fixed);
    EXPECT_FALSE(fixed->capacity_auto);
    EXPECT_EQ(24u, fixed->capacity_mib);
    EXPECT_EQ(0, fixed->shard_bits);
    const StandardUri automatic("local://?capacity=1&capacity=auto&group_index_capacity_ratio=0.4&num_shard_bits=auto");
    const auto policy = ParseStoredSizingPolicy(automatic, error);
    ASSERT_TRUE(policy);
    EXPECT_TRUE(policy->capacity_auto);
    EXPECT_TRUE(policy->num_shard_bits_auto);
    EXPECT_DOUBLE_EQ(0.4, policy->group_index_capacity_ratio);
}

TEST_F(MetaCacheSizingTest, StoredPolicyStillRejectsUnsafeNumbersAndBadAutomaticRatios) {
    for (const auto *arg : {"capacity=0", "capacity=17592186044416", "capacity=18446744073709551615",
                            "num_shard_bits=-1", "num_shard_bits=20", "num_shard_bits=2147483647",
                            "capacity=auto&group_index_capacity_ratio=",
                            "capacity=auto&group_index_capacity_ratio=0.4&group_index_capacity_ratio=1.1"}) {
        std::string error;
        EXPECT_FALSE(ParseStoredSizingPolicy(StandardUri(std::string("local://?") + arg), error)) << arg;
        EXPECT_FALSE(error.empty());
    }
}

TEST_F(MetaCacheSizingTest, LocalBackendUsesCalculatedShards) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=24&num_shard_bits=auto");
    MetaLocalBackend local;
    ASSERT_EQ(EC_OK, local.Init("local", config));
    EXPECT_EQ(3 * kMiB, local.GetMaxEntrySize());
    ASSERT_EQ(EC_OK, local.Close());
}

TEST_F(MetaCacheSizingTest, RatioIsRoundedDownInMiB) {
    const auto probe = []() -> std::optional<uint64_t> { return 1000 * kMiB; };
    for (const auto &[rate, expected] : {std::pair{"0.35", 350}, {"0.399999", 399}, {"0.4", 400}, {"0.8", 800}}) {
        const StandardUri uri(
            std::string("local://?capacity=auto&num_shard_bits=auto&group_index_capacity_ratio=") + rate);
        const auto sized = ResolveMetaCacheSizing(uri, probe);
        ASSERT_TRUE(sized);
        EXPECT_EQ(expected, sized->capacity_mib);
        EXPECT_TRUE(sized->capacity_auto);
        EXPECT_TRUE(sized->num_shard_bits_auto);
        EXPECT_DOUBLE_EQ(std::stod(rate), sized->group_index_capacity_ratio);
    }
    const auto manual = ResolveMetaCacheSizing(
        StandardUri("local://?capacity=300&group_index_capacity_ratio=0.35&num_shard_bits=auto"), probe);
    ASSERT_TRUE(manual);
    EXPECT_FALSE(manual->capacity_auto);
    EXPECT_TRUE(manual->num_shard_bits_auto);
    EXPECT_EQ(300u, manual->capacity_mib);
    for (const auto *rate : {"", "0", "0.0", "1.01", "-0.2", "nan", "inf", "1e-2", ".5", "0.1234567"}) {
        double value = 0;
        EXPECT_FALSE(ParseCapacityRatio(rate, value)) << rate;
    }
    EXPECT_EQ(UINT64_MAX, CapacityBytes(UINT64_MAX, 1.0));
}

TEST_F(MetaCacheSizingTest, AutoCapacityUsesSmallerLimitBeforeApplyingRatio) {
    constexpr uint64_t kGiB = 1024 * kMiB;
    const StandardUri uri("local://?capacity=auto&num_shard_bits=auto");
    const auto probe = []() -> std::optional<uint64_t> { return 64 * kGiB; };
    const auto host_limited = ResolveMetaCacheSizing(uri, probe, 20 * kGiB);
    ASSERT_TRUE(host_limited);
    EXPECT_EQ(15 * kGiB, host_limited->EffectiveCapacityBytes());
    EXPECT_EQ(12, host_limited->shard_bits);
    for (const uint64_t host_bytes : {uint64_t{0}, 128 * kGiB}) {
        const auto container_limited = ResolveMetaCacheSizing(uri, probe, host_bytes);
        ASSERT_TRUE(container_limited);
        EXPECT_EQ(48 * kGiB, container_limited->EffectiveCapacityBytes());
    }
    const auto unlimited = []() -> std::optional<uint64_t> { return std::nullopt; };
    ScopedEnv bare_metal("KUBERNETES_SERVICE_HOST", nullptr);
    const auto host_only = ResolveMetaCacheSizing(uri, unlimited, 124 * kGiB);
    ASSERT_TRUE(host_only);
    EXPECT_EQ(93 * kGiB, host_only->EffectiveCapacityBytes());
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, []() -> std::optional<uint64_t> { return 0; }, 20 * kGiB));
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, probe, kMiB));
}

TEST_F(MetaCacheSizingTest, KubernetesWithoutCgroupIgnoresHostMemory) {
    constexpr uint64_t kGiB = 1024 * kMiB;
    ScopedEnv kubernetes("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc");
    const auto missing = []() -> std::optional<uint64_t> { return std::nullopt; };
    const auto limit = []() -> std::optional<uint64_t> { return 124 * kGiB; };
    for (const auto *query : {"capacity=auto", "num_shard_bits=3"}) {
        const StandardUri uri(std::string("local://?") + query);
        for (const uint64_t host : {uint64_t{0}, 124 * kGiB, 1024 * kGiB}) {
            const auto fallback = ResolveMetaCacheSizing(uri, missing, host);
            ASSERT_TRUE(fallback);
            EXPECT_TRUE(fallback->capacity_auto);
            EXPECT_EQ(64 * kGiB, fallback->EffectiveCapacityBytes());
            EXPECT_EQ(fallback->num_shard_bits_auto ? 15 : 3, fallback->shard_bits);
        }
        const auto sized = ResolveMetaCacheSizing(uri, limit, 1024 * kGiB);
        ASSERT_TRUE(sized);
        EXPECT_EQ(93 * kGiB, sized->EffectiveCapacityBytes());
    }
    const auto fixed = ResolveMetaCacheSizing(StandardUri("local://?capacity=49152"), missing, 1000 * kMiB);
    ASSERT_TRUE(fixed);
    EXPECT_EQ(48 * kGiB, fixed->EffectiveCapacityBytes());
    EXPECT_EQ(14, fixed->shard_bits);
}

TEST_F(MetaCacheSizingTest, StandaloneIndexesRejectRatherThanClampOverBudget) {
    ScopedEnv bare_metal("KUBERNETES_SERVICE_HOST", nullptr);
    const auto limit = []() -> std::optional<uint64_t> { return 1000 * kMiB; };
    const auto missing = []() -> std::optional<uint64_t> { return std::nullopt; };
    for (const auto *query : {"capacity=800", "group_index_capacity_ratio=0.8"}) {
        const StandardUri uri(std::string("local://?") + query);
        const auto sized = ResolveMetaCacheSizing(uri, limit);
        ASSERT_TRUE(sized);
        EXPECT_EQ(800 * kMiB, sized->EffectiveCapacityBytes());
        EXPECT_EQ(8, sized->shard_bits);
    }
    for (const auto *query :
         {"capacity=801", "group_index_capacity_ratio=0.801", "capacity=auto&group_index_capacity_ratio=1"}) {
        const StandardUri uri(std::string("local://?") + query);
        EXPECT_FALSE(ResolveMetaCacheSizing(uri, limit));
        EXPECT_FALSE(ResolveMetaCacheSizing(uri, missing, 1000 * kMiB));
    }
}

TEST_F(MetaCacheSizingTest, IndexWatermarksRequireExplicitOptIn) {
    std::string error;
    const std::string prefix = "local://?capacity=10&index_reclaim_ratio=0.45";
    for (const auto parse : {ParseSizingPolicy, ParseStoredSizingPolicy}) {
        const auto legacy = parse(StandardUri(prefix), error);
        ASSERT_TRUE(legacy) << error;
        EXPECT_FALSE(legacy->enable_index_watermarks);
        const auto enabled = parse(StandardUri(prefix + "&enable_index_watermarks=true"), error);
        ASSERT_TRUE(enabled) << error;
        EXPECT_TRUE(enabled->enable_index_watermarks);
        const auto disabled = parse(StandardUri(prefix + "&enable_index_watermarks=false"), error);
        ASSERT_TRUE(disabled) << error;
        EXPECT_FALSE(disabled->enable_index_watermarks);
    }
    for (const auto *value : {"", "1", "yes"}) {
        EXPECT_FALSE(ParseSizingPolicy(StandardUri(prefix + "&enable_index_watermarks=" + value), error)) << value;
    }
    EXPECT_FALSE(ValidateCapacityQuery(prefix + "&enable_index_watermarks=true&enable_index_watermarks=false", error));
}

TEST_F(MetaCacheSizingTest, WatermarksAreIndependentOfAutomaticSizing) {
    std::string error;
    for (const auto *type : {"local://?capacity=10&", "redis://host?capacity=auto&"}) {
        const std::string prefix(type);
        const auto policy = ParseSizingPolicy(
            StandardUri(prefix + "index_reclaim_ratio=0.45&index_stop_write_ratio=0.85&index_resume_write_ratio=0.7"),
            error);
        ASSERT_TRUE(policy) << error;
        EXPECT_DOUBLE_EQ(0.45, policy->index_reclaim_ratio);
        EXPECT_DOUBLE_EQ(0.85, policy->index_stop_write_ratio);
        EXPECT_DOUBLE_EQ(0.70, policy->index_resume_write_ratio);
        for (const auto *option : {"index_reclaim_ratio=0",
                                   "index_stop_write_ratio=0.8",
                                   "index_resume_write_ratio=0.5",
                                   "index_stop_write_ratio=1.1",
                                   "index_reclaim_ratio=0.800001",
                                   "index_stop_write_ratio="}) {
            EXPECT_FALSE(ParseSizingPolicy(StandardUri(prefix + option), error)) << option;
        }
        EXPECT_FALSE(ValidateCapacityQuery(prefix + "index_reclaim_ratio=1&index_reclaim_ratio=0.6", error));
        EXPECT_FALSE(ValidateCapacityQuery(prefix + "index_stop%5fwrite_ratio=1", error));
    }
}

TEST_F(MetaCacheSizingTest, GroupUsageIsSampledOnceAcrossLiveIndexes) {
    class TestCache final : public CacheWrapper {
    public:
        TestCache() : CacheWrapper(NewLRUCache(10 * kMiB, 0)) {}
        const char *Name() const override { return "TestCache"; }
        size_t GetUsage() const override {
            ++locked_reads;
            return used;
        }
        size_t SampleUsage() const override {
            ++samples;
            return used;
        }
        size_t GetOccupancyCount() const override {
            ADD_FAILURE() << "the index watermark only needs bytes";
            return 0;
        }
        size_t used = 0;
        mutable size_t samples = 0;
        mutable size_t locked_reads = 0;
    };
    MetaCacheSizing sizing{10, 0};
    sizing.enable_index_watermarks = true;
    auto group = std::make_shared<GroupCacheBudget>(sizing);
    auto first = std::make_shared<TestCache>();
    auto second = std::make_shared<TestCache>();
    MetaCacheBudget a(group);
    MetaCacheBudget b(group);
    const auto first_usage = a.Bind(first);
    ASSERT_TRUE(first_usage);
    EXPECT_EQ(first_usage, a.Bind(first));
    const auto second_usage = b.Bind(second);
    ASSERT_TRUE(second_usage);
    first->used = 4 * kMiB;
    group->Refresh();
    EXPECT_FALSE(group->ShouldReclaim());
    EXPECT_EQ(1u, first->samples);
    EXPECT_EQ(1u, second->samples);
    EXPECT_TRUE(a.HasIndexUsage());
    EXPECT_FALSE(b.HasIndexUsage());

    second->used = 2 * kMiB;
    group->Refresh();
    EXPECT_EQ(2u, first->samples);
    EXPECT_EQ(2u, second->samples);
    EXPECT_TRUE(b.HasIndexUsage());
    EXPECT_EQ(4 * kMiB, first_usage->load(std::memory_order_relaxed));
    EXPECT_EQ(2 * kMiB, second_usage->load(std::memory_order_relaxed));
    EXPECT_EQ(6 * kMiB, group->UsageBytes());
    EXPECT_TRUE(group->ShouldReclaim());
    EXPECT_FALSE(a.WriteStopped());
    second->used = 5 * kMiB;
    group->Refresh();
    EXPECT_EQ(3u, first->samples);
    EXPECT_EQ(3u, second->samples);
    EXPECT_TRUE(a.WriteStopped());
    EXPECT_TRUE(b.WriteStopped());
    group->OnReclaimSubmitted();
    EXPECT_FALSE(group->ShouldReclaim());
    EXPECT_TRUE(group->WriteStopped());
    group->Refresh();
    EXPECT_TRUE(group->ShouldReclaim());

    const auto original_sample = group->ReclaimSample();
    second->used = 4 * kMiB + 1;
    group->Refresh();
    // An older partial completion must not suppress the next round requested by a newer sample.
    group->RefreshAfterPartialReclaim(original_sample);
    EXPECT_TRUE(group->ShouldReclaim());
    EXPECT_TRUE(group->WriteStopped());
    --second->used;
    group->RefreshAfterPartialReclaim(group->ReclaimSample());
    EXPECT_FALSE(group->WriteStopped());
    EXPECT_TRUE(group->ShouldReclaim());

    sizing.capacity_mib = 8;
    group->Update(sizing);
    EXPECT_TRUE(group->WriteStopped());
    EXPECT_EQ(8 * kMiB, first->GetCapacity());
    EXPECT_EQ(8 * kMiB, second->GetCapacity());
    sizing.capacity_mib = 20;
    group->Update(sizing);
    EXPECT_FALSE(group->WriteStopped());
    EXPECT_FALSE(group->ShouldReclaim());
    EXPECT_EQ(20 * kMiB, first->GetCapacity());
    EXPECT_EQ(20 * kMiB, second->GetCapacity());
    auto late = std::make_shared<TestCache>();
    group->Bind(late);
    EXPECT_EQ(20 * kMiB, late->GetCapacity());
    second.reset();
    EXPECT_FALSE(b.HasIndexUsage());
    const auto samples = first->samples;
    EXPECT_EQ(0u, first->locked_reads);
    // Shrink validation must still wait for ongoing shard updates.
    EXPECT_EQ(4 * kMiB, group->MeasureUsage());
    EXPECT_EQ(1u, first->locked_reads);
    EXPECT_EQ(samples, first->samples);
    first.reset();
    late.reset();
    group->Refresh();
    EXPECT_EQ(0u, group->UsageBytes());
    EXPECT_FALSE(group->HasLiveCaches());
}

TEST_F(MetaCacheSizingTest, SnapshotRecoverySharesHeadroomAcrossInstances) {
    auto group = std::make_shared<GroupCacheBudget>(MetaCacheSizing{10, 0});
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetCacheBudget(std::make_shared<MetaCacheBudget>(group));
    MetaLocalBackend local;
    ASSERT_EQ(EC_OK, local.Init("instance", config));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, local.Put(nullptr, {1}, CacheLocationMapVector(1), PropertyMapVector(1)));
    const auto used = group->MeasureUsage();
    ASSERT_GT(used, 0u);
    EXPECT_EQ(9 * kMiB + kMiB / 2 - used, group->SnapshotGrowthLimit());
    MetaCacheBudget other(group);
    auto guard = group->TryLockSnapshotRecovery();
    ASSERT_TRUE(guard.owns_lock());
    bool acquired = true;
    std::thread contender([&] { acquired = other.Group().TryLockSnapshotRecovery().owns_lock(); });
    contender.join();
    EXPECT_FALSE(acquired);
    guard.unlock();
    EXPECT_TRUE(other.Group().TryLockSnapshotRecovery().owns_lock());
}

TEST_F(MetaCacheSizingTest, UsageSampleFollowsTheLocalCacheAcrossInstanceRebind) {
    auto group = std::make_shared<GroupCacheBudget>(MetaCacheSizing{16, 2});
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetCacheBudget(std::make_shared<MetaCacheBudget>(group));
    MetaLocalBackend first;
    ASSERT_EQ(EC_OK, first.Init("instance", config));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, first.Put(nullptr, {1}, CacheLocationMapVector(1), PropertyMapVector(1)));
    EXPECT_GT(group->MeasureUsage(), 0u);
    EXPECT_EQ(0u, first.GetMemUsage());
    group->Refresh();
    const auto used = first.GetMemUsage();
    ASSERT_GT(used, 0u);

    MetaLocalBackend replacement;
    ASSERT_EQ(EC_OK, replacement.Init("instance", config));
    group->Refresh();
    EXPECT_EQ(used, first.GetMemUsage());
    EXPECT_EQ(0u, replacement.GetMemUsage());
    ASSERT_EQ(EC_OK, first.Close());
    EXPECT_EQ(0u, first.GetMemUsage());
    group->Refresh();
    EXPECT_EQ(0u, group->UsageBytes());
}

TEST_F(MetaCacheSizingTest, LocalBackendUsesCurrentGroupPolicyAtInitialization) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=auto&num_shard_bits=auto");
    auto group = std::make_shared<GroupCacheBudget>(MetaCacheSizing{64, 5, true, true});
    auto budget = std::make_shared<MetaCacheBudget>(group);
    config->SetCacheBudget(budget);
    EXPECT_FALSE(budget->LiveSizing());
    // A cache constructed before a shrink but bound afterwards keeps its physical shards.
    auto pending_cache = NewLRUCache(64 * kMiB, 5, true, true);
    ASSERT_TRUE(pending_cache);
    MetaCacheBudget pending(group);
    group->Update(MetaCacheSizing{24, 3, true, true});
    pending.Bind(pending_cache);
    const auto pending_sizing = pending.LiveSizing();
    ASSERT_TRUE(pending_sizing);
    EXPECT_EQ(24u, pending_sizing->capacity_mib);
    EXPECT_EQ(5, pending_sizing->shard_bits);

    // Instances initialized after the shrink use both new settings.
    MetaLocalBackend local;
    ASSERT_EQ(EC_OK, local.Init("local", config));
    const auto local_sizing = budget->LiveSizing();
    ASSERT_TRUE(local_sizing);
    EXPECT_EQ(24u, local_sizing->capacity_mib);
    EXPECT_EQ(3, local_sizing->shard_bits);
    EXPECT_EQ(3 * kMiB, local.GetMaxEntrySize());
    ASSERT_EQ(EC_OK, local.Close());
    EXPECT_FALSE(budget->LiveSizing());
}
} // namespace
} // namespace kv_cache_manager
