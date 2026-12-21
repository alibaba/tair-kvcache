#include <filesystem>
#include <fstream>

#include "src/master/common/cgroup_memory.h"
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
    auto no_probe = []() -> std::optional<uint64_t> {
        ADD_FAILURE() << "manual capacity must not read cgroups";
        return std::nullopt;
    };
    auto defaults = ResolveMetaCacheSizing(StandardUri(), no_probe);
    ASSERT_TRUE(defaults);
    EXPECT_EQ(65536u, defaults->capacity_mib);
    EXPECT_EQ(15, defaults->shard_bits);
    for (const auto &[capacity, bits] : {std::pair{1, 0}, {3, 0}, {4, 1}, {409600, 17}, {4194304, 19}}) {
        auto sizes = ResolveMetaCacheSizing(
            StandardUri("local://?capacity=" + std::to_string(capacity) + "&num_shard_bits=auto"), no_probe);
        ASSERT_TRUE(sizes);
        EXPECT_EQ(bits, sizes->shard_bits);
    }
}

TEST_F(MetaCacheSizingTest, RejectsInvalidLimitsAndNumbers) {
    const StandardUri uri("local://?capacity=auto&num_shard_bits=auto");
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, []() -> std::optional<uint64_t> { return std::nullopt; }));
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, []() -> std::optional<uint64_t> { return kMiB; }));
    for (const auto *arg : {"capacity=", "num_shard_bits=", "capacity=0", "capacity=-1",
                            "capacity=18446744073709551615", "capacity=autoX", "num_shard_bits=20",
                            "num_shard_bits=-1", "num_shard_bits=-0", "num_shard_bits=32"}) {
        EXPECT_FALSE(ResolveMetaCacheSizing(StandardUri(std::string("local://?") + arg))) << arg;
    }
}

TEST_F(MetaCacheSizingTest, RejectsDuplicateAndEncodedPolicyKeysBeforeParsing) {
    for (const auto *arg : {"capacity=auto&capacity=128", "capacity=&capacity=auto",
                            "capacity_ratio=1&capacity_ratio=1", "num_shard_bits=auto&num_shard_bits=0",
                            "%63apacity=auto", "num%5Fshard_bits=3", "capacity%5fratio=0.2",
                            "max%5Ftotal_capacity_ratio=0.8"}) {
        std::string error;
        EXPECT_FALSE(ValidateCapacityQuery(std::string("local://?") + arg, error)) << arg;
        EXPECT_FALSE(error.empty());
    }
    std::string error;
    EXPECT_TRUE(
        ValidateCapacityQuery("redis://host?capacity=auto&capacity_ratio=0.5&num_shard_bits=auto&x=1&x=2", error));
}

TEST_F(MetaCacheSizingTest, StoredQueryAllowsDuplicateKeysButRejectsMasterSettings) {
    std::string error;
    const std::string duplicate = "local://?capacity=1&capacity=auto&capacity_ratio=0.5&capacity_ratio=0.4"
                                  "&num_shard_bits=0&num_shard_bits=auto";
    EXPECT_TRUE(ValidateCapacityQuery(duplicate, error, true));
    EXPECT_TRUE(error.empty());
    EXPECT_FALSE(ValidateCapacityQuery("local://?max_total_capacity_ratio=0.8", error, true));
}

TEST_F(MetaCacheSizingTest, StoredQueryIgnoresEscapedKeysWithoutOverridingLiteralKeys) {
    const std::string escaped = "local://?%63apacity=64&num%5Fshard_bits=0&capacity%5Fratio=0.4"
                                "&max%5Ftotal_capacity_ratio=0.8";
    std::string error;
    ASSERT_TRUE(ValidateCapacityQuery(escaped, error, true));
    const auto defaults = ParseStoredSizingPolicy(StandardUri(escaped), error);
    ASSERT_TRUE(defaults);
    EXPECT_EQ(65536u, defaults->capacity_mib);
    EXPECT_EQ(15, defaults->shard_bits);
    EXPECT_DOUBLE_EQ(0.75, defaults->capacity_ratio);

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
    const StandardUri duplicate("local://?capacity=auto&capacity=24&num_shard_bits=4&num_shard_bits=0&capacity_ratio=");
    const auto fixed = ParseStoredSizingPolicy(duplicate, error);
    ASSERT_TRUE(fixed);
    EXPECT_FALSE(fixed->capacity_auto);
    EXPECT_EQ(24u, fixed->capacity_mib);
    EXPECT_EQ(0, fixed->shard_bits);
    const StandardUri automatic("local://?capacity=1&capacity=auto&capacity_ratio=0.4&num_shard_bits=auto");
    const auto policy = ParseStoredSizingPolicy(automatic, error);
    ASSERT_TRUE(policy);
    EXPECT_TRUE(policy->capacity_auto);
    EXPECT_TRUE(policy->num_shard_bits_auto);
    EXPECT_DOUBLE_EQ(0.4, policy->capacity_ratio);
}

TEST_F(MetaCacheSizingTest, StoredPolicyStillRejectsUnsafeNumbersAndBadAutomaticRatios) {
    for (const auto *arg : {"capacity=0", "capacity=17592186044416", "capacity=18446744073709551615",
                            "num_shard_bits=-1", "num_shard_bits=20", "num_shard_bits=2147483647",
                            "capacity=auto&capacity_ratio=", "capacity=auto&capacity_ratio=0.4&capacity_ratio=1.1"}) {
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

TEST_F(MetaCacheSizingTest, RatioIsPerInstanceAndRoundedDownInMiB) {
    const auto probe = []() -> std::optional<uint64_t> { return 1000 * kMiB; };
    for (const auto &[rate, expected] : {std::pair{"0.35", 350}, {"0.399999", 399}, {"0.4", 400}, {"1.0", 1000}}) {
        const auto sized = ResolveMetaCacheSizing(
            StandardUri(std::string("local://?capacity=auto&num_shard_bits=auto&capacity_ratio=") + rate), probe);
        ASSERT_TRUE(sized);
        EXPECT_EQ(expected, sized->capacity_mib);
        EXPECT_TRUE(sized->capacity_auto);
        EXPECT_TRUE(sized->num_shard_bits_auto);
        EXPECT_DOUBLE_EQ(std::stod(rate), sized->capacity_ratio);
    }
    const auto manual = ResolveMetaCacheSizing(
        StandardUri("local://?capacity=300&capacity_ratio=0.35&num_shard_bits=auto"), probe);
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
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, unlimited, 20 * kGiB));
    EXPECT_FALSE(ResolveMetaCacheSizing(uri, probe, kMiB));
}

TEST_F(MetaCacheSizingTest, HostLimitPrecedesAutomaticSharding) {
    constexpr uint64_t kGiB = 1024 * kMiB;
    const auto sized = ResolveMetaCacheSizing(
        StandardUri("local://?capacity=65536&num_shard_bits=auto"), nullptr, 20 * kGiB);
    ASSERT_TRUE(sized);
    EXPECT_EQ(65536u, sized->capacity_mib);
    EXPECT_EQ(17 * kGiB, sized->EffectiveCapacityBytes());
    EXPECT_EQ(13, sized->shard_bits);

    const auto probe = []() -> std::optional<uint64_t> { return 20 * kGiB; };
    const auto fixed_bits = ResolveMetaCacheSizing(
        StandardUri("local://?capacity=auto&capacity_ratio=1&num_shard_bits=15"), probe, 20 * kGiB);
    ASSERT_TRUE(fixed_bits);
    EXPECT_EQ(17 * kGiB, fixed_bits->EffectiveCapacityBytes());
    EXPECT_EQ(15, fixed_bits->shard_bits);
}

TEST_F(MetaCacheSizingTest, LocalBackendUsesExactAdmittedBytesAndShardCount) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=64&num_shard_bits=auto");
    const auto sizing = ResolveMetaCacheSizing(StandardUri(config->GetStorageUri()), nullptr, 21 * kMiB);
    ASSERT_TRUE(sizing);
    constexpr uint64_t expected = 21 * kMiB * 85 / 100;
    EXPECT_EQ(expected, sizing->EffectiveCapacityBytes());
    EXPECT_EQ(3, sizing->shard_bits);
    auto budget = std::make_shared<MetaCacheBudget>(*sizing);
    config->SetCacheBudget(budget);
    MetaLocalBackend local;
    ASSERT_EQ(EC_OK, local.Init("local", config));
    EXPECT_EQ(expected, budget->LiveCapacityBytes());
    const auto live = budget->LiveSizing();
    ASSERT_TRUE(live);
    EXPECT_EQ(expected, live->EffectiveCapacityBytes());
    EXPECT_EQ(17u, live->capacity_mib);
    EXPECT_EQ(3, live->shard_bits);
    ASSERT_EQ(EC_OK, local.Close());
}

TEST_F(MetaCacheSizingTest, LocalBackendBindsTheAdmittedBudget) {
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=auto&num_shard_bits=auto");
    auto budget = std::make_shared<MetaCacheBudget>(MetaCacheSizing{24, 3, true});
    config->SetCacheBudget(budget);
    EXPECT_FALSE(budget->LiveCapacityBytes());
    MetaLocalBackend local;
    ASSERT_EQ(EC_OK, local.Init("local", config));
    EXPECT_EQ(24 * kMiB, budget->LiveCapacityBytes());
    const auto local_sizing = budget->LiveSizing();
    ASSERT_TRUE(local_sizing);
    EXPECT_EQ(24u, local_sizing->capacity_mib);
    EXPECT_EQ(3, local_sizing->shard_bits);
    EXPECT_EQ(3 * kMiB, local.GetMaxEntrySize());
    ASSERT_EQ(EC_OK, local.Close());
    EXPECT_FALSE(budget->LiveCapacityBytes());
}
} // namespace
} // namespace kv_cache_manager
