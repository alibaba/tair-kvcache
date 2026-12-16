#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

#include "kv_cache_manager/common/memory_util.h"
#include "kv_cache_manager/common/unittest.h"

namespace kv_cache_manager {
namespace {

constexpr uint64_t kGiB = uint64_t{1} << 30;

class MemoryUtilTest : public TESTBASE {
protected:
    void SetUp() override {
        std::string pattern = (std::filesystem::temp_directory_path() / "kvcm-memory-util-XXXXXX").string();
        const char *path = mkdtemp(pattern.data());
        ASSERT_NE(nullptr, path);
        root_ = path;
    }

    void TearDown() override {
        if (!root_.empty()) {
            std::error_code error;
            std::filesystem::remove_all(root_, error);
            EXPECT_FALSE(error);
        }
    }

    std::string WriteMemInfo(std::string_view contents) {
        const std::filesystem::path file = root_ / "meminfo";
        std::ofstream out(file);
        out << contents << "\n";
        out.close();
        EXPECT_TRUE(out);
        return file.string();
    }

    std::filesystem::path root_;
};

TEST_F(MemoryUtilTest, ReadsValidSystemMemoryInfoAndTotalOnly) {
    const std::string full_path =
        WriteMemInfo("MemTotal:\t  4194304   kB\nMemFree: 1048576 kB\nMemAvailable:   0   kB");
    SystemMemoryInfo info;
    ASSERT_TRUE(ReadSystemMemoryInfo(full_path.c_str(), info));
    EXPECT_EQ(4 * kGiB, info.total_bytes);
    EXPECT_EQ(0u, info.available_bytes);

    uint64_t total_bytes = 0;
    ASSERT_TRUE(ReadSystemTotalMemoryBytes(full_path.c_str(), total_bytes));
    EXPECT_EQ(4 * kGiB, total_bytes);

    // MemTotal-only file succeeds for total reader and fails for full reader.
    const std::string total_only_path = WriteMemInfo("MemTotal: 8388608 kB");
    ASSERT_TRUE(ReadSystemTotalMemoryBytes(total_only_path.c_str(), total_bytes));
    EXPECT_EQ(8 * kGiB, total_bytes);
    EXPECT_FALSE(ReadSystemMemoryInfo(total_only_path.c_str(), info));
    EXPECT_EQ(4 * kGiB, info.total_bytes);
    EXPECT_EQ(0u, info.available_bytes);

    // Duplicate MemTotal uses consistent last-wins semantics across both readers.
    const std::string dup_path = WriteMemInfo("MemTotal: 4194304 kB\nMemTotal: 8388608 kB\nMemAvailable: 2097152 kB");
    ASSERT_TRUE(ReadSystemMemoryInfo(dup_path.c_str(), info));
    ASSERT_TRUE(ReadSystemTotalMemoryBytes(dup_path.c_str(), total_bytes));
    EXPECT_EQ(8 * kGiB, info.total_bytes);
    EXPECT_EQ(8 * kGiB, total_bytes);
}

TEST_F(MemoryUtilTest, RejectsInvalidInputsWithoutModifyingOutputs) {
    SystemMemoryInfo info{123, 45};
    uint64_t total_bytes = 678;
    EXPECT_FALSE(ReadSystemMemoryInfo(nullptr, info));
    EXPECT_FALSE(ReadSystemTotalMemoryBytes(nullptr, total_bytes));
    const std::string missing = (root_ / "missing").string();
    EXPECT_FALSE(ReadSystemMemoryInfo(missing.c_str(), info));
    EXPECT_FALSE(ReadSystemTotalMemoryBytes(missing.c_str(), total_bytes));

    const std::string_view invalid_total[] = {
        "MemFree: 4194304 kB",
        "MemTotal: 0 kB\nMemAvailable: 0 kB",
        "MemTotal: 4194304 kB\nMemTotal: 0 kB\nMemAvailable: 0 kB",
        "MemTotal: 4194304 MB\nMemAvailable: 4194304 kB",
        "MemTotal: 4194304x kB\nMemAvailable: 4194304 kB",
        "MemTotal: -1 kB\nMemAvailable: 4194304 kB",
        "MemTotal: 4194304 kB extra\nMemAvailable: 4194304 kB",
        "MemTotal: 18446744073709551615 kB\nMemAvailable: 4194304 kB",
    };
    for (std::string_view contents : invalid_total) {
        SCOPED_TRACE(contents);
        const std::string path = WriteMemInfo(contents);
        EXPECT_FALSE(ReadSystemTotalMemoryBytes(path.c_str(), total_bytes));
        EXPECT_FALSE(ReadSystemMemoryInfo(path.c_str(), info));
    }

    const std::string avail_gt_total = WriteMemInfo("MemTotal: 4194304 kB\nMemAvailable: 4194305 kB");
    EXPECT_FALSE(ReadSystemMemoryInfo(avail_gt_total.c_str(), info));
    EXPECT_EQ(123u, info.total_bytes);
    EXPECT_EQ(45u, info.available_bytes);
    EXPECT_EQ(678u, total_bytes);
}

TEST_F(MemoryUtilTest, ReadsRealProcMemInfo) {
    uint64_t total_bytes = 0;
    ASSERT_TRUE(ReadSystemTotalMemoryBytes(kProcMemInfoPath, total_bytes));
    EXPECT_GT(total_bytes, 0u);
}

} // namespace
} // namespace kv_cache_manager
