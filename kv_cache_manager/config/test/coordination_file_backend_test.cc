#include <filesystem>
#include <future>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <memory>

#include "kv_cache_manager/config/test/coordination_backend_test_base.h"

namespace kv_cache_manager {

class CoordinationDirectoryTest : public TESTBASE {};

TEST_F(CoordinationDirectoryTest, ConcurrentFirstStart) {
    const auto uri = "file://" + GetPrivateTestRuntimeDataPath() + "shared";
    std::promise<void> start;
    auto ready = start.get_future().share();
    std::vector<std::future<bool>> workers;
    for (int i = 0; i < 8; ++i) {
        workers.push_back(std::async(std::launch::async, [ready, uri] {
            ready.wait();
            return CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri) != nullptr;
        }));
    }
    start.set_value();
    for (auto &worker : workers) {
        EXPECT_TRUE(worker.get());
    }
}

TEST_F(CoordinationDirectoryTest, ConcurrentRegistrationDoesNotOverwriteWinner) {
    const auto uri = "file://" + GetPrivateTestRuntimeDataPath() + "fixed-count";
    std::promise<void> start;
    auto ready = start.get_future().share();
    const auto register_count = [&](const std::string &count) {
        auto backend = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri);
        ready.wait();
        return backend ? backend->CreateValue("count", count) : EC_ERROR;
    };
    auto two = std::async(std::launch::async, register_count, "2");
    auto three = std::async(std::launch::async, register_count, "3");
    start.set_value();
    const auto result = two.get();
    ASSERT_TRUE(result == EC_EXIST || result == EC_OK);
    EXPECT_EQ(result == EC_OK ? EC_EXIST : EC_OK, three.get());
    auto reopened = CoordinationBackendFactory::CreateAndInitCoordinationBackend(uri);
    ASSERT_NE(nullptr, reopened);
    std::string value;
    ASSERT_EQ(EC_OK, reopened->GetValue("count", value));
    EXPECT_EQ(result == EC_OK ? "2" : "3", value);
}

CoordinationBackendTestConfig file_backend_config{
    .get_test_uri =
        [](CoordinationBackendTest *test_base) {
            return "file://" + test_base->GetPrivateTestRuntimeDataPath() + "coordination_test";
        },
    .set_up_ =
        [](CoordinationBackendTest *test_base) {
            // 创建测试目录
            std::string test_dir = test_base->GetPrivateTestRuntimeDataPath() + "coordination_test";
            std::error_code ec;
            std::filesystem::create_directories(test_dir, ec);
        },
    .tear_down_ =
        [](CoordinationBackendTest *test_base) {
            // 清理测试目录
            std::error_code ec;
            std::string test_dir = test_base->GetPrivateTestRuntimeDataPath() + "coordination_test";
            std::filesystem::remove_all(test_dir, ec);
        }};

INSTANTIATE_TEST_SUITE_P(CoordinationBackendFileTest, CoordinationBackendTest, testing::Values(file_backend_config));

} // namespace kv_cache_manager
