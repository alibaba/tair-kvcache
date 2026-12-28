#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <thread>
#include <unistd.h>

#include "alog/Appender.h"
#include "alog/Logger.h"
#include "src/master/common/env_util.h"
#include "src/master/common/logger.h"
#include "src/master/common/unittest.h"

using namespace kv_cache_manager;

class LoggerTest : public TESTBASE {
public:
    void SetUp() override {}

    void TearDown() override {}
};

TEST_F(LoggerTest, TestSimple) {
    {
        LoggerBroker::InitLogger("");
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_TO_CONSOLE", "1");
        LoggerBroker::InitLogger("");
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        LoggerBroker::InitLogger("");
        KVCM_INTERVAL_LOG_DEBUG(2, "test interval debug1");
        KVCM_INTERVAL_LOG_DEBUG(2, "test interval debug2");
        KVCM_INTERVAL_LOG_DEBUG(2, "test interval debug3");
        KVCM_INTERVAL_LOG_INFO(1, "test interval info");
        KVCM_INTERVAL_LOG_WARN(1, "test interval warn");
        KVCM_INTERVAL_LOG_ERROR(1, "test interval error");
        LoggerBroker::DestroyLogger();
    }

    {
        LoggerBroker::InitLogger("");
        KVCM_PERIOD_LOG_DEBUG(2, "test period debug1");
        KVCM_PERIOD_LOG_DEBUG(2, "test period debug2");
        KVCM_PERIOD_LOG_INFO(1, "test period info");
        KVCM_PERIOD_LOG_WARN(1, "test period warn");
        KVCM_PERIOD_LOG_ERROR(1, "test period error");
        LoggerBroker::DestroyLogger();
    }
}

TEST_F(LoggerTest, TestSetLogLevel) {
    {
        LoggerBroker::InitLogger("");
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::SetLogLevel(Logger::LEVEL_DEBUG);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        ASSERT_EQ(Logger::LEVEL_DEBUG, LoggerBroker::base_log_level_);
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "WARN");
        LoggerBroker::InitLogger("");
        ASSERT_EQ(Logger::LEVEL_WARN, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::SetLogLevel(Logger::LEVEL_DEBUG);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        ASSERT_EQ(Logger::LEVEL_DEBUG, LoggerBroker::base_log_level_);
        LoggerBroker::SetLogLevel(9999);
        ASSERT_EQ(Logger::LEVEL_DEBUG, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "INVALID_LEVEL");
        LoggerBroker::InitLogger("");
        ASSERT_EQ(Logger::LEVEL_UNSET, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::SetLogLevel(9999);
        ASSERT_EQ(Logger::LEVEL_UNSET, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "100");
        LoggerBroker::InitLogger("");
        ASSERT_EQ(Logger::LEVEL_UNSET, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }
}

TEST_F(LoggerTest, TestClientLogger) {
    {
        LoggerBroker::InitLoggerForClient();
        ASSERT_EQ(Logger::LEVEL_UNSET, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "DEBUG");
        LoggerBroker::InitLoggerForClient();
        ASSERT_EQ(Logger::LEVEL_DEBUG, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        const std::string client_marker = "kvcm_client_autoflush_info_" + std::to_string(::getpid());
        KVCM_LOG_INFO("%s", client_marker.c_str());
        {
            std::ifstream ifs("logs/kv_cache_manager_client.log");
            ASSERT_TRUE(ifs.is_open());
            std::ostringstream oss;
            oss << ifs.rdbuf();
            EXPECT_NE(oss.str().find(client_marker), std::string::npos);
        }
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::SetLogLevel(Logger::LEVEL_INFO);
        ASSERT_EQ(Logger::LEVEL_INFO, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "ERROR");
        LoggerBroker::InitLoggerForClient();
        ASSERT_EQ(Logger::LEVEL_ERROR, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "INVALID_LEVEL");
        LoggerBroker::InitLoggerForClient();
        ASSERT_EQ(Logger::LEVEL_UNSET, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }

    {
        ScopedEnv env("KVCM_LOG_LEVEL", "100");
        LoggerBroker::InitLoggerForClient();
        ASSERT_EQ(Logger::LEVEL_UNSET, LoggerBroker::base_log_level_);
        KVCM_LOG_DEBUG("test debug");
        KVCM_LOG_INFO("test info");
        KVCM_LOG_WARN("test warn");
        KVCM_LOG_ERROR("test error");
        LoggerBroker::DestroyLogger();
    }
}

TEST_F(LoggerTest, TestInitLoggerForClientOnce) {

    ScopedEnv env("KVCM_LOG_LEVEL", "DEBUG");
    LoggerBroker::InitLoggerForClientOnce();
    constexpr int kThreadCount = 10; // 测试线程数
    constexpr int kIterations = 100; // 每个线程调用次数
    std::vector<std::thread> threads;
    std::atomic<int> success_count{0};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    // 创建多个线程
    for (int i = 0; i < kThreadCount; ++i) {
        threads.emplace_back([&]() {
            // 等待所有线程准备就绪
            ready++;
            while (!go) {
                std::this_thread::yield();
            }
            // 每个线程多次调用初始化
            for (int j = 0; j < kIterations; ++j) {
                LoggerBroker::InitLoggerForClientOnce();
                if (LoggerBroker::logger_) {
                    success_count++;
                }
            }
            KVCM_LOG_DEBUG("test debug");
        });
    }
    // 等待所有线程准备就绪
    while (ready < kThreadCount) {
        std::this_thread::yield();
    }
    go = true; // 同时启动所有线程
    // 等待所有线程完成
    for (auto &t : threads) {
        t.join();
    }
    // 验证结果
    ASSERT_GT(success_count, 0);
    ASSERT_TRUE(LoggerBroker::logger_);
    ASSERT_EQ(Logger::LEVEL_DEBUG, LoggerBroker::base_log_level_);
    LoggerBroker::DestroyLogger();
}

TEST_F(LoggerTest, TestUpdateLogLevel) {
    LoggerBroker::InitLogger("");
    LoggerBroker::SetLogLevel(Logger::LEVEL_DEBUG);
    std::atomic<bool> stop{false};
    std::future f = std::async(std::launch::async, [&]() {
        while (!stop) {
            KVCM_LOG_DEBUG("test debug, wait log level update");
        }
    });
    ASSERT_EQ(Logger::LEVEL_DEBUG, LoggerBroker::base_log_level_);
    usleep(1000);
    LoggerBroker::SetLogLevel(Logger::LEVEL_INFO);
    KVCM_LOG_DEBUG("test debug, logger info update");
    KVCM_LOG_INFO("test info, logger info update");
    stop = true;
    f.wait();
    ASSERT_EQ(Logger::LEVEL_INFO, LoggerBroker::base_log_level_);
    LoggerBroker::DestroyLogger();
}

TEST_F(LoggerTest, TestExternalLogRouter) {
    static std::atomic<int> skip_init_calls{0};
    static std::atomic<int> level_calls{0};
    static std::atomic<int> log_calls{0};
    skip_init_calls = 0;
    level_calls = 0;
    log_calls = 0;

    static const ExternalLogRouter kRouter = {
        []() -> bool {
            skip_init_calls.fetch_add(1);
            return true;
        },
        [](uint32_t level, bool *enabled) -> bool {
            level_calls.fetch_add(1);
            if (enabled != nullptr) {
                *enabled = (level <= Logger::LEVEL_WARN);
            }
            return true;
        },
        [](uint32_t, const char *, int, const char *, const char *, va_list) -> bool {
            log_calls.fetch_add(1);
            return true;
        },
    };

    LoggerBroker::SetExternalRouter(&kRouter);
    LoggerBroker::InitLoggerForClientOnce();
    EXPECT_EQ(1, skip_init_calls.load());
    EXPECT_TRUE(LoggerBroker::IsLevelEnable(Logger::LEVEL_WARN));
    EXPECT_FALSE(LoggerBroker::IsLevelEnable(Logger::LEVEL_INFO));
    KVCM_LOG_WARN("routed warn %d", 42);
    KVCM_LOG_INFO("filtered info %d", 42);
    EXPECT_GE(level_calls.load(), 4);
    EXPECT_EQ(1, log_calls.load());
    LoggerBroker::SetExternalRouter(nullptr);
}

TEST_F(LoggerTest, TestAsyncConfigErrorLogFlushesImmediately) {
    // Debug builds set KVCM_LOG_TO_CONSOLE=1 in unittest.h; explicitly route to file here.
    ScopedEnv env_console("KVCM_LOG_TO_CONSOLE", "0");
    const std::filesystem::path base_dir =
        std::filesystem::temp_directory_path() / ("kvcm_async_err_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    ASSERT_TRUE(std::filesystem::create_directories(base_dir, ec));

    const std::filesystem::path log_file = base_dir / "async.log";
    const std::filesystem::path conf_file = base_dir / "logger.conf";
    {
        std::ofstream ofs(conf_file);
        ofs << "alog.rootLogger=INFO, rootAppender\n"
            << "alog.appender.rootAppender=FileAppender\n"
            << "alog.appender.rootAppender.fileName=" << log_file.string() << "\n"
            << "alog.appender.rootAppender.layout=PatternLayout\n"
            << "alog.appender.rootAppender.layout.LogPattern=[%%d] [%%l] [%%p:%%t] %%m\n"
            << "alog.appender.rootAppender.async_flush=true\n"
            << "alog.appender.rootAppender.flush=false\n"
            << "alog.appender.rootAppender.flush_interval=60000\n"
            << "alog.appender.rootAppender.compress=false\n";
    }

    ASSERT_TRUE(LoggerBroker::InitLogger(conf_file.string()));
    LoggerBroker::SetLogLevel(Logger::LEVEL_INFO);
    const std::string marker = "kvcm_async_error_flush_" + std::to_string(::getpid());
    KVCM_LOG_ERROR("%s", marker.c_str());

    std::ifstream ifs(log_file);
    ASSERT_TRUE(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    EXPECT_NE(oss.str().find(marker), std::string::npos);
    LoggerBroker::DestroyLogger();
    std::filesystem::remove_all(base_dir, ec);
}

TEST_F(LoggerTest, TestLogFileOverrideAndInvalidDirectory) {
    ScopedEnv env_console("KVCM_LOG_TO_CONSOLE", "0");
    const std::filesystem::path base_dir =
        std::filesystem::temp_directory_path() / ("kvcm_logger_test_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);
    ASSERT_TRUE(std::filesystem::create_directories(base_dir, ec));

    // Valid KVCM_LOG_FILE override (async enabled): ERROR flushes immediately,
    // and INFO flushes asynchronously via alog's background EventBase.
    const std::filesystem::path valid_log = base_dir / "nested" / "override.log";
    {
        ScopedEnv env_file("KVCM_LOG_FILE", valid_log.c_str());
        ScopedEnv env_async("KVCM_LOG_ASYNC", "1");
        ASSERT_TRUE(LoggerBroker::InitLogger(""));
        LoggerBroker::SetLogLevel(Logger::LEVEL_INFO);
        const std::string err_marker = "kvcm_override_error_" + std::to_string(::getpid());
        const std::string info_marker = "kvcm_override_async_info_" + std::to_string(::getpid());
        KVCM_LOG_ERROR("%s", err_marker.c_str());

        {
            std::ifstream ifs(valid_log);
            ASSERT_TRUE(ifs.is_open());
            std::ostringstream oss;
            oss << ifs.rdbuf();
            EXPECT_NE(oss.str().find(err_marker), std::string::npos);
        }

        KVCM_LOG_INFO("%s", info_marker.c_str());
        bool saw_async_info = false;
        for (int attempt = 0; attempt < 20; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            std::ifstream ifs(valid_log);
            if (ifs.is_open()) {
                std::ostringstream oss;
                oss << ifs.rdbuf();
                if (oss.str().find(info_marker) != std::string::npos) {
                    saw_async_info = true;
                    break;
                }
            }
        }
        EXPECT_TRUE(saw_async_info);
        LoggerBroker::DestroyLogger();
    }

    // Invalid KVCM_LOG_FILE where a parent component is a regular file must fail
    // cleanly without throwing an uncaught filesystem exception.
    const std::filesystem::path regular_file = base_dir / "not_a_dir";
    {
        std::ofstream ofs(regular_file);
        ofs << "placeholder";
    }
    const std::filesystem::path invalid_log = regular_file / "kvcm.log";
    {
        ScopedEnv env_file("KVCM_LOG_FILE", invalid_log.c_str());
        EXPECT_FALSE(LoggerBroker::InitLogger(""));
    }

    std::filesystem::remove_all(base_dir, ec);
}

TEST_F(LoggerTest, FlushLoggersForExitFlushesAndKeepsThirdPartyLogger) {
    LoggerBroker::DestroyLogger();
    ASSERT_TRUE(LoggerBroker::InitLogger(""));
    auto *sdk_logger = alog::Logger::getLogger("third-party-sdk", false);
    sdk_logger->setLevel(alog::LOG_LEVEL_WARN);

    const auto log_file = std::filesystem::path(GetPrivateTestRuntimeDataPath()) / "sdk.log";
    auto *appender = static_cast<alog::FileAppender *>(alog::FileAppender::getAppender(log_file.c_str()));
    // Do not register the appender for background flushing; only the exit flush can drain it here.
    appender->setAsyncFlush(true);
    sdk_logger->setAppender(appender);
    sdk_logger->log(alog::LOG_LEVEL_WARN, "pending SDK record");
    EXPECT_EQ(0u, std::filesystem::file_size(log_file));

    LoggerBroker::FlushLoggersForExit();

    std::ifstream input(log_file);
    std::ostringstream contents;
    contents << input.rdbuf();
    EXPECT_NE(std::string::npos, contents.str().find("pending SDK record"));
    const auto *registered_logger = alog::Logger::getLogger("third-party-sdk", false);
    EXPECT_EQ(sdk_logger, registered_logger);
    EXPECT_EQ(alog::LOG_LEVEL_WARN, registered_logger->getLevel());
    LoggerBroker::DestroyLogger();
}

TEST_F(LoggerTest, FlushLoggersForExitSurvivesConcurrentThirdPartyLogging) {
    LoggerBroker::DestroyLogger();
    ASSERT_TRUE(LoggerBroker::InitLogger(""));
    auto *sdk_logger = alog::Logger::getLogger("third-party-sdk-thread", false);
    sdk_logger->setLevel(alog::LOG_LEVEL_INFO);
    const auto log_file = std::filesystem::path(GetPrivateTestRuntimeDataPath()) / "sdk.log";
    auto *appender = alog::FileAppender::getAppender(log_file.c_str());
    appender->setAutoFlush(true);
    sdk_logger->setAppender(appender);

    std::promise<void> first_log;
    auto started = first_log.get_future();
    std::atomic<bool> flushed{false};
    std::thread worker([&] {
        sdk_logger->log(alog::LOG_LEVEL_INFO, "SDK log before exit flush");
        first_log.set_value();
        while (!flushed.load()) {
            sdk_logger->log(alog::LOG_LEVEL_DEBUG, "SDK log attempt during exit flush");
            std::this_thread::yield();
        }
        sdk_logger->log(alog::LOG_LEVEL_INFO, "SDK log after exit flush");
    });

    started.wait();
    LoggerBroker::FlushLoggersForExit();
    flushed.store(true);
    worker.join();

    std::ifstream input(log_file);
    std::ostringstream contents;
    contents << input.rdbuf();
    EXPECT_NE(std::string::npos, contents.str().find("SDK log after exit flush"));
    LoggerBroker::DestroyLogger();
}

TEST_F(LoggerTest, FlushLoggersForExitDrainsLateRotationAtProcessExit) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    const std::filesystem::path log_dir(GetPrivateTestRuntimeDataPath());
    const auto log_file = log_dir / "rotation.log";
    const auto old_archive = log_dir / "rotation.log.00000000000000-001";
    const auto trash_dir = log_dir / "retired-log-files-for-exit-rotation";
    const std::string previous_record = "previous record\n";
    const char *late_record = "record queued after exit flush";

    ASSERT_EXIT(
        {
            LoggerBroker::DestroyLogger();
            std::filesystem::create_directory(trash_dir);
            std::ofstream(log_file) << previous_record;
            std::ofstream(old_archive) << "old archive\n";
            alog::Logger::setTrashDir(trash_dir.string());

            auto *logger = alog::Logger::getLogger("exit-rotation", false);
            logger->setLevel(alog::LOG_LEVEL_INFO);
            auto *appender = static_cast<alog::FileAppender *>(alog::FileAppender::getAppender(log_file.c_str()));
            appender->setMaxSizeByBytes(previous_record.size() + 1);
            appender->setHistoryLogKeepCount(1);
            appender->setFlushThreshold(1024 * 1024);
            appender->setFlushIntervalInMS(60 * 60 * 1000);
            appender->setAsyncFlush(true);
            appender->registerAsyncFlush();
            logger->setAppender(appender);
            LoggerBroker::FlushLoggersForExit();
            logger->log(alog::LOG_LEVEL_INFO, "%s", late_record);
            if (std::filesystem::file_size(log_file) != previous_record.size() ||
                !std::filesystem::exists(old_archive)) {
                std::exit(2);
            }
            std::exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");

    std::ifstream active_log(log_file);
    std::string line;
    ASSERT_TRUE(std::getline(active_log, line));
    EXPECT_NE(std::string::npos, line.find(late_record));
    EXPECT_FALSE(std::filesystem::exists(old_archive));
    std::ifstream rotated_log;
    for (const auto &entry : std::filesystem::directory_iterator(log_dir)) {
        if (entry.path().filename().string().find("rotation.log.") == 0) {
            rotated_log.open(entry.path());
            break;
        }
    }
    ASSERT_TRUE(std::getline(rotated_log, line));
    EXPECT_EQ(previous_record, line + '\n');
    const std::filesystem::directory_iterator retired(trash_dir);
    ASSERT_NE(retired, std::filesystem::directory_iterator{});
    std::ifstream retired_log(retired->path());
    ASSERT_TRUE(std::getline(retired_log, line));
    EXPECT_EQ("old archive", line);
}
