#include <memory>
#include <typeinfo>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/dummy_metrics_reporter.h"
#include "src/master/metrics/metrics_extension.h"
#include "src/master/metrics/local_metrics_reporter.h"
#include "src/master/metrics/logging_metrics_reporter.h"
#include "src/master/metrics/metrics_reporter_factory.h"

using namespace kv_cache_manager;

class MetricsReporterFactoryTest : public TESTBASE {
protected:
    void SetUp() override { factory_ = std::make_unique<MetricsReporterFactory>(); }

    void TearDown() override { factory_.reset(); }

    std::unique_ptr<MetricsReporterFactory> factory_;
};

TEST_F(MetricsReporterFactoryTest, TestConstructor) { EXPECT_NE(factory_, nullptr); }

TEST_F(MetricsReporterFactoryTest, TestInitWithNull) {
    // nullptr is allowed
    EXPECT_TRUE(factory_->Init(nullptr, nullptr));
}

TEST_F(MetricsReporterFactoryTest, TestCreateDummyReporter) {
    auto reporter = factory_->Create("dummy", "");
    EXPECT_NE(reporter, nullptr);
    auto dummy_reporter = std::dynamic_pointer_cast<DummyMetricsReporter>(reporter);
    EXPECT_NE(dummy_reporter, nullptr);
}

TEST_F(MetricsReporterFactoryTest, TestConfiguredExtension) {
    if (*ExtensionReporterName()) {
        EXPECT_TRUE(factory_->IsSupportedType(ExtensionReporterName()));
        EXPECT_NE(factory_->Create(ExtensionReporterName(), ""), nullptr);
    }
}

TEST_F(MetricsReporterFactoryTest, TestCreateLocalReporter) {
    auto reporter = factory_->Create("local", "");
    ASSERT_NE(reporter, nullptr);
    EXPECT_TRUE(typeid(*reporter) == typeid(LocalMetricsReporter));
}

TEST_F(MetricsReporterFactoryTest, TestCreateLoggingReporter) {
    auto reporter = factory_->Create("logging", "");
    EXPECT_NE(reporter, nullptr);
    auto logging_reporter = std::dynamic_pointer_cast<LoggingMetricsReporter>(reporter);
    EXPECT_NE(logging_reporter, nullptr);
}

TEST_F(MetricsReporterFactoryTest, TestCreateDefaultReporter) {
    auto reporter = factory_->Create("", "");
    ASSERT_NE(reporter, nullptr);
    EXPECT_TRUE(typeid(*reporter) == typeid(LocalMetricsReporter));
}

TEST_F(MetricsReporterFactoryTest, TestCreateUnsupportedReporter) {
    EXPECT_EQ(nullptr, factory_->Create("unknown", ""));
}

TEST_F(MetricsReporterFactoryTest, CommonTagsAreProvidedToEveryBackend) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto registry_manager = std::make_shared<RegistryManager>("", metrics_registry);
    auto cache_manager = std::make_shared<CacheManager>(metrics_registry, registry_manager);
    ASSERT_TRUE(factory_->Init(cache_manager, metrics_registry));
    const MetricsTags expected{{"workspace", "workspace_a"}};
    std::vector<std::string> types{"", "dummy", "local", "logging"};
    if (*ExtensionReporterName()) {
        types.emplace_back(ExtensionReporterName());
    }
    for (const auto &type : types) {
        auto tags = expected;
        auto reporter = factory_->Create(type, "", tags);
        ASSERT_NE(nullptr, reporter) << type;
        tags["workspace"] = "changed";
        EXPECT_EQ(expected, reporter->GetCommonTags()) << type;
        std::vector<MetricsRegistry::metrics_tuple_t> metrics;
        metrics_registry->GetAllMetrics(metrics);
        for (const auto &[name, metric_tags, value] : metrics) {
            EXPECT_EQ(0, metric_tags.count("workspace")) << type;
        }
    }
}

TEST_F(MetricsReporterFactoryTest, MetricsPrefixIsProvidedToEveryBackend) {
    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto registry_manager = std::make_shared<RegistryManager>("", metrics_registry);
    auto cache_manager = std::make_shared<CacheManager>(metrics_registry, registry_manager);
    ASSERT_TRUE(factory_->Init(cache_manager, metrics_registry));
    std::vector<std::string> types{"", "dummy", "local", "logging"};
    if (*ExtensionReporterName()) {
        types.emplace_back(ExtensionReporterName());
    }
    for (const auto &type : types) {
        auto default_reporter = factory_->Create(type, "");
        ASSERT_NE(nullptr, default_reporter) << type;
        EXPECT_TRUE(default_reporter->GetMetricsPrefix().empty()) << type;

        auto prefixed_reporter = factory_->Create(type, "", {}, "kvs_master");
        ASSERT_NE(nullptr, prefixed_reporter) << type;
        EXPECT_EQ("kvs_master", prefixed_reporter->GetMetricsPrefix()) << type;
    }
}
