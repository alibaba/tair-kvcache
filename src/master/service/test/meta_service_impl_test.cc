#include <google/protobuf/arena.h>
#include <memory>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_group.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/local_metrics_reporter.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"
#include "src/master/service/meta_service_impl.h"
#include "stub.h"

namespace kv_cache_manager {

namespace {
ErrorCode RequestResult(RequestContext *context) { return context->trace_id() == "failure" ? EC_ERROR : EC_OK; }

template <typename Result, typename... Args, typename Reply>
void StubCacheRead(Stub &stub, Result (CacheManager::*method)(Args...), Reply reply) {
    Result (*callback)(CacheManager *, Args...) = reply;
    stub.set(method, callback);
}

std::pair<ErrorCode, CacheLocationViewVecWrapper> GetCacheLocationForMetrics(CacheManager *,
                                                                             RequestContext *context,
                                                                             const std::string &,
                                                                             CacheManager::QueryType,
                                                                             const KeyVector &,
                                                                             const CacheManager::TokenIdsVector &,
                                                                             const BlockMask &,
                                                                             int32_t,
                                                                             const std::vector<std::string> &) {
    return {RequestResult(context), CacheLocationViewVecWrapper{}};
}

std::pair<ErrorCode, BatchLocationsView> GetCacheLocationsByBackendForMetrics(CacheManager *,
                                                                              RequestContext *context,
                                                                              const std::string &,
                                                                              CacheManager::QueryType,
                                                                              const KeyVector &,
                                                                              const CacheManager::TokenIdsVector &,
                                                                              const BlockMask &,
                                                                              int32_t,
                                                                              const std::vector<std::string> &,
                                                                              const std::vector<BackendSelector> &) {
    return {RequestResult(context), BatchLocationsView{}};
}

std::pair<ErrorCode, StartWriteCacheInfo>
StartWriteCacheForMetrics(CacheManager *,
                          RequestContext *context,
                          const std::string &,
                          const KeyVector &,
                          const CacheManager::TokenIdsVector &,
                          const std::vector<std::string> &,
                          int64_t,
                          int32_t,
                          std::optional<CacheManager::StorageReplicaRequirement>) {
    return {RequestResult(context), StartWriteCacheInfo{}};
}

ErrorCode FinishWriteCacheForMetrics(CacheManager *,
                                     RequestContext *context,
                                     const std::string &,
                                     const std::string &,
                                     const BlockMask &,
                                     std::unique_ptr<WriteLocationManager::WriteLocationInfo>) {
    return RequestResult(context);
}

ErrorCode ReportEventForMetrics(CacheManager *,
                                RequestContext *context,
                                const proto::meta::ReportEventRequest *,
                                proto::meta::ReportEventResponse *response) {
    const auto ec = context->trace_id() == "partial" ? EC_PARTIAL_OK : RequestResult(context);
    response->mutable_header()->mutable_status()->set_code(ec == EC_OK ? proto::meta::OK : proto::meta::INTERNAL_ERROR);
    return ec;
}
} // namespace

class MetaServiceImplTest : public TESTBASE {
protected:
    void SetUp() override {
        metrics_registry_ = std::make_shared<MetricsRegistry>();
        registry_manager_ = std::make_shared<RegistryManager>("", metrics_registry_);
        cache_manager_ = std::make_shared<CacheManager>(metrics_registry_, registry_manager_);
        reporter_ = std::make_shared<LocalMetricsReporter>();
        ASSERT_TRUE(reporter_->Init(cache_manager_, metrics_registry_, ""));
        service_ =
            std::make_unique<MetaServiceImpl>(cache_manager_, reporter_, nullptr, MetaServiceImpl::AccessLogOptions{});
        service_->DisableLeaderOnlyRequests();
    }

    template <typename Request, typename Response>
    void CheckErrorMetrics(const std::string &api_name,
                           Request request,
                           void (MetaServiceImpl::*method)(RequestContext *, const Request *, Response *)) {
        service_->EnableLeaderOnlyRequests();
        auto collector =
            std::make_shared<ServiceMetricsCollector>(metrics_registry_, MetricsTags{{"api_name", api_name}});
        ASSERT_TRUE(collector->Init());
        std::uint64_t queries = 0;
        std::uint64_t errors = 0;
        for (const auto &trace : {"success", "failure", "success"}) {
            RequestContext context(trace, collector);
            Response response;
            (service_.get()->*method)(&context, &request, &response);
            const bool failed = context.trace_id() == "failure";
            EXPECT_EQ(failed ? proto::meta::INTERNAL_ERROR : proto::meta::OK, response.header().status().code());
            EXPECT_EQ(++queries, collector->get_service_query_counter_metrics());
            errors += failed;
            EXPECT_EQ(errors, collector->get_service_error_counter_metrics());
            EXPECT_DOUBLE_EQ(failed ? 1. : 0., collector->get_service_error_code_metrics());
        }

        request.Clear();
        request.set_instance_id("test-instance");
        RequestContext context("invalid-request", collector);
        Response response;
        (service_.get()->*method)(&context, &request, &response);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ(++queries, collector->get_service_query_counter_metrics());
        EXPECT_EQ(++errors, collector->get_service_error_counter_metrics());
    }

    std::shared_ptr<LocalMetricsReporter> reporter_;

    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<RegistryManager> registry_manager_;
    std::shared_ptr<CacheManager> cache_manager_;
    std::unique_ptr<MetaServiceImpl> service_;
};

TEST_F(MetaServiceImplTest, OnlyFullModeMaterializesPayloadBeforeTransport) {
    for (const bool include_access_log_payload : {false, true}) {
        MetaServiceImpl service(
            cache_manager_, reporter_, nullptr, MetaServiceImpl::AccessLogOptions{include_access_log_payload});
        RequestContext context("payload-mode");
        proto::meta::GetInstanceInfoRequest request;
        request.set_trace_id(context.trace_id());
        proto::meta::GetInstanceInfoResponse response;
        service.GetInstanceInfo(&context, &request, &response);

        ASSERT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ(include_access_log_payload, context.request_debug_json().valid);
        EXPECT_EQ(include_access_log_payload, context.response_debug_json_.materialized_);
    }
}

TEST_F(MetaServiceImplTest, FullAccessLogOverridesApplyToTheirApi) {
    const MetaServiceImpl::AccessLogOptions modes[] = {
        {},
        {true, false, false},
        {false, true, false},
        {false, false, true},
    };
    for (const MetaServiceImpl::AccessLogOptions &options : modes) {
        MetaServiceImpl service(cache_manager_, reporter_, nullptr, options);
        const bool log_report_event = options.include_payload || options.full_report_event;
        RequestContext report_context("report-event-log");
        proto::meta::ReportEventRequest report_request;
        report_request.set_trace_id(report_context.trace_id());
        proto::meta::ReportEventResponse report_response;
        service.ReportEvent(&report_context, &report_request, &report_response);
        EXPECT_EQ(log_report_event, report_context.request_debug_json().valid);
        EXPECT_EQ(log_report_event, report_context.response_debug_json().valid);
        EXPECT_EQ(options.full_report_event, report_context.TakeReusableResponseJson().has_value());

        const bool log_cache_state = options.include_payload || options.full_get_host_cache_state;
        RequestContext state_context("cache-state-log");
        proto::meta::GetHostCacheStateRequest state_request;
        state_request.set_trace_id(state_context.trace_id());
        proto::meta::GetHostCacheStateResponse state_response;
        service.GetHostCacheState(&state_context, &state_request, &state_response);
        EXPECT_EQ(log_cache_state, state_context.request_debug_json().valid);
        EXPECT_EQ(log_cache_state, state_context.response_debug_json().valid);
        EXPECT_EQ(options.full_get_host_cache_state, state_context.TakeReusableResponseJson().has_value());
    }
}

TEST_F(MetaServiceImplTest, IdleAccessIsRecordedAfterLeaderAdmissionAndBeforeBusinessExecution) {
    Stub stub;
    stub.set(ADDR(CacheManager, ReportEvent), ReportEventForMetrics);
    cache_manager_->EnableIdleInstanceReclaim();
    auto group = std::make_shared<InstanceGroup>();
    group->set_empty_instance_idle_timeout_seconds(60);
    auto activity = std::make_shared<CacheManager::IdleInstanceActivity>();
    activity->group = group;
    activity->observing.store(true);
    cache_manager_->idle_activities_.TryEmplace("observed", activity);

    const auto report = [&] {
        RequestContext context("failure");
        proto::meta::ReportEventRequest request;
        request.set_instance_id("observed");
        proto::meta::ReportEventResponse response;
        service_->ReportEvent(&context, &request, &response);
        return response.header().status().code();
    };
    EXPECT_EQ(proto::meta::SERVER_NOT_LEADER, report());
    EXPECT_EQ(0U, activity->revision);

    service_->EnableLeaderOnlyRequests();
    EXPECT_EQ(proto::meta::INTERNAL_ERROR, report());
    EXPECT_EQ(1U, activity->revision);

    activity->closing = true;
    EXPECT_EQ(proto::meta::INSTANCE_NOT_EXIST, report());
    EXPECT_EQ(1U, activity->revision);
    EXPECT_EQ(0, service_->active_leader_only_request_count_.load());
}

TEST_F(MetaServiceImplTest, FollowerRejectsReportEventQueryAndWrite) {
    RequestContext query_context("follower-query");
    proto::meta::GetHostCacheStateRequest query_request;
    query_request.set_trace_id(query_context.trace_id());
    query_request.set_instance_id("follower-instance");
    query_request.set_query_type(proto::meta::QT_PREFIX_MATCH);
    query_request.add_block_cache_keys(1);
    proto::meta::GetHostCacheStateResponse query_response;

    service_->GetHostCacheState(&query_context, &query_request, &query_response);

    // Reject valid queries before accessing the follower's unrecovered instance state.
    EXPECT_EQ(proto::meta::SERVER_NOT_LEADER, query_response.header().status().code());

    RequestContext write_context("follower-write");
    proto::meta::ReportEventRequest write_request;
    write_request.set_trace_id(write_context.trace_id());
    proto::meta::ReportEventResponse write_response;

    service_->ReportEvent(&write_context, &write_request, &write_response);

    EXPECT_EQ(proto::meta::SERVER_NOT_LEADER, write_response.header().status().code());
}

TEST_F(MetaServiceImplTest, FollowerRejectsStartWriteMetadataRefresh) {
    RequestContext context("follower-metadata-update");
    proto::meta::StartWriteCacheRequest request;
    request.set_trace_id(context.trace_id());
    request.set_instance_id("shared-instance");
    request.add_block_keys(1);
    request.add_cache_key_metas("P");
    request.set_refresh_existing_key_meta("P");
    proto::meta::StartWriteCacheResponse response;
    service_->StartWriteCache(&context, &request, &response);
    EXPECT_EQ(proto::meta::SERVER_NOT_LEADER, response.header().status().code());
}

TEST_F(MetaServiceImplTest, WriteDrainCoversStartSessionAndFinishWithoutReopeningOnLeaseLoss) {
    struct WriteContext : RequestContext {
        explicit WriteContext(MetaServiceImpl &service) : RequestContext("drain"), service(service) {}
        MetaServiceImpl &service;
    };
    Stub stub;
    StubCacheRead(stub, &CacheManager::StartWriteCache, [](CacheManager *cache, RequestContext *context, auto...) {
        auto &service = static_cast<WriteContext *>(context)->service;
        // Stop arrives after admission but before the session is visible.
        service.BeginWriteDrain();
        EXPECT_FALSE(cache->HasPendingWriteSessions());
        EXPECT_FALSE(service.WriteSessionsDrained());
        cache->write_location_manager_->Put("session", {1}, {"location"}, 60, [](auto) {});
        return std::make_pair(EC_OK, StartWriteCacheInfo("session", {}, {}));
    });
    StubCacheRead(stub, &CacheManager::FinishWriteCache, [](CacheManager *cache, RequestContext *context, auto...) {
        WriteLocationManager::WriteLocationInfo info;
        EXPECT_TRUE(cache->write_location_manager_->GetAndDelete("session", info));
        // The session has been consumed but the result has yet to be committed.
        EXPECT_FALSE(cache->HasPendingWriteSessions());
        EXPECT_FALSE(static_cast<WriteContext *>(context)->service.WriteSessionsDrained());
        return EC_OK;
    });

    service_->EnableLeaderOnlyRequests();
    WriteContext start(*service_);
    proto::meta::StartWriteCacheRequest request;
    request.set_instance_id("instance");
    request.add_block_keys(1);
    proto::meta::StartWriteCacheResponse started;
    service_->StartWriteCache(&start, &request, &started);
    ASSERT_EQ(proto::meta::OK, started.header().status().code());
    EXPECT_FALSE(service_->WriteSessionsDrained());

    WriteContext next(*service_);
    proto::meta::StartWriteCacheResponse refused;
    service_->StartWriteCache(&next, &request, &refused);
    EXPECT_EQ(proto::meta::SERVICE_NOT_READY, refused.header().status().code());
    EXPECT_EQ("Server draining write sessions", refused.header().status().message());
    EXPECT_TRUE(refused.write_session_id().empty());

    WriteContext finish(*service_);
    proto::meta::FinishWriteCacheRequest complete;
    complete.set_instance_id("instance");
    complete.set_write_session_id(started.write_session_id());
    complete.mutable_success_blocks();
    proto::meta::CommonResponse finished;
    service_->FinishWriteCache(&finish, &complete, &finished);
    EXPECT_EQ(proto::meta::OK, finished.header().status().code());
    EXPECT_TRUE(service_->WriteSessionsDrained());

    service_->DisableLeaderOnlyRequests();
    WriteContext follower(*service_);
    proto::meta::StartWriteCacheResponse rejected;
    service_->StartWriteCache(&follower, &request, &rejected);
    EXPECT_EQ(proto::meta::SERVER_NOT_LEADER, rejected.header().status().code());
}

TEST_F(MetaServiceImplTest, AdmittedMutationsDoNotRedirectAfterLosingLeadership) {
    Stub stub;
    StubCacheRead(stub, &CacheManager::StartWriteCache, [](CacheManager *, RequestContext *, auto...) {
        return std::make_pair(EC_SERVICE_NOT_LEADER, StartWriteCacheInfo{});
    });
    StubCacheRead(stub, &CacheManager::FinishWriteCache, [](CacheManager *, RequestContext *, auto...) {
        return EC_SERVICE_NOT_LEADER;
    });
    StubCacheRead(stub, &CacheManager::RemoveCache, [](CacheManager *, RequestContext *, auto...) {
        return EC_SERVICE_NOT_LEADER;
    });
    service_->EnableLeaderOnlyRequests();

    RequestContext start("lost-during-allocation");
    proto::meta::StartWriteCacheRequest request;
    request.set_instance_id("instance");
    request.add_block_keys(1);
    proto::meta::StartWriteCacheResponse started;
    service_->StartWriteCache(&start, &request, &started);
    EXPECT_EQ(proto::meta::SERVICE_NOT_READY, started.header().status().code());
    EXPECT_NE("Server draining write sessions", started.header().status().message());
    EXPECT_TRUE(started.write_session_id().empty());
    EXPECT_EQ(0, started.locations_size());

    RequestContext finish("lost-during-commit");
    proto::meta::FinishWriteCacheRequest complete;
    complete.set_instance_id("instance");
    complete.set_write_session_id("session");
    complete.mutable_success_blocks();
    proto::meta::CommonResponse finished;
    service_->FinishWriteCache(&finish, &complete, &finished);
    EXPECT_EQ(proto::meta::SERVICE_NOT_READY, finished.header().status().code());

    RequestContext remove("lost-during-remove");
    proto::meta::RemoveCacheRequest erase;
    erase.set_instance_id("instance");
    erase.add_block_keys(1);
    proto::meta::CommonResponse removed;
    service_->RemoveCache(&remove, &erase, &removed);
    EXPECT_EQ(proto::meta::SERVICE_NOT_READY, removed.header().status().code());
}

TEST_F(MetaServiceImplTest, LostTermBeforeDeliveryRemovesSessionAndUrisFromReply) {
    Stub stub;
    StubCacheRead(stub, &CacheManager::StartWriteCache, [](CacheManager *cache, RequestContext *, auto...) {
        cache->write_location_manager_->Put("session", {1}, {"location"}, 60, [](auto) {});
        auto expired = std::make_shared<Lease>([] { return 10; });
        expired->Grant(1, 10);
        cache->SetWriteTerm(LeaseTerm(expired));
        CacheLocationVector locations;
        std::vector<LocationSpec> specs;
        specs.emplace_back("tp0", "nfs://a");
        locations.push_back(std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs));
        return std::make_pair(
            EC_OK, StartWriteCacheInfo("session", {}, CacheLocationViewVecWrapper(std::move(locations))));
    });
    StubCacheRead(stub, &CacheManager::FinishWriteCache, [](CacheManager *cache, RequestContext *, auto...) {
        WriteLocationManager::WriteLocationInfo session;
        EXPECT_TRUE(cache->write_location_manager_->GetAndDelete("session", session));
        return EC_OK;
    });
    service_->EnableLeaderOnlyRequests();
    RequestContext context("expired-before-delivery");
    proto::meta::StartWriteCacheRequest request;
    request.set_instance_id("instance");
    request.add_block_keys(1);
    proto::meta::StartWriteCacheResponse response;
    service_->StartWriteCache(&context, &request, &response);
    EXPECT_EQ(proto::meta::SERVICE_NOT_READY, response.header().status().code());
    EXPECT_NE("Server draining write sessions", response.header().status().message());
    EXPECT_TRUE(response.write_session_id().empty());
    EXPECT_FALSE(response.has_block_mask());
    EXPECT_EQ(0, response.locations_size());
    EXPECT_TRUE(service_->WriteSessionsDrained());
}

TEST_F(MetaServiceImplTest, FillsMultiRecordReadResponses) {
    static const auto make_locations = [] {
        CacheLocationVector locations;
        std::vector<LocationSpec> specs;
        for (const char *uri : {"nfs://a", "nfs://b"}) {
            specs.emplace_back("tp" + std::to_string(specs.size()), uri).set_checksum("sum");
            locations.push_back(
                std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_NFS, specs.size(), specs));
        }
        return locations;
    };
    Stub stub;
    StubCacheRead(stub, &CacheManager::GetCacheLocation,
                  [](auto...) { return std::make_pair(EC_OK, CacheLocationViewVecWrapper(make_locations())); });
    StubCacheRead(stub, &CacheManager::GetCacheLocationsByBackend, [](auto...) {
        BatchLocationsView rows(1);
        rows.emplace_back(make_locations());
        return std::make_pair(EC_OK, std::move(rows));
    });
    StubCacheRead(stub, &CacheManager::GetCacheMeta, [](auto...) {
        return std::make_pair(EC_OK, CacheMetaVecWrapper({"meta-a", "meta-b"}, make_locations()));
    });
    StubCacheRead(stub, &CacheManager::GetHostCacheState, [](auto...) {
        return std::make_pair(EC_OK, std::vector<CacheManager::HostCacheMatch>{{"a:80", 1, 3}, {"b:80", 2, 4}});
    });
    using namespace proto::meta;
    service_->EnableLeaderOnlyRequests();
    const auto read = [&](auto method, auto &request, auto *keys, auto *response) {
        request.set_instance_id("test-instance");
        keys->Add(1);
        keys->Add(2);
        RequestContext context("multi-record");
        (service_.get()->*method)(&context, &request, response);
        EXPECT_EQ(OK, response->header().status().code());
    };
    const auto spec_count = &proto::meta::CacheLocation::location_specs_size;
    const auto rows = ElementsAre(Property(spec_count, 1), Property(spec_count, 2));

    GetCacheLocationRequest location_request;
    location_request.set_include_checksums(true);
    google::protobuf::Arena arena;
    auto *locations = google::protobuf::Arena::CreateMessage<GetCacheLocationResponse>(&arena);
    read(&MetaServiceImpl::GetCacheLocation, location_request, location_request.mutable_block_keys(), locations);
    ASSERT_THAT(locations->locations(), rows);
    const auto &spec = locations->locations(1).location_specs(1);
    EXPECT_EQ(&arena, spec.GetArena());
    EXPECT_EQ("nfs://b", spec.uri());
    EXPECT_EQ("sum", spec.checksum());

    GetCacheLocationsByBackendRequest backend_request;
    GetCacheLocationsByBackendResponse backend;
    read(&MetaServiceImpl::GetCacheLocationsByBackend, backend_request, backend_request.mutable_block_keys(), &backend);
    ASSERT_EQ(2, backend.key_locations_size());
    EXPECT_EQ(0, backend.key_locations(0).locations_size());
    EXPECT_THAT(backend.key_locations(1).locations(), rows);

    GetCacheMetaRequest meta_request;
    GetCacheMetaResponse meta;
    read(&MetaServiceImpl::GetCacheMeta, meta_request, meta_request.mutable_block_keys(), &meta);
    EXPECT_THAT(meta.metas(), ElementsAre("meta-a", "meta-b"));
    EXPECT_THAT(meta.locations(), rows);

    GetHostCacheStateRequest host_request;
    GetHostCacheStateResponse hosts;
    read(&MetaServiceImpl::GetHostCacheState, host_request, host_request.mutable_block_cache_keys(), &hosts);
    const auto host = &HostCacheMatch::host_ip_port;
    ASSERT_THAT(hosts.hosts(), ElementsAre(Property(host, "a:80"), Property(host, "b:80")));
    EXPECT_EQ(2, hosts.hosts(1).local());
    EXPECT_EQ(4, hosts.hosts(1).global());
}

TEST_F(MetaServiceImplTest, GetCacheLocationErrorMetrics) {
    Stub stub;
    stub.set(ADDR(CacheManager, GetCacheLocation), GetCacheLocationForMetrics);
    proto::meta::GetCacheLocationRequest request;
    request.set_instance_id("test-instance");
    request.add_block_keys(1);
    CheckErrorMetrics("GetCacheLocation", request, &MetaServiceImpl::GetCacheLocation);
}

TEST_F(MetaServiceImplTest, GetCacheLocationsByBackendErrorMetrics) {
    Stub stub;
    stub.set(ADDR(CacheManager, GetCacheLocationsByBackend), GetCacheLocationsByBackendForMetrics);
    proto::meta::GetCacheLocationsByBackendRequest request;
    request.set_instance_id("test-instance");
    request.add_block_keys(1);
    CheckErrorMetrics("GetCacheLocationsByBackend", request, &MetaServiceImpl::GetCacheLocationsByBackend);
}

TEST_F(MetaServiceImplTest, StartWriteCacheErrorMetrics) {
    Stub stub;
    stub.set(ADDR(CacheManager, StartWriteCache), StartWriteCacheForMetrics);
    proto::meta::StartWriteCacheRequest request;
    request.set_instance_id("test-instance");
    request.add_block_keys(1);
    CheckErrorMetrics("StartWriteCache", request, &MetaServiceImpl::StartWriteCache);
}

TEST_F(MetaServiceImplTest, InvalidStorageReplicaRequirementIsRejectedBeforeInstanceLookup) {
    service_->EnableLeaderOnlyRequests();
    RequestContext context("invalid-storage-replica");
    proto::meta::StartWriteCacheRequest request;
    request.set_instance_id("not-registered");
    request.add_block_keys(1);
    request.set_write_timeout_seconds(60);
    for (const auto &[type, count] :
         std::vector<std::pair<int, int>>{{0, 0}, {0, 1}, {3, 0}, {3, -1}, {7, 1}, {8, 1}, {263, 1}}) {
        auto *requirement = request.mutable_storage_replica_requirement();
        requirement->set_storage_type(static_cast<proto::meta::StorageType>(type));
        requirement->set_min_location_count(count);
        proto::meta::StartWriteCacheResponse response;
        service_->StartWriteCache(&context, &request, &response);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    }
    request.mutable_storage_replica_requirement()->set_storage_type(proto::meta::ST_TAIRMEMPOOL);
    request.mutable_storage_replica_requirement()->set_min_location_count(1);
    for (int old_count : {1, 2}) {
        request.set_min_replica_count(old_count);
        proto::meta::StartWriteCacheResponse response;
        service_->StartWriteCache(&context, &request, &response);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    }
}

TEST_F(MetaServiceImplTest, InvalidExcludedStorageTypesFailBeforeInstanceLookup) {
    service_->EnableLeaderOnlyRequests();
    RequestContext context("invalid-excluded-storage");
    proto::meta::StartWriteCacheRequest request;
    request.set_instance_id("not-registered");
    request.add_block_keys(1);
    request.set_write_timeout_seconds(60);
    auto *requirement = request.mutable_storage_replica_requirement();
    requirement->set_min_location_count(1);
    for (int value : {0, 263}) {
        requirement->clear_excluded_storage_types();
        requirement->add_excluded_storage_types(static_cast<proto::meta::StorageType>(value));
        proto::meta::StartWriteCacheResponse response;
        service_->StartWriteCache(&context, &request, &response);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    }
    requirement->clear_excluded_storage_types();
    requirement->add_excluded_storage_types(proto::meta::ST_EVENT_REPORT_L2);
    // An unknown explicit enum must not disappear during conversion and turn
    // a conflicting request into a valid exclusion-only request.
    for (int value : {static_cast<int>(proto::meta::ST_NFS), 263}) {
        requirement->set_storage_type(static_cast<proto::meta::StorageType>(value));
        proto::meta::StartWriteCacheResponse response;
        service_->StartWriteCache(&context, &request, &response);
        EXPECT_EQ(proto::meta::INVALID_ARGUMENT, response.header().status().code());
    }
}

TEST_F(MetaServiceImplTest, FinishWriteCacheErrorMetrics) {
    Stub stub;
    stub.set(ADDR(CacheManager, FinishWriteCache), FinishWriteCacheForMetrics);
    proto::meta::FinishWriteCacheRequest request;
    request.set_instance_id("test-instance");
    request.set_write_session_id("session");
    request.mutable_success_blocks();
    CheckErrorMetrics("FinishWriteCache", request, &MetaServiceImpl::FinishWriteCache);
}

TEST_F(MetaServiceImplTest, ReportEventCountsFailuresAndPartialFailuresOnce) {
    Stub stub;
    stub.set(ADDR(CacheManager, ReportEvent), ReportEventForMetrics);
    service_->EnableLeaderOnlyRequests();
    auto collector = std::make_shared<ServiceMetricsCollector>(metrics_registry_);
    auto event_collector =
        std::make_shared<EventReportMetricsCollector>(metrics_registry_, MetricsTags{{"event_type", "block_add"}});
    ASSERT_TRUE(collector->Init());
    ASSERT_TRUE(event_collector->Init());

    std::uint64_t queries = 0;
    std::uint64_t errors = 0;
    for (const auto &trace : {"success", "failure", "partial", "success"}) {
        RequestContext context(trace, collector);
        context.GetMetricsCollectorsVehicle().AddMetricsCollector(event_collector);
        proto::meta::ReportEventRequest request;
        proto::meta::ReportEventResponse response;
        service_->ReportEvent(&context, &request, &response);
        const bool failed = context.trace_id() != "success";
        EXPECT_EQ(failed ? proto::meta::INTERNAL_ERROR : proto::meta::OK, response.header().status().code());
        ++queries;
        errors += failed;
        EXPECT_EQ(queries, collector->get_service_query_counter_metrics());
        EXPECT_EQ(errors, collector->get_service_error_counter_metrics());
        EXPECT_EQ(queries, event_collector->get_service_query_counter_metrics());
        EXPECT_EQ(errors, event_collector->get_service_error_counter_metrics());
    }
}

} // namespace kv_cache_manager
