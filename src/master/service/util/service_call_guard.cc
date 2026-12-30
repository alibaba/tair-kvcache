#include "src/master/service/util/service_call_guard.h"

#include <cassert>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_reporter.h"
#include "src/master/service/util/access_log_writer.h"

namespace kv_cache_manager {

ServiceCallGuard::ServiceCallGuard(CacheManager *cache_manager,
                                   RequestContext *request_context,
                                   MetricsReporter *metrics_reporter,
                                   bool include_access_log_payload,
                                   std::function<void()> completion_callback,
                                   std::function<void()> finalize_response)
    : cache_manager_(cache_manager)
    , request_context_(request_context)
    , metrics_reporter_(metrics_reporter)
    , include_access_log_payload_(include_access_log_payload)
    , completion_callback_(std::move(completion_callback))
    , finalize_response_(std::move(finalize_response)) {
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context->metrics_collector());
    query_scope_ = KVCM_METRICS_COLLECTOR_CHRONO_SCOPE(service_metrics_collector, ServiceQuery);
}

ServiceCallGuard::~ServiceCallGuard() {
    assert(cache_manager_);
    assert(request_context_);
    // Member destructors run after this function body, so we explicitly end the
    // scope here to flush query_rt_us into the Gauge; otherwise the subsequent
    // ReportPerQuery would read the stale value from the previous request.
    query_scope_ = ChronoScopeGuard{};
    auto *service_metrics_collector = dynamic_cast<ServiceMetricsCollector *>(request_context_->metrics_collector());
    const auto extra_collectors = request_context_->GetMetricsCollectorsVehicle().GetMetricsCollectors();
    const double request_rt_us =
        static_cast<double>(TimestampUtil::GetCurrentTimeUs() - request_context_->request_begin_time_us());
    // Finalize the wire status before caching JSON or sampling the request outcome.
    if (finalize_response_) {
        finalize_response_();
    }
    // MetricsReporter treats any non-zero error_code sample as a failed
    // request, so this gauge is deliberately a 0/1 failure flag rather than
    // the wire enum value (where a successful request is non-zero).
    const bool request_failed = request_context_->status_code() != RequestContext::kOkStatusCode;
    const double error_code = request_failed ? 1.0 : 0.0;
    if (include_access_log_payload_) {
        // Full logs and HTTP can share these bytes after the response is finalized.
        request_context_->MaterializeResponseJson();
    }
    if (metrics_reporter_) {
        KVCM_METRICS_COLLECTOR_SET_METRICS(service_metrics_collector, service, error_code, error_code);
        // Count using this request's outcome; concurrent requests may overwrite the shared gauge.
        metrics_reporter_->ReportPerQuery(service_metrics_collector, request_failed);
        for (const auto &mc : extra_collectors) {
            if (auto *event_metrics_collector = dynamic_cast<EventReportMetricsCollector *>(mc.get())) {
                // The master ServiceMetricsCollector is cached per instance and
                // its gauges can be overwritten by concurrent requests. Source
                // event samples from this request's private context instead,
                // and write immediately before reporting to minimize the shared
                // registry gauge race window.
                SET_METRICS_(event_metrics_collector, service, query_rt_us, request_rt_us);
                SET_METRICS_(event_metrics_collector, service, error_code, error_code);
                event_metrics_collector->SetRequestSample(request_rt_us, error_code);
                if (event_metrics_collector->HasRequestKeyCountSample()) {
                    SET_METRICS_(event_metrics_collector,
                                 manager,
                                 request_key_count,
                                 event_metrics_collector->GetRequestKeyCountSample());
                }
            }
            metrics_reporter_->ReportPerQuery(mc.get());
        }
    }
    PrintAccessLog(request_context_);
    if (completion_callback_) {
        completion_callback_();
    }
}

void ServiceCallGuard::PrintAccessLog(RequestContext *request_context) {
    if (!LoggerBroker::ShouldBuildAccessLog()) {
        return;
    }
    std::string access_log = AccessLogWriter::Build(*request_context, include_access_log_payload_);
    KVCM_ACCESS_LOG(access_log);
}

} // namespace kv_cache_manager
