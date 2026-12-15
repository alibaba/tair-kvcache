#include "src/master/service/grpc_service/meta_service_grpc.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <google/protobuf/arena.h>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#endif

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/protocol/protobuf/meta_service.grpc.pb.h"
#include "src/master/service/grpc_service/kv_meta_service_grpc.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/proxy/meta_forwarder.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/common.h"

namespace kv_cache_manager {

namespace {
template <typename Response,
          bool UseArena = std::is_same_v<Response, proto::meta::GetCacheLocationResponse> ||
                          std::is_same_v<Response, proto::meta::GetCacheLocationsByBackendResponse> ||
                          std::is_same_v<Response, proto::meta::GetCacheMetaResponse>>
struct CallResponse {
    Response value;
};

template <typename Response>
struct CallResponse<Response, true> {
private:
    google::protobuf::Arena arena_;

public:
    Response &value = *google::protobuf::Arena::CreateMessage<Response>(&arena_);
};
} // namespace

// Next/AsyncNext also deserialize typed protobuf requests and drive network IO;
// the last Call reference may release request/response storage on this thread.
// Business code and potentially blocking preparation run on the shared executor.
class MetaServiceGRpc::AsyncCalls {
public:
    AsyncCalls(MetaServiceGRpc *service,
               std::shared_ptr<ServiceRequestExecutor> executor,
               std::shared_ptr<MetricsRegistry> metrics_registry)
        : service_(service), executor_(std::move(executor)), metrics_registry_(std::move(metrics_registry)) {
        assert(executor_);
    }

    ~AsyncCalls() {
        // Server owns shutdown ordering. This also handles a failed startup,
        // where no application RequestX was posted.
        assert(live_calls_.load(std::memory_order_acquire) == 0);
        ShutdownCompletionQueueAndJoin();
    }

    bool
    PrepareCompletionQueue(grpc::ServerBuilder &builder, std::size_t poller_count, KvMetaServiceGRpc *kv_meta_service) {
        assert(cqs_.empty() && poller_count > 0);
        cqs_.reserve(poller_count);
        pollers_.reserve(poller_count);
        for (std::size_t i = 0; i < poller_count; ++i) {
            auto cq_state = std::make_unique<CqState>();
            cq_state->cq = builder.AddCompletionQueue();
            RegisterMethods(cq_state.get());
            if (kv_meta_service) {
                RegisterKvMetaMethods(cq_state.get(), kv_meta_service);
            }
            cqs_.push_back(std::move(cq_state));
        }
        for (std::size_t i = 0; i < poller_count; ++i) {
            grpc::ServerCompletionQueue *cq = cqs_[i]->cq.get();
            try {
                pollers_.emplace_back([this, cq] { Poll(cq); });
            } catch (const std::system_error &error) {
                KVCM_LOG_ERROR("create Meta gRPC CQ poller failed: %s", error.what());
                ShutdownCompletionQueueAndJoin();
                return false;
            }
        }
        return true;
    }

    void StartAccepting() {
        assert(!cqs_.empty());
        CallLease startup_lease(this);
        {
            std::lock_guard<std::mutex> lock(calls_mutex_);
            drained_ = false;
        }
        for (const auto &cq_state : cqs_) {
            std::lock_guard<std::mutex> lock(cq_state->accept_mutex);
            assert(cq_state->cq && !cq_state->accepting);
            cq_state->accepting = true;
        }
        for (const auto &method : methods_) {
            method->Post();
        }
    }

    void StopAccepting() {
        for (const auto &cq_state : cqs_) {
            std::lock_guard<std::mutex> lock(cq_state->accept_mutex);
            cq_state->accepting = false;
        }
    }

    void WaitForCalls() {
        std::unique_lock<std::mutex> lock(calls_mutex_);
        calls_drained_.wait(lock, [this] { return drained_ && live_calls_.load(std::memory_order_acquire) == 0; });
    }

    void ShutdownCompletionQueueAndJoin() {
        for (const auto &cq_state : cqs_) {
            if (cq_state && cq_state->cq) {
                cq_state->cq->Shutdown();
            }
        }
        for (auto &poller : pollers_) {
            if (poller.joinable()) {
                poller.join();
            }
        }
        pollers_.clear();
        methods_.clear();
        cqs_.clear();
    }

private:
    struct alignas(64) CqState {
        std::unique_ptr<grpc::ServerCompletionQueue> cq;
        std::mutex accept_mutex;
        bool accepting = false;
    };

    void Poll(grpc::ServerCompletionQueue *cq) {
#ifdef __linux__
        pthread_setname_np(pthread_self(), "kvcm_meta_cq");
#endif
        void *raw_tag = nullptr;
        bool ok = false;
        while (cq->Next(&raw_tag, &ok)) {
            std::unique_ptr<Tag> tag(static_cast<Tag *>(raw_tag));
            tag->Complete(ok);
        }
    }

    struct Tag {
        virtual ~Tag() = default;
        virtual void Complete(bool ok) = 0;
    };

    using Admission = ServiceRequestExecutor::Admission;

    struct MethodBase {
        virtual ~MethodBase() = default;
        virtual void Post() = 0;
    };

    // Declared first in Call, so it is destroyed after context/writer and after
    // both event tags and the executor task release their shared ownership.
    struct CallLease {
        explicit CallLease(AsyncCalls *owner) : owner(owner) {
            owner->live_calls_.fetch_add(1, std::memory_order_relaxed);
        }
        ~CallLease() {
            if (owner->live_calls_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(owner->calls_mutex_);
                if (owner->live_calls_.load(std::memory_order_acquire) == 0) {
                    owner->drained_ = true;
                    owner->calls_drained_.notify_all();
                }
            }
        }
        AsyncCalls *owner;
    };

    template <typename Request, typename Response>
    class Method final : public MethodBase {
    public:
        using RequestFn = std::function<void(grpc::ServerContext *,
                                             Request *,
                                             grpc::ServerAsyncResponseWriter<Response> *,
                                             grpc::ServerCompletionQueue *,
                                             void *)>;
        using PrepareFn = std::function<bool(grpc::ServerContext &, RequestContext *, const Request *, Response *)>;
        using RunFn = std::function<void(RequestContext *, const Request *, Response *)>;
        using ForwardFn = std::function<void(const Request &,
                                             Response &,
                                             std::chrono::system_clock::time_point,
                                             std::function<void(grpc::Status)>)>;

        Method(AsyncCalls *owner,
               CqState *cq_state,
               const char *name,
               Counter queue_full_counter,
               RequestFn request,
               PrepareFn prepare,
               RunFn run,
               ForwardFn forward,
               Admission admission)
            : owner_(owner)
            , cq_state_(cq_state)
            , name_(name)
            , queue_full_counter_(std::move(queue_full_counter))
            , request_(std::move(request))
            , prepare_(std::move(prepare))
            , run_(std::move(run))
            , forward_(std::move(forward))
            , admission_(admission) {}

        void Post() noexcept override {
            // Register the lease before closing admission. Issue RequestX outside
            // this lock so transport work cannot serialize CQ shutdown or pollers.
            std::unique_lock<std::mutex> lock(cq_state_->accept_mutex);
            if (!cq_state_->accepting) {
                return;
            }
            auto call = std::make_shared<Call>(owner_);
            auto tag = std::make_unique<CallTag>(this, call, true);
            auto *done = new DoneTag(call);
            tag->unmatched_done = done;
            call->context.AsyncNotifyWhenDone(done);
            lock.unlock();
            request_(&call->context, &call->request, &call->writer, cq_state_->cq.get(), tag.get());
            tag.release();
        }

    private:
        struct Call {
            explicit Call(AsyncCalls *owner) : lease(owner), writer(&context) {}
            CallLease lease;
            grpc::ServerContext context;
            Request request;
            CallResponse<Response> response;
            grpc::ServerAsyncResponseWriter<Response> writer;
            std::shared_ptr<RequestContext> request_context;
            std::atomic<bool> cancelled{false};
        };

        struct DoneTag final : Tag {
            explicit DoneTag(std::shared_ptr<Call> call) : call(std::move(call)) {}
            void Complete(bool) override {
                // IsCancelled is safe for an async ServerContext only after this event.
                call->cancelled.store(call->context.IsCancelled(), std::memory_order_relaxed);
            }
            std::shared_ptr<Call> call;
        };

        struct CallTag final : Tag {
            CallTag(Method *method, std::shared_ptr<Call> call, bool accept)
                : method(method), call(std::move(call)), accept(accept) {}
            void Complete(bool ok) override {
                if (accept) {
                    if (ok) {
                        method->Accepted(call);
                    } else {
                        // An unmatched receive never starts gRPC's completion op.
                        delete unmatched_done;
                    }
                }
            }
            Method *method;
            std::shared_ptr<Call> call;
            bool accept;
            DoneTag *unmatched_done = nullptr;
        };

        void Finish(const std::shared_ptr<Call> &call, const grpc::Status &status = grpc::Status::OK) noexcept {
            auto tag = std::make_unique<CallTag>(this, call, false);
            call->writer.Finish(call->response.value, status, tag.get());
            tag.release();
        }

        void Reject(const std::shared_ptr<Call> &call, ServiceRequestExecutor::SubmitResult reason) noexcept {
            auto *header = call->response.value.mutable_header();
            if (call->request_context) {
                header->set_request_id(call->request_context->request_id());
            } else {
                header->set_request_id(call->request.trace_id() + "_" +
                                       std::to_string(TimestampUtil::GetCurrentTimeUs()));
            }
            const bool full = reason == ServiceRequestExecutor::SubmitResult::kFull;
            if (full) {
                ++queue_full_counter_;
            }
            auto *status = header->mutable_status();
            using Code = decltype(status->code());
            const auto stopping = forward_ ? Code::SERVICE_NOT_READY : Code::SERVER_NOT_LEADER;
            status->set_code(full ? Code::SERVICE_BUSY : stopping);
            status->set_message(full ? "service request queue is full" : "service is stopping");
            Finish(call);
        }

        void Accepted(const std::shared_ptr<Call> &call) {
            try {
                Dispatch(call);
            } catch (...) { FinishUnexpected(call, "ingress"); }
            // Resolve admission before potentially blocking in RequestX.
            // Keep reposting outside the catch to avoid finishing a call twice.
            Post();
        }

        void FinishUnexpected(const std::shared_ptr<Call> &call, const char *phase) noexcept {
            KVCM_LOG_ERROR("Meta gRPC exception: method=%s phase=%s trace_id=%s request_id=%s",
                           name_,
                           phase,
                           call->request.trace_id().c_str(),
                           call->request_context ? call->request_context->request_id().c_str() : "");
            Finish(call, unexpected_error_);
        }

        const grpc::Status *StopReason(const Call &call) const {
            // Once admitted, a finalizer owns the client's commit/rollback decision.
            // The session manager still checks the lease and generation.
            if (admission_ == Admission::kFinalizer) {
                return nullptr;
            }
            if (call.context.deadline() <= std::chrono::system_clock::now()) {
                return &deadline_exceeded_;
            }
            return call.cancelled.load(std::memory_order_relaxed) ? &cancelled_ : nullptr;
        }

        void Dispatch(const std::shared_ptr<Call> &call) {
            if (call->context.deadline() <= std::chrono::system_clock::now()) {
                Finish(call, deadline_exceeded_);
                return;
            }
            if (const auto rejection = owner_->executor_->RejectIfUnavailable(false, admission_)) {
                Reject(call, *rejection);
                return;
            }
            // Capture arrival timing and peer data on the CQ thread. The
            // collector lookup may wait for instance removal's lifecycle
            // lock, so all preparation that can block belongs on a worker.
            call->request_context = std::make_shared<RequestContext>(call->request.trace_id());
            call->request_context->set_client_ip(ExtractIpFromPeer(call->context.peer()));
            ServiceRequestExecutor::Request task;
            task.run = [this, call](ServiceRequestExecutor::CompletionToken completion) {
                if (const auto *reason = StopReason(*call)) {
                    Finish(call, *reason);
                    return;
                }
                auto *context = call->request_context.get();
                const grpc::Status *reason = nullptr;
                try {
                    Response &response = call->response.value;
                    const bool prepared = !prepare_ || prepare_(call->context, context, &call->request, &response);
                    if (prepared && forward_) {
                        forward_(call->request,
                                 response,
                                 call->context.deadline(),
                                 [this, call, completion](grpc::Status status) { Finish(call, status); });
                        return;
                    }
                    reason = StopReason(*call);
                    if (prepared && !reason) {
                        run_(context, &call->request, &response);
                    }
                } catch (...) {
                    FinishUnexpected(call, "worker");
                    return;
                }
                Finish(call, reason ? *reason : grpc::Status::OK);
            };
            task.on_discard = [this, call](ServiceRequestExecutor::CompletionToken) {
                Reject(call, ServiceRequestExecutor::SubmitResult::kClosed);
            };
            const auto result = owner_->executor_->TrySubmit(std::move(task), admission_);
            if (result != ServiceRequestExecutor::SubmitResult::kAccepted) {
                Reject(call, result);
            }
        }

        AsyncCalls *owner_;
        CqState *const cq_state_;
        const char *const name_;
        Counter queue_full_counter_;
        RequestFn request_;
        PrepareFn prepare_;
        RunFn run_;
        ForwardFn forward_;
        const Admission admission_;
        const grpc::Status unexpected_error_{grpc::StatusCode::UNKNOWN, "Unexpected error in RPC handling"};
        const grpc::Status deadline_exceeded_{grpc::StatusCode::DEADLINE_EXCEEDED, "Request expired before execution"};
        const grpc::Status cancelled_{grpc::StatusCode::CANCELLED, "Request cancelled before execution"};
    };

    template <typename Request, typename Response>
    bool CheckPartitionTarget(grpc::ServerContext &rpc_context,
                              RequestContext *request_context,
                              const Request &request,
                              Response &response) const {
        const auto &guard = service_->route_guard_;
        if (!guard || guard(rpc_context, MetaRoute(request))) {
            return true;
        }
        auto *header = response.mutable_header();
        header->set_request_id(request_context->request_id());
        auto *status = header->mutable_status();
        status->set_code(proto::meta::SERVICE_NOT_READY);
        status->set_message("partition target does not match forwarded request");
        return false;
    }

    template <typename Request, typename Response>
    typename Method<Request, Response>::ForwardFn BindForwarder() const {
        if (!service_->forwarder_) {
            return {};
        }
        return [forwarder = service_->forwarder_](const Request &request,
                                                 Response &response,
                                                 auto deadline,
                                                 auto finish) {
            forwarder->Forward(request, response, deadline, std::move(finish));
        };
    }

    void RegisterMethods(CqState *cq_state) {
        auto *service = service_;
        const auto queue_full = metrics_registry_->GetCounter("grpc.request_queue_full", {{"rpc_service", "meta"}});
#define ADD_METHOD(method, request, response)                                                                          \
    AddMethod<proto::meta::request, proto::meta::response>(                                                            \
        cq_state,                                                                                                      \
        #method,                                                                                                       \
        queue_full,                                                                                                    \
        [service](auto *context, auto *req, auto *writer, auto *cq, void *tag) {                                       \
            service->Request##method(context, req, writer, cq, cq, tag);                                               \
        },                                                                                                             \
        [this, service](auto &rpc_context, auto *context, const auto *req, auto *resp) {                                \
            return CheckPartitionTarget(rpc_context, context, *req, *resp) &&                                           \
                   (service->forwarder_ || service->Prepare##method(context, req, resp));                             \
        },                                                                                                             \
        [service](auto *context, const auto *req, auto *resp) {                                                        \
            service->meta_service_impl_->method(context, req, resp);                                                   \
        },                                                                                                             \
        BindForwarder<proto::meta::request, proto::meta::response>())
        ADD_METHOD(RegisterInstance, RegisterInstanceRequest, RegisterInstanceResponse);
        ADD_METHOD(GetInstanceInfo, GetInstanceInfoRequest, GetInstanceInfoResponse);
        ADD_METHOD(GetCacheMeta, GetCacheMetaRequest, GetCacheMetaResponse);
        ADD_METHOD(GetCacheLocation, GetCacheLocationRequest, GetCacheLocationResponse);
        ADD_METHOD(GetCacheLocationsByBackend, GetCacheLocationsByBackendRequest, GetCacheLocationsByBackendResponse);
        ADD_METHOD(GetCacheLocationLen, GetCacheLocationLenRequest, GetCacheLocationLenResponse);
        ADD_METHOD(StartWriteCache, StartWriteCacheRequest, StartWriteCacheResponse);
        ADD_METHOD(FinishWriteCache, FinishWriteCacheRequest, CommonResponse);
        ADD_METHOD(RemoveCache, RemoveCacheRequest, CommonResponse);
        ADD_METHOD(TrimCache, TrimCacheRequest, CommonResponse);
        ADD_METHOD(GetClusterInfo, GetClusterInfoRequest, GetClusterInfoResponse);
        ADD_METHOD(ReportEvent, ReportEventRequest, ReportEventResponse);
        ADD_METHOD(GetHostCacheState, GetHostCacheStateRequest, GetHostCacheStateResponse);
#undef ADD_METHOD
    }

    void RegisterKvMetaMethods(CqState *cq_state, KvMetaServiceGRpc *service) {
        const auto queue_full = metrics_registry_->GetCounter("grpc.request_queue_full", {{"rpc_service", "kv_meta"}});
#define ADD_KV_META_METHOD(method, request, response, admission)                                                       \
    AddMethod<proto::kv_meta::request, proto::kv_meta::response>(                                                      \
        cq_state,                                                                                                      \
        "KvMeta." #method,                                                                                             \
        queue_full,                                                                                                    \
        [service](auto *context, auto *req, auto *writer, auto *cq, void *tag) {                                       \
            service->Request##method(context, req, writer, cq, cq, tag);                                               \
        },                                                                                                             \
        nullptr,                                                                                                       \
        [service](auto *context, const auto *req, auto *resp) { service->method(context, req, resp); },                \
        {},                                                                                                            \
        admission)
        ADD_KV_META_METHOD(RegisterInstance, RegisterInstanceRequest, RegisterInstanceResponse, Admission::kRegular);
        ADD_KV_META_METHOD(GetInstanceInfo, GetInstanceInfoRequest, GetInstanceInfoResponse, Admission::kRegular);
        ADD_KV_META_METHOD(Get, GetRequest, GetResponse, Admission::kRegular);
        ADD_KV_META_METHOD(PutStart, PutStartRequest, PutStartResponse, Admission::kRegular);
        ADD_KV_META_METHOD(PutFinish, PutFinishRequest, CommonResponse, Admission::kFinalizer);
        ADD_KV_META_METHOD(Remove, RemoveRequest, CommonResponse, Admission::kRegular);
#undef ADD_KV_META_METHOD
    }

    template <typename Request, typename Response, typename RequestFn, typename PrepareFn, typename RunFn>
    void AddMethod(CqState *cq_state,
                   const char *name,
                   const Counter &queue_full,
                   RequestFn request,
                   PrepareFn prepare,
                   RunFn run,
                   typename Method<Request, Response>::ForwardFn forward = {},
                   Admission admission = Admission::kRegular) {
        methods_.push_back(std::make_unique<Method<Request, Response>>(
            this, cq_state, name, queue_full, request, prepare, run, std::move(forward), admission));
    }

    MetaServiceGRpc *const service_;
    std::shared_ptr<ServiceRequestExecutor> executor_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::vector<std::unique_ptr<CqState>> cqs_;
    std::vector<std::thread> pollers_;
    std::mutex calls_mutex_;
    std::condition_variable calls_drained_;
    // Protected by calls_mutex_. Starts true for failed-bind shutdown before
    // StartAccepting(), is cleared under startup_lease in StartAccepting(),
    // and flips back to true on the final live_calls_ 1 -> 0 transition so
    // WaitForCalls() never misses the terminal wakeup.
    bool drained_ = true;
    std::atomic<size_t> live_calls_{0};
    std::vector<std::unique_ptr<MethodBase>> methods_;
};

MetaServiceGRpc::MetaServiceGRpc(std::shared_ptr<MetricsRegistry> metrics_registry,
                                 std::shared_ptr<MetaServiceImpl> meta_service_impl,
                                 std::shared_ptr<RegistryManager> registry_manager,
                                 std::shared_ptr<ServiceRequestExecutor> executor,
                                 std::shared_ptr<MetricsLifecycle> metrics_lifecycle)
    : MetaServiceMetricsBase(metrics_registry, registry_manager, std::move(metrics_lifecycle))
    , meta_service_impl_(std::move(meta_service_impl))
    , async_calls_(std::make_unique<AsyncCalls>(this, std::move(executor), std::move(metrics_registry))) {}

MetaServiceGRpc::~MetaServiceGRpc() = default;

void MetaServiceGRpc::Init() {
    if (!forwarder_) {
        MetaServiceMetricsBase::InitMetrics();
    }
}

bool MetaServiceGRpc::RegisterAsyncServices(grpc::ServerBuilder &builder,
                                            std::size_t poller_count,
                                            KvMetaServiceGRpc *kv_meta_service) {
    if (!async_calls_->PrepareCompletionQueue(builder, poller_count, kv_meta_service)) {
        return false;
    }
    builder.RegisterService(this);
    if (kv_meta_service) {
        builder.RegisterService(kv_meta_service);
    }
    return true;
}

void MetaServiceGRpc::StartAccepting() { async_calls_->StartAccepting(); }
void MetaServiceGRpc::StopAccepting() { async_calls_->StopAccepting(); }
void MetaServiceGRpc::WaitForCalls() { async_calls_->WaitForCalls(); }
void MetaServiceGRpc::ShutdownCompletionQueueAndJoin() { async_calls_->ShutdownCompletionQueueAndJoin(); }

bool MetaServiceGRpc::PrepareRegisterInstance(RequestContext *request_context,
                                              const proto::meta::RegisterInstanceRequest *request,
                                              proto::meta::RegisterInstanceResponse *response) {
    request_context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(RegisterInstance));
    return true;
}

bool MetaServiceGRpc::PrepareGetInstanceInfo(RequestContext *request_context,
                                             const proto::meta::GetInstanceInfoRequest *request,
                                             proto::meta::GetInstanceInfoResponse *response) {
    request_context->InitMetricsCollector(KVCM_METRICS_COLLECTOR_(GetInstanceInfo));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheMeta(RequestContext *request_context,
                                          const proto::meta::GetCacheMetaRequest *request,
                                          proto::meta::GetCacheMetaResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheMeta, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheLocation(RequestContext *request_context,
                                              const proto::meta::GetCacheLocationRequest *request,
                                              proto::meta::GetCacheLocationResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheLocation, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheLocationsByBackend(RequestContext *request_context,
                                                        const proto::meta::GetCacheLocationsByBackendRequest *request,
                                                        proto::meta::GetCacheLocationsByBackendResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheLocationsByBackend, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetCacheLocationLen(RequestContext *request_context,
                                                 const proto::meta::GetCacheLocationLenRequest *request,
                                                 proto::meta::GetCacheLocationLenResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetCacheLocationLen, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareStartWriteCache(RequestContext *request_context,
                                             const proto::meta::StartWriteCacheRequest *request,
                                             proto::meta::StartWriteCacheResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(StartWriteCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}
bool MetaServiceGRpc::PrepareFinishWriteCache(RequestContext *request_context,
                                              const proto::meta::FinishWriteCacheRequest *request,
                                              proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(FinishWriteCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}
bool MetaServiceGRpc::PrepareRemoveCache(RequestContext *request_context,
                                         const proto::meta::RemoveCacheRequest *request,
                                         proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(RemoveCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}
bool MetaServiceGRpc::PrepareTrimCache(RequestContext *request_context,
                                       const proto::meta::TrimCacheRequest *request,
                                       proto::meta::CommonResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(TrimCache, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareGetClusterInfo(RequestContext *request_context,
                                            const proto::meta::GetClusterInfoRequest *request,
                                            proto::meta::GetClusterInfoResponse *response) {
    // instance_id 可能尚未注册（如 RegisterInstance 之前），此时 fallback 到全局 collector
    auto metrics_collector = get_metrics_collector_from_map_for_GetClusterInfo(request->instance_id());
    if (metrics_collector == nullptr) {
        metrics_collector = KVCM_METRICS_COLLECTOR_(GetClusterInfo);
    }
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

bool MetaServiceGRpc::PrepareReportEvent(RequestContext *request_context,
                                         const proto::meta::ReportEventRequest *request,
                                         proto::meta::ReportEventResponse *response) {
    std::string metrics_type;
    auto metrics_collector = ResolveReportEventMetricsCollector(*request, metrics_type);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    AttachReportEventTypeMetricsCollectors(*request, metrics_type, request_context);
    return true;
}

bool MetaServiceGRpc::PrepareGetHostCacheState(RequestContext *request_context,
                                               const proto::meta::GetHostCacheStateRequest *request,
                                               proto::meta::GetHostCacheStateResponse *response) {
    API_CONTEXT_GET_AND_INIT_COLLECTOR(GetHostCacheState, false);
    request_context->InitMetricsCollector(std::move(metrics_collector));
    return true;
}

} // namespace kv_cache_manager
