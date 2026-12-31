#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <google/protobuf/arena.h>
#include <grpcpp/grpcpp.h>
#include <grpcpp/support/async_unary_call.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "src/master/metrics/metrics_registry.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/common.h"

namespace kv_cache_manager {

template <typename Request, typename Response>
struct UnaryMethodOptions {
    using RequestFn = std::function<void(grpc::ServerContext *,
                                         Request *,
                                         grpc::ServerAsyncResponseWriter<Response> *,
                                         grpc::ServerCompletionQueue *,
                                         void *)>;
    using TraceIdFn = std::function<std::string(const grpc::ServerContext &, const Request &)>;
    using PrepareFn = std::function<bool(grpc::ServerContext &, RequestContext *, const Request *, Response *)>;
    using RunFn = std::function<void(grpc::ServerContext &, RequestContext *, const Request *, Response *)>;
    using DoneFn = std::function<void(grpc::Status)>;
    using AsyncRunFn =
        std::function<void(grpc::ServerContext &, RequestContext *, const Request &, Response &, DoneFn)>;
    using RejectFn = std::function<grpc::Status(const grpc::ServerContext &,
                                                const Request &,
                                                const RequestContext *,
                                                Response &,
                                                ServiceRequestExecutor::SubmitResult)>;

    std::string name;
    Counter queue_full_counter;
    // Prefer AsyncGrpcDispatcher::BindUnaryRequest. A custom request must be
    // noexcept and post exactly one receive with the supplied CQ and tag.
    // Returning without posting leaks the call lease and stalls shutdown.
    // Reposts and trace extraction run on shared CQ pollers. Keep both
    // callbacks bounded and non-blocking so other services can make progress.
    RequestFn request;
    TraceIdFn extract_trace_id;
    // Blocking work belongs in prepare, run or async_run on executor workers.
    // Returning false from prepare skips the handler and sends the prepared response.
    PrepareFn prepare;
    RunFn run;
    // Takes precedence over run. The handler must invoke done when it stops
    // using the borrowed arguments, even if the client cancels.
    AsyncRunFn async_run;
    // Admission rejection runs on the shared CQ poller (possibly with a null
    // RequestContext). Discard runs on the thread closing executor admission.
    // Keep reject bounded and non-blocking in both cases.
    RejectFn reject;
    ServiceRequestExecutor::Admission admission = ServiceRequestExecutor::Admission::kRegular;
};

// Prepare, register services and methods, then start pollers before BuildAndStart.
// StartAccepting posts receives once the server is ready. Stop accepting before
// server shutdown, then drain calls before shutting down the completion queues.
// Registered services must outlive their calls.
class AsyncGrpcDispatcher {
public:
    AsyncGrpcDispatcher(std::shared_ptr<ServiceRequestExecutor> executor,
                        std::shared_ptr<MetricsRegistry> metrics_registry);
    ~AsyncGrpcDispatcher();

    Counter GetQueueFullCounter(const std::string &rpc_service) const;
    bool Prepare(grpc::ServerBuilder &builder, std::size_t poller_count);

    template <typename Request, typename Response>
    using UnaryMethodOptions = kv_cache_manager::UnaryMethodOptions<Request, Response>;

    // Deduce Service from the generated method, which may be inherited by the adapter.
    template <typename Service, typename Request, typename Response>
    static typename UnaryMethodOptions<Request, Response>::RequestFn
    BindUnaryRequest(std::add_pointer_t<Service> service,
                     void (Service::*method)(grpc::ServerContext *,
                                             Request *,
                                             grpc::ServerAsyncResponseWriter<Response> *,
                                             grpc::CompletionQueue *,
                                             grpc::ServerCompletionQueue *,
                                             void *)) {
        if (!service || !method) {
            return {};
        }
        return [service, method](grpc::ServerContext *context,
                                 Request *request,
                                 grpc::ServerAsyncResponseWriter<Response> *writer,
                                 grpc::ServerCompletionQueue *cq,
                                 void *tag) noexcept { (service->*method)(context, request, writer, cq, cq, tag); };
    }

    template <typename Request, typename Response, bool UseArena = false>
    bool RegisterUnaryMethod(const UnaryMethodOptions<Request, Response> &options) {
        if (cqs_.empty() || !pollers_.empty() || !options.request || (!options.run && !options.async_run)) {
            KVCM_LOG_ERROR("Invalid gRPC method registration: method=%s", options.name.c_str());
            return false;
        }
        for (const auto &state : cqs_) {
            methods_.push_back(std::make_unique<Method<Request, Response, UseArena>>(this, state.get(), options));
        }
        return true;
    }

    bool StartPollers();
    void StartAccepting();
    void StopAccepting();
    void WaitForCalls();
    void ShutdownCompletionQueueAndJoin();

private:
    template <typename Response, bool UseArena>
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

    struct alignas(64) CqState {
        std::unique_ptr<grpc::ServerCompletionQueue> cq;
        std::mutex accept_mutex;
        bool accepting = false;
    };

    static void Poll(grpc::ServerCompletionQueue *cq);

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
        explicit CallLease(AsyncGrpcDispatcher *owner);
        ~CallLease();
        AsyncGrpcDispatcher *const owner;
    };

    template <typename Request, typename Response, bool UseArena>
    class Method final : public MethodBase {
    public:
        Method(AsyncGrpcDispatcher *owner, CqState *cq_state, const UnaryMethodOptions<Request, Response> &options)
            : owner_(owner), cq_state_(cq_state), options_(options) {}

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
            options_.request(&call->context, &call->request, &call->writer, cq_state_->cq.get(), tag.get());
            tag.release();
        }

    private:
        struct Call {
            explicit Call(AsyncGrpcDispatcher *owner) : lease(owner), writer(&context) {}
            CallLease lease;
            grpc::ServerContext context;
            Request request;
            CallResponse<Response, UseArena> response;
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
            const bool full = reason == ServiceRequestExecutor::SubmitResult::kFull;
            if (full) {
                // An unbound Counter ignores increments.
                ++options_.queue_full_counter;
            }
            try {
                if (options_.reject) {
                    Finish(
                        call,
                        options_.reject(
                            call->context, call->request, call->request_context.get(), call->response.value, reason));
                } else if (full) {
                    Finish(call, {grpc::StatusCode::RESOURCE_EXHAUSTED, "service request queue is full"});
                } else {
                    Finish(call, {grpc::StatusCode::UNAVAILABLE, "service is stopping"});
                }
            } catch (...) {
                FinishUnexpected(call, "rejection");
            }
        }

        void Accepted(const std::shared_ptr<Call> &call) {
            try {
                Dispatch(call);
            } catch (...) {
                FinishUnexpected(call, "ingress");
            }
            // Resolve admission before potentially blocking in RequestX.
            // Keep reposting outside the catch to avoid finishing a call twice.
            Post();
        }

        void FinishUnexpected(const std::shared_ptr<Call> &call, const char *phase) noexcept {
            KVCM_LOG_ERROR("gRPC exception: method=%s phase=%s trace_id=%s request_id=%s",
                           options_.name.c_str(),
                           phase,
                           call->request_context ? call->request_context->trace_id().c_str() : "",
                           call->request_context ? call->request_context->request_id().c_str() : "");
            Finish(call, unexpected_error_);
        }

        const grpc::Status *StopReason(const Call &call) const {
            // Once admitted, a finalizer owns the client's commit/rollback decision.
            if (options_.admission == Admission::kFinalizer) {
                return nullptr;
            }
            if (call.context.deadline() <= std::chrono::system_clock::now()) {
                return &deadline_exceeded_;
            }
            return call.cancelled.load(std::memory_order_relaxed) ? &cancelled_ : nullptr;
        }

        // A handler may retain copies of done, invoke it concurrently, or throw
        // after handing off done to async work. While any copy of done lives,
        // request and response remain borrowed; only the first Complete() wins.
        // If every copy of done is dropped without invoking it (including a
        // throw before handoff), ~AsyncCompletion finishes the RPC safely.
        struct AsyncCompletion {
            AsyncCompletion(Method *method, std::shared_ptr<Call> call, ServiceRequestExecutor::CompletionToken token)
                : method(method), call(std::move(call)), token(std::move(token)) {}

            ~AsyncCompletion() { Complete(nullptr); }

            void Complete(const grpc::Status *status) noexcept {
                if (completed.test_and_set()) {
                    return;
                }
                if (status) {
                    method->Finish(call, *status);
                } else {
                    method->FinishUnexpected(call, "worker");
                }
                token = {};
                call.reset();
            }

            std::atomic_flag completed = ATOMIC_FLAG_INIT;
            Method *const method;
            std::shared_ptr<Call> call;
            ServiceRequestExecutor::CompletionToken token;
        };

        void RunAsync(const std::shared_ptr<Call> &call, ServiceRequestExecutor::CompletionToken token) {
            auto completion = std::make_shared<AsyncCompletion>(this, call, std::move(token));
            try {
                options_.async_run(call->context,
                                   call->request_context.get(),
                                   call->request,
                                   call->response.value,
                                   [completion](grpc::Status status) { completion->Complete(&status); });
            } catch (...) {
                // Do not finish directly here: if async_run already handed off
                // done to background work, that work still borrows request and
                // response until it invokes or drops done. If no handoff
                // happened, dropping our local completion triggers
                // ~AsyncCompletion() immediately and completes with error.
                KVCM_LOG_ERROR("gRPC async_run threw: method=%s trace_id=%s request_id=%s",
                               options_.name.c_str(),
                               call->request_context ? call->request_context->trace_id().c_str() : "",
                               call->request_context ? call->request_context->request_id().c_str() : "");
            }
        }

        void Dispatch(const std::shared_ptr<Call> &call) {
            if (call->context.deadline() <= std::chrono::system_clock::now()) {
                Finish(call, deadline_exceeded_);
                return;
            }
            if (const auto rejection = owner_->executor_->RejectIfUnavailable(false, options_.admission)) {
                Reject(call, *rejection);
                return;
            }
            // Capture arrival timing and peer data on the CQ thread. The
            // collector lookup may wait for instance removal's lifecycle
            // lock, so all preparation that can block belongs on a worker.
            const auto trace_id =
                options_.extract_trace_id ? options_.extract_trace_id(call->context, call->request) : std::string{};
            call->request_context = std::make_shared<RequestContext>(trace_id);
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
                    const bool prepared =
                        !options_.prepare || options_.prepare(call->context, context, &call->request, &response);
                    reason = StopReason(*call);
                    if (prepared && !reason) {
                        if (options_.async_run) {
                            RunAsync(call, std::move(completion));
                            return;
                        }
                        options_.run(call->context, context, &call->request, &response);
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
            const auto result = owner_->executor_->TrySubmit(std::move(task), options_.admission);
            if (result != ServiceRequestExecutor::SubmitResult::kAccepted) {
                Reject(call, result);
            }
        }

        AsyncGrpcDispatcher *const owner_;
        CqState *const cq_state_;
        UnaryMethodOptions<Request, Response> options_;
        const grpc::Status unexpected_error_{grpc::StatusCode::UNKNOWN, "Unexpected error in RPC handling"};
        const grpc::Status deadline_exceeded_{grpc::StatusCode::DEADLINE_EXCEEDED, "Request expired before execution"};
        const grpc::Status cancelled_{grpc::StatusCode::CANCELLED, "Request cancelled before execution"};
    };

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
    std::atomic<std::size_t> live_calls_{0};
    std::vector<std::unique_ptr<MethodBase>> methods_;
};

} // namespace kv_cache_manager
