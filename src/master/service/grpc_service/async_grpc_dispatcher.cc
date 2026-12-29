#include "src/master/service/grpc_service/async_grpc_dispatcher.h"

#include <cassert>
#include <system_error>
#include <utility>
#ifdef __linux__
#include <pthread.h>
#endif

namespace kv_cache_manager {

AsyncGrpcDispatcher::AsyncGrpcDispatcher(std::shared_ptr<ServiceRequestExecutor> executor,
                                         std::shared_ptr<MetricsRegistry> metrics_registry)
    : executor_(std::move(executor)), metrics_registry_(std::move(metrics_registry)) {
    assert(executor_);
}

AsyncGrpcDispatcher::~AsyncGrpcDispatcher() {
    assert(live_calls_.load(std::memory_order_acquire) == 0);
    ShutdownCompletionQueueAndJoin();
}

Counter AsyncGrpcDispatcher::GetQueueFullCounter(const std::string &rpc_service) const {
    if (!metrics_registry_) {
        return {};
    }
    return metrics_registry_->GetCounter("grpc.request_queue_full", {{"rpc_service", rpc_service}});
}

bool AsyncGrpcDispatcher::Prepare(grpc::ServerBuilder &builder, std::size_t poller_count) {
    if (!cqs_.empty() || poller_count == 0) {
        return false;
    }
    cqs_.reserve(poller_count);
    pollers_.reserve(poller_count);
    for (std::size_t i = 0; i < poller_count; ++i) {
        auto state = std::make_unique<CqState>();
        state->cq = builder.AddCompletionQueue();
        cqs_.push_back(std::move(state));
    }
    return true;
}

bool AsyncGrpcDispatcher::StartPollers() {
    if (cqs_.empty() || !pollers_.empty()) {
        return false;
    }
    try {
        for (const auto &state : cqs_) {
            pollers_.emplace_back(&AsyncGrpcDispatcher::Poll, state->cq.get());
        }
    } catch (const std::system_error &error) {
        KVCM_LOG_ERROR("create gRPC CQ poller failed: %s", error.what());
        ShutdownCompletionQueueAndJoin();
        return false;
    }
    return true;
}

void AsyncGrpcDispatcher::StartAccepting() {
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

void AsyncGrpcDispatcher::StopAccepting() {
    for (const auto &cq_state : cqs_) {
        std::lock_guard<std::mutex> lock(cq_state->accept_mutex);
        cq_state->accepting = false;
    }
}

void AsyncGrpcDispatcher::WaitForCalls() {
    std::unique_lock<std::mutex> lock(calls_mutex_);
    calls_drained_.wait(lock, [this] { return drained_ && live_calls_.load(std::memory_order_acquire) == 0; });
}

void AsyncGrpcDispatcher::ShutdownCompletionQueueAndJoin() {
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

// Next also deserializes requests and drives network IO. Business code and
// potentially blocking preparation run on the shared executor.
void AsyncGrpcDispatcher::Poll(grpc::ServerCompletionQueue *cq) {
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

AsyncGrpcDispatcher::CallLease::CallLease(AsyncGrpcDispatcher *owner) : owner(owner) {
    owner->live_calls_.fetch_add(1, std::memory_order_relaxed);
}

AsyncGrpcDispatcher::CallLease::~CallLease() {
    if (owner->live_calls_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lock(owner->calls_mutex_);
        if (owner->live_calls_.load(std::memory_order_acquire) == 0) {
            owner->drained_ = true;
            owner->calls_drained_.notify_all();
        }
    }
}

} // namespace kv_cache_manager
