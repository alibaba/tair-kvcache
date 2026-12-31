#include "src/master/service/http_service/coro_http_service.h"

#include <atomic>
#include <chrono>
#include <coroutine>
#include <memory>
#include <string>
#include <utility>

#include "async_simple/Promise.h"
#include "src/master/common/logger.h"
#include "src/master/common/request_context.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace kv_cache_manager {

namespace {

constexpr size_t kHttpBodyShrinkThreshold = 8 * 1024 * 1024;
using SubmitResult = ServiceRequestExecutor::SubmitResult;
using CompletionToken = ServiceRequestExecutor::CompletionToken;
using HttpDispatchResult = CoroHttpService::HttpDispatchResult;

bool IsValidStaticRoute(const std::string &path) {
    // YLT interprets these characters as parameter or regex routes.
    return !path.empty() && path.find_first_of(":{)") == std::string::npos;
}

const char *RejectionMessage(SubmitResult reason) {
    return reason == SubmitResult::kFull ? "service request queue is full" : "service is stopping";
}

void LogDebugHttpRequest(coro_http::coro_http_request &req) {
    KVCM_LOG_DEBUG("[REQ] method=%.*s path=%.*s body=%.*s",
                   (int)req.get_method().size(),
                   req.get_method().data(),
                   (int)req.get_url().size(),
                   req.get_url().data(),
                   (int)req.get_body().size(),
                   req.get_body().data());
}

void LogDebugHttpResponse(coro_http::coro_http_response &res) {
    KVCM_LOG_DEBUG(
        "[RES] status=%d body=%.*s", static_cast<int>(res.status()), (int)res.content().size(), res.content().data());
}

void LogDispatchException(const char *phase, const char *type, const RequestContext *context) {
    KVCM_LOG_ERROR("HTTP exception: request_type=%s phase=%s request_id=%s",
                   type,
                   phase,
                   context ? context->request_id().c_str() : "");
}

// A worker may still borrow the handler's protobuf messages when a cancellation
// signal arrives. Resume only on completion, without installing FutureAwaiter's
// cancellation callback or disabling cancellation for the rest of the IO task.
struct DispatchAwaiter {
    async_simple::Future<HttpDispatchResult> &future;
    async_simple::Executor *executor = nullptr;

    DispatchAwaiter coAwait(async_simple::Executor *ex) const { return {future, ex}; }
    bool await_ready() const { return future.hasResult(); }
    void await_suspend(std::coroutine_handle<> continuation) const {
        auto ctx = executor ? executor->checkout() : async_simple::Executor::NULLCTX;
        future.setContinuation([continuation, ex = executor, ctx](auto &&) {
            if (ex) {
                ex->checkin(continuation, ctx);
            } else {
                continuation.resume();
            }
        });
    }
    HttpDispatchResult await_resume() const { return std::move(future.value()); }
};

// A callback can outlive the worker, race a synchronous exception, or
// remain stored after invocation. Transfer the lease only to the first result.
class AsyncCompletion {
public:
    AsyncCompletion(async_simple::Promise<HttpDispatchResult> promise, CompletionToken token)
        : promise_(std::move(promise)), token_(std::move(token)) {}

    ~AsyncCompletion() noexcept { Finish(std::nullopt, true); }

    void Finish(CoroHttpService::CachedJsonResponse cached, bool failed) {
        if (!finished_.test_and_set()) {
            promise_.setValue(HttpDispatchResult{std::move(cached), failed, std::move(token_)});
        }
    }

private:
    std::atomic_flag finished_ = ATOMIC_FLAG_INIT;
    async_simple::Promise<HttpDispatchResult> promise_;
    CompletionToken token_;
};

async_simple::coro::Lazy<HttpDispatchResult> DispatchAsync(ServiceRequestExecutor &executor,
                                                           CoroHttpService::AsyncDispatchFn work,
                                                           std::function<void(SubmitResult, const char *)> reject,
                                                           std::string request_type,
                                                           std::shared_ptr<const RequestContext> context,
                                                           ServiceRequestExecutor::Admission admission) {
    auto on_reject = [reject = std::move(reject)](SubmitResult reason) {
        HttpDispatchResult result;
        if (reject) {
            reject(reason, RejectionMessage(reason));
        } else {
            result.failed = true;
        }
        return result;
    };
    ServiceRequestExecutor::Request task;
    auto future = [&] {
        // Only the submitted task and its callbacks may retain the promise while we await the reply.
        async_simple::Promise<HttpDispatchResult> promise;
        task.run = [promise, work = std::move(work), request_type, context](CompletionToken token) {
            auto completion = std::make_shared<AsyncCompletion>(promise, std::move(token));
            try {
                work([completion](CoroHttpService::CachedJsonResponse cached, bool failed) {
                    completion->Finish(std::move(cached), failed);
                });
            } catch (...) {
                // A handed-off callback may still borrow the coroutine's request and response.
                LogDispatchException("worker", request_type.c_str(), context.get());
            }
        };
        task.on_discard = [promise, on_reject, request_type, context](CompletionToken token) mutable {
            HttpDispatchResult result;
            try {
                result = on_reject(SubmitResult::kClosed);
            } catch (...) {
                LogDispatchException("discard", request_type.c_str(), context.get());
                result.failed = true;
            }
            result.completion = std::move(token);
            promise.setValue(std::move(result));
        };
        return promise.getFuture();
    }();
    const auto submitted = executor.TrySubmit(std::move(task), admission);
    if (submitted != SubmitResult::kAccepted) {
        co_return on_reject(submitted);
    }
    co_return co_await DispatchAwaiter{future};
}

} // namespace

async_simple::coro::Lazy<CoroHttpService::HttpDispatchResult>
CoroHttpService::DispatchAsyncHttpRequest(ServiceRequestExecutor &executor,
                                          AsyncDispatchFn async_run,
                                          std::function<void(SubmitResult, const char *)> reject,
                                          const char *request_type,
                                          std::shared_ptr<const RequestContext> context,
                                          ServiceRequestExecutor::Admission admission) {
    return DispatchAsync(executor,
                         std::move(async_run),
                         std::move(reject),
                         request_type ? request_type : "",
                         std::move(context),
                         admission);
}

async_simple::coro::Lazy<CoroHttpService::HttpDispatchResult>
CoroHttpService::DispatchHttpRequest(ServiceRequestExecutor &executor,
                                    std::function<CachedJsonResponse()> run,
                                    std::function<void(ServiceRequestExecutor::SubmitResult, const char *)> reject,
                                    const char *request_type,
                                    std::shared_ptr<const RequestContext> context) {
    async_simple::Promise<HttpDispatchResult> promise;
    auto future = promise.getFuture();
    ServiceRequestExecutor::Request task;
    task.run = [promise, run = std::move(run), request_type, context](
                   ServiceRequestExecutor::CompletionToken completion) mutable {
        HttpDispatchResult result;
        result.completion = std::move(completion);
        try {
            result.cached_response = run();
        } catch (...) {
            LogDispatchException("worker", request_type, context.get());
            result.failed = true;
        }
        promise.setValue(std::move(result));
    };
    task.on_discard = [promise, reject, request_type, context = std::move(context)](
                          ServiceRequestExecutor::CompletionToken completion) mutable {
        HttpDispatchResult result;
        result.completion = std::move(completion);
        try {
            reject(ServiceRequestExecutor::SubmitResult::kClosed, "service is stopping");
        } catch (...) {
            LogDispatchException("discard", request_type, context.get());
            result.failed = true;
        }
        promise.setValue(std::move(result));
    };
    const auto submitted = executor.TrySubmit(std::move(task));
    if (submitted != ServiceRequestExecutor::SubmitResult::kAccepted) {
        reject(submitted, RejectionMessage(submitted));
        co_return HttpDispatchResult{};
    }
    // The result (including failures) retains its token until the HTTP handler
    // has resumed; Promise::setException would release that token too early.
    co_return co_await DispatchAwaiter{future};
}

void CoroHttpService::SetJsonResponse(coro_http::coro_http_response &res,
                                      const google::protobuf::Message &message,
                                      CachedJsonResponse cached,
                                      bool failed) {
    std::string json;
    if (cached) {
        json = std::move(*cached);
    } else if (!failed) {
        json.reserve(512);
        failed = !ProtoMessageJsonUtil::ToJson(&message, json);
    }
    if (failed) {
        res.set_status_and_content(coro_http::status_type::internal_server_error, "{}");
        return;
    }
    res.add_header("Content-Type", "application/json");
    res.set_status_and_content(coro_http::status_type::ok, std::move(json));
}

async_simple::coro::Lazy<void> CoroHttpService::WriteAcceptedReply(coro_http::coro_http_connection &connection,
                                                                   coro_http::coro_http_response &res) {
    // Await the write while the caller holds its completion token. A reader
    // that stops consuming a response must not block shutdown indefinitely.
    asio::steady_timer deadline(connection.tcp_socket().get_executor(), std::chrono::seconds(30));
    deadline.async_wait([conn = connection.shared_from_this()](const std::error_code &error) {
        if (!error) {
            conn->close();
        }
    });
    res.set_delay(true); // Cinatra must not send this response a second time.
    co_await connection.reply();
}

void CoroHttpService::RegisterGetHandler(const std::string &api, HandlerType handler) {
    if (get_handlers_.contains(api)) {
        KVCM_LOG_ERROR("Duplicate HTTP route: GET %s", api.c_str());
        has_duplicate_route_ = true;
    }
    get_handlers_[api] = std::move(handler);
}

void CoroHttpService::RegisterPostHandler(const std::string &api, HandlerType handler) {
    if (post_handlers_.contains(api)) {
        KVCM_LOG_ERROR("Duplicate HTTP route: POST %s", api.c_str());
        has_duplicate_route_ = true;
    }
    post_handlers_[api] = std::move(handler);
}

bool CoroHttpService::Start(int32_t port, size_t thread_num) {
    return StartListening(port, thread_num) && WaitForExit();
}

bool CoroHttpService::HasValidStaticRoutes() const {
    for (const auto *routes : {&get_handlers_, &post_handlers_}) {
        for (const auto &[path, handler] : *routes) {
            if (!IsValidStaticRoute(path)) {
                KVCM_LOG_ERROR("Expected a nonempty static HTTP route, got [%s]", path.c_str());
                return false;
            }
        }
    }
    return true;
}

bool CoroHttpService::StartListening(int32_t port, size_t thread_num) {
    if (!HasValidStaticRoutes()) {
        return false;
    }
    server_ = std::make_unique<coro_http::coro_http_server>(thread_num, static_cast<unsigned short>(port), "0.0.0.0");

    for (const auto &[path, handler] : get_handlers_) {
        server_->set_http_handler<coro_http::GET>(path, WrapWithLogger(path, handler));
    }
    for (const auto &[path, handler] : post_handlers_) {
        server_->set_http_handler<coro_http::POST>(path, WrapWithLogger(path, handler));
    }

    exit_result_.emplace(server_->async_start());
    auto ec = server_->get_errc();
    if (ec) {
        KVCM_LOG_ERROR("HTTP server start failed on port [%d]: %s", port, ec.message().c_str());
        return false;
    }

    return true;
}

bool CoroHttpService::WaitForExit() {
    if (!exit_result_) {
        return true;
    }
    auto result = std::move(*exit_result_);
    exit_result_.reset();
    return !std::move(result).get();
}

bool CoroHttpService::MergeFrom(const CoroHttpService &other, HandlerWrapper wrapper) {
    if (!other.HasValidStaticRoutes()) {
        return false;
    }
    if (other.has_duplicate_route_) {
        KVCM_LOG_ERROR("Rejecting HTTP route merge from source with duplicate route registrations");
        return false;
    }
    const auto conflicts = [](const char *method, const auto &routes, const auto &incoming) {
        for (const auto &[path, handler] : incoming) {
            if (routes.contains(path)) {
                KVCM_LOG_ERROR("Duplicate HTTP route: %s %s", method, path.c_str());
                return true;
            }
        }
        return false;
    };
    if (conflicts("GET", get_handlers_, other.get_handlers_) ||
        conflicts("POST", post_handlers_, other.post_handlers_)) {
        return false;
    }
    const auto copy_routes = [&wrapper](auto &dst, const auto &src) {
        for (const auto &[path, handler] : src) {
            dst.emplace(path, wrapper ? wrapper(handler) : handler);
        }
    };
    copy_routes(get_handlers_, other.get_handlers_);
    copy_routes(post_handlers_, other.post_handlers_);
    return true;
}

void CoroHttpService::Stop() {
    if (server_) {
        server_->stop();
        KVCM_LOG_INFO("http server stopped.");
    }
}

std::string CoroHttpService::GetHttpClientIp(const coro_http::coro_http_connection *http_conn) {
    if (http_conn) {
        coro_http::coro_http_connection *non_const_conn = const_cast<coro_http::coro_http_connection *>(http_conn);
        std::string remote_addr = non_const_conn->remote_address();
        if (!remote_addr.empty()) {
            // 处理 IPv6 地址 [IP]:port 格式
            if (remote_addr.front() == '[') {
                auto end_bracket = remote_addr.find(']');
                if (end_bracket != std::string::npos) {
                    return remote_addr.substr(1, end_bracket - 1);
                }
            }

            // 处理 IPv4 地址 IP:port 格式
            auto pos = remote_addr.find(':');
            if (pos != std::string::npos) {
                return remote_addr.substr(0, pos); // 取 IP 部分
            }
            return remote_addr;
        }
    }

    return "0.0.0.0";
}

CoroHttpService::HandlerType CoroHttpService::WrapWithLogger(const std::string &api, HandlerType handler) {
    return [api, handler](coro_http::coro_http_request &req,
                          coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
        LogDebugHttpRequest(req);

        // cinatra shrinks after replying; reset the flag for each request to preserve small-buffer reuse.
        const bool shrink_body = req.get_body().size() >= kHttpBodyShrinkThreshold;
        req.get_conn()->set_shrink_to_fit(shrink_body);
        co_await handler(req, res);

        LogDebugHttpResponse(res);
    };
}

} // namespace kv_cache_manager
