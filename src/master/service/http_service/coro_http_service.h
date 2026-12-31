#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "google/protobuf/arena.h"
#include "google/protobuf/message.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/util/proto_message_json_util.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace kv_cache_manager {

class MetricsCollector;
class MetricsRegistry;
class RequestContext;

class CoroHttpService {
public:
    using HandlerType =
        std::function<async_simple::coro::Lazy<void>(coro_http::coro_http_request &, coro_http::coro_http_response &)>;
    using HandlerWrapper = std::function<HandlerType(HandlerType)>;
    using CachedJsonResponse = std::optional<std::string>;

    struct HttpDispatchResult {
        CachedJsonResponse cached_response;
        bool failed = false;
        ServiceRequestExecutor::CompletionToken completion;
    };

    CoroHttpService() = default;
    virtual ~CoroHttpService() = default;

    virtual void Init() = 0;
    virtual void RegisterHandler() = 0;

    bool Start(int32_t port, size_t thread_num = std::thread::hardware_concurrency());
    bool StartListening(int32_t port, size_t thread_num);
    uint16_t ListeningPort() const { return server_ ? server_->port() : 0; }
    bool WaitForExit();
    void Stop();

    // Register only nonempty static paths before starting the listener.
    // StartListening rejects paths containing ':', '{' or ')'.
    void RegisterGetHandler(const std::string &api, HandlerType handler);
    void RegisterPostHandler(const std::string &api, HandlerType handler);
    void RegisterDeleteHandler(const std::string &api, HandlerType handler);
    void RegisterPutHandler(const std::string &api, HandlerType handler);
    // Copy handlers and their captures. An invalid static path or a duplicate
    // method/path pair rejects the entire merge without changing the listener.
    bool MergeFrom(const CoroHttpService &other, HandlerWrapper wrapper = {});

    // Call done when all access to the request and response has ended.
    // It may run on any thread. Only the first completion takes effect.
    // A handoff keeps the borrowed messages alive even if the worker throws.
    // Dropping the last uncalled callback completes the request with HTTP 500.
    using AsyncDispatchDone = std::function<void(CachedJsonResponse cached_response, bool failed)>;
    using AsyncDispatchFn = std::function<void(AsyncDispatchDone)>;

    static async_simple::coro::Lazy<HttpDispatchResult>
    DispatchAsyncHttpRequest(ServiceRequestExecutor &executor,
                             AsyncDispatchFn async_run,
                             std::function<void(ServiceRequestExecutor::SubmitResult, const char *)> reject,
                             const char *request_type = "",
                             std::shared_ptr<const RequestContext> context = nullptr,
                             ServiceRequestExecutor::Admission admission = ServiceRequestExecutor::Admission::kRegular);

    struct RawHttpReply {
        coro_http::status_type status = coro_http::status_type::ok;
        std::string content_type = "application/json";
        std::vector<std::pair<std::string, std::string>> headers;
        std::string body;
    };

    // The same completion and drop rules apply as for AsyncDispatchDone.
    using RawAsyncDone = std::function<void(RawHttpReply)>;
    using RawAsyncWork = std::function<void(RawAsyncDone)>;

    struct PreparedRawHttpRequest {
        std::optional<RawHttpReply> immediate_reply;
        RawAsyncWork async_work;
    };

    // Prepare on IO and return either an immediate reply or work that owns
    // its inputs. Never carry request views or the connection into a worker.
    using RawPrepareFn = std::function<PreparedRawHttpRequest(coro_http::coro_http_request &)>;
    using RawRejectFn = std::function<RawHttpReply(ServiceRequestExecutor::SubmitResult, const char *)>;

    static HandlerType
    MakeRawAsyncHandler(std::shared_ptr<ServiceRequestExecutor> executor,
                        RawPrepareFn prepare_on_io,
                        RawRejectFn reject,
                        const char *request_type = "",
                        ServiceRequestExecutor::Admission admission = ServiceRequestExecutor::Admission::kRegular);

    static std::string GetHttpClientIp(const coro_http::coro_http_connection *http_conn);

protected:
    virtual CachedJsonResponse TryRejectRequest() { return std::nullopt; }
    HandlerType WrapWithLogger(const std::string &api, HandlerType handler);

    static async_simple::coro::Lazy<HttpDispatchResult>
    DispatchHttpRequest(ServiceRequestExecutor &executor,
                        std::function<CachedJsonResponse()> run,
                        std::function<void(ServiceRequestExecutor::SubmitResult, const char *)> reject,
                        const char *request_type = "",
                        std::shared_ptr<const RequestContext> context = nullptr);

    template <typename ServiceType, typename PbRequestMessage, typename PbResponseMessage, typename Callback>
    HandlerType GetHandler(Callback callback);
    template <typename ServiceType, typename PbRequestMessage, typename PbResponseMessage, typename Callback>
    HandlerType GetArenaHandler(Callback callback,
                                bool (*request_parser)(char *, size_t, PbRequestMessage *) = nullptr);

private:
    bool HasValidStaticRoutes() const;
    static void SetJsonResponse(coro_http::coro_http_response &res,
                                const google::protobuf::Message &message,
                                CachedJsonResponse cached,
                                bool failed);
    static async_simple::coro::Lazy<void> WriteAcceptedReply(coro_http::coro_http_connection &connection,
                                                             coro_http::coro_http_response &res);

    std::unordered_map<std::string, HandlerType> get_handlers_{};
    std::unordered_map<std::string, HandlerType> post_handlers_{};
    std::unordered_map<std::string, HandlerType> delete_handlers_{};
    std::unordered_map<std::string, HandlerType> put_handlers_{};
    bool has_duplicate_route_ = false;
    std::unique_ptr<coro_http::coro_http_server> server_{};
    std::optional<async_simple::Future<std::error_code>> exit_result_;
};

template <typename ServiceType, typename PbRequestMessage, typename PbResponseMessage, typename Callback>
CoroHttpService::HandlerType CoroHttpService::GetHandler(Callback callback) {
    static_assert(std::is_base_of_v<CoroHttpService, ServiceType>);
    using CallbackResult = std::invoke_result_t<Callback,
                                                ServiceType *,
                                                coro_http::coro_http_connection *,
                                                PbRequestMessage *,
                                                PbResponseMessage *>;
    static_assert(std::is_void_v<CallbackResult> || std::is_same_v<std::decay_t<CallbackResult>, CachedJsonResponse> ||
                      std::is_same_v<CallbackResult, async_simple::coro::Lazy<HttpDispatchResult>>,
                  "Unsupported HTTP callback result");
    return [this,
            callback = std::move(callback)](coro_http::coro_http_request &req,
                                            coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
        if (auto rejection = TryRejectRequest()) {
            res.add_header("Content-Type", "application/json");
            res.set_status_and_content(coro_http::status_type::ok, std::move(*rejection));
            co_return;
        }
        ServiceRequestExecutor::CompletionToken completion;
        {
            PbRequestMessage pb_req;
            PbResponseMessage pb_res;

            if (!ProtoMessageJsonUtil::FromJson(req.get_body(), &pb_req)) {
                res.set_status_and_content(coro_http::status_type::bad_request, "{}");
                co_return;
            }

            HttpDispatchResult dispatched;
            if constexpr (std::is_void_v<CallbackResult>) {
                std::invoke(callback, static_cast<ServiceType *>(this), req.get_conn(), &pb_req, &pb_res);
            } else if constexpr (std::is_same_v<CallbackResult, async_simple::coro::Lazy<HttpDispatchResult>>) {
                dispatched =
                    co_await std::invoke(callback, static_cast<ServiceType *>(this), req.get_conn(), &pb_req, &pb_res);
            } else {
                dispatched.cached_response =
                    std::invoke(callback, static_cast<ServiceType *>(this), req.get_conn(), &pb_req, &pb_res);
            }

            SetJsonResponse(res, pb_res, std::move(dispatched.cached_response), dispatched.failed);
            completion = std::move(dispatched.completion);
        }
        if (completion && req.get_conn()) {
            co_await WriteAcceptedReply(*req.get_conn(), res);
        }
        co_return;
    };
}

template <typename ServiceType, typename PbRequestMessage, typename PbResponseMessage, typename Callback>
CoroHttpService::HandlerType
CoroHttpService::GetArenaHandler(Callback callback, bool (*request_parser)(char *, size_t, PbRequestMessage *)) {
    static_assert(std::is_base_of_v<CoroHttpService, ServiceType>);
    using CallbackResult = std::invoke_result_t<Callback,
                                                ServiceType *,
                                                coro_http::coro_http_connection *,
                                                PbRequestMessage *,
                                                PbResponseMessage *>;
    static_assert(std::is_void_v<CallbackResult> || std::is_same_v<std::decay_t<CallbackResult>, CachedJsonResponse> ||
                      std::is_same_v<CallbackResult, async_simple::coro::Lazy<HttpDispatchResult>>,
                  "Unsupported HTTP callback result");
    return [this, callback = std::move(callback), request_parser](
               coro_http::coro_http_request &req,
               coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
        if (auto rejection = TryRejectRequest()) {
            res.add_header("Content-Type", "application/json");
            res.set_status_and_content(coro_http::status_type::ok, std::move(*rejection));
            co_return;
        }
        ServiceRequestExecutor::CompletionToken completion;
        {
            // Large ReportEvent requests contain tens of thousands of nested
            // protobuf messages. Keeping them on a request-scoped arena avoids a
            // separate malloc/free for every EventItem/spec and releases all
            // parser-owned objects in one pass before the socket write.
            const std::string_view body = req.get_body();
            google::protobuf::ArenaOptions arena_options;
            if (body.size() >= 32 * 1024) {
                // Protobuf 3.13 defaults to 256-byte/8-KiB arena blocks. A multi-MiB
                // ReportEvent would otherwise allocate and free hundreds of tiny
                // blocks. Keep small heartbeats on the defaults while allowing
                // large requests to grow geometrically to 1 MiB blocks.
                arena_options.start_block_size = 64 * 1024;
                arena_options.max_block_size = 1024 * 1024;
            }
            google::protobuf::Arena arena(arena_options);
            auto *pb_req = google::protobuf::Arena::CreateMessage<PbRequestMessage>(&arena);
            auto *pb_res = google::protobuf::Arena::CreateMessage<PbResponseMessage>(&arena);

            // cinatra 0.5.5 backs get_body() with the connection's mutable
            // std::string. Parsing completes on the IO thread before dispatch;
            // neither a DOM view nor the body is passed to a worker. A specialized
            // parser can therefore safely decode it in place. Generic handlers
            // continue to receive the immutable length-aware view.
            const bool parsed =
                request_parser
                    ? request_parser(body.empty() ? nullptr : const_cast<char *>(body.data()), body.size(), pb_req)
                    : ProtoMessageJsonUtil::FromJson(body, pb_req);
            if (!parsed) {
                res.set_status_and_content(coro_http::status_type::bad_request, "{}");
                co_return;
            }

            HttpDispatchResult dispatched;
            if constexpr (std::is_void_v<CallbackResult>) {
                std::invoke(callback, static_cast<ServiceType *>(this), req.get_conn(), pb_req, pb_res);
            } else if constexpr (std::is_same_v<CallbackResult, async_simple::coro::Lazy<HttpDispatchResult>>) {
                dispatched =
                    co_await std::invoke(callback, static_cast<ServiceType *>(this), req.get_conn(), pb_req, pb_res);
            } else {
                dispatched.cached_response =
                    std::invoke(callback, static_cast<ServiceType *>(this), req.get_conn(), pb_req, pb_res);
            }

            SetJsonResponse(res, *pb_res, std::move(dispatched.cached_response), dispatched.failed);
            completion = std::move(dispatched.completion);
        }
        if (completion && req.get_conn()) {
            co_await WriteAcceptedReply(*req.get_conn(), res);
        }
        co_return;
    };
}

} // namespace kv_cache_manager
