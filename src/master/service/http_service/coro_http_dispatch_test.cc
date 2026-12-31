#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "async_simple/Promise.h"
#include "async_simple/coro/FutureAwaiter.h"
#include "google/protobuf/wrappers.pb.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/leader_elector.h"
#include "src/master/config/registry_manager.h"
#include "src/master/manager/cache_manager.h"
#include "src/master/metrics/metrics_lifecycle.h"
#include "src/master/service/http_service/coro_http_service.h"
#include "src/master/service/http_service/meta_service_http.h"
#include "src/master/service/meta_service_impl.h"
#include "src/master/service/util/proto_message_json_util.h"
#include "src/master/service/util/report_event_body_budget.h"
#include "ylt/coro_http/coro_http_client.hpp"

namespace kv_cache_manager {
namespace {

using namespace std::chrono_literals;
using StringMessage = google::protobuf::StringValue;
using AsyncDone = CoroHttpService::AsyncDispatchDone;
using RawDone = CoroHttpService::RawAsyncDone;
using RawReply = CoroHttpService::RawHttpReply;
using Prepared = CoroHttpService::PreparedRawHttpRequest;
using Status = coro_http::status_type;
using SubmitResult = ServiceRequestExecutor::SubmitResult;
using Admission = ServiceRequestExecutor::Admission;

class Gate {
public:
    Gate() : ready_(open_.get_future().share()) {}
    void Open() { open_.set_value(); }
    void Wait() const {
        if (ready_.wait_for(5s) != std::future_status::ready) {
            throw std::runtime_error("test gate timed out");
        }
    }

private:
    std::promise<void> open_;
    std::shared_future<void> ready_;
};

struct HttpExchange {
    explicit HttpExchange(std::string json) : request(parser, nullptr), response(nullptr), body(std::move(json)) {
        request.set_body(body);
    }
    cinatra::http_parser parser;
    coro_http::coro_http_request request;
    coro_http::coro_http_response response;
    std::string body;
};

struct Reply {
    coro_http::status_type status;
    std::string body;
    std::thread::id thread;
};

class IoLoop {
public:
    IoLoop() : executor_(io_.get_executor()), work_(asio::make_work_guard(io_)), thread_([this] { io_.run(); }) {}
    ~IoLoop() {
        work_.reset();
        thread_.join();
    }

    std::future<Reply> Start(CoroHttpService::HandlerType handler, std::string body) {
        auto exchange = std::make_shared<HttpExchange>(std::move(body));
        auto done = std::make_shared<std::promise<Reply>>();
        auto future = done->get_future();
        // The registered handler owns its coroutine-lambda capture state until
        // completion, just as the router does in the actual HTTP server.
        auto owner = std::make_shared<CoroHttpService::HandlerType>(std::move(handler));
        (*owner)(exchange->request, exchange->response)
            .via(&executor_)
            .start([exchange, done, owner](async_simple::Try<void> result) {
                if (result.hasError()) {
                    done->set_exception(result.getException());
                } else {
                    done->set_value({exchange->response.status(),
                                     std::string(exchange->response.content()),
                                     std::this_thread::get_id()});
                }
            });
        return future;
    }

    void Post(std::function<void()> callback) { asio::post(io_, std::move(callback)); }
    std::shared_ptr<Gate> Pause() {
        auto paused = std::make_shared<Gate>();
        auto resume = std::make_shared<Gate>();
        Post([paused, resume] {
            paused->Open();
            resume->Wait();
        });
        paused->Wait();
        return resume;
    }
    std::thread::id thread_id() const { return thread_.get_id(); }

private:
    asio::io_context io_{1};
    coro_io::ExecutorWrapper<> executor_;
    asio::executor_work_guard<asio::io_context::executor_type> work_;
    std::thread thread_;
};

class DispatchService : public CoroHttpService {
public:
    using Work = std::function<CachedJsonResponse(StringMessage *, StringMessage *)>;

    DispatchService(ServiceRequestExecutor &executor, Work work) : executor_(executor), work_(std::move(work)) {}
    void Init() override {}
    void RegisterHandler() override {}

    HandlerType Handler(bool arena = false) {
        return arena ? GetArenaHandler<DispatchService, StringMessage, StringMessage>(&DispatchService::Call)
                     : GetHandler<DispatchService, StringMessage, StringMessage>(&DispatchService::Call);
    }
    HandlerType SynchronousHandler() {
        return GetHandler<DispatchService, StringMessage, StringMessage>(&DispatchService::SynchronousCall);
    }
    HandlerType BorrowingHandler(std::function<void(StringMessage *, StringMessage *, AsyncDone)> run, bool arena) {
        auto call = [run = std::move(run)](DispatchService *self,
                                           coro_http::coro_http_connection *,
                                           StringMessage *req,
                                           StringMessage *res) {
            return DispatchAsyncHttpRequest(
                self->executor_, [run, req, res](AsyncDone done) { run(req, res, std::move(done)); }, nullptr, nullptr);
        };
        return arena ? GetArenaHandler<DispatchService, StringMessage, StringMessage>(call)
                     : GetHandler<DispatchService, StringMessage, StringMessage>(call);
    }
    HandlerType AsyncHandler(AsyncDispatchFn run, Admission admission = Admission::kRegular) {
        return GetHandler<DispatchService, StringMessage, StringMessage>(
            [run = std::move(run), admission](
                DispatchService *self, coro_http::coro_http_connection *, StringMessage *, StringMessage *response) {
                return DispatchAsyncHttpRequest(
                    self->executor_,
                    run,
                    [response](SubmitResult, const char *message) { response->set_value(message); },
                    "test",
                    nullptr,
                    admission);
            });
    }

    async_simple::coro::Lazy<HttpDispatchResult>
    Call(coro_http::coro_http_connection *, StringMessage *request, StringMessage *response) {
        return DispatchHttpRequest(
            executor_,
            [work = work_, request, response] { return work(request, response); },
            [response](ServiceRequestExecutor::SubmitResult, const char *message) { response->set_value(message); });
    }
    void SynchronousCall(coro_http::coro_http_connection *, StringMessage *request, StringMessage *response) {
        response->set_value(request->value());
    }

private:
    ServiceRequestExecutor &executor_;
    Work work_;
};

TEST(CoroHttpDispatchTest, MergeIsAtomicAndListenerServesAllMethodsOnTheSamePath) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    DispatchService listener(*executor, {});
    DispatchService routes(*executor, {});
    auto echo = [](coro_http::coro_http_request &req,
                   coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
        res.set_status_and_content(Status::ok, std::string(req.get_method()));
        co_return;
    };
    auto put = CoroHttpService::MakeRawAsyncHandler(
        executor,
        [](coro_http::coro_http_request &req) {
            std::string value = std::string(req.get_method()) + ":" + std::string(req.get_query_value("id")) + ":" +
                                std::string(req.get_header_value("X-Input")) + ":" + std::string(req.get_body());
            auto prepare_thread = std::this_thread::get_id();
            return Prepared{std::nullopt, [value = std::move(value), prepare_thread](RawDone done) {
                                EXPECT_NE(std::this_thread::get_id(), prepare_thread);
                                done({Status::created, "text/plain", {{"X-Result", "stored"}}, value});
                            }};
        },
        nullptr);
    routes.RegisterGetHandler("/item", echo);
    routes.RegisterPostHandler("/item", echo);
    routes.RegisterDeleteHandler("/item", echo);
    routes.RegisterPutHandler("/item", put);
    ASSERT_TRUE(listener.MergeFrom(routes));

    // A conflict in the last method must not insert any of the other routes.
    DispatchService conflict(*executor, {});
    conflict.RegisterGetHandler("/other", echo);
    conflict.RegisterPostHandler("/other", echo);
    conflict.RegisterDeleteHandler("/other", echo);
    conflict.RegisterPutHandler("/item", echo);
    EXPECT_FALSE(listener.MergeFrom(conflict));
    DispatchService other(*executor, {});
    other.RegisterGetHandler("/other", echo);
    other.RegisterPostHandler("/other", echo);
    other.RegisterDeleteHandler("/other", echo);
    ASSERT_TRUE(listener.MergeFrom(other));
    for (auto register_route : {&CoroHttpService::RegisterGetHandler,
                                &CoroHttpService::RegisterPostHandler,
                                &CoroHttpService::RegisterDeleteHandler,
                                &CoroHttpService::RegisterPutHandler}) {
        DispatchService duplicate(*executor, {});
        (duplicate.*register_route)("/item", echo);
        EXPECT_FALSE(listener.MergeFrom(duplicate));
    }

    ASSERT_TRUE(listener.StartListening(0, 1));
    const auto url = "http://127.0.0.1:" + std::to_string(listener.ListeningPort()) + "/item";
    {
        coro_http::coro_http_client client;
        constexpr auto none = coro_http::req_content_type::none;
        EXPECT_EQ(client.get(url).resp_body, "GET");
        EXPECT_EQ(client.post(url, "", none).resp_body, "POST");
        const auto deleted = async_simple::coro::syncAwait(client.async_delete(url, "", none));
        EXPECT_EQ(deleted.status, 200);
        EXPECT_EQ(deleted.resp_body, "DELETE");
        const auto created =
            async_simple::coro::syncAwait(client.async_put(url + "?id=7", "data", none, {{"X-Input", "value"}}));
        EXPECT_FALSE(created.net_err) << created.net_err.message();
        EXPECT_EQ(created.status, 201);
        EXPECT_EQ(created.resp_body, "PUT:7:value:data");
        auto header = [&](std::string_view name) -> std::string_view {
            for (const auto &field : created.resp_headers) {
                if (field.name == name) {
                    return field.value;
                }
            }
            return {};
        };
        EXPECT_EQ(header("Content-Type"), "text/plain");
        EXPECT_EQ(header("X-Result"), "stored");
    }
    executor->CloseAdmission();
    executor->Drain();
    listener.Stop();
    listener.WaitForExit();
}

TEST(CoroHttpDispatchTest, InvalidStaticPathsRejectEntireMergeAndListenerStartup) {
    ServiceRequestExecutor executor;
    for (const auto *path : {"", "/jobs/:id/status", "/jobs/{id}", "/jobs/(.*)"}) {
        SCOPED_TRACE(path);
        DispatchService listener(executor, {});
        DispatchService routes(executor, {});
        routes.RegisterGetHandler("/jobs", routes.SynchronousHandler());
        routes.RegisterPutHandler(path, routes.SynchronousHandler());
        EXPECT_FALSE(listener.MergeFrom(routes));
        EXPECT_FALSE(routes.StartListening(0, 1));
        EXPECT_EQ(0, routes.ListeningPort());

        DispatchService valid(executor, {});
        valid.RegisterGetHandler("/jobs", valid.SynchronousHandler());
        EXPECT_TRUE(listener.MergeFrom(valid));
    }
}

void CheckAsyncDrainUntilIoResumes(bool drop_callbacks) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    IoLoop io;
    DispatchService service(*executor, {});
    std::promise<AsyncDone> json_callback;
    std::promise<RawDone> raw_callback;
    auto json_ready = json_callback.get_future();
    auto raw_ready = raw_callback.get_future();
    auto json =
        io.Start(service.AsyncHandler([&](AsyncDone done) { json_callback.set_value(std::move(done)); }), R"("input")");
    ASSERT_EQ(json_ready.wait_for(5s), std::future_status::ready);
    auto finish_json = json_ready.get();
    auto raw_handler = CoroHttpService::MakeRawAsyncHandler(
        executor,
        [&](auto &) {
            EXPECT_EQ(io.thread_id(), std::this_thread::get_id());
            return Prepared{std::nullopt, [&](RawDone done) { raw_callback.set_value(std::move(done)); }};
        },
        nullptr);
    auto raw = io.Start(raw_handler, "");
    // The same worker must start the second request before the first callback fires.
    ASSERT_EQ(raw_ready.wait_for(5s), std::future_status::ready);
    auto finish_raw = raw_ready.get();
    auto resume = io.Pause();
    executor->CloseAdmission();
    executor->Join();
    EXPECT_EQ(executor->GetSnapshot().completion_tokens, 2u);
    auto drain = std::async(std::launch::async, [&] { executor->Drain(); });
    if (drop_callbacks) {
        finish_json = nullptr;
        finish_raw = nullptr;
    } else {
        finish_json(R"("first")", false);
        finish_json(std::nullopt, true);
        finish_raw({Status::conflict, "text/plain", {}, "conflict"});
        finish_raw({});
    }
    EXPECT_EQ(executor->GetSnapshot().completion_tokens, 2u);
    EXPECT_EQ(drain.wait_for(50ms), std::future_status::timeout);
    resume->Open();
    ASSERT_EQ(json.wait_for(5s), std::future_status::ready);
    ASSERT_EQ(raw.wait_for(5s), std::future_status::ready);
    auto json_reply = json.get();
    auto raw_reply = raw.get();
    EXPECT_EQ(json_reply.status, drop_callbacks ? Status::internal_server_error : Status::ok);
    EXPECT_EQ(json_reply.body, drop_callbacks ? "{}" : R"("first")");
    EXPECT_EQ(json_reply.thread, io.thread_id());
    EXPECT_EQ(raw_reply.status, drop_callbacks ? Status::internal_server_error : Status::conflict);
    EXPECT_EQ(raw_reply.body, drop_callbacks ? "{}" : "conflict");
    EXPECT_EQ(raw_reply.thread, io.thread_id());
    // Keeping the spent callbacks alive must not retain either token.
    EXPECT_EQ(drain.wait_for(5s), std::future_status::ready);
    finish_json = nullptr;
    finish_raw = nullptr;
}

TEST(CoroHttpDispatchTest, AsyncCallbacksReleaseWorkerAndKeepDrainPendingUntilIoResumes) {
    CheckAsyncDrainUntilIoResumes(/*drop_callbacks=*/false);
}

TEST(CoroHttpDispatchTest, DroppedJsonAndRawCallbacksReturn500AndKeepDrainPendingUntilIoResumes) {
    CheckAsyncDrainUntilIoResumes(/*drop_callbacks=*/true);
}

TEST(CoroHttpDispatchTest, RawDrainWaitsForSlowSocketWrite) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    DispatchService service(*executor, {});
    std::promise<RawDone> callback;
    auto ready = callback.get_future();
    auto prepare = [&](coro_http::coro_http_request &req) {
        req.get_conn()->tcp_socket().set_option(asio::socket_base::send_buffer_size(4096));
        return Prepared{std::nullopt, [&](RawDone done) { callback.set_value(std::move(done)); }};
    };
    service.RegisterGetHandler("/large", CoroHttpService::MakeRawAsyncHandler(executor, prepare, nullptr));
    ASSERT_TRUE(service.StartListening(0, 1));

    asio::io_context io;
    asio::ip::tcp::socket socket(io, asio::ip::tcp::v4());
    socket.set_option(asio::socket_base::receive_buffer_size(16384));
    socket.connect({asio::ip::address_v4::loopback(), service.ListeningPort()});
    const std::string request = "GET /large HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    asio::write(socket, asio::buffer(request));
    ASSERT_EQ(ready.wait_for(5s), std::future_status::ready);
    executor->CloseAdmission();
    executor->Join();
    const std::string body(1024 * 1024, 'x');
    ready.get()({Status::created, "text/plain", {}, body});
    auto drain = std::async(std::launch::async, [&] { executor->Drain(); });

    // The response is larger than both TCP buffers. Once the first bytes
    // arrive the IO continuation has run, but the write cannot be complete.
    std::string response;
    asio::read(socket, asio::dynamic_buffer(response), asio::transfer_exactly(1));
    EXPECT_EQ(drain.wait_for(100ms), std::future_status::timeout);
    std::error_code error;
    asio::read(socket, asio::dynamic_buffer(response), error);
    EXPECT_EQ(error, asio::error::eof);
    EXPECT_TRUE(response.starts_with("HTTP/1.1 201"));
    EXPECT_TRUE(response.ends_with(body));
    EXPECT_EQ(drain.wait_for(5s), std::future_status::ready);
    service.Stop();
    service.WaitForExit();
}

TEST(CoroHttpDispatchTest, AsyncWorkerExceptionCompletesOnceEvenIfCallbackEscapes) {
    ServiceRequestExecutor executor;
    ASSERT_TRUE(executor.Init(1));
    IoLoop io;
    DispatchService service(executor, {});
    auto throw_before = service.AsyncHandler([](AsyncDone) { throw std::runtime_error("before handoff"); });
    auto failed = io.Start(throw_before, R"("input")");
    ASSERT_EQ(failed.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(failed.get().status, Status::internal_server_error);
    auto throw_after = service.AsyncHandler([](AsyncDone done) {
        done("success", false);
        throw std::runtime_error("after completion");
    });
    auto completed = io.Start(throw_after, R"("input")");
    ASSERT_EQ(completed.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(completed.get().body, "success");

    std::promise<AsyncDone> handoff;
    auto late = handoff.get_future();
    auto throw_after_handoff = service.AsyncHandler([&](AsyncDone done) {
        handoff.set_value(std::move(done));
        throw std::runtime_error("after handoff");
    });
    auto escaped = io.Start(throw_after_handoff, R"("input")");
    ASSERT_EQ(late.wait_for(5s), std::future_status::ready);
    auto dropped = late.get();
    executor.Join();
    EXPECT_EQ(escaped.wait_for(50ms), std::future_status::timeout);
    dropped = nullptr;
    ASSERT_EQ(escaped.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(escaped.get().status, Status::internal_server_error);
    executor.Drain();
}

TEST(CoroHttpDispatchTest, ThrowAfterHandoffKeepsBorrowedMessagesAliveUntilCallback) {
    for (bool arena : {false, true}) {
        ServiceRequestExecutor executor;
        ASSERT_TRUE(executor.Init(1));
        IoLoop io;
        DispatchService service(executor, {});
        std::promise<std::function<void()>> handoff;
        auto late = handoff.get_future();
        auto handler = service.BorrowingHandler(
            [&](StringMessage *req, StringMessage *res, AsyncDone done) {
                handoff.set_value([req, res, done = std::move(done)] {
                    res->set_value("echo:" + req->value());
                    done(std::nullopt, false);
                });
                throw std::runtime_error("after handoff");
            },
            arena);
        auto reply = io.Start(handler, R"("input")");
        ASSERT_EQ(late.wait_for(5s), std::future_status::ready);
        executor.Join(); // The throwing worker has unwound and released its own callback.
        ASSERT_EQ(reply.wait_for(50ms), std::future_status::timeout);
        auto drain = std::async(std::launch::async, [&] { executor.Drain(); });
        EXPECT_EQ(drain.wait_for(50ms), std::future_status::timeout);
        std::async(std::launch::async, late.get()).get();
        ASSERT_EQ(reply.wait_for(5s), std::future_status::ready);
        EXPECT_EQ(reply.get().body, R"("echo:input")");
        EXPECT_EQ(drain.wait_for(5s), std::future_status::ready);
    }
}

TEST(CoroHttpDispatchTest, NullDispatchArgumentsAreSafe) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    IoLoop io;
    auto prepare = [](auto &) {
        return Prepared{std::nullopt, [](RawDone done) { done({Status::ok, "", {}, "ok"}); }};
    };
    auto missing_executor = CoroHttpService::MakeRawAsyncHandler(nullptr, prepare, nullptr);
    auto missing_prepare = CoroHttpService::MakeRawAsyncHandler(executor, nullptr, nullptr);
    EXPECT_EQ(io.Start(missing_executor, "").get().status, Status::internal_server_error);
    EXPECT_EQ(io.Start(missing_prepare, "").get().status, Status::internal_server_error);
    auto unnamed = CoroHttpService::MakeRawAsyncHandler(executor, prepare, nullptr, nullptr);
    EXPECT_EQ(io.Start(unnamed, "").get().body, "ok");
    executor->CloseAdmission();
    auto rejected = CoroHttpService::DispatchAsyncHttpRequest(
        *executor, [](AsyncDone) { ADD_FAILURE() << "unexpected work"; }, nullptr, nullptr);
    auto result = async_simple::coro::syncAwait(std::move(rejected));
    EXPECT_TRUE(result.failed);
    EXPECT_FALSE(result.completion);

    DispatchService service(*executor, {});
    for (bool arena : {false, true}) {
        auto handler =
            service.BorrowingHandler([](auto *, auto *, AsyncDone) { ADD_FAILURE() << "unexpected work"; }, arena);
        const auto reply = io.Start(handler, R"("input")").get();
        EXPECT_EQ(Status::internal_server_error, reply.status);
        EXPECT_EQ("{}", reply.body);
    }
}

TEST(CoroHttpDispatchTest, RawResponseOmitsEmptyAndDuplicateContentType) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    DispatchService service(*executor, {});
    auto prepare = [](auto &req) {
        RawReply reply;
        if (req.get_body().empty()) {
            reply.content_type.clear();
        } else {
            reply.headers.emplace_back("cOnTeNt-TyPe", "text/plain");
        }
        return Prepared{std::move(reply), {}};
    };
    service.RegisterPostHandler("/headers", CoroHttpService::MakeRawAsyncHandler(executor, prepare, nullptr));
    ASSERT_TRUE(service.StartListening(0, 1));
    const auto url = "http://127.0.0.1:" + std::to_string(service.ListeningPort()) + "/headers";
    coro_http::coro_http_client client;
    for (bool custom : {false, true}) {
        auto reply = client.post(url, custom ? "custom" : "", coro_http::req_content_type::none);
        EXPECT_EQ(reply.status, 200);
        int count = 0;
        for (const auto &field : reply.resp_headers) {
            if (field.name == "Content-Type" || field.name == "cOnTeNt-TyPe") {
                ++count;
                EXPECT_EQ(field.value, "text/plain");
            }
        }
        EXPECT_EQ(count, custom ? 1 : 0);
    }
    service.Stop();
    service.WaitForExit();
}

TEST(CoroHttpDispatchTest, AsyncQueueFullAndDiscardKeepBothTokensUntilIoResumes) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1, 1));
    IoLoop io;
    DispatchService service(*executor, {});
    auto entered = std::make_shared<Gate>();
    auto release = std::make_shared<Gate>();
    ASSERT_EQ(executor->TrySubmit({[entered, release](auto) {
                                       entered->Open();
                                       release->Wait();
                                   },
                                   [](auto) {}}),
              SubmitResult::kAccepted);
    entered->Wait();
    auto json_handler = service.AsyncHandler([](AsyncDone) { ADD_FAILURE() << "unexpected JSON work"; });
    auto queued = io.Start(json_handler, R"("queued")");
    auto full = io.Start(json_handler, R"("full")");
    ASSERT_EQ(full.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(full.get().body, R"("service request queue is full")");

    auto never_prepare = CoroHttpService::MakeRawAsyncHandler(
        executor,
        [](auto &) {
            ADD_FAILURE() << "unavailable requests must not be parsed";
            return Prepared{};
        },
        nullptr);
    auto busy = io.Start(never_prepare, "").get();
    EXPECT_EQ(busy.status, Status::service_unavailable);
    EXPECT_EQ(busy.body, R"({"error":"service busy/stopping"})");

    // Finalizers have a reserved slot at both admission checks.
    auto finalizer = CoroHttpService::MakeRawAsyncHandler(
        executor,
        [](auto &) { return Prepared{std::nullopt, [](RawDone) { ADD_FAILURE() << "unexpected raw work"; }}; },
        [](SubmitResult reason, const char *message) {
            EXPECT_EQ(reason, SubmitResult::kClosed);
            return RawReply{Status::service_unavailable, "text/plain", {}, message};
        },
        "finalizer",
        Admission::kFinalizer);
    auto raw = io.Start(finalizer, "");
    auto resume = io.Pause();
    EXPECT_EQ(executor->GetSnapshot().queued, 2u);
    executor->CloseAdmission();
    release->Open();
    executor->Join();
    EXPECT_EQ(executor->GetSnapshot().discarded, 2u);
    EXPECT_EQ(executor->GetSnapshot().completion_tokens, 2u);
    resume->Open();
    EXPECT_EQ(queued.get().body, R"("service is stopping")");
    auto discarded = raw.get();
    EXPECT_EQ(discarded.thread, io.thread_id());
    EXPECT_EQ(discarded.status, Status::service_unavailable);
    EXPECT_EQ(discarded.body, "service is stopping");
    EXPECT_EQ(io.Start(never_prepare, "").get().status, Status::service_unavailable);
    EXPECT_EQ(io.Start(json_handler, R"("closed")").get().body, R"("service is stopping")");
    executor->Drain();
}

TEST(CoroHttpDispatchTest, RawValidationAndExceptionsReturnWithoutLeakingTokens) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    IoLoop io;
    auto handler = CoroHttpService::MakeRawAsyncHandler(
        executor,
        [&](coro_http::coro_http_request &req) -> Prepared {
            EXPECT_EQ(io.thread_id(), std::this_thread::get_id());
            if (req.get_body() == "invalid") {
                return {RawReply{Status::bad_request, "text/plain", {}, "bad input"}, {}};
            }
            if (req.get_body() == "throw") {
                throw std::runtime_error("prepare failed");
            }
            if (req.get_body() == "worker") {
                return {std::nullopt, [](RawDone) { throw std::runtime_error("worker failed"); }};
            }
            return {};
        },
        nullptr);
    auto invalid = io.Start(handler, "invalid").get();
    EXPECT_EQ(invalid.status, Status::bad_request);
    EXPECT_EQ(invalid.body, "bad input");
    EXPECT_EQ(io.Start(handler, "throw").get().status, Status::internal_server_error);
    EXPECT_EQ(io.Start(handler, "").get().status, Status::internal_server_error);
    EXPECT_EQ(executor->GetSnapshot().queue_wait.count, 0u);
    EXPECT_EQ(io.Start(handler, "worker").get().status, Status::internal_server_error);
    executor->CloseAdmission();
    executor->Drain();
    EXPECT_EQ(executor->GetSnapshot().queue_wait.count, 1u);
}

TEST(CoroHttpDispatchTest, RawSubmissionRechecksAdmissionAfterPreparation) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    IoLoop io;
    auto handler = CoroHttpService::MakeRawAsyncHandler(
        executor,
        [&](auto &) {
            executor->CloseAdmission();
            return Prepared{std::nullopt, [](RawDone) { ADD_FAILURE() << "unexpected work"; }};
        },
        [](SubmitResult reason, const char *message) {
            EXPECT_EQ(reason, SubmitResult::kClosed);
            return RawReply{Status::unauthorized, "text/plain", {}, message};
        });
    auto rejected = io.Start(handler, "").get();
    EXPECT_EQ(rejected.status, Status::unauthorized);
    EXPECT_EQ(rejected.body, "service is stopping");
    EXPECT_EQ(executor->GetSnapshot().completion_tokens, 0u);
}

TEST(CoroHttpDispatchTest, SlowBusinessAllowsAnotherHandlerOnSameIoAndReturnsToIo) {
    ServiceRequestExecutor executor;
    ASSERT_TRUE(executor.Init(2));
    IoLoop io;
    auto gate = std::make_shared<Gate>();
    std::promise<std::thread::id> started;
    DispatchService service(executor, [&](StringMessage *request, StringMessage *response) {
        if (request->value() == "slow") {
            started.set_value(std::this_thread::get_id());
            gate->Wait();
        }
        response->set_value(request->value());
        return CoroHttpService::CachedJsonResponse{};
    });
    auto started_future = started.get_future();
    auto slow = io.Start(service.Handler(), R"("slow")");
    ASSERT_EQ(started_future.wait_for(5s), std::future_status::ready);
    EXPECT_NE(started_future.get(), io.thread_id());
    auto fast = io.Start(service.Handler(), R"("fast")");
    ASSERT_EQ(fast.wait_for(5s), std::future_status::ready);
    auto fast_reply = fast.get();
    EXPECT_EQ(fast_reply.body, R"("fast")");
    EXPECT_EQ(fast_reply.thread, io.thread_id());
    EXPECT_EQ(slow.wait_for(0ms), std::future_status::timeout);
    gate->Open();
    ASSERT_EQ(slow.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(slow.get().thread, io.thread_id());
    executor.CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
    executor.Drain();
}

TEST(CoroHttpDispatchTest, ArenaAndCachedJsonSurviveDispatch) {
    ServiceRequestExecutor executor;
    ASSERT_TRUE(executor.Init(1));
    IoLoop io;
    DispatchService service(executor, [](StringMessage *request, StringMessage *response) {
        EXPECT_NE(request->GetArena(), nullptr);
        EXPECT_EQ(request->GetArena(), response->GetArena());
        EXPECT_EQ(request->value(), "arena");
        response->set_value("unused fallback");
        return CoroHttpService::CachedJsonResponse{R"("cached")"};
    });
    auto future = io.Start(service.Handler(true), R"("arena")");
    ASSERT_EQ(future.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(future.get().body, R"("cached")");
    executor.CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
    executor.Drain();
}

TEST(CoroHttpDispatchTest, DrainWaitsForIoContinuationIncludingWorkerException) {
    for (bool fail : {false, true}) {
        ServiceRequestExecutor executor;
        ASSERT_TRUE(executor.Init(1));
        IoLoop io;
        auto business_gate = std::make_shared<Gate>();
        auto io_gate = std::make_shared<Gate>();
        std::promise<void> entered;
        DispatchService service(executor, [&](StringMessage *, StringMessage *response) {
            entered.set_value();
            business_gate->Wait();
            if (fail) {
                throw std::runtime_error("business failed");
            }
            response->set_value("done");
            return CoroHttpService::CachedJsonResponse{};
        });
        auto entered_future = entered.get_future();
        auto response = io.Start(service.Handler(), R"("request")");
        ASSERT_EQ(entered_future.wait_for(5s), std::future_status::ready);
        std::promise<void> io_blocked;
        auto io_blocked_future = io_blocked.get_future();
        io.Post([&io_blocked, io_gate] {
            io_blocked.set_value();
            io_gate->Wait();
        });
        ASSERT_EQ(io_blocked_future.wait_for(5s), std::future_status::ready);
        std::promise<void> worker_finished;
        auto worker_finished_future = worker_finished.get_future();
        ServiceRequestExecutor::Request marker;
        marker.run = [&worker_finished](ServiceRequestExecutor::CompletionToken) { worker_finished.set_value(); };
        marker.on_discard = [](ServiceRequestExecutor::CompletionToken) {};
        ASSERT_EQ(executor.TrySubmit(std::move(marker)), ServiceRequestExecutor::SubmitResult::kAccepted);
        business_gate->Open();
        ASSERT_EQ(worker_finished_future.wait_for(5s), std::future_status::ready);
        executor.CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
        auto drain = std::async(std::launch::async, [&] { executor.Drain(); });
        EXPECT_EQ(drain.wait_for(50ms), std::future_status::timeout);
        io_gate->Open();
        ASSERT_EQ(response.wait_for(5s), std::future_status::ready);
        if (fail) {
            EXPECT_EQ(response.get().status, coro_http::status_type::internal_server_error);
        } else {
            EXPECT_EQ(response.get().thread, io.thread_id());
        }
        EXPECT_EQ(drain.wait_for(5s), std::future_status::ready);
    }
}

TEST(CoroHttpDispatchTest, FullDiscardAndClosedCompleteWithoutExecutingBusiness) {
    ServiceRequestExecutor executor;
    ASSERT_TRUE(executor.Init(1, 1));
    IoLoop io;
    auto gate = std::make_shared<Gate>();
    std::promise<void> entered;
    auto entered_future = entered.get_future();
    ServiceRequestExecutor::Request blocker;
    blocker.run = [&entered, gate](ServiceRequestExecutor::CompletionToken) {
        entered.set_value();
        gate->Wait();
    };
    blocker.on_discard = [](ServiceRequestExecutor::CompletionToken) {};
    ASSERT_EQ(executor.TrySubmit(std::move(blocker)), ServiceRequestExecutor::SubmitResult::kAccepted);
    ASSERT_EQ(entered_future.wait_for(5s), std::future_status::ready);
    DispatchService service(executor, [](StringMessage *, StringMessage *) {
        ADD_FAILURE() << "rejected or discarded task must not execute";
        return CoroHttpService::CachedJsonResponse{};
    });
    auto pending = io.Start(service.Handler(), R"("pending")");
    // A later operation on this single IO thread runs after the first handler
    // has submitted and suspended, so the one waiting queue slot is occupied.
    std::promise<void> submitted;
    auto submitted_future = submitted.get_future();
    io.Post([&submitted] { submitted.set_value(); });
    ASSERT_EQ(submitted_future.wait_for(5s), std::future_status::ready);
    auto full = io.Start(service.Handler(), R"("full")");
    ASSERT_EQ(full.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(full.get().body, R"("service request queue is full")");
    executor.CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDiscardPending);
    ASSERT_EQ(pending.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(pending.get().body, R"("service is stopping")");
    auto closed = io.Start(service.Handler(), R"("closed")");
    ASSERT_EQ(closed.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(closed.get().body, R"("service is stopping")");
    gate->Open();
    executor.Drain();
}

class MetaDispatchService : public MetaServiceHttp {
public:
    using MetaServiceHttp::MetaServiceHttp;
    using MetaServiceHttp::LimitReportEventBodyBytes;
    HandlerType MissingInstanceHandler(bool arena = false) {
        if (arena) {
            return GetArenaHandler<MetaServiceHttp,
                                   proto::meta::GetCacheMetaRequest,
                                   proto::meta::GetCacheMetaResponse>(&MetaServiceHttp::GetCacheMeta);
        }
        return GetHandler<MetaServiceHttp, proto::meta::GetCacheMetaRequest, proto::meta::GetCacheMetaResponse>(
            &MetaServiceHttp::GetCacheMeta);
    }
    HandlerType DiscoveryHandler() {
        return GetHandler<MetaServiceHttp, proto::meta::GetClusterInfoRequest, proto::meta::GetClusterInfoResponse>(
            &MetaServiceHttp::GetClusterInfo);
    }
};

TEST(CoroHttpDispatchTest, ReplicaRejectsBeforeRegistryBindingAndDiscoveryRemainsAvailable) {
    for (const bool early_guard : {false, true}) {
        auto executor = std::make_shared<ServiceRequestExecutor>();
        ASSERT_TRUE(executor->Init(1));
        auto metrics = std::make_shared<MetricsRegistry>();
        auto registry = std::make_shared<RegistryManager>("", metrics);
        auto cache = std::make_shared<CacheManager>(metrics, registry);
        auto backend = std::make_shared<CoordinationMemoryBackend>();
        ASSERT_EQ(EC_OK, backend->Init(StandardUri("memory://")));
        auto elector = std::make_shared<LeaderElector>(backend, "lock", "standby", 10000, 100);
        auto impl = std::make_shared<MetaServiceImpl>(cache, nullptr, elector, MetaServiceImpl::AccessLogOptions{});
        impl->DisableLeaderOnlyRequests();
        auto budget = std::make_shared<ReportEventBodyBudget>(64 * 1024 * 1024);
        MetaDispatchService service(metrics, impl, registry, executor, nullptr, budget, nullptr);
        service.SetLeaderGuardBeforeRegistryBinding(early_guard);
        service.Init();
        IoLoop io;
        auto pending = io.Start(service.MissingInstanceHandler(), R"({"instance_id":"missing"})");
        ASSERT_EQ(std::future_status::ready, pending.wait_for(5s));
        proto::meta::GetCacheMetaResponse response;
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(pending.get().body, &response));
        EXPECT_EQ(early_guard ? proto::meta::SERVER_NOT_LEADER : proto::meta::INSTANCE_NOT_EXIST,
                  response.header().status().code());
        auto discovery = io.Start(service.DiscoveryHandler(), R"({"trace_id":"replica-discovery"})");
        ASSERT_EQ(std::future_status::ready, discovery.wait_for(5s));
        proto::meta::GetClusterInfoResponse cluster;
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(discovery.get().body, &cluster));
        EXPECT_EQ(proto::meta::OK, cluster.header().status().code());
        EXPECT_EQ("standby", cluster.self_node_id());
        executor->CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
        executor->Drain();
    }
}

TEST(CoroHttpDispatchTest, ShutdownHandlesAcceptedSocketWritesAndDisconnects) {
    using ShutdownMode = ServiceRequestExecutor::ShutdownMode;
    struct NotifyArenaRelease {
        std::promise<void> &released;
        ~NotifyArenaRelease() { released.set_value(); }
    };
    const struct {
        ShutdownMode mode;
        bool disconnect;
    } cases[] = {
        {ShutdownMode::kDrain, false},
        {ShutdownMode::kDiscardPending, false},
        {ShutdownMode::kDiscardPending, true},
    };
    const std::string large_response(4 * 1024 * 1024, 'x');
    for (const auto &[mode, disconnect] : cases) {
        SCOPED_TRACE(disconnect ? "client disconnects" : mode == ShutdownMode::kDrain ? "drain" : "discard");
        std::promise<void> arena_released;
        auto released = arena_released.get_future();
        ServiceRequestExecutor executor;
        ASSERT_TRUE(executor.Init(1));
        auto gate = std::make_shared<Gate>();
        std::promise<void> active;
        auto entered = active.get_future();
        DispatchService service(executor, [&](StringMessage *request, StringMessage *response) {
            if (request->value() == "active") {
                if (auto *arena = request->GetArena()) {
                    arena->Own(new NotifyArenaRelease{arena_released});
                }
                active.set_value();
                gate->Wait();
                response->set_value(large_response);
            } else {
                response->set_value(request->value());
            }
            return CoroHttpService::CachedJsonResponse{};
        });
        coro_http::coro_http_server transport(1, 0, "127.0.0.1", false);
        transport.set_http_handler<coro_http::POST>(
            "/test",
            [handler = service.Handler(mode == ShutdownMode::kDrain)](
                coro_http::coro_http_request &req,
                coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                std::error_code error;
                req.get_conn()->tcp_socket().set_option(asio::socket_base::send_buffer_size(4096), error);
                EXPECT_FALSE(error);
                co_await handler(req, res);
            });
        auto stopped = transport.async_start();
        ASSERT_NE(0u, transport.port());
        asio::io_context io;
        const asio::ip::tcp::endpoint endpoint(asio::ip::address_v4::loopback(), transport.port());
        auto send = [&](std::string body) {
            asio::ip::tcp::socket socket(io);
            socket.connect(endpoint);
            const std::string request = "POST /test HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                                        "Content-Type: application/json\r\nContent-Length: " +
                                        std::to_string(body.size()) + "\r\n\r\n" + body;
            asio::write(socket, asio::buffer(request));
            return socket;
        };
        auto receive = [](asio::ip::tcp::socket &socket) {
            std::string response;
            std::error_code error;
            asio::read(socket, asio::dynamic_buffer(response), error);
            EXPECT_EQ(asio::error::eof, error);
            EXPECT_TRUE(response.starts_with("HTTP/1.1 200"));
            return response;
        };
        auto running = send(R"("active")");
        EXPECT_EQ(std::future_status::ready, entered.wait_for(5s));
        auto pending = send(R"("pending")");
        const auto limit = std::chrono::steady_clock::now() + 5s;
        while (executor.GetSnapshot().queued != 1 && std::chrono::steady_clock::now() < limit) {
            std::this_thread::sleep_for(1ms);
        }
        EXPECT_EQ(1u, executor.GetSnapshot().queued);
        executor.CloseAdmission(mode);
        auto shutdown = std::async(std::launch::async, [&] {
            executor.Drain();
            transport.stop();
        });
        if (disconnect) {
            // The peer gives up before the response is written.
            running.set_option(asio::socket_base::linger(true, 0));
            running.close();
        }
        gate->Open();
        if (!disconnect) {
            // This response cannot fit into the TCP buffers until the client reads.
            if (mode == ShutdownMode::kDrain) {
                EXPECT_EQ(std::future_status::ready, released.wait_for(5s));
            }
            EXPECT_EQ(std::future_status::timeout, shutdown.wait_for(100ms));
            EXPECT_TRUE(receive(running).ends_with('"' + large_response + '"'));
        }
        EXPECT_TRUE(
            receive(pending).ends_with(mode == ShutdownMode::kDrain ? R"("pending")" : R"("service is stopping")"));
        EXPECT_EQ(std::future_status::ready, shutdown.wait_for(5s));
        shutdown.get();
        EXPECT_EQ(0u, executor.GetSnapshot().completion_tokens);
        stopped.wait();
    }
}

TEST(CoroHttpDispatchTest, ReportEventBudgetRejectsBeforeQueueAndReleasesAfterReply) {
    constexpr size_t kBudgetBytes = 8 * 1024 * 1024;
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1, 4));
    auto metrics = std::make_shared<MetricsRegistry>();
    auto budget = std::make_shared<ReportEventBodyBudget>(kBudgetBytes);
    std::atomic<size_t> reported_rejections{0};
    MetaDispatchService service(metrics,
                                nullptr,
                                std::make_shared<RegistryManager>("", metrics),
                                executor,
                                nullptr,
                                budget,
                                [&reported_rejections]() { ++reported_rejections; });
    IoLoop io;
    async_simple::Promise<bool> release;
    std::promise<void> started;
    auto entered = started.get_future();
    auto limited = service.LimitReportEventBodyBytes(
        [&](coro_http::coro_http_request &req, coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
            if (req.get_body().substr(0, 1) == "H") {
                started.set_value();
                co_await release.getFuture();
            }
            res.set_status_and_content(coro_http::status_type::ok, "done");
        });
    std::future<Reply> held = io.Start(limited, std::string(kBudgetBytes, 'H'));
    const auto ready = entered.wait_for(5s);
    EXPECT_EQ(std::future_status::ready, ready);
    if (ready == std::future_status::ready) {
        EXPECT_EQ("done", io.Start(limited, "heartbeat").get().body);
        EXPECT_EQ("done", io.Start(limited, std::string(kBudgetBytes - 1, 'x')).get().body);
        const Reply rejected = io.Start(limited, std::string(kBudgetBytes, 'x')).get();
        EXPECT_NE(std::string::npos, rejected.body.find("SERVICE_BUSY"));
        EXPECT_EQ(0u, executor->GetSnapshot().queued);
        EXPECT_EQ(1u, executor->GetSnapshot().rejected);
        EXPECT_EQ(1u, budget->TakeRejected());
        EXPECT_EQ(1u, reported_rejections.load());
        EXPECT_EQ(kBudgetBytes, budget->InUse());
    }
    release.setValue(true);
    EXPECT_EQ("done", held.get().body);
    EXPECT_EQ("done", io.Start(limited, std::string(kBudgetBytes, 'x')).get().body);
    EXPECT_EQ(0u, budget->InUse());
    executor->CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
    const Reply closed = io.Start(limited, std::string(kBudgetBytes + 1, 'x')).get();
    EXPECT_NE(std::string::npos, closed.body.find("SERVER_NOT_LEADER"));
}

class MetaSubmitRaceService : public MetaDispatchService {
public:
    using MetaDispatchService::MetaDispatchService;
    CachedJsonResponse TryRejectRequest() override { return std::nullopt; }
};

TEST(CoroHttpDispatchTest, OverloadedMetaRejectsBeforeParsingJson) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1, 1));
    auto gate = std::make_shared<Gate>();
    std::promise<void> entered;
    auto ready = entered.get_future();
    executor->TrySubmit({[&entered, gate](ServiceRequestExecutor::CompletionToken) {
                             entered.set_value();
                             gate->Wait();
                         },
                         [](ServiceRequestExecutor::CompletionToken) {}});
    ASSERT_EQ(std::future_status::ready, ready.wait_for(5s));
    auto metrics = std::make_shared<MetricsRegistry>();
    auto budget = std::make_shared<ReportEventBodyBudget>(64 * 1024 * 1024);
    MetaDispatchService service(
        metrics, nullptr, std::make_shared<RegistryManager>("", metrics), executor, nullptr, budget, nullptr);
    service.Init();
    MetaSubmitRaceService race_service(
        metrics, nullptr, std::make_shared<RegistryManager>("", metrics), executor, nullptr, budget, nullptr);
    race_service.Init();
    IoLoop io;
    auto pending = io.Start(service.MissingInstanceHandler(), "{}");
    for (auto *adapter : {&service, static_cast<MetaDispatchService *>(&race_service)}) {
        for (bool arena : {false, true}) {
            const auto reply =
                io.Start(adapter->MissingInstanceHandler(arena), adapter == &service ? "not json" : "{}").get();
            EXPECT_EQ(coro_http::status_type::ok, reply.status);
            EXPECT_NE(std::string::npos, reply.body.find("SERVICE_BUSY"));
        }
    }
    EXPECT_EQ(4u, executor->GetSnapshot().rejected);
    EXPECT_EQ(1u, executor->GetSnapshot().queued);
    executor->CloseAdmission();
    EXPECT_NE(std::string::npos, pending.get().body.find("SERVER_NOT_LEADER"));
    const auto closed = io.Start(service.MissingInstanceHandler(), "not json").get();
    EXPECT_NE(std::string::npos, closed.body.find("SERVER_NOT_LEADER"));
    EXPECT_NE(std::string::npos,
              io.Start(race_service.MissingInstanceHandler(), "{}").get().body.find("SERVER_NOT_LEADER"));
    EXPECT_NE(std::string::npos, closed.body.find("stopping"));
    gate->Open();
    executor->Drain();
}

TEST(CoroHttpDispatchTest, MetaCollectorLookupWaitsOnWorkerWithoutBlockingSingleIoThread) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    auto metrics = std::make_shared<MetricsRegistry>();
    auto lifecycle = std::make_shared<MetricsLifecycle>();
    auto registry = std::make_shared<RegistryManager>("", metrics);
    // The unknown-instance preparation returns before dereferencing impl.
    auto budget = std::make_shared<ReportEventBodyBudget>(64 * 1024 * 1024);
    MetaDispatchService service(metrics, nullptr, registry, executor, lifecycle, budget, nullptr);
    service.Init();
    IoLoop io;
    std::unique_lock<std::shared_mutex> hold_lifecycle(lifecycle->mut_);
    auto request = io.Start(service.MissingInstanceHandler(), R"({"trace_id":"http-cold","instance_id":"missing"})");
    std::promise<void> io_progress;
    auto progress = io_progress.get_future();
    io.Post([&] { io_progress.set_value(); });
    // Always unlock before fatal assertions/destruction, so a regression
    // blocks this check for at most two seconds and cannot hang the test.
    const auto io_status = progress.wait_for(2s);
    const auto request_status = request.wait_for(0ms);
    if (io_status == std::future_status::ready) {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (executor->GetSnapshot().running == 0 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
    }
    const auto snapshot = executor->GetSnapshot();
    hold_lifecycle.unlock();
    EXPECT_EQ(std::future_status::ready, io_status);
    EXPECT_EQ(std::future_status::timeout, request_status);
    EXPECT_EQ(1u, snapshot.running);
    ASSERT_EQ(std::future_status::ready, request.wait_for(5s));
    const auto reply = request.get();
    EXPECT_EQ(coro_http::status_type::ok, reply.status);
    EXPECT_EQ(io.thread_id(), reply.thread);
    EXPECT_NE(std::string::npos, reply.body.find("INSTANCE_NOT_EXIST"));
    executor->CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDrain);
    executor->Drain();
}

TEST(CoroHttpDispatchTest, InvalidJsonAndSynchronousHandlersKeepOriginalBehavior) {
    ServiceRequestExecutor executor;
    ASSERT_TRUE(executor.Init(1));
    IoLoop io;
    DispatchService service(executor, [](StringMessage *, StringMessage *) {
        ADD_FAILURE() << "invalid request must not reach business";
        return CoroHttpService::CachedJsonResponse{};
    });
    auto invalid = io.Start(service.Handler(), "not json");
    ASSERT_EQ(invalid.wait_for(5s), std::future_status::ready);
    auto reply = invalid.get();
    EXPECT_EQ(reply.status, coro_http::status_type::bad_request);
    EXPECT_EQ(reply.body, "{}");
    executor.CloseAdmission(ServiceRequestExecutor::ShutdownMode::kDiscardPending);
    auto synchronous = io.Start(service.SynchronousHandler(), R"("admin still works")");
    ASSERT_EQ(synchronous.wait_for(5s), std::future_status::ready);
    EXPECT_EQ(synchronous.get().body, R"("admin still works")");
    executor.Drain();
}

} // namespace
} // namespace kv_cache_manager
