#include <atomic>
#include <chrono>
#include <csignal>
#include <future>
#include <getopt.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#include "src/master/protocol/protobuf/meta_service.grpc.pb.h"
#include "src/master/service/command_line.h"
#include "src/master/service/grpc_service/async_grpc_dispatcher.h"
#include "src/master/service/http_service/coro_http_service.h"
#include "src/master/service/process_extension.h"
#include "src/master/service/server.h"
#include "src/master/service/service_extension.h"
#include "src/master/service/service_request_executor.h"
#include "src/master/service/test/extension_echo_service.grpc.pb.h"
#include "src/master/service/util/proto_message_json_util.h"
#include "ylt/coro_http/coro_http_client.hpp"

namespace kv_cache_manager {
namespace {

using namespace std::chrono_literals;
using EchoAsyncService = proto::test_ext::ExtensionEchoService::AsyncService;

// Declare after the async future so a fatal assertion unblocks the task before joining it.
struct ScopedGate {
    std::promise<void> gate;
    bool released = false;

    void Release() {
        if (!released) {
            gate.set_value();
            released = true;
        }
    }
    ~ScopedGate() { Release(); }
};

class EchoHttpAdapter final : public CoroHttpService {
public:
    EchoHttpAdapter(std::shared_ptr<ServiceRequestExecutor> executor, bool register_conflicting_route)
        : executor_(std::move(executor)), register_conflicting_route_(register_conflicting_route) {}

    void Init() override {}

    void RegisterHandler() override {
        RegisterPostHandler(register_conflicting_route_ ? "/api/getClusterInfo" : "/ext/echo",
                            GetHandler<EchoHttpAdapter, proto::test_ext::EchoRequest, proto::test_ext::EchoResponse>(
                                &EchoHttpAdapter::Echo));
        RegisterPostHandler(
            "/ext/echoArena",
            GetArenaHandler<EchoHttpAdapter, proto::test_ext::EchoRequest, proto::test_ext::EchoResponse>(
                &EchoHttpAdapter::Echo));
    }

private:
    async_simple::coro::Lazy<HttpDispatchResult>
    Echo(coro_http::coro_http_connection *, proto::test_ext::EchoRequest *req, proto::test_ext::EchoResponse *res) {
        return DispatchAsyncHttpRequest(
            *executor_,
            [req, res](AsyncDispatchDone done) {
                res->set_request_id(req->trace_id());
                res->set_payload("echo:" + req->payload());
                done(std::nullopt, false);
            },
            nullptr,
            "ExtensionEchoService.Echo");
    }

    std::shared_ptr<ServiceRequestExecutor> executor_;
    bool register_conflicting_route_ = false;
};

class EchoServiceExtension final : public ServiceExtension {
public:
    EchoServiceExtension(std::vector<std::string> *events, bool conflict_http = false)
        : events_(events), conflict_http_(conflict_http) {}

    ~EchoServiceExtension() override { Record("svc_destroy"); }

    bool Init(const ServiceExtensionContext &context) override {
        Record("svc_init");
        return context.metrics_registry != nullptr;
    }

    bool RegisterGrpcServices(grpc::ServerBuilder &builder,
                              AsyncGrpcDispatcher &dispatcher,
                              std::shared_ptr<ServiceRequestExecutor> executor) override {
        Record("svc_reg_grpc");
        executor_ = std::move(executor);
        grpc_service_ = std::make_unique<EchoAsyncService>();
        builder.RegisterService(grpc_service_.get());

        UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
        options.name = "ExtensionEchoService.Echo";
        options.queue_full_counter = dispatcher.GetQueueFullCounter("test_ext");
        options.request = AsyncGrpcDispatcher::BindUnaryRequest(grpc_service_.get(), &EchoAsyncService::RequestEcho);
        options.extract_trace_id = [](const grpc::ServerContext &, const proto::test_ext::EchoRequest &req) {
            return req.trace_id();
        };
        options.async_run =
            [](grpc::ServerContext &rpc_ctx,
               RequestContext *req_ctx,
               const proto::test_ext::EchoRequest &req,
               proto::test_ext::EchoResponse &resp,
               UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse>::DoneFn done) {
                std::string header_val;
                const auto &md = rpc_ctx.client_metadata();
                const auto it = md.find("x-ext-header");
                if (it != md.end()) {
                    header_val.assign(it->second.data(), it->second.size());
                }
                const std::string request_id = req_ctx ? req_ctx->request_id() : "";
                const std::string payload = req.payload();
                std::thread([&resp, request_id, payload, header_val, done = std::move(done)]() {
                    resp.set_request_id(request_id);
                    resp.set_payload("echo:" + payload);
                    resp.set_header_echo(header_val);
                    done(grpc::Status::OK);
                }).detach();
            };
        return dispatcher.RegisterUnaryMethod(options);
    }

    bool RegisterHttpHandlers(CoroHttpService &meta_http,
                              CoroHttpService &,
                              std::shared_ptr<ServiceRequestExecutor> executor) override {
        Record("svc_reg_http");
        EXPECT_EQ(executor_, executor);
        http_adapter_ = std::make_unique<EchoHttpAdapter>(std::move(executor), conflict_http_);
        http_adapter_->Init();
        http_adapter_->RegisterHandler();
        return meta_http.MergeFrom(*http_adapter_);
    }

    bool Start() override {
        Record("svc_start");
        return true;
    }

    void StopAccepting() override { Record("svc_stop_accepting"); }
    void Stop() noexcept override { Record("svc_stop"); }

private:
    void Record(const std::string &event) {
        if (events_) {
            events_->push_back(event);
        }
    }

    std::vector<std::string> *events_;
    bool conflict_http_ = false;
    std::shared_ptr<ServiceRequestExecutor> executor_;
    std::unique_ptr<EchoAsyncService> grpc_service_;
    std::unique_ptr<EchoHttpAdapter> http_adapter_;
};

class RecordingProcExtension final : public ProcessExtension {
public:
    explicit RecordingProcExtension(std::vector<std::string> &events) : events_(events) {}
    ~RecordingProcExtension() override { events_.push_back("proc_destroy"); }

    bool Start(const ProcessExtensionContext &) override {
        events_.push_back("proc_start");
        // RunWorker has installed the signal handlers and retains this request
        // until the server finishes starting.
        return std::raise(SIGTERM) == 0;
    }

    std::vector<std::unique_ptr<ServiceExtension>> CreateServiceExtensions() override {
        events_.push_back("proc_create_svc");
        std::vector<std::unique_ptr<ServiceExtension>> list;
        list.push_back(std::make_unique<EchoServiceExtension>(&events_));
        return list;
    }

    void OnServerReady(std::shared_ptr<MetricsRegistry>) override { events_.push_back("proc_ready"); }
    void OnServerShutdown() override { events_.push_back("proc_shutdown"); }
    void Stop() noexcept override { events_.push_back("proc_stop"); }

private:
    std::vector<std::string> &events_;
};

template <typename Predicate>
bool WaitUntil(Predicate predicate, std::chrono::milliseconds timeout = 5s) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(5ms);
    }
    return true;
}

std::string HttpUrl(uint16_t port, const std::string &path) {
    return "http://127.0.0.1:" + std::to_string(port) + path;
}

void CheckHttpEcho(uint16_t port, const std::string &path) {
    SCOPED_TRACE(path);
    coro_http::coro_http_client client;
    const auto url = HttpUrl(port, path);
    // Cinatra passes an empty body for requests after the first in a pipeline.
    EXPECT_EQ(400, client.post(url, "", coro_http::req_content_type::json).status);
    const auto result =
        client.post(url, R"({"trace_id":"http-ext","payload":"world"})", coro_http::req_content_type::json);
    ASSERT_FALSE(result.net_err) << result.net_err.message();
    ASSERT_EQ(200, result.status);
    proto::test_ext::EchoResponse echo;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(result.resp_body, &echo));
    EXPECT_EQ("http-ext", echo.request_id());
    EXPECT_EQ("echo:world", echo.payload());
}

TEST(ServiceExtensionTest, RejectsNullAndLateExtensionsWithoutRunningHooks) {
    std::vector<std::string> events;
    Server server;
    EXPECT_FALSE(server.AddServiceExtension(nullptr));
    ServerConfig config;
    ASSERT_TRUE(config.Parse("", {{"kvcm.coordination.uri", "memory://"}, {"kvcm.service.worker_thread_num", "1"}}));
    ASSERT_TRUE(server.Init(config));
    EXPECT_FALSE(server.AddServiceExtension(std::make_unique<EchoServiceExtension>(&events)));
    EXPECT_EQ(events, std::vector<std::string>{"svc_destroy"});
    server.Stop();
    server.Wait();
    EXPECT_FALSE(server.AddServiceExtension(std::make_unique<ServiceExtension>()));
    EXPECT_EQ(events, std::vector<std::string>{"svc_destroy"});
}

TEST(ServiceExtensionTest, FailedHostRegistrationPreventsStartup) {
    struct FailingExtension final : ServiceExtension {
        explicit FailingExtension(bool throws) : throws(throws) {}
        bool RegisterGrpcServices(grpc::ServerBuilder &,
                                  AsyncGrpcDispatcher &,
                                  std::shared_ptr<ServiceRequestExecutor>) override {
            if (throws) {
                throw std::runtime_error("registration failed");
            }
            return false;
        }
        const bool throws;
    };

    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.coordination.uri", "memory://"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"}}));
    for (bool throws : {false, true}) {
        SCOPED_TRACE(throws);
        Server server;
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<FailingExtension>(throws)));
        ASSERT_TRUE(server.Init(config));
        grpc::ServerBuilder builder;
        if (throws) {
            EXPECT_THROW(server.RegisterGrpcServices(builder), std::runtime_error);
        } else {
            EXPECT_FALSE(server.RegisterGrpcServices(builder));
        }
        ASSERT_FALSE(server.SetBoundGrpcPorts(12345));
        EXPECT_FALSE(server.StartHttpServer());
        EXPECT_FALSE(server.Start());
        grpc::ServerBuilder retry_builder;
        EXPECT_FALSE(server.RegisterGrpcServices(retry_builder));
        server.Stop();
        EXPECT_TRUE(server.Wait());
    }
}

TEST(ServiceExtensionTest, UnaryRegistrationRequiresPreparedQueuesAndValidCallbacks) {
    grpc::ServerBuilder builder;
    AsyncGrpcDispatcher dispatcher(std::make_shared<ServiceRequestExecutor>(), nullptr);
    UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
    static_assert(!std::is_assignable_v<decltype(options.request) &, decltype([](auto...) {})>);
    EchoAsyncService service;
    const auto request = AsyncGrpcDispatcher::BindUnaryRequest(&service, &EchoAsyncService::RequestEcho);
    const auto run = [](auto &, auto *, auto *, auto *) {};
    options.request = request;
    options.run = run;
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    ASSERT_TRUE(dispatcher.Prepare(builder, 1));
    options.run = nullptr;
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    options.run = run;
    options.request = AsyncGrpcDispatcher::BindUnaryRequest(nullptr, &EchoAsyncService::RequestEcho);
    EXPECT_FALSE(options.request);
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    decltype(&EchoAsyncService::RequestEcho) null_method = nullptr;
    options.request = AsyncGrpcDispatcher::BindUnaryRequest(&service, null_method);
    EXPECT_FALSE(options.request);
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    options.request = request;
    ASSERT_TRUE(dispatcher.StartPollers());
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
}

TEST(ServiceExtensionTest, ExpiryDuringPrepareSkipsAsyncRun) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    EchoAsyncService service;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    AsyncGrpcDispatcher dispatcher(executor, nullptr);
    ASSERT_TRUE(dispatcher.Prepare(builder, 1));
    std::atomic<bool> prepared{false}, ran{false};
    UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
    options.request = AsyncGrpcDispatcher::BindUnaryRequest(&service, &EchoAsyncService::RequestEcho);
    options.prepare = [&](grpc::ServerContext &ctx, auto *, auto *, auto *) {
        std::this_thread::sleep_until(ctx.deadline());
        prepared = true;
        return true;
    };
    options.async_run = [&](auto &, auto *, const auto &, auto &, auto done) {
        ran = true;
        done(grpc::Status::OK);
    };
    ASSERT_TRUE(dispatcher.RegisterUnaryMethod(options));
    ASSERT_TRUE(dispatcher.StartPollers());
    auto server = builder.BuildAndStart();
    ASSERT_NE(nullptr, server);
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials());
    ASSERT_TRUE(channel->WaitForConnected(std::chrono::system_clock::now() + 5s));
    dispatcher.StartAccepting();
    auto stub = proto::test_ext::ExtensionEchoService::NewStub(channel);
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + 500ms);
    proto::test_ext::EchoResponse response;
    EXPECT_EQ(grpc::StatusCode::DEADLINE_EXCEEDED, stub->Echo(&ctx, {}, &response).error_code());
    dispatcher.StopAccepting();
    server->Shutdown();
    executor->Drain();
    dispatcher.WaitForCalls();
    EXPECT_TRUE(prepared);
    EXPECT_FALSE(ran);
}

TEST(ServiceExtensionTest, SharesPortsAndExecutorWithBuiltInMetaService) {
    std::vector<std::string> events;
    Server server;
    ASSERT_TRUE(server.AddServiceExtension(std::make_unique<EchoServiceExtension>(&events)));

    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "2"},
                              {"kvcm.coordination.uri", "memory://"}}));
    ASSERT_TRUE(server.Init(config));
    ASSERT_TRUE(server.Start());

    const int rpc_port = server.GetRpcListeningPort();
    ASSERT_GT(rpc_port, 0);
    ASSERT_TRUE(WaitUntil([&] { return server.GetHttpListeningPort() > 0; }));
    const uint16_t http_port = server.GetHttpListeningPort();

    // 1. Built-in MetaService and independent ExtensionEchoService share the same gRPC port.
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(rpc_port), grpc::InsecureChannelCredentials());
    {
        auto meta_stub = proto::meta::MetaService::NewStub(channel);
        grpc::ClientContext ctx;
        proto::meta::GetClusterInfoRequest req;
        req.set_trace_id("meta-t1");
        proto::meta::GetClusterInfoResponse resp;
        ASSERT_TRUE(meta_stub->GetClusterInfo(&ctx, req, &resp).ok());
        EXPECT_EQ(proto::meta::OK, resp.header().status().code());
    }
    {
        auto ext_stub = proto::test_ext::ExtensionEchoService::NewStub(channel);
        grpc::ClientContext ctx;
        ctx.AddMetadata("x-ext-header", "secret-val");
        proto::test_ext::EchoRequest req;
        req.set_trace_id("ext-t1");
        req.set_payload("hello");
        proto::test_ext::EchoResponse resp;
        ASSERT_TRUE(ext_stub->Echo(&ctx, req, &resp).ok());
        EXPECT_EQ("echo:hello", resp.payload());
        EXPECT_EQ("secret-val", resp.header_echo());
        EXPECT_NE(std::string::npos, resp.request_id().find("ext-t1"));
    }

    // The same protobuf service also accepts JSON on the Meta HTTP port.
    {
        coro_http::coro_http_client client;
        const auto meta = client.post(HttpUrl(http_port, "/api/getClusterInfo"),
                                      R"({"trace_id":"http-meta"})",
                                      coro_http::req_content_type::json);
        EXPECT_EQ(200, meta.status);
        const auto invalid = client.post(HttpUrl(http_port, "/ext/echo"), "invalid", coro_http::req_content_type::json);
        EXPECT_EQ(400, invalid.status);
    }
    CheckHttpEcho(http_port, "/ext/echo");
    CheckHttpEcho(http_port, "/ext/echoArena");

    server.Stop();
    server.Wait();

    const std::vector<std::string> expected = {
        "svc_init", "svc_reg_grpc", "svc_reg_http", "svc_start", "svc_stop_accepting", "svc_stop"};
    EXPECT_EQ(expected, events);
}

TEST(ServiceExtensionTest, HttpRouteCollisionFailsServerStart) {
    Server server;
    ASSERT_TRUE(server.AddServiceExtension(std::make_unique<EchoServiceExtension>(nullptr, /*conflict_http=*/true)));

    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.coordination.uri", "memory://"}}));
    ASSERT_TRUE(server.Init(config));
    EXPECT_FALSE(server.Start());
    server.Stop();
    server.Wait();
}

void RunProcessExtensionCommandLine() {
    std::vector<std::string> events;
    {
        CommandLine command(std::make_unique<RecordingProcExtension>(events));
        const char *argv[] = {"test",
                              "-e",
                              "kvcm.coordination.uri=memory://",
                              "-e",
                              "kvcm.service.rpc_port=0",
                              "-e",
                              "kvcm.service.admin_rpc_port=0",
                              "-e",
                              "kvcm.service.http_port=0",
                              "-e",
                              "kvcm.service.admin_http_port=0",
                              "-e",
                              "kvcm.service.io_thread_num=1",
                              "-e",
                              "kvcm.service.grpc_cq_thread_num=1",
                              "-e",
                              "kvcm.service.worker_thread_num=1"};
        optind = 0;
        const int rc = command.Run(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        if (rc != 0) {
            _exit(2);
        }
    }
    const std::vector<std::string> expected = {
        "proc_start",
        "proc_create_svc",
        "svc_init",
        "proc_ready",
        "svc_reg_grpc",
        "svc_reg_http",
        "svc_start",
        "svc_stop_accepting",
        "svc_stop",
        "proc_shutdown",
        "svc_destroy",
        "proc_stop",
        "proc_destroy",
    };
    _exit(events == expected ? 0 : 1);
}

TEST(ServiceExtensionTest, ProcessExtensionSuppliesServicesAndRetainsEarlyTerminationSignal) {
    EXPECT_EXIT(RunProcessExtensionCommandLine(), testing::ExitedWithCode(0), "");
}

class DirectRouteExtension final : public ServiceExtension {
public:
    explicit DirectRouteExtension(std::string path) : path_(std::move(path)) {}

    bool RegisterHttpHandlers(CoroHttpService &meta_http,
                              CoroHttpService &,
                              std::shared_ptr<ServiceRequestExecutor>) override {
        meta_http.RegisterPostHandler(
            path_,
            [](coro_http::coro_http_request &, coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                res.set_status_and_content(coro_http::status_type::ok, "{}");
                co_return;
            });
        return true;
    }

private:
    std::string path_;
};

TEST(ServiceExtensionTest, InvalidDirectHttpRoutesFailServerStart) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.coordination.uri", "memory://"}}));

    // Reject both a built-in route collision and a parameterized route.
    for (const auto *path : {"/api/getClusterInfo", "/jobs/:id/status"}) {
        SCOPED_TRACE(path);
        Server server;
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<DirectRouteExtension>(path)));
        ASSERT_TRUE(server.Init(config));
        EXPECT_FALSE(server.Start());
        server.Stop();
        server.Wait();
    }

    // Direct registration colliding with an earlier extension's route must also fail.
    {
        Server server;
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<DirectRouteExtension>("/ext/shared")));
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<DirectRouteExtension>("/ext/shared")));
        ASSERT_TRUE(server.Init(config));
        EXPECT_FALSE(server.Start());
        server.Stop();
        server.Wait();
    }
}

class GatedStartExtension final : public ServiceExtension {
public:
    GatedStartExtension(std::promise<void> &start_entered,
                        std::shared_future<void> allow_finish,
                        std::atomic<int> &http_calls,
                        std::atomic<int> &grpc_calls)
        : start_entered_(start_entered)
        , allow_finish_(std::move(allow_finish))
        , http_calls_(http_calls)
        , grpc_calls_(grpc_calls) {}

    bool RegisterGrpcServices(grpc::ServerBuilder &builder,
                              AsyncGrpcDispatcher &dispatcher,
                              std::shared_ptr<ServiceRequestExecutor>) override {
        grpc_service_ = std::make_unique<EchoAsyncService>();
        builder.RegisterService(grpc_service_.get());
        UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
        options.name = "ExtensionEchoService.Echo";
        options.request = AsyncGrpcDispatcher::BindUnaryRequest(grpc_service_.get(), &EchoAsyncService::RequestEcho);
        options.run = [this](grpc::ServerContext &,
                             RequestContext *,
                             const proto::test_ext::EchoRequest *req,
                             proto::test_ext::EchoResponse *resp) {
            grpc_calls_.fetch_add(1);
            resp->set_payload("gated:" + req->payload());
        };
        return dispatcher.RegisterUnaryMethod(options);
    }

    bool RegisterHttpHandlers(CoroHttpService &meta_http,
                              CoroHttpService &,
                              std::shared_ptr<ServiceRequestExecutor>) override {
        meta_http.RegisterPostHandler("/ext/gated",
                                      [this](coro_http::coro_http_request &,
                                             coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                                          http_calls_.fetch_add(1);
                                          res.set_status_and_content(coro_http::status_type::ok, R"({"ready":true})");
                                          co_return;
                                      });
        return true;
    }

    bool Start() override {
        start_entered_.set_value();
        allow_finish_.wait();
        return true;
    }

private:
    std::promise<void> &start_entered_;
    std::shared_future<void> allow_finish_;
    std::atomic<int> &http_calls_;
    std::atomic<int> &grpc_calls_;
    std::unique_ptr<EchoAsyncService> grpc_service_;
};

TEST(ServiceExtensionTest, ExtensionTrafficIsGatedUntilAllStartHooksSucceed) {
    std::promise<void> start_entered;
    auto start_entered_future = start_entered.get_future();
    std::promise<void> allow_finish;
    std::atomic<int> http_calls{0};
    std::atomic<int> grpc_calls{0};

    Server server;
    ASSERT_TRUE(server.AddServiceExtension(std::make_unique<GatedStartExtension>(
        start_entered, allow_finish.get_future().share(), http_calls, grpc_calls)));

    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.coordination.uri", "memory://"}}));
    ASSERT_TRUE(server.Init(config));

    auto start_future = std::async(std::launch::async, [&] { return server.Start(); });
    ScopedGate start_gate{std::move(allow_finish)};

    ASSERT_EQ(std::future_status::ready, start_entered_future.wait_for(5s));

    const int rpc_port = server.GetRpcListeningPort();
    const uint16_t http_port = server.GetHttpListeningPort();
    ASSERT_GT(rpc_port, 0);
    ASSERT_GT(http_port, 0);

    // HTTP extension route must return 503 while extension Start() is still running.
    coro_http::coro_http_client client;
    const auto url = HttpUrl(http_port, "/ext/gated");
    EXPECT_EQ(503, client.post(url, "{}", coro_http::req_content_type::json).status);
    EXPECT_EQ(0, http_calls.load());

    // gRPC extension call must remain unaccepted until Start() completes.
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(rpc_port), grpc::InsecureChannelCredentials());
    auto ext_stub = proto::test_ext::ExtensionEchoService::NewStub(channel);
    auto grpc_future = std::async(std::launch::async, [&] {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 5s);
        proto::test_ext::EchoRequest req;
        req.set_payload("ping");
        proto::test_ext::EchoResponse resp;
        const auto st = ext_stub->Echo(&ctx, req, &resp);
        return std::make_pair(st.ok(), resp.payload());
    });
    EXPECT_EQ(std::future_status::timeout, grpc_future.wait_for(80ms));
    EXPECT_EQ(0, grpc_calls.load());

    // Release Start(): both transports must open cleanly.
    start_gate.Release();
    ASSERT_TRUE(start_future.get());

    const auto [grpc_ok, grpc_payload] = grpc_future.get();
    EXPECT_TRUE(grpc_ok);
    EXPECT_EQ("gated:ping", grpc_payload);
    EXPECT_EQ(1, grpc_calls.load());

    EXPECT_EQ(200, client.post(url, "{}", coro_http::req_content_type::json).status);
    EXPECT_EQ(1, http_calls.load());

    server.Stop();
    server.Wait();
}

class RollbackExtension final : public ServiceExtension {
public:
    RollbackExtension(
        std::string name, std::vector<std::string> &events, bool fail_init, bool fail_start, bool throw_stop_accepting)
        : name_(std::move(name))
        , events_(events)
        , fail_init_(fail_init)
        , fail_start_(fail_start)
        , throw_stop_accepting_(throw_stop_accepting) {}

    bool Init(const ServiceExtensionContext &) override {
        events_.push_back(name_ + ":init");
        return !fail_init_;
    }

    bool Start() override {
        events_.push_back(name_ + ":start");
        return !fail_start_;
    }

    void StopAccepting() override {
        events_.push_back(name_ + ":stop_accepting");
        if (throw_stop_accepting_) {
            throw std::runtime_error("stop accepting failure");
        }
    }

    void Stop() noexcept override { events_.push_back(name_ + ":stop"); }

private:
    std::string name_;
    std::vector<std::string> &events_;
    bool fail_init_;
    bool fail_start_;
    bool throw_stop_accepting_;
};

TEST(ServiceExtensionTest, PartialInitAndStartRollbackAndThrowingStopAcceptingContained) {
    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "1"},
                              {"kvcm.coordination.uri", "memory://"}}));

    // Partial Init failure: only initialized extensions receive Stop(); none receive StopAccepting().
    {
        std::vector<std::string> events;
        Server server;
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<RollbackExtension>("e0", events, false, false, false)));
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<RollbackExtension>("e1", events, true, false, false)));
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<RollbackExtension>("e2", events, false, false, false)));
        EXPECT_FALSE(server.Init(config));
        server.Stop();
        server.Wait();
        const std::vector<std::string> expected = {"e0:init", "e1:init", "e0:stop"};
        EXPECT_EQ(expected, events);
    }

    // Partial Start failure with throwing StopAccepting: exceptions are contained and all initialized
    // extensions still receive Stop() in reverse order.
    {
        std::vector<std::string> events;
        Server server;
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<RollbackExtension>("e0", events, false, false, true)));
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<RollbackExtension>("e1", events, false, false, true)));
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<RollbackExtension>("e2", events, false, true, false)));
        ASSERT_TRUE(server.Init(config));
        EXPECT_FALSE(server.Start());
        server.Stop();
        server.Wait();
        const std::vector<std::string> expected = {
            "e0:init",
            "e1:init",
            "e2:init",
            "e0:start",
            "e1:start",
            "e2:start",
            "e1:stop_accepting",
            "e0:stop_accepting",
            "e2:stop",
            "e1:stop",
            "e0:stop",
        };
        EXPECT_EQ(expected, events);
    }
}

class AsyncHandoffExtension final : public ServiceExtension {
public:
    struct Gate {
        std::promise<void> entered;
        std::promise<void> release;
        std::shared_future<void> released = release.get_future().share();
    };

    AsyncHandoffExtension(Gate &handoff_gate, Gate &shutdown_gate)
        : handoff_gate_(handoff_gate), shutdown_gate_(shutdown_gate) {}

    bool RegisterGrpcServices(grpc::ServerBuilder &builder,
                              AsyncGrpcDispatcher &dispatcher,
                              std::shared_ptr<ServiceRequestExecutor>) override {
        grpc_service_ = std::make_unique<EchoAsyncService>();
        builder.RegisterService(grpc_service_.get());

        UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
        options.name = "ExtensionEchoService.Echo";
        options.request = AsyncGrpcDispatcher::BindUnaryRequest(grpc_service_.get(), &EchoAsyncService::RequestEcho);
        options.async_run =
            [this](grpc::ServerContext &,
                   RequestContext *,
                   const proto::test_ext::EchoRequest &req,
                   proto::test_ext::EchoResponse &resp,
                   UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse>::DoneFn done) {
                if (req.payload() == "throw-before-handoff") {
                    throw std::runtime_error("boom before handoff");
                }
                if (req.payload() == "throw-after-handoff") {
                    std::thread([&req, &resp, gate = &handoff_gate_, done = std::move(done)]() mutable {
                        gate->entered.set_value();
                        gate->released.wait();
                        resp.set_payload("survived:" + req.payload());
                        done(grpc::Status::OK);
                    }).detach();
                    throw std::runtime_error("boom after handoff");
                }
                if (req.payload() == "inflight-shutdown") {
                    std::thread([&req, &resp, gate = &shutdown_gate_, done = std::move(done)]() mutable {
                        gate->entered.set_value();
                        gate->released.wait();
                        resp.set_payload("drained:" + req.payload());
                        done(grpc::Status::OK);
                    }).detach();
                    return;
                }
                resp.set_payload("ok:" + req.payload());
                done(grpc::Status::OK);
            };
        return dispatcher.RegisterUnaryMethod(options);
    }

private:
    Gate &handoff_gate_;
    Gate &shutdown_gate_;
    std::unique_ptr<EchoAsyncService> grpc_service_;
};

TEST(ServiceExtensionTest, AsyncGrpcThrowAfterHandoffAndShutdownWithInflightCall) {
    AsyncHandoffExtension::Gate handoff_gate;
    AsyncHandoffExtension::Gate shutdown_gate;
    Server server;
    ASSERT_TRUE(server.AddServiceExtension(std::make_unique<AsyncHandoffExtension>(handoff_gate, shutdown_gate)));

    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "2"},
                              {"kvcm.coordination.uri", "memory://"}}));
    ASSERT_TRUE(server.Init(config));
    ASSERT_TRUE(server.Start());

    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(server.GetRpcListeningPort()),
                                       grpc::InsecureChannelCredentials());
    auto stub = proto::test_ext::ExtensionEchoService::NewStub(channel);
    auto echo = [&](const char *payload) {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + 10s);
        proto::test_ext::EchoRequest req;
        req.set_payload(payload);
        proto::test_ext::EchoResponse resp;
        const auto status = stub->Echo(&ctx, req, &resp);
        return std::make_pair(status.error_code(), resp.payload());
    };

    EXPECT_EQ(grpc::StatusCode::UNKNOWN, echo("throw-before-handoff").first);

    // Throw after handoff preserves borrowed request/response until async owner calls done.
    {
        auto entered = handoff_gate.entered.get_future();
        auto call_future = std::async(std::launch::async, echo, "throw-after-handoff");
        ScopedGate gate{std::move(handoff_gate.release)};
        ASSERT_EQ(std::future_status::ready, entered.wait_for(5s));
        EXPECT_EQ(std::future_status::timeout, call_future.wait_for(50ms));
        gate.Release();
        const auto [code, payload] = call_future.get();
        EXPECT_EQ(grpc::StatusCode::OK, code);
        EXPECT_EQ("survived:throw-after-handoff", payload);
    }

    // Shutdown waits for an outstanding async call to finish cleanly.
    {
        auto entered = shutdown_gate.entered.get_future();
        auto call_future = std::async(std::launch::async, echo, "inflight-shutdown");
        std::future<void> stop_future;
        ScopedGate gate{std::move(shutdown_gate.release)};
        ASSERT_EQ(std::future_status::ready, entered.wait_for(5s));
        stop_future = std::async(std::launch::async, [&] {
            server.Stop();
            server.Wait();
        });
        EXPECT_EQ(std::future_status::timeout, stop_future.wait_for(80ms));
        gate.Release();
        const auto [code, payload] = call_future.get();
        EXPECT_EQ(grpc::StatusCode::OK, code);
        EXPECT_EQ("drained:inflight-shutdown", payload);
        ASSERT_EQ(std::future_status::ready, stop_future.wait_for(5s));
    }
}

TEST(ServiceExtensionTest, HostOwnedGrpcServerWorksWithServiceExtension) {
    std::vector<std::string> events;
    Server server;
    ASSERT_TRUE(server.AddServiceExtension(std::make_unique<EchoServiceExtension>(&events)));

    ServerConfig config;
    ASSERT_TRUE(config.Parse("",
                             {{"kvcm.service.rpc_port", "0"},
                              {"kvcm.service.admin_rpc_port", "0"},
                              {"kvcm.service.http_port", "0"},
                              {"kvcm.service.admin_http_port", "0"},
                              {"kvcm.service.io_thread_num", "1"},
                              {"kvcm.service.grpc_cq_thread_num", "1"},
                              {"kvcm.service.worker_thread_num", "2"},
                              {"kvcm.coordination.uri", "memory://"}}));
    ASSERT_TRUE(server.Init(config));

    grpc::ServerBuilder builder;
    int bound_port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &bound_port);
    ASSERT_TRUE(server.RegisterGrpcServices(builder));
    auto host_rpc = builder.BuildAndStart();
    ASSERT_NE(nullptr, host_rpc);
    ASSERT_GT(bound_port, 0);
    ASSERT_TRUE(server.SetBoundGrpcPorts(bound_port));
    ASSERT_TRUE(server.StartHttpServer());
    ASSERT_TRUE(server.Start());

    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(bound_port), grpc::InsecureChannelCredentials());
    {
        auto ext_stub = proto::test_ext::ExtensionEchoService::NewStub(channel);
        grpc::ClientContext ctx;
        proto::test_ext::EchoRequest req;
        req.set_trace_id("hosted-ext");
        req.set_payload("hi");
        proto::test_ext::EchoResponse resp;
        ASSERT_TRUE(ext_stub->Echo(&ctx, req, &resp).ok());
        EXPECT_EQ("echo:hi", resp.payload());
    }
    CheckHttpEcho(server.GetHttpListeningPort(), "/ext/echo");

    server.BeginShutdown();
    host_rpc->Shutdown();
    server.Stop();
    host_rpc->Wait();
    server.Wait();

    const std::vector<std::string> expected = {
        "svc_init", "svc_reg_grpc", "svc_reg_http", "svc_start", "svc_stop_accepting", "svc_stop"};
    EXPECT_EQ(expected, events);
}

} // namespace
} // namespace kv_cache_manager

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
