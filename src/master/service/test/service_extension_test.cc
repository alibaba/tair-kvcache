#include <atomic>
#include <chrono>
#include <csignal>
#include <future>
#include <getopt.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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
#include "ylt/coro_http/coro_http_client.hpp"

namespace kv_cache_manager {
namespace {

using namespace std::chrono_literals;

class EchoHttpAdapter final : public CoroHttpService {
public:
    EchoHttpAdapter(std::shared_ptr<ServiceRequestExecutor> executor, bool register_conflicting_route)
        : executor_(std::move(executor)), register_conflicting_route_(register_conflicting_route) {}

    void Init() override {}

    void RegisterHandler() override {
        if (register_conflicting_route_) {
            RegisterPostHandler("/api/getClusterInfo",
                                [](coro_http::coro_http_request &,
                                   coro_http::coro_http_response &res) -> async_simple::coro::Lazy<void> {
                                    res.set_status_and_content(coro_http::status_type::ok, "{}");
                                    co_return;
                                });
            return;
        }
        RegisterPostHandler(
            "/ext/echo",
            MakeRawAsyncHandler(
                executor_,
                [](coro_http::coro_http_request &req) -> PreparedRawHttpRequest {
                    std::string body(req.get_body());
                    std::string auth(req.get_header_value("Authorization"));
                    return {std::nullopt, [body = std::move(body), auth = std::move(auth)](RawAsyncDone done) {
                                // Complete asynchronously on a detached helper thread to prove
                                // worker threads are not required to stay blocked until reply.
                                std::thread([body = std::move(body), auth = std::move(auth), done = std::move(done)]() {
                                    done({coro_http::status_type::ok,
                                          "application/json",
                                          {{"X-Ext-Auth", auth}},
                                          R"({"echo":")" + body + R"("})"});
                                }).detach();
                            }};
                },
                nullptr,
                "ExtEcho"));

        RegisterGetHandler(
            "/ext/ping",
            MakeRawAsyncHandler(
                executor_,
                [](coro_http::coro_http_request &req) -> PreparedRawHttpRequest {
                    std::string name(req.get_decode_query_value("name"));
                    return {
                        std::nullopt, [name = std::move(name)](RawAsyncDone done) {
                            done({coro_http::status_type::ok, "application/json", {}, R"({"pong":")" + name + R"("})"});
                        }};
                },
                nullptr,
                "ExtPing"));

        RegisterDeleteHandler("/ext/item",
                              MakeRawAsyncHandler(
                                  executor_,
                                  [](coro_http::coro_http_request &req) -> PreparedRawHttpRequest {
                                      std::string id(req.get_decode_query_value("id"));
                                      if (id.empty()) {
                                          return {RawHttpReply{coro_http::status_type::bad_request,
                                                               "application/json",
                                                               {},
                                                               R"({"error":"missing id"})"},
                                                  {}};
                                      }
                                      return {std::nullopt, [id = std::move(id)](RawAsyncDone done) {
                                                  done({coro_http::status_type::accepted,
                                                        "application/json",
                                                        {},
                                                        R"({"deleted":")" + id + R"("})"});
                                              }};
                                  },
                                  nullptr,
                                  "ExtDelete"));
    }

private:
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
        if (!context.metrics_registry) {
            return false;
        }
        if (context.config.HasWorkerSetting("test.ext.mode")) {
            observed_setting_ = context.config.WorkerSetting("test.ext.mode");
        }
        return true;
    }

    bool RegisterGrpcServices(grpc::ServerBuilder &builder,
                              AsyncGrpcDispatcher &dispatcher,
                              std::shared_ptr<ServiceRequestExecutor> executor) override {
        Record("svc_reg_grpc");
        executor_ = std::move(executor);
        grpc_service_ = std::make_unique<proto::test_ext::ExtensionEchoService::AsyncService>();
        builder.RegisterService(grpc_service_.get());

        UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
        options.name = "ExtensionEchoService.Echo";
        options.queue_full_counter = dispatcher.GetQueueFullCounter("test_ext");
        auto *service = grpc_service_.get();
        options.request = [service](grpc::ServerContext *ctx,
                                    proto::test_ext::EchoRequest *req,
                                    grpc::ServerAsyncResponseWriter<proto::test_ext::EchoResponse> *writer,
                                    grpc::ServerCompletionQueue *cq,
                                    void *tag) { service->RequestEcho(ctx, req, writer, cq, cq, tag); };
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

    const std::string &observed_setting() const { return observed_setting_; }

private:
    void Record(const std::string &event) {
        if (events_) {
            events_->push_back(event);
        }
    }

    std::vector<std::string> *events_;
    bool conflict_http_ = false;
    std::string observed_setting_;
    std::shared_ptr<ServiceRequestExecutor> executor_;
    std::unique_ptr<proto::test_ext::ExtensionEchoService::AsyncService> grpc_service_;
    std::unique_ptr<EchoHttpAdapter> http_adapter_;
};

class RecordingProcExtension final : public ProcessExtension {
public:
    RecordingProcExtension(std::vector<std::string> &events, std::string &observed_setting)
        : events_(events), observed_setting_(observed_setting) {}

    ~RecordingProcExtension() override { events_.push_back("proc_destroy"); }

    void RegisterConfigSettings(ServerConfig &config) override {
        events_.push_back("proc_reg_config");
        config.AddWorkerSetting("test.ext.mode");
    }

    bool Start(const ProcessExtensionContext &) override {
        events_.push_back("proc_start");
        return true;
    }

    std::vector<std::unique_ptr<ServiceExtension>> CreateServiceExtensions() override {
        events_.push_back("proc_create_svc");
        auto ext = std::make_unique<EchoServiceExtension>(&events_);
        ext_ptr_ = ext.get();
        std::vector<std::unique_ptr<ServiceExtension>> list;
        list.push_back(std::move(ext));
        return list;
    }

    void OnServerReady(std::shared_ptr<MetricsRegistry>) override {
        events_.push_back("proc_ready");
        if (ext_ptr_) {
            observed_setting_ = ext_ptr_->observed_setting();
        }
    }

    void OnServerShutdown() override {
        events_.push_back("proc_shutdown");
        ext_ptr_ = nullptr;
    }

    void Stop() noexcept override { events_.push_back("proc_stop"); }

private:
    std::vector<std::string> &events_;
    std::string &observed_setting_;
    EchoServiceExtension *ext_ptr_ = nullptr;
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

std::string RawHttpRequest(uint16_t port,
                           const std::string &method,
                           const std::string &path,
                           const std::string &body = {},
                           const std::vector<std::pair<std::string, std::string>> &headers = {}) {
    asio::io_context io;
    asio::ip::tcp::socket socket(io);
    socket.connect(asio::ip::tcp::endpoint(asio::ip::address_v4::loopback(), port));
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n";
    for (const auto &[k, v] : headers) {
        req += k + ": " + v + "\r\n";
    }
    if (!body.empty() || method == "POST") {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "\r\n" + body;
    asio::write(socket, asio::buffer(req));
    std::string response;
    std::error_code ec;
    asio::read(socket, asio::dynamic_buffer(response), ec);
    return response;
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

TEST(ServiceExtensionTest, UnaryRegistrationRequiresPreparedQueuesAndValidCallbacks) {
    grpc::ServerBuilder builder;
    AsyncGrpcDispatcher dispatcher(std::make_shared<ServiceRequestExecutor>(), nullptr);
    UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
    const auto request = [](auto *, auto *, auto *, auto *, void *) {};
    const auto run = [](auto &, auto *, auto *, auto *) {};
    options.request = request;
    options.run = run;
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    ASSERT_TRUE(dispatcher.Prepare(builder, 1));
    options.run = nullptr;
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    options.run = run;
    options.request = nullptr;
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
    options.request = request;
    ASSERT_TRUE(dispatcher.StartPollers());
    EXPECT_FALSE(dispatcher.RegisterUnaryMethod(options));
}

TEST(ServiceExtensionTest, ExpiryDuringPrepareSkipsAsyncRun) {
    auto executor = std::make_shared<ServiceRequestExecutor>();
    ASSERT_TRUE(executor->Init(1));
    proto::test_ext::ExtensionEchoService::AsyncService service;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    AsyncGrpcDispatcher dispatcher(executor, nullptr);
    ASSERT_TRUE(dispatcher.Prepare(builder, 1));
    std::atomic<bool> prepared{false}, ran{false};
    UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
    options.request = [&](auto *ctx, auto *req, auto *writer, auto *cq, void *tag) {
        service.RequestEcho(ctx, req, writer, cq, cq, tag);
    };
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
    dispatcher.StartAccepting();

    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials());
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

    // 2. Built-in MetaServiceHttp and extension POST/GET/DEL routes share the same HTTP port.
    {
        const std::string resp =
            RawHttpRequest(http_port, "POST", "/api/getClusterInfo", R"({"trace_id":"http-meta"})");
        EXPECT_TRUE(resp.starts_with("HTTP/1.1 200")) << resp;
    }
    {
        const std::string resp =
            RawHttpRequest(http_port, "POST", "/ext/echo", "world", {{"Authorization", "Basic dGVzdA=="}});
        EXPECT_TRUE(resp.starts_with("HTTP/1.1 200")) << resp;
        EXPECT_NE(std::string::npos, resp.find("X-Ext-Auth: Basic dGVzdA==")) << resp;
        EXPECT_NE(std::string::npos, resp.find(R"({"echo":"world"})")) << resp;
    }
    {
        const std::string resp = RawHttpRequest(http_port, "GET", "/ext/ping?name=alice");
        EXPECT_TRUE(resp.starts_with("HTTP/1.1 200")) << resp;
        EXPECT_NE(std::string::npos, resp.find(R"({"pong":"alice"})")) << resp;
    }
    {
        const std::string bad = RawHttpRequest(http_port, "DELETE", "/ext/item");
        EXPECT_TRUE(bad.starts_with("HTTP/1.1 400")) << bad;

        const std::string ok = RawHttpRequest(http_port, "DELETE", "/ext/item?id=42");
        EXPECT_TRUE(ok.starts_with("HTTP/1.1 202")) << ok;
        EXPECT_NE(std::string::npos, ok.find(R"({"deleted":"42"})")) << ok;
    }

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
    std::string observed_setting;
    {
        CommandLine command(std::make_unique<RecordingProcExtension>(events, observed_setting));
        const char *argv[] = {"test",
                              "-e",
                              "test.ext.mode=custom-enabled",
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
        std::thread killer([] {
            std::this_thread::sleep_for(300ms);
            std::raise(SIGTERM);
        });
        optind = 0;
        const int rc = command.Run(static_cast<int>(sizeof(argv) / sizeof(argv[0])), argv);
        killer.join();
        if (rc != 0) {
            _exit(2);
        }
    }
    const std::vector<std::string> expected = {
        "proc_reg_config",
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
    _exit(observed_setting == "custom-enabled" && events == expected ? 0 : 1);
}

TEST(ServiceExtensionTest, ProcessExtensionSuppliesConfigSettingsAndServiceExtensions) {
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

TEST(ServiceExtensionTest, DirectHttpRouteRegistrationCollisionIsRejected) {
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

    // Direct registration colliding with a built-in MetaServiceHttp route must fail.
    {
        Server server;
        ASSERT_TRUE(server.AddServiceExtension(std::make_unique<DirectRouteExtension>("/api/getClusterInfo")));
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
        grpc_service_ = std::make_unique<proto::test_ext::ExtensionEchoService::AsyncService>();
        builder.RegisterService(grpc_service_.get());
        UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
        options.name = "ExtensionEchoService.Echo";
        auto *service = grpc_service_.get();
        options.request = [service](grpc::ServerContext *ctx,
                                    proto::test_ext::EchoRequest *req,
                                    grpc::ServerAsyncResponseWriter<proto::test_ext::EchoResponse> *writer,
                                    grpc::ServerCompletionQueue *cq,
                                    void *tag) { service->RequestEcho(ctx, req, writer, cq, cq, tag); };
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
        meta_http.RegisterGetHandler("/ext/gated",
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
    std::unique_ptr<proto::test_ext::ExtensionEchoService::AsyncService> grpc_service_;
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
    ASSERT_EQ(std::future_status::ready, start_entered_future.wait_for(5s));

    const int rpc_port = server.GetRpcListeningPort();
    const uint16_t http_port = server.GetHttpListeningPort();
    ASSERT_GT(rpc_port, 0);
    ASSERT_GT(http_port, 0);

    // HTTP extension route must return 503 while extension Start() is still running.
    const std::string early_http = RawHttpRequest(http_port, "GET", "/ext/gated");
    EXPECT_TRUE(early_http.starts_with("HTTP/1.1 503")) << early_http;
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
    allow_finish.set_value();
    ASSERT_TRUE(start_future.get());

    const auto [grpc_ok, grpc_payload] = grpc_future.get();
    EXPECT_TRUE(grpc_ok);
    EXPECT_EQ("gated:ping", grpc_payload);
    EXPECT_EQ(1, grpc_calls.load());

    const std::string ready_http = RawHttpRequest(http_port, "GET", "/ext/gated");
    EXPECT_TRUE(ready_http.starts_with("HTTP/1.1 200")) << ready_http;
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

class ThrowingConfigProcExtension final : public ProcessExtension {
public:
    void RegisterConfigSettings(ServerConfig &) override { throw std::runtime_error("config registration failed"); }
    bool Start(const ProcessExtensionContext &) override { return true; }
    void Stop() noexcept override {}
};

TEST(ServiceExtensionTest, CommandLineContainsRegisterConfigSettingsException) {
    CommandLine command(std::make_unique<ThrowingConfigProcExtension>());
    const char *argv[] = {"test"};
    optind = 0;
    EXPECT_EQ(-1, command.Run(1, argv));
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
        grpc_service_ = std::make_unique<proto::test_ext::ExtensionEchoService::AsyncService>();
        builder.RegisterService(grpc_service_.get());

        UnaryMethodOptions<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse> options;
        options.name = "ExtensionEchoService.Echo";
        auto *service = grpc_service_.get();
        options.request = [service](grpc::ServerContext *ctx,
                                    proto::test_ext::EchoRequest *req,
                                    grpc::ServerAsyncResponseWriter<proto::test_ext::EchoResponse> *writer,
                                    grpc::ServerCompletionQueue *cq,
                                    void *tag) { service->RequestEcho(ctx, req, writer, cq, cq, tag); };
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
    std::unique_ptr<proto::test_ext::ExtensionEchoService::AsyncService> grpc_service_;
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

    // 1. Throw before handoff immediately completes RPC with UNKNOWN.
    {
        grpc::ClientContext ctx;
        proto::test_ext::EchoRequest req;
        req.set_payload("throw-before-handoff");
        proto::test_ext::EchoResponse resp;
        EXPECT_EQ(grpc::StatusCode::UNKNOWN, stub->Echo(&ctx, req, &resp).error_code());
    }

    // 2. Throw after handoff preserves borrowed request/response until async owner calls done.
    {
        auto entered = handoff_gate.entered.get_future();
        auto call_future = std::async(std::launch::async, [&] {
            grpc::ClientContext ctx;
            proto::test_ext::EchoRequest req;
            req.set_payload("throw-after-handoff");
            proto::test_ext::EchoResponse resp;
            const auto st = stub->Echo(&ctx, req, &resp);
            return std::make_pair(st.ok(), resp.payload());
        });
        ASSERT_EQ(std::future_status::ready, entered.wait_for(5s));
        EXPECT_EQ(std::future_status::timeout, call_future.wait_for(50ms));
        handoff_gate.release.set_value();
        const auto [ok, payload] = call_future.get();
        EXPECT_TRUE(ok);
        EXPECT_EQ("survived:throw-after-handoff", payload);
    }

    // 3. Shutdown waits for an outstanding async call to finish cleanly.
    {
        auto entered = shutdown_gate.entered.get_future();
        auto call_future = std::async(std::launch::async, [&] {
            grpc::ClientContext ctx;
            proto::test_ext::EchoRequest req;
            req.set_payload("inflight-shutdown");
            proto::test_ext::EchoResponse resp;
            const auto st = stub->Echo(&ctx, req, &resp);
            return std::make_pair(st.ok(), resp.payload());
        });
        ASSERT_EQ(std::future_status::ready, entered.wait_for(5s));
        auto stop_future = std::async(std::launch::async, [&] {
            server.Stop();
            server.Wait();
        });
        EXPECT_EQ(std::future_status::timeout, stop_future.wait_for(80ms));
        shutdown_gate.release.set_value();
        const auto [ok, payload] = call_future.get();
        EXPECT_TRUE(ok);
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
    {
        const std::string reply = RawHttpRequest(server.GetHttpListeningPort(), "GET", "/ext/ping?name=host");
        EXPECT_TRUE(reply.starts_with("HTTP/1.1 200")) << reply;
        EXPECT_NE(std::string::npos, reply.find(R"({"pong":"host"})")) << reply;
    }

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
