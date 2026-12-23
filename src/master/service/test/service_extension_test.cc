#include <atomic>
#include <chrono>
#include <csignal>
#include <getopt.h>
#include <grpcpp/grpcpp.h>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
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
        dispatcher.RegisterUnaryMethod<proto::test_ext::EchoRequest, proto::test_ext::EchoResponse>(options);
        return true;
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

TEST(ServiceExtensionTest, SharesPortsAndExecutorWithBuiltInMetaService) {
    std::vector<std::string> events;
    Server server;
    server.AddServiceExtension(std::make_unique<EchoServiceExtension>(&events));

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
    server.AddServiceExtension(std::make_unique<EchoServiceExtension>(nullptr, /*conflict_http=*/true));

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

} // namespace
} // namespace kv_cache_manager

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
