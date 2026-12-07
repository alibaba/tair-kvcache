#include <atomic>
#include <future>
#include <grpcpp/grpcpp.h>
#include <grpcpp/support/client_interceptor.h>
#include <initializer_list>

#include "src/master/common/unittest.h"
#include "src/master/service/proxy/meta_forwarder.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;

// Pause inside gRPC's Async RPC setup, before ClientContext acquires its call.
struct Gate {
    std::promise<void> entered;
    std::future<void> entered_future{entered.get_future()};
    std::promise<void> release;
    std::shared_future<void> released{release.get_future().share()};
    void Pause() {
        entered.set_value();
        released.wait();
    }
};

class PauseStart final : public grpc::experimental::ClientInterceptorFactoryInterface {
public:
    PauseStart(Gate &gate, size_t index) : gate_(gate), index_(index) {}
    grpc::experimental::Interceptor *CreateClientInterceptor(grpc::experimental::ClientRpcInfo *) override {
        if (calls_.fetch_add(1) == index_) {
            gate_.Pause();
        }
        return nullptr;
    }

private:
    Gate &gate_;
    const size_t index_;
    std::atomic<size_t> calls_{0};
};

struct Query {
    proto::meta::GetCacheLocationLenRequest request;
    proto::meta::GetCacheLocationLenResponse response;
    std::promise<grpc::Status> done;
    std::future<grpc::Status> result{done.get_future()};
    explicit Query(const std::string &session = "session") { request.set_session_id(session); }
    void Send(MetaForwarder &forwarder) {
        forwarder.Forward(request, response, std::chrono::system_clock::now() + 5s, [this](grpc::Status status) {
            done.set_value(std::move(status));
        });
    }
};

class Backend final : public proto::meta::MetaService::Service {
public:
    Gate hold;
    std::atomic<unsigned> report_calls{0};
    grpc::Status ReportEvent(grpc::ServerContext *,
                             const proto::meta::ReportEventRequest *,
                             proto::meta::ReportEventResponse *response) override {
        ++report_calls;
        response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
        return grpc::Status::OK;
    }
    grpc::Status GetCacheLocationLen(grpc::ServerContext *,
                                     const proto::meta::GetCacheLocationLenRequest *request,
                                     proto::meta::GetCacheLocationLenResponse *response) override {
        if (request->session_id() == "hold") {
            hold.Pause();
        }
        response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
        response->set_cache_location_len(1);
        return grpc::Status::OK;
    }
};
} // namespace

class MetaForwarderTest : public TESTBASE {
protected:
    void SetUp() override {
        grpc::ServerBuilder builder;
        int port = 0;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&backend_);
        server_ = builder.BuildAndStart();
        ASSERT_TRUE(server_);
        endpoint_ = "127.0.0.1:" + std::to_string(port);
        ASSERT_TRUE(routes_.Report({0, "backend", 1, 1, endpoint_, true, 1}, RoutingTable::Clock::now()));
    }
    void TearDown() override { server_->Shutdown(); }

    void PauseCall(MetaForwarder &forwarder, Gate &gate, size_t index = 0) {
        std::vector<std::unique_ptr<grpc::experimental::ClientInterceptorFactoryInterface>> factories;
        factories.push_back(std::make_unique<PauseStart>(gate, index));
        auto channel = grpc::experimental::CreateCustomChannelWithInterceptors(
            endpoint_, grpc::InsecureChannelCredentials(), {}, std::move(factories));
        forwarder.peers_[0] = {endpoint_, proto::meta::MetaService::NewStub(channel)};
    }
    size_t Inflight(MetaForwarder &forwarder) {
        std::lock_guard lock(forwarder.mutex_);
        return forwarder.inflight_.size();
    }

    RoutingTable routes_{std::make_shared<HashBucketPolicy>()};
    Backend backend_;
    std::unique_ptr<grpc::Server> server_;
    std::string endpoint_;
};

TEST_F(MetaForwarderTest, RejectsInvalidReportEventBatchesBeforeForwardingToEitherPartition) {
    using namespace proto::meta;
    RoutingTable routes(std::make_shared<HashBucketPolicy>());
    const auto now = RoutingTable::Clock::now();
    ASSERT_TRUE(routes.Report({0, "zero", 2, 1, endpoint_, true, 1}, now));
    ASSERT_TRUE(routes.Report({1, "one", 2, 1, endpoint_, true, 1}, now));

    MetaForwarder forwarder(routes, {}, 60s, 2);
    ReportEventRequest request;
    request.set_host_ip_port("10.0.8.2:32000@0");
    request.set_instance_id("instance");
    request.set_storage_type(ST_EVENT_REPORT_L2);
    auto send = [&] {
        ReportEventResponse response;
        std::promise<grpc::Status> done;
        forwarder.Forward(request, response, std::chrono::system_clock::now() + 5s,
                          [&](grpc::Status status) { done.set_value(std::move(status)); });
        EXPECT_TRUE(done.get_future().get().ok());
        return response;
    };

    // A valid heartbeat from this reporter reaches both role zero and its data partition.
    auto *heartbeat = request.add_events();
    heartbeat->set_event_type(EVENT_HEARTBEAT);
    heartbeat->mutable_heartbeat();
    ASSERT_EQ(OK, send().header().status().code());
    ASSERT_EQ(2u, backend_.report_calls.load());

    auto reject = [&](std::initializer_list<ReportEventType> types, const char *message) {
        request.clear_events();
        for (auto type : types) {
            request.add_events()->set_event_type(type);
        }
        const auto response = send();
        EXPECT_EQ(INVALID_ARGUMENT, response.header().status().code());
        EXPECT_EQ(message, response.header().status().message());
        EXPECT_EQ(0, response.item_results_size());
        EXPECT_EQ(2u, backend_.report_calls.load());
    };
    const char *snapshot_delta = "snapshot and delta mutations must use separate ReportEvent requests";
    reject({EVENT_HOST_DOWN, EVENT_BLOCK_ADD}, "host-down must be the only event in a ReportEvent request");
    reject({EVENT_NODE_REGISTER, EVENT_BLOCK_SNAPSHOT, EVENT_BLOCK_ADD}, snapshot_delta);
    reject({EVENT_HEARTBEAT, EVENT_BLOCK_SNAPSHOT, EVENT_BLOCK_DELETE}, snapshot_delta);
    reject({EVENT_NODE_REGISTER, EVENT_BLOCK_SNAPSHOT, EVENT_BLOCK_SNAPSHOT},
           "a ReportEvent request may contain only one complete snapshot");
    reject({EVENT_BLOCK_SNAPSHOT, EVENT_BLOCK_ADD}, snapshot_delta);

    request.clear_storage_type();
    reject({EVENT_HEARTBEAT}, "storage_type is required");
    request.clear_instance_id();
    reject({}, "invalid instance_id or host_ip_port");
}

TEST_F(MetaForwarderTest, CloseCancelsAnAdmittedCallBeforeAsyncStartReturns) {
    MetaForwarder forwarder(routes_, {}, 60s, 2);
    Gate gate;
    PauseCall(forwarder, gate);
    Query first;
    auto sender = std::async(std::launch::async, [&] { first.Send(forwarder); });
    const auto entered = gate.entered_future.wait_for(2s);
    auto close = std::async(std::launch::async, [&] { forwarder.Close(); });
    const auto closed = close.wait_for(1s);
    // Always release the sender before asserting, including with the old implementation.
    gate.release.set_value();
    sender.get();
    close.get();
    EXPECT_EQ(std::future_status::ready, entered);
    EXPECT_EQ(std::future_status::ready, closed);
    EXPECT_EQ(grpc::StatusCode::CANCELLED, first.result.get().error_code());
    EXPECT_EQ(0u, Inflight(forwarder));
    Query rejected;
    rejected.Send(forwarder);
    EXPECT_TRUE(rejected.result.get().ok());
    EXPECT_EQ(proto::meta::SERVICE_NOT_READY, rejected.response.header().status().code());
}

TEST_F(MetaForwarderTest, StartingCallReservesCapacityWithoutBlockingOtherSenders) {
    MetaForwarder forwarder(routes_, {}, 60s, 1);
    Gate gate;
    PauseCall(forwarder, gate);
    Query first;
    Query second;
    auto sender = std::async(std::launch::async, [&] { first.Send(forwarder); });
    const auto entered = gate.entered_future.wait_for(2s);
    auto other = std::async(std::launch::async, [&] { second.Send(forwarder); });
    const auto rejected = second.result.wait_for(1s);
    gate.release.set_value();
    sender.get();
    other.get();
    EXPECT_EQ(std::future_status::ready, entered);
    EXPECT_EQ(std::future_status::ready, rejected);
    EXPECT_TRUE(first.result.get().ok());
    EXPECT_TRUE(second.result.get().ok());
    EXPECT_EQ(proto::meta::SERVICE_BUSY, second.response.header().status().code());
    EXPECT_EQ(0u, Inflight(forwarder));
    Query next;
    next.Send(forwarder);
    EXPECT_TRUE(next.result.get().ok());
    EXPECT_EQ(proto::meta::OK, next.response.header().status().code());
    EXPECT_EQ(1, next.response.cache_location_len());
}

TEST_F(MetaForwarderTest, CompletionCanRunWhileAnotherCallStarts) {
    MetaForwarder forwarder(routes_, {}, 60s, 2);
    Gate gate;
    PauseCall(forwarder, gate, 1);
    Query first("hold");
    first.Send(forwarder);
    const auto received = backend_.hold.entered_future.wait_for(2s);
    Query second;
    auto sender = std::async(std::launch::async, [&] { second.Send(forwarder); });
    const auto entered = gate.entered_future.wait_for(2s);
    backend_.hold.release.set_value();
    const auto completed = first.result.wait_for(1s);
    gate.release.set_value();
    sender.get();
    EXPECT_EQ(std::future_status::ready, received);
    EXPECT_EQ(std::future_status::ready, entered);
    EXPECT_EQ(std::future_status::ready, completed);
    EXPECT_TRUE(first.result.get().ok());
    EXPECT_TRUE(second.result.get().ok());
    EXPECT_EQ(0u, Inflight(forwarder));
}

} // namespace kv_cache_manager
