#include <atomic>
#include <future>
#include <grpcpp/grpcpp.h>
#include <grpcpp/support/client_interceptor.h>
#include <mutex>
#include <set>
#include <stdexcept>

#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/service/proxy/meta_forwarder.h"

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
    explicit Backend(int64_t length = 1) : length_(length) {}
    Gate hold;
    std::mutex mutex;
    std::set<std::string> peers;
    std::set<std::string> epochs;
    grpc::Status GetCacheLocationLen(grpc::ServerContext *context,
                                     const proto::meta::GetCacheLocationLenRequest *request,
                                     proto::meta::GetCacheLocationLenResponse *response) override {
        {
            std::lock_guard lock(mutex);
            peers.insert(context->peer());
            const auto epoch = context->client_metadata().find("kvcm-leader-epoch");
            if (epoch != context->client_metadata().end()) {
                epochs.emplace(epoch->second.data(), epoch->second.size());
            }
        }
        if (request->session_id() == "hold") {
            hold.Pause();
        }
        response->mutable_header()->mutable_status()->set_code(proto::meta::OK);
        response->set_cache_location_len(length_);
        return grpc::Status::OK;
    }

private:
    const int64_t length_;
};
} // namespace

class MetaForwarderTest : public TESTBASE, public ::testing::WithParamInterface<std::pair<size_t, size_t>> {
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
        std::shared_ptr<proto::meta::MetaService::Stub> stub = proto::meta::MetaService::NewStub(channel);
        forwarder.peers_[0] = {endpoint_,
                               std::vector<std::shared_ptr<proto::meta::MetaService::Stub>>(GetParam().first, stub)};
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

TEST_P(MetaForwarderTest, CloseCancelsAnAdmittedCallBeforeAsyncStartReturns) {
    MetaForwarder forwarder(routes_, {}, 60s, 2, GetParam().first, GetParam().second);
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

TEST_P(MetaForwarderTest, StartingCallReservesCapacityWithoutBlockingOtherSenders) {
    MetaForwarder forwarder(routes_, {}, 60s, 1, GetParam().first, GetParam().second);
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

TEST_P(MetaForwarderTest, CompletionCanRunWhileAnotherCallStarts) {
    MetaForwarder forwarder(routes_, {}, 60s, 2, GetParam().first, GetParam().second);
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

TEST_P(MetaForwarderTest, ConcurrentRepliesUseDistinctConnectionsAndKeepRoutingMetadata) {
    MetaForwarder forwarder(routes_, {}, 60s, 32, GetParam().first, GetParam().second);
    std::vector<std::unique_ptr<Query>> queries;
    for (size_t i = 0; i < 16; ++i) {
        queries.push_back(std::make_unique<Query>("query-" + std::to_string(i)));
        queries.back()->Send(forwarder);
    }
    for (auto &query : queries) {
        EXPECT_TRUE(query->result.get().ok());
        EXPECT_EQ(proto::meta::OK, query->response.header().status().code());
        EXPECT_EQ(1, query->response.cache_location_len());
    }
    std::lock_guard lock(backend_.mutex);
    EXPECT_EQ(GetParam().first, backend_.peers.size());
    EXPECT_EQ(std::set<std::string>({"1"}), backend_.epochs);
}

TEST_P(MetaForwarderTest, EndpointChangeReplacesPoolWithoutDroppingAdmittedCalls) {
    Backend replacement(2);
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&replacement);
    auto server = builder.BuildAndStart();
    ASSERT_TRUE(server);
    MetaForwarder forwarder(routes_, {}, 60s, 32, GetParam().first, GetParam().second);
    Query held("hold");
    held.Send(forwarder);
    const auto entered = backend_.hold.entered_future.wait_for(2s);
    const bool updated =
        routes_.Report({0, "backend", 1, 2, "127.0.0.1:" + std::to_string(port), true, 2}, RoutingTable::Clock::now());
    std::vector<std::unique_ptr<Query>> queries;
    for (size_t i = 0; i < 16; ++i) {
        queries.push_back(std::make_unique<Query>("replacement-" + std::to_string(i)));
        queries.back()->Send(forwarder);
    }
    for (auto &query : queries) {
        EXPECT_TRUE(query->result.get().ok());
        EXPECT_EQ(2, query->response.cache_location_len());
    }
    backend_.hold.release.set_value();
    EXPECT_EQ(std::future_status::ready, entered);
    EXPECT_TRUE(updated);
    EXPECT_TRUE(held.result.get().ok());
    EXPECT_EQ(1, held.response.cache_location_len());
    {
        std::lock_guard lock(replacement.mutex);
        EXPECT_EQ(GetParam().first, replacement.peers.size());
        EXPECT_EQ(std::set<std::string>({"2"}), replacement.epochs);
    }
    server->Shutdown();
}

TEST_P(MetaForwarderTest, RejectsEmptyDownstreamPools) {
    EXPECT_THROW(MetaForwarder(routes_, {}, 60s, 32, 0, 1), std::invalid_argument);
    EXPECT_THROW(MetaForwarder(routes_, {}, 60s, 32, 1, 0), std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(
    DownstreamPools,
    MetaForwarderTest,
    ::testing::Values(std::make_pair(1u, 1u), std::make_pair(4u, 1u), std::make_pair(1u, 4u), std::make_pair(4u, 4u)));
} // namespace kv_cache_manager
