#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "kv_cache_manager/client/src/kv_meta_object_client_impl.h"
#include "src/master/common/unittest.h"
#include "src/master/data_storage/kv_meta_uri.h"
#include "stub.h"

namespace kv_cache_manager {
namespace {

static_assert(kKvMetaObjectClientApiVersion == 3);

TEST(KvMetaObjectClientVersionTest, SharedLibraryExportsHeaderCapabilityVersion) {
    EXPECT_EQ(GetKvMetaObjectClientApiVersion(), kKvMetaObjectClientApiVersion);
    EXPECT_EQ(GetKvMetaObjectTransferStateVersion(), 1);
    EXPECT_EQ(GetKvMetaObjectAddressUpdateVersion(), 1);
}

enum class ThrowMode {
    NONE,
    STANDARD,
    UNKNOWN
};

void ThrowIfRequested(ThrowMode mode) {
    if (mode == ThrowMode::STANDARD) {
        throw std::runtime_error("injected provider detail");
    }
    if (mode == ThrowMode::UNKNOWN) {
        throw 7;
    }
}

KvMetaValueLocation MakeLocation(const std::string &uri, std::uint64_t size) {
    KvMetaValueLocation location;
    location.type = uri.rfind("pace://", 0) == 0 ? KvMetaStorageType::TAIR_MEMPOOL : KvMetaStorageType::UNSPECIFIED;
    location.value_size = size;
    location.location_specs.push_back({"value", uri});
    return location;
}

std::string PaceUri(std::uint64_t offset, std::uint64_t size) {
    return "pace://pace/" + std::to_string(offset) + "?media_type=0&node_id=1&range_id=0&size=" + std::to_string(size);
}

BlockBuffer MakeBuffer(void *base, std::size_t size) {
    BlockBuffer buffer;
    buffer.iovs.push_back({MemoryType::CPU, base, size, false});
    return buffer;
}

KvMetaObjectClientConfig MakeStaticallyValidCreateConfig() {
    KvMetaObjectClientConfig config;
    config.metadata.instance_id = "metadata-instance";
    config.metadata.call_timeout_ms = 1;
    config.instance_group = "metadata-group";
    config.transfer_client_config = R"({
        "instance_group": "metadata-group",
        "instance_id": "metadata-instance",
        "block_size": 1,
        "sdk_config": {
            "thread_num": 2,
            "queue_size": 64,
            "sdk_backend_configs": [],
            "timeout_config": {
                "get_timeout_ms": 10,
                "put_timeout_ms": 10
            }
        },
        "location_spec_infos": {"value": 1}
    })";
    config.transfer_init_params.role_type = RoleType::WORKER;
    config.transfer_init_params.self_location_spec_name = "value";
    config.write_timeout_seconds = 1;
    return config;
}

class FakeKvMetaClient : public KvMetaClient {
public:
    ClientErrorCode UpdateAddresses(const std::vector<std::string> &addresses) override {
        ++update_calls;
        updated_addresses = addresses;
        if (update_hook) {
            update_hook();
        }
        return update_ec;
    }
    std::pair<ClientErrorCode, std::string>
    RegisterInstance(const std::string &, const std::string &, const std::string &) override {
        return {ER_OK, "[]"};
    }

    std::pair<ClientErrorCode, KvMetaInstanceInfo> GetInstanceInfo(const std::string &) override { return {ER_OK, {}}; }

    std::pair<ClientErrorCode, KvMetaGetResult> Get(const std::string &trace_id,
                                                    const std::vector<std::string> &keys) override {
        ++get_calls;
        ThrowIfRequested(get_throw);
        get_trace = trace_id;
        gotten_keys = keys;
        return {get_ec, get_result};
    }

    std::pair<ClientErrorCode, KvMetaGetResult> GetWithDeadline(const std::string &trace_id,
                                                                const std::vector<std::string> &keys,
                                                                std::chrono::steady_clock::time_point) override {
        return Get(trace_id, keys);
    }

    std::pair<ClientErrorCode, KvMetaStartWriteResult> StartWrite(const std::string &trace_id,
                                                                  const std::vector<std::string> &keys,
                                                                  const std::vector<std::uint64_t> &value_sizes,
                                                                  std::int32_t write_timeout_seconds) override {
        ++start_calls;
        ThrowIfRequested(start_throw);
        start_trace = trace_id;
        started_keys = keys;
        started_sizes = value_sizes;
        started_timeout_seconds = write_timeout_seconds;
        return {start_ec, start_result};
    }

    ClientErrorCode FinishWrite(const std::string &trace_id,
                                const std::string &write_session_id,
                                const std::vector<bool> &success_keys) override {
        ++finish_calls;
        attempts.emplace_back(write_session_id, success_keys);
        if (finish_hook) {
            finish_hook();
        }
        ThrowIfRequested(finish_throw);
        finish_trace = trace_id;
        finished_session = write_session_id;
        finished_keys = success_keys;
        return finish_ec;
    }

    ClientErrorCode Remove(const std::string &trace_id, const std::vector<std::string> &keys) override {
        ++remove_calls;
        ThrowIfRequested(remove_throw);
        remove_trace = trace_id;
        removed_keys = keys;
        return remove_ec;
    }

    ClientErrorCode get_ec{ER_OK};
    ClientErrorCode update_ec{ER_OK};
    int update_calls{0};
    std::vector<std::string> updated_addresses;
    std::function<void()> update_hook;
    std::function<void()> finish_hook;
    std::function<ClientErrorCode(std::chrono::steady_clock::time_point)> rollback_hook;

    ClientErrorCode FinishWriteWithDeadline(const std::string &trace, const std::string &session,
                                            const std::vector<bool> &mask,
                                            std::chrono::steady_clock::time_point deadline) override {
        if (rollback_hook) return rollback_hook(deadline);
        return FinishWrite(trace, session, mask);
    }
    ClientErrorCode start_ec{ER_OK};
    ClientErrorCode finish_ec{ER_OK};
    ClientErrorCode remove_ec{ER_OK};
    ThrowMode get_throw{ThrowMode::NONE};
    ThrowMode start_throw{ThrowMode::NONE};
    ThrowMode finish_throw{ThrowMode::NONE};
    ThrowMode remove_throw{ThrowMode::NONE};
    KvMetaGetResult get_result;
    KvMetaStartWriteResult start_result;
    int get_calls{0};
    int start_calls{0};
    int finish_calls{0};
    std::vector<std::pair<std::string, std::vector<bool>>> attempts;
    int remove_calls{0};
    std::string get_trace;
    std::string start_trace;
    std::string finish_trace;
    std::string remove_trace;
    std::vector<std::string> gotten_keys;
    std::vector<std::string> started_keys;
    std::vector<std::uint64_t> started_sizes;
    std::int32_t started_timeout_seconds{0};
    std::string finished_session;
    std::vector<bool> finished_keys;
    std::vector<std::string> removed_keys;
};

struct BlockingStartControl {
    std::mutex mutex;
    std::condition_variable condition;
    bool entered{false};
    std::size_t entered_count{0};
    bool released{false};
};

class BlockingStartKvMetaClient final : public FakeKvMetaClient {
public:
    explicit BlockingStartKvMetaClient(std::shared_ptr<BlockingStartControl> control) : control_(std::move(control)) {}

    std::pair<ClientErrorCode, KvMetaStartWriteResult> StartWrite(const std::string &,
                                                                  const std::vector<std::string> &,
                                                                  const std::vector<std::uint64_t> &,
                                                                  std::int32_t) override {
        std::unique_lock<std::mutex> lock(control_->mutex);
        control_->entered = true;
        ++control_->entered_count;
        control_->condition.notify_all();
        control_->condition.wait(lock, [&]() { return control_->released; });
        return {ER_SERVICE_NOT_READY, {}};
    }

private:
    std::shared_ptr<BlockingStartControl> control_;
};

class FakeKvMetaTransferClient final : public KvMetaTransferClient {
public:
    bool SupportsTransferRanges() const override { return true; }
    ClientErrorCode LoadObjects(const UriStrVec &uris,
                                const std::vector<std::uint64_t> &value_sizes,
                                const BlockBuffers &buffers) override {
        ++load_calls;
        ThrowIfRequested(load_throw);
        if (load_hook) {
            load_hook();
        }
        loaded_uris = uris;
        loaded_sizes = value_sizes;
        loaded_buffer_count = buffers.size();
        loaded_bases.clear();
        for (const auto &buffer : buffers) {
            loaded_bases.push_back(buffer.iovs.empty() ? nullptr : buffer.iovs.front().base);
        }
        return load_ec;
    }

    std::pair<ClientErrorCode, UriStrVec> SaveObjects(const UriStrVec &uris,
                                                      const std::vector<std::uint64_t> &value_sizes,
                                                      const BlockBuffers &buffers) override {
        ++save_calls;
        ThrowIfRequested(save_throw);
        saved_uris = uris;
        saved_sizes = value_sizes;
        saved_buffer_count = buffers.size();
        saved_bases.clear();
        for (const auto &buffer : buffers) {
            saved_bases.push_back(buffer.iovs.empty() ? nullptr : buffer.iovs.front().base);
        }
        return {save_ec, actual_uris.empty() ? uris : actual_uris};
    }

    WriteDrainProbe late_drain;
    std::pair<ClientErrorCode, UriStrVec> SaveWithDrain(
        const UriStrVec &uris, const std::vector<std::uint64_t> &sizes, const BlockBuffers &buffers,
        WriteDrainProbe &probe) override {
        probe = late_drain;
        return SaveObjects(uris, sizes, buffers);
    }

    ClientErrorCode load_ec{ER_OK};
    ClientErrorCode save_ec{ER_OK};
    ThrowMode load_throw{ThrowMode::NONE};
    ThrowMode save_throw{ThrowMode::NONE};
    std::function<void()> load_hook;
    UriStrVec actual_uris;
    int load_calls{0};
    int save_calls{0};
    UriStrVec loaded_uris;
    UriStrVec saved_uris;
    std::vector<std::uint64_t> loaded_sizes;
    std::vector<std::uint64_t> saved_sizes;
    std::vector<void *> loaded_bases;
    std::vector<void *> saved_bases;
    std::size_t loaded_buffer_count{0};
    std::size_t saved_buffer_count{0};
};

class KvMetaObjectClientTest : public TESTBASE {
protected:
    void SetUp() override {
        auto metadata = std::make_unique<FakeKvMetaClient>();
        metadata_ = metadata.get();
        auto transfer = std::make_unique<FakeKvMetaTransferClient>();
        transfer_ = transfer.get();
        client_ = std::make_unique<KvMetaObjectClientImpl>(std::move(metadata), std::move(transfer), 1024, 30);
        buffers_ = {MakeBuffer(first_, sizeof(first_)), MakeBuffer(second_, sizeof(second_))};
        sizes_ = {sizeof(first_), sizeof(second_)};
        keys_ = {"first", "second"};
    }

    char first_[5]{1, 2, 3, 4, 5};
    char second_[9]{9, 8, 7, 6, 5, 4, 3, 2, 1};
    std::vector<std::string> keys_;
    std::vector<std::uint64_t> sizes_;
    BlockBuffers buffers_;
    FakeKvMetaClient *metadata_{nullptr};
    FakeKvMetaTransferClient *transfer_{nullptr};
    std::unique_ptr<KvMetaObjectClientImpl> client_;
};

TEST_F(KvMetaObjectClientTest, MetadataReportsHitMissAndFailureWithoutPayloadIo) {
    metadata_->get_result = {{true}, {{KvMetaStorageType::TAIR_MEMPOOL, 17, {}}}};
    auto [hit_ec, hit] = client_->GetObjectMeta("first", 100, "meta-hit");
    ASSERT_EQ(ER_OK, hit_ec);
    ASSERT_TRUE(hit);
    EXPECT_EQ(17, hit->SizeBytes());
    EXPECT_EQ("meta-hit", metadata_->get_trace);

    metadata_->get_result = {{false}, {{}}};
    auto [miss_ec, miss] = client_->GetObjectMeta("absent", 100, "meta-miss");
    EXPECT_EQ(ER_OK, miss_ec);
    EXPECT_FALSE(miss);

    metadata_->get_ec = ER_SDK_TIMEOUT;
    auto [error_ec, failed] = client_->GetObjectMeta("first", 100, "meta-timeout");
    EXPECT_EQ(ER_SDK_TIMEOUT, error_ec);
    EXPECT_FALSE(failed);
    EXPECT_EQ(ER_INVALID_PARAMS, client_->GetObjectMeta("first", 0, "").first);

    client_->Close();
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client_->GetObjectMeta("first", 100, "").first);
}

TEST_F(KvMetaObjectClientTest, LoadFromMetaOnlyTransfersTheValidatedLocation) {
    const auto size = sizeof(first_);
    const auto uri = PaceUri(1, size);
    metadata_->get_result = {{true}, {MakeLocation(uri, size)}};
    auto [ec, meta] = client_->GetObjectMeta("first", 100, "single-read");
    ASSERT_EQ(ER_OK, ec);
    ASSERT_TRUE(meta);
    EXPECT_EQ("single-read", metadata_->get_trace);

    EXPECT_EQ(ER_INVALID_LOCAL_BUFFERS, client_->LoadFromMeta(*meta, buffers_[1], "wrong-size").ec);
    auto other = std::make_unique<KvMetaObjectClientImpl>(
        std::make_unique<FakeKvMetaClient>(), std::make_unique<FakeKvMetaTransferClient>(), 1024, 30);
    EXPECT_EQ(ER_INVALID_PARAMS, other->LoadFromMeta(*meta, buffers_[0], "wrong-client").ec);
    EXPECT_EQ(0, transfer_->load_calls);

    metadata_->get_ec = ER_CONNECT_FAIL;
    const auto loaded = client_->LoadFromMeta(*meta, buffers_[0], "single-read");
    EXPECT_EQ(ER_OK, loaded.ec);
    EXPECT_FALSE(loaded.data_transfer_may_be_inflight);
    EXPECT_EQ(1, metadata_->get_calls);
    EXPECT_EQ(1, transfer_->load_calls);
    EXPECT_EQ((UriStrVec{uri}), transfer_->loaded_uris);

    transfer_->load_ec = ER_SDK_TIMEOUT_BUFFER_SAFE;
    const auto safe = client_->LoadFromMeta(*meta, buffers_[0], "safe-timeout");
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, safe.ec);
    EXPECT_FALSE(safe.data_transfer_may_be_inflight);
    transfer_->load_ec = ER_SDKREAD_ERROR;
    EXPECT_TRUE(client_->LoadFromMeta(*meta, buffers_[0], "unknown-timeout").data_transfer_may_be_inflight);
    EXPECT_EQ(1, metadata_->get_calls);
}

TEST_F(KvMetaObjectClientTest, MetadataAddressUpdateRetainsTheTransferClient) {
    EXPECT_EQ(ER_OK, client_->UpdateMetadataAddresses({"new-metadata:50051"}));
    EXPECT_EQ(1, metadata_->update_calls);
    EXPECT_EQ((std::vector<std::string>{"new-metadata:50051"}), metadata_->updated_addresses);
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(0, transfer_->load_calls);
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    EXPECT_EQ(ER_OK, client_->LoadObjects("existing-transfer", keys_, sizes_, buffers_));
    EXPECT_EQ(1, transfer_->load_calls);
    EXPECT_EQ((std::vector<void *>{first_, second_}), transfer_->loaded_bases);
}

TEST(KvMetaObjectClientDependencyTest, CloseDrainsAnAdmittedMetadataAddressUpdate) {
    using namespace std::chrono_literals;
    auto control = std::make_shared<BlockingStartControl>();
    auto metadata = std::make_unique<FakeKvMetaClient>();
    metadata->update_hook = [control]() {
        std::unique_lock<std::mutex> lock(control->mutex);
        control->entered = true;
        control->condition.notify_all();
        control->condition.wait(lock, [&]() { return control->released; });
    };
    KvMetaObjectClientImpl client(std::move(metadata), std::make_unique<FakeKvMetaTransferClient>(), 1024, 30);
    auto update = std::async(std::launch::async, [&]() { return client.UpdateMetadataAddresses({"new:50051"}); });
    bool entered = false;
    {
        std::unique_lock<std::mutex> lock(control->mutex);
        entered = control->condition.wait_for(lock, 2s, [&]() { return control->entered; });
        if (!entered) {
            control->released = true;
            control->condition.notify_all();
        }
    }
    ASSERT_TRUE(entered);
    auto close = std::async(std::launch::async, [&]() { client.Close(); });
    EXPECT_EQ(std::future_status::timeout, close.wait_for(50ms));
    {
        std::lock_guard<std::mutex> lock(control->mutex);
        control->released = true;
        control->condition.notify_all();
    }
    EXPECT_EQ(ER_OK, update.get());
    EXPECT_EQ(std::future_status::ready, close.wait_for(2s));
    close.get();
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.UpdateMetadataAddresses({"after-close:50051"}));
}

TEST_F(KvMetaObjectClientTest, WriteErrorsDistinguishMetadataFailureFromUnconfirmedTransfer) {
    metadata_->start_ec = ER_INVALID_GRPCSTATUS;
    auto result = client_->SaveObjectsWithTransferState("start-failed", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_INVALID_GRPCSTATUS);
    EXPECT_FALSE(result.data_transfer_may_be_inflight);
    EXPECT_EQ(transfer_->save_calls, 0);

    metadata_->start_ec = ER_OK;
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    metadata_->finish_ec = ER_INVALID_GRPCSTATUS;
    result = client_->SaveObjectsWithTransferState("commit-failed", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_INVALID_GRPCSTATUS);
    EXPECT_FALSE(result.data_transfer_may_be_inflight);
    EXPECT_EQ(transfer_->save_calls, 1);

    // An unconfirmed transfer must not send an abort RPC at all.
    transfer_->save_ec = ER_SDKWRITE_ERROR;
    result = client_->SaveObjectsWithTransferState("transfer-failed", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_SDKWRITE_ERROR);
    EXPECT_TRUE(result.data_transfer_may_be_inflight);
    EXPECT_EQ(metadata_->finish_calls, 1);
    transfer_->save_ec = ER_OK;
    metadata_->finish_throw = ThrowMode::STANDARD;
    result = client_->SaveObjectsWithTransferState("commit-threw", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_INVALID_GRPCSTATUS);
    EXPECT_FALSE(result.data_transfer_may_be_inflight);
}

TEST_F(KvMetaObjectClientTest, ReadErrorsRetainUncertaintyOnlyAfterDataPlaneDispatch) {
    metadata_->get_ec = ER_INVALID_GRPCSTATUS;
    auto result = client_->LoadObjectsWithTransferState("get-failed", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_INVALID_GRPCSTATUS);
    EXPECT_FALSE(result.data_transfer_may_be_inflight);
    EXPECT_EQ(transfer_->load_calls, 0);
    metadata_->get_ec = ER_OK;
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    transfer_->load_ec = ER_SDKREAD_ERROR;
    result = client_->LoadObjectsWithTransferState("transfer-failed", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_SDKREAD_ERROR);
    EXPECT_TRUE(result.data_transfer_may_be_inflight);
    transfer_->load_ec = ER_SDK_TIMEOUT;
    result = client_->LoadObjectsWithTransferState("transfer-timeout", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_SDK_TIMEOUT);
    EXPECT_TRUE(result.data_transfer_may_be_inflight);
    transfer_->load_throw = ThrowMode::STANDARD;
    result = client_->LoadObjectsWithTransferState("transfer-threw", keys_, sizes_, buffers_);
    EXPECT_TRUE(result.data_transfer_may_be_inflight);
    transfer_->load_throw = ThrowMode::UNKNOWN;
    result = client_->LoadObjectsWithTransferState("transfer-threw-unknown", keys_, sizes_, buffers_);
    EXPECT_TRUE(result.data_transfer_may_be_inflight);
    transfer_->load_throw = ThrowMode::NONE;
    transfer_->load_ec = ER_OK;
    result = client_->LoadObjectsWithTransferState("retry-succeeded", keys_, sizes_, buffers_);
    EXPECT_EQ(result.ec, ER_OK);
    EXPECT_FALSE(result.data_transfer_may_be_inflight);
}

TEST_F(KvMetaObjectClientTest, BufferSafeReadFailuresPreserveClientReuse) {
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    for (const auto ec : {ER_SDK_ERROR_BUFFER_SAFE, ER_SDK_TIMEOUT_BUFFER_SAFE}) {
        transfer_->load_ec = ec;
        const auto result = client_->LoadObjectsWithTransferState("safe-read-failure", keys_, sizes_, buffers_);
        EXPECT_EQ(ec, result.ec);
        EXPECT_FALSE(result.data_transfer_may_be_inflight);
        EXPECT_EQ(0, metadata_->start_calls);
        EXPECT_EQ(0, metadata_->finish_calls);

        transfer_->load_ec = ER_OK;
        const auto retry = client_->LoadObjectsWithTransferState("read-retry", keys_, sizes_, buffers_);
        EXPECT_EQ(ER_OK, retry.ec);
        EXPECT_FALSE(retry.data_transfer_may_be_inflight);
    }
    EXPECT_EQ(4, transfer_->load_calls);
    metadata_->start_result.write_session_id = "after-safe-read";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = metadata_->get_result.locations;
    const auto write = client_->SaveObjectsWithTransferState("write-after-read-failure", keys_, sizes_, buffers_);
    EXPECT_EQ(ER_OK, write.ec);
    EXPECT_FALSE(write.data_transfer_may_be_inflight);
    EXPECT_EQ(1, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ((std::vector<bool>{true, true}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, LateDrainRollsBackTheOriginalSessionWhileCloseWaits) {
    using namespace std::chrono_literals;
    metadata_->start_result.write_session_id = "original";
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    transfer_->save_ec = ER_SDK_TIMEOUT_BUFFER_SAFE;
    auto drained = std::make_shared<std::atomic<bool>>(false);
    transfer_->late_drain = [drained] { return drained->load(); };
    std::atomic<int> finishes{0};
    metadata_->finish_hook = [&] {
        EXPECT_TRUE(drained->load());
        EXPECT_EQ("original", metadata_->attempts.back().first);
        EXPECT_EQ(std::vector<bool>{false}, metadata_->attempts.back().second);
        ++finishes;
    };
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, client_->SaveObjects("late", keys_, sizes_, buffers_));
    EXPECT_EQ(1, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->start_calls);
    auto closing = std::async(std::launch::async, [this] { client_->Close(); });
    EXPECT_EQ(closing.wait_for(50ms), std::future_status::timeout);
    EXPECT_EQ(finishes.load(), 0);
    drained->store(true);
    EXPECT_EQ(closing.wait_for(2s), std::future_status::ready);
    closing.get();
    EXPECT_EQ(finishes.load(), 1);
}

thread_local int rejected_rollbacks = 0;
void RejectRollback(KvMetaObjectClientImpl *, KvMetaObjectClientImpl::PendingRollback) {
    ++rejected_rollbacks;
    throw std::bad_alloc();
}

TEST_F(KvMetaObjectClientTest, RollbackEnqueueFailurePreservesLocalBufferSafety) {
    rejected_rollbacks = 0;
    Stub stub;
    stub.set(ADDR(KvMetaObjectClientImpl, DeferRollback), RejectRollback);
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    transfer_->late_drain = [] { return true; };
    for (auto ec : {ER_SDK_ERROR_BUFFER_SAFE, ER_SDK_TIMEOUT_BUFFER_SAFE}) {
        metadata_->start_result.write_session_id = std::to_string(ec);
        transfer_->save_ec = ec;
        const auto result = client_->SaveObjectsWithTransferState("late", keys_, sizes_, buffers_);
        EXPECT_EQ(ec, result.ec);
        EXPECT_FALSE(result.data_transfer_may_be_inflight);
        EXPECT_FALSE(client_->rollback_worker_.joinable());
        EXPECT_EQ(0, metadata_->finish_calls);
    }
    EXPECT_EQ(2, rejected_rollbacks);
}

TEST_F(KvMetaObjectClientTest, CloseBoundsInflightRollbackRetryAndBacklog) {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    transfer_->save_ec = ER_SDK_TIMEOUT_BUFFER_SAFE;
    transfer_->late_drain = [] { return true; };
    std::promise<void> started;
    std::vector<Clock::time_point> deadlines;
    metadata_->rollback_hook = [&](Clock::time_point deadline) {
        deadlines.push_back(deadline);
        if (deadlines.size() == 1) {
            started.set_value();
            std::this_thread::sleep_for(250ms);
            return ER_SERVICE_BUSY;
        }
        // Simulate an RPC with a much longer configured timeout. The retry
        // consumes the remaining close budget. No third attempt may start.
        std::this_thread::sleep_until(std::min(deadline, Clock::now() + 5s));
        return ER_SERVICE_BUSY;
    };
    for (int i = 0; i < 4; ++i) {
        metadata_->start_result.write_session_id = std::to_string(i);
        EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, client_->SaveObjects("late", keys_, sizes_, buffers_));
    }
    EXPECT_EQ(std::future_status::ready, started.get_future().wait_for(2s));
    const auto start = Clock::now();
    client_->Close();
    EXPECT_LT(Clock::now() - start, 4s);
    ASSERT_EQ(2u, deadlines.size());
    EXPECT_LE(deadlines.front(), start + 3s);
    EXPECT_LE(deadlines.back(), start + 3050ms);
    EXPECT_GE(deadlines.back(), start + 2900ms);
}

TEST_F(KvMetaObjectClientTest, DestructionWithoutExplicitCloseJoinsRollbackWorker) {
    metadata_->start_result.write_session_id = "deferred";
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    transfer_->save_ec = ER_SDK_TIMEOUT_BUFFER_SAFE;
    auto drained = std::make_shared<std::atomic<bool>>(false);
    transfer_->late_drain = [drained] { return drained->load(); };
    std::atomic<int> finishes{0};
    metadata_->finish_hook = [&] {
        EXPECT_EQ("deferred", metadata_->attempts.back().first);
        EXPECT_EQ(std::vector<bool>{false}, metadata_->attempts.back().second);
        ++finishes;
    };
    EXPECT_EQ(ER_SDK_TIMEOUT_BUFFER_SAFE, client_->SaveObjects("late", keys_, sizes_, buffers_));
    EXPECT_EQ(0, finishes.load());
    drained->store(true);
    client_.reset();
    EXPECT_EQ(1, finishes.load());
}

TEST_F(KvMetaObjectClientTest, SavesOnlyMissingObjectsAndCommits) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };

    EXPECT_EQ(ER_OK, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ("trace", metadata_->start_trace);
    EXPECT_EQ(keys_, metadata_->started_keys);
    EXPECT_EQ(sizes_, metadata_->started_sizes);
    EXPECT_EQ(30, metadata_->started_timeout_seconds);
    EXPECT_EQ(0, metadata_->get_calls);
    EXPECT_EQ(1, transfer_->save_calls);
    EXPECT_EQ((UriStrVec{PaceUri(2, sizeof(second_))}), transfer_->saved_uris);
    EXPECT_EQ((std::vector<std::uint64_t>{sizeof(second_)}), transfer_->saved_sizes);
    EXPECT_EQ((std::vector<void *>{second_}), transfer_->saved_bases);
    EXPECT_EQ(1U, transfer_->saved_buffer_count);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ("trace", metadata_->finish_trace);
    EXPECT_EQ("session", metadata_->finished_session);
    EXPECT_EQ((std::vector<bool>{true}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, RetriesOnlyBusyFinishWithOriginalSessionAndMask) {
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    for (const auto outcome : {ER_OK, ER_INVALID_LOCAL_BUFFERS}) {
        const std::string session = outcome == ER_OK ? "commit" : "rollback";
        metadata_->start_result.write_session_id = session;
        transfer_->save_ec = outcome;
        metadata_->attempts.clear();
        metadata_->finish_hook = [&] {
            metadata_->finish_ec = metadata_->attempts.size() < 3 ? ER_SERVICE_BUSY : ER_OK;
        };
        EXPECT_EQ(outcome, client_->SaveObjects("trace", keys_, sizes_, buffers_));
        ASSERT_EQ(3u, metadata_->attempts.size());
        for (const auto &[id, mask] : metadata_->attempts) {
            EXPECT_EQ(session, id);
            EXPECT_EQ(std::vector<bool>{outcome == ER_OK}, mask);
        }
    }
    EXPECT_EQ(2, metadata_->start_calls);
    EXPECT_EQ(2, transfer_->save_calls);
}

TEST_F(KvMetaObjectClientTest, BoundedFinishRetriesStopOnAmbiguousErrors) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {true, false};
    metadata_->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    metadata_->finish_ec = ER_SERVICE_BUSY;
    EXPECT_EQ(ER_SERVICE_BUSY, client_->SaveObjects("busy", keys_, sizes_, buffers_));
    EXPECT_EQ(7, metadata_->finish_calls);
    for (const auto error : {ER_INVALID_GRPCSTATUS, ER_SDK_TIMEOUT, ER_SERVICE_RESOURCE_EXHAUSTED}) {
        metadata_->attempts.clear();
        metadata_->finish_hook = [&, error] {
            metadata_->finish_ec = metadata_->attempts.size() == 1 ? ER_SERVICE_BUSY : error;
        };
        EXPECT_EQ(error, client_->SaveObjects("ambiguous", keys_, sizes_, buffers_));
        EXPECT_EQ(2u, metadata_->attempts.size());
    }
}

TEST_F(KvMetaObjectClientTest, BusyFinishDoesNotRestartTheWriteLease) {
    auto metadata = std::make_unique<FakeKvMetaClient>();
    auto *calls = metadata.get();
    calls->start_result.write_session_id = "short-lease";
    calls->start_result.key_mask = {true, false};
    calls->start_result.locations = {MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_))};
    calls->finish_ec = ER_SERVICE_BUSY;
    calls->finish_hook = [] { std::this_thread::sleep_for(std::chrono::seconds(1)); };
    KvMetaObjectClientImpl client(std::move(metadata), std::make_unique<FakeKvMetaTransferClient>(), 1024, 1);
    EXPECT_EQ(ER_SERVICE_BUSY, client.SaveObjects("expired", keys_, sizes_, buffers_));
    EXPECT_EQ(1, calls->finish_calls);
}

TEST_F(KvMetaObjectClientTest, StartFailureDoesNotReadWriteOrFinish) {
    metadata_->start_ec = ER_SERVICE_NOT_READY;

    EXPECT_EQ(ER_SERVICE_NOT_READY, client_->SaveObjects("start-failed", keys_, sizes_, buffers_));

    EXPECT_EQ(1, metadata_->start_calls);
    EXPECT_EQ("start-failed", metadata_->start_trace);
    EXPECT_EQ(0, metadata_->get_calls);
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(0, metadata_->finish_calls);
}

TEST_F(KvMetaObjectClientTest, StartExceptionsBecomeAmbiguousErrorsWithoutDataIo) {
    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE(static_cast<int>(mode));
        metadata_->start_throw = mode;

        EXPECT_EQ(ER_INVALID_GRPCSTATUS, client_->SaveObjects("start-threw", keys_, sizes_, buffers_));
        EXPECT_EQ(0, metadata_->get_calls);
        EXPECT_EQ(0, transfer_->save_calls);
        EXPECT_EQ(0, metadata_->finish_calls);
    }
}

TEST_F(KvMetaObjectClientTest, ReturnsAllCommittedHitsWithoutStartingDataIo) {
    metadata_->start_result.key_mask = {true, true};

    EXPECT_EQ(ER_OK, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, metadata_->get_calls);
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(0, metadata_->finish_calls);
}

TEST_F(KvMetaObjectClientTest, AbortsMalformedAllHitResponseWithAllocation) {
    metadata_->start_result.write_session_id = "unexpected-session";
    metadata_->start_result.key_mask = {true, true};
    metadata_->start_result.locations = {
        MakeLocation("file://nfs/unexpected?size=5", sizeof(first_)),
    };

    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ("unexpected-session", metadata_->finished_session);
    EXPECT_EQ((std::vector<bool>{false}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, UsesMissingMaskCountToAbortMalformedLocationResponse) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {true, false};
    // The mask says that the session owns one value, but a malformed service
    // response carries two locations. Abort must use the mask-derived session
    // size or PutFinish would reject the rollback and leave it active until
    // timeout.
    metadata_->start_result.locations = {
        MakeLocation("file://nfs/second?size=9", sizeof(second_)),
        MakeLocation("file://nfs/unexpected?size=5", sizeof(first_)),
    };

    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ("session", metadata_->finished_session);
    EXPECT_EQ((std::vector<bool>{false}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, UnknownTransferFailuresLeaveTheSessionForMetadataOnlyExpiry) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    for (const auto ec : {ER_SDKWRITE_ERROR, ER_SDK_TIMEOUT}) {
        transfer_->save_ec = ec;
        const auto result = client_->SaveObjectsWithTransferState("trace", keys_, sizes_, buffers_);
        EXPECT_EQ(ec, result.ec);
        EXPECT_TRUE(result.data_transfer_may_be_inflight);
        EXPECT_EQ(0, metadata_->finish_calls);
    }
}

TEST_F(KvMetaObjectClientTest, BufferSafeFailuresDoNotReleaseUnconfirmedRemoteAllocations) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    for (const auto ec : {ER_SDK_ERROR_BUFFER_SAFE, ER_SDK_TIMEOUT_BUFFER_SAFE}) {
        transfer_->save_ec = ec;
        const auto result = client_->SaveObjectsWithTransferState("trace", keys_, sizes_, buffers_);
        EXPECT_EQ(ec, result.ec);
        EXPECT_FALSE(result.data_transfer_may_be_inflight);
        EXPECT_EQ(0, metadata_->finish_calls);
    }
}

TEST_F(KvMetaObjectClientTest, ConfirmedWriteDrainRollsBackSameSessionWithoutReplayingData) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    for (const auto ec : {ER_SDK_WRITE_DRAINED, ER_SDK_WRITE_TIMEOUT_DRAINED}) {
        transfer_->save_ec = ec;
        const auto result = client_->SaveObjectsWithTransferState("trace", keys_, sizes_, buffers_);
        EXPECT_EQ(ec == ER_SDK_WRITE_DRAINED ? ER_SDK_ERROR_BUFFER_SAFE : ER_SDK_TIMEOUT_BUFFER_SAFE, result.ec);
        EXPECT_FALSE(result.data_transfer_may_be_inflight);
        EXPECT_EQ((std::vector<bool>{false, false}), metadata_->finished_keys);
    }
    EXPECT_EQ(2, metadata_->finish_calls);
    EXPECT_EQ(2, transfer_->save_calls);
}

TEST_F(KvMetaObjectClientTest, PreIoTransferRejectionsAbortSafely) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    for (const auto ec : {ER_INVALID_PARAMS, ER_INVALID_LOCAL_BUFFERS, ER_INVALID_SDKWRAPPER_CONFIG}) {
        transfer_->save_ec = ec;
        const auto result = client_->SaveObjectsWithTransferState("trace", keys_, sizes_, buffers_);
        EXPECT_EQ(ec, result.ec);
        EXPECT_FALSE(result.data_transfer_may_be_inflight);
        EXPECT_EQ((std::vector<bool>{false, false}), metadata_->finished_keys);
    }
    EXPECT_EQ(3, metadata_->finish_calls);
}

TEST_F(KvMetaObjectClientTest, DataPlaneSaveExceptionsNeverAcknowledgeAnAbort) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };

    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE(static_cast<int>(mode));
        transfer_->save_throw = mode;

        const auto result = client_->SaveObjectsWithTransferState("trace", keys_, sizes_, buffers_);
        EXPECT_EQ(ER_SDKWRITE_ERROR, result.ec);
        EXPECT_TRUE(result.data_transfer_may_be_inflight);
    }
    EXPECT_EQ(2, transfer_->save_calls);
    EXPECT_EQ(0, metadata_->finish_calls);
}

TEST_F(KvMetaObjectClientTest, AbortsWholeSessionWhenBackendRewritesAnyUri) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    transfer_->actual_uris = {
        PaceUri(1, sizeof(first_)),
        PaceUri(3, sizeof(second_)),
    };

    const auto result = client_->SaveObjectsWithTransferState("trace", keys_, sizes_, buffers_);
    EXPECT_EQ(ER_SDKWRITE_ERROR, result.ec);
    EXPECT_FALSE(result.data_transfer_may_be_inflight);
    EXPECT_EQ(1, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ((std::vector<bool>{false, false}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, RejectsNonCanonicalMetadataUrisBeforeDataIo) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation("pace://pace/1?size=5&range_id=0&node_id=1&media_type=0", sizeof(first_)),
        MakeLocation("pace://pace/2?size=9&range_id=0&node_id=1&media_type=0", sizeof(second_)),
    };
    transfer_->actual_uris = {
        PaceUri(1, sizeof(first_)),
        PaceUri(2, sizeof(second_)),
    };

    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ((std::vector<bool>{false, false}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, PropagatesCommitFailureWithoutRepeatingDataWrite) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    metadata_->finish_ec = ER_INVALID_GRPCSTATUS;

    EXPECT_EQ(ER_INVALID_GRPCSTATUS, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(1, metadata_->start_calls);
    EXPECT_EQ(1, transfer_->save_calls);
    EXPECT_EQ(1, metadata_->finish_calls);
    EXPECT_EQ((std::vector<bool>{true, true}), metadata_->finished_keys);
}

TEST_F(KvMetaObjectClientTest, CommitExceptionsBecomeAmbiguousErrorsWithoutRepeatingDataWrite) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };

    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE(static_cast<int>(mode));
        metadata_->finish_throw = mode;

        EXPECT_EQ(ER_INVALID_GRPCSTATUS, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    }
    EXPECT_EQ(2, transfer_->save_calls);
    EXPECT_EQ(2, metadata_->finish_calls);
}

TEST_F(KvMetaObjectClientTest, ReturnsRollbackErrorWhenAbortOutcomeIsUnknown) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    metadata_->finish_ec = ER_INVALID_GRPCSTATUS;
    transfer_->save_ec = ER_INVALID_LOCAL_BUFFERS;

    EXPECT_EQ(ER_INVALID_GRPCSTATUS, client_->SaveObjects("trace", keys_, sizes_, buffers_));
}

TEST_F(KvMetaObjectClientTest, RollbackExceptionsBecomeAmbiguousErrors) {
    metadata_->start_result.write_session_id = "session";
    metadata_->start_result.key_mask = {false, false};
    metadata_->start_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    transfer_->save_ec = ER_INVALID_LOCAL_BUFFERS;

    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE(static_cast<int>(mode));
        metadata_->finish_throw = mode;
        EXPECT_EQ(ER_INVALID_GRPCSTATUS, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    }
    EXPECT_EQ(2, metadata_->finish_calls);
}

TEST_F(KvMetaObjectClientTest, RejectsBadBufferBeforeMetadataMutation) {
    buffers_[0].iovs[0].size -= 1;

    EXPECT_EQ(ER_INVALID_LOCAL_BUFFERS, client_->SaveObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, metadata_->start_calls);
    EXPECT_EQ(0, transfer_->save_calls);
}

TEST_F(KvMetaObjectClientTest, LoadsOnlyAfterEveryKeyAndSizeMatches) {
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };

    EXPECT_EQ(ER_OK, client_->LoadObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(1, transfer_->load_calls);
    EXPECT_EQ((UriStrVec{PaceUri(1, sizeof(first_)), PaceUri(2, sizeof(second_))}), transfer_->loaded_uris);
    EXPECT_EQ(sizes_, transfer_->loaded_sizes);
    EXPECT_EQ((std::vector<void *>{first_, second_}), transfer_->loaded_bases);
    EXPECT_EQ(2U, transfer_->loaded_buffer_count);
}

TEST_F(KvMetaObjectClientTest, RejectsUnsupportedMooncakeLocations) {
    metadata_->get_result.hit_mask = {true, true};
    const std::string first_uri = "mooncake://moon/first?key=kvmeta/a/1/0123456789abcdefghijklmnopqrstuv&size=5";
    const std::string second_uri = "mooncake://moon/second?key=kvmeta/a/2/0123456789abcdefghijklmnopqrstuv&size=9";
    auto first = MakeLocation(first_uri, sizeof(first_));
    first.type = static_cast<KvMetaStorageType>(2);
    auto second = MakeLocation(second_uri, sizeof(second_));
    second.type = static_cast<KvMetaStorageType>(2);
    metadata_->get_result.locations = {first, second};

    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->LoadObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->load_calls);
}

TEST_F(KvMetaObjectClientTest, PropagatesLoadFailureAfterOneExactDataPlaneCall) {
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };
    transfer_->load_ec = ER_SDKREAD_ERROR;

    EXPECT_EQ(ER_SDKREAD_ERROR, client_->LoadObjects("load", keys_, sizes_, buffers_));
    EXPECT_EQ(1, metadata_->get_calls);
    EXPECT_EQ("load", metadata_->get_trace);
    EXPECT_EQ(1, transfer_->load_calls);
    EXPECT_EQ(sizes_, transfer_->loaded_sizes);
}

TEST_F(KvMetaObjectClientTest, MetadataAndDataPlaneLoadExceptionsAreContained) {
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };

    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE("metadata");
        metadata_->get_throw = mode;
        EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->LoadObjects("load", keys_, sizes_, buffers_));
    }
    EXPECT_EQ(0, transfer_->load_calls);

    metadata_->get_throw = ThrowMode::NONE;
    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE("data plane");
        transfer_->load_throw = mode;
        EXPECT_EQ(ER_SDKREAD_ERROR, client_->LoadObjects("load", keys_, sizes_, buffers_));
    }
    EXPECT_EQ(2, transfer_->load_calls);
}

TEST_F(KvMetaObjectClientTest, DoesNotReadDataForMetadataMiss) {
    metadata_->get_result.hit_mask = {true, false};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        {},
    };

    EXPECT_EQ(ER_SERVICE_NOT_FOUND, client_->LoadObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->load_calls);
}

TEST_F(KvMetaObjectClientTest, DoesNotReadDataForMetadataSizeMismatch) {
    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_) - 1), sizeof(second_) - 1),
    };

    EXPECT_EQ(ER_SERVICE_SIZE_MISMATCH, client_->LoadObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->load_calls);
}

TEST_F(KvMetaObjectClientTest, MalformedLocationSchemaIsInternalErrorNotSizeMismatch) {
    metadata_->get_result.hit_mask = {true, true};
    const auto valid_second = MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_));
    const auto expect_internal = [&](KvMetaValueLocation malformed) {
        metadata_->get_result.locations = {std::move(malformed), valid_second};
        EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->LoadObjects("trace", keys_, sizes_, buffers_));
        EXPECT_EQ(0, transfer_->load_calls);
    };

    auto malformed = MakeLocation("file://nfs/first?size=5", sizeof(first_));
    malformed.type = KvMetaStorageType::UNSPECIFIED;
    expect_internal(std::move(malformed));

    malformed = MakeLocation("file://nfs/first?size=5", sizeof(first_));
    malformed.type = static_cast<KvMetaStorageType>(999);
    expect_internal(std::move(malformed));

    malformed = MakeLocation("file://nfs/first?size=5", sizeof(first_));
    malformed.location_specs.push_back({"unexpected", "file://nfs/other?size=5"});
    expect_internal(std::move(malformed));

    malformed = MakeLocation("file://nfs/first?size=5", sizeof(first_));
    malformed.location_specs[0].spec_name = "unexpected";
    expect_internal(std::move(malformed));

    malformed = MakeLocation("", sizeof(first_));
    expect_internal(std::move(malformed));

    malformed = MakeLocation("mooncake://nfs/first?size=5", sizeof(first_));
    expect_internal(std::move(malformed));

    malformed = MakeLocation("mooncake://moon/first?size=5", sizeof(first_));
    malformed.type = static_cast<KvMetaStorageType>(2);
    expect_internal(std::move(malformed));

    malformed = MakeLocation("mooncake://moon/first?key=&size=5", sizeof(first_));
    malformed.type = static_cast<KvMetaStorageType>(2);
    expect_internal(std::move(malformed));

    malformed = MakeLocation("mooncake://moon/first?key=arbitrary-nonempty-key&size=5", sizeof(first_));
    malformed.type = static_cast<KvMetaStorageType>(2);
    expect_internal(std::move(malformed));

    malformed = MakeLocation("file://nfs/first?blkid=1&size=5", sizeof(first_));
    expect_internal(std::move(malformed));

    malformed = MakeLocation("event_report_l1p5://reporter/first?size=5", sizeof(first_));
    malformed.type = static_cast<KvMetaStorageType>(7);
    expect_internal(std::move(malformed));

    malformed = MakeLocation("file://nfs/" + std::string(kKvMetaMaxLocationUriBytes, 'x') + "?size=5", sizeof(first_));
    expect_internal(std::move(malformed));
}

TEST_F(KvMetaObjectClientTest, DoesNotReadDataForMalformedMetadataAlignment) {
    metadata_->get_result.hit_mask = {true};
    metadata_->get_result.locations = {
        MakeLocation(PaceUri(1, sizeof(first_)), sizeof(first_)),
        MakeLocation(PaceUri(2, sizeof(second_)), sizeof(second_)),
    };

    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->LoadObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->load_calls);

    metadata_->get_result.hit_mask = {true, true};
    metadata_->get_result.locations.pop_back();
    EXPECT_EQ(ER_SERVICE_INTERNAL_ERROR, client_->LoadObjects("trace", keys_, sizes_, buffers_));
    EXPECT_EQ(0, transfer_->load_calls);
}

TEST_F(KvMetaObjectClientTest, RemoveValidatesBeforeMetadataAndForwardsResult) {
    std::vector<std::string> too_many_keys;
    for (std::size_t i = 0; i < 65; ++i) {
        too_many_keys.push_back("key-" + std::to_string(i));
    }

    EXPECT_EQ(ER_INVALID_PARAMS, client_->Remove("trace", {}));
    EXPECT_EQ(ER_INVALID_PARAMS, client_->Remove("trace", too_many_keys));
    EXPECT_EQ(ER_INVALID_PARAMS, client_->Remove("trace", {""}));
    EXPECT_EQ(ER_INVALID_PARAMS, client_->Remove("trace", {std::string(513, 'k')}));
    EXPECT_EQ(ER_INVALID_PARAMS, client_->Remove("trace", {"duplicate", "duplicate"}));
    EXPECT_EQ(0, metadata_->remove_calls);

    metadata_->remove_ec = ER_SERVICE_NOT_READY;
    EXPECT_EQ(ER_SERVICE_NOT_READY, client_->Remove("remove-trace", keys_));
    EXPECT_EQ(1, metadata_->remove_calls);
    EXPECT_EQ("remove-trace", metadata_->remove_trace);
    EXPECT_EQ(keys_, metadata_->removed_keys);
}

TEST_F(KvMetaObjectClientTest, RemoveExceptionsBecomeAmbiguousErrors) {
    for (const auto mode : {ThrowMode::STANDARD, ThrowMode::UNKNOWN}) {
        SCOPED_TRACE(static_cast<int>(mode));
        metadata_->remove_throw = mode;
        EXPECT_EQ(ER_INVALID_GRPCSTATUS, client_->Remove("remove", keys_));
    }
    EXPECT_EQ(2, metadata_->remove_calls);
}

TEST_F(KvMetaObjectClientTest, RejectsServiceLimitViolationsBeforeMetadataCalls) {
    char byte = 0;
    std::vector<std::string> keys;
    std::vector<std::uint64_t> sizes;
    BlockBuffers buffers;
    for (std::size_t i = 0; i < 65; ++i) {
        keys.push_back("key-" + std::to_string(i));
        sizes.push_back(1);
        buffers.push_back(MakeBuffer(&byte, 1));
    }
    EXPECT_EQ(ER_INVALID_PARAMS, client_->SaveObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(0, metadata_->start_calls);

    keys = {std::string(513, 'k')};
    sizes = {1};
    buffers = {MakeBuffer(&byte, 1)};
    EXPECT_EQ(ER_INVALID_PARAMS, client_->LoadObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(0, metadata_->get_calls);
}

TEST_F(KvMetaObjectClientTest, RejectsMalformedObjectVectorsAndIovsBeforeMetadataCalls) {
    const auto expect_invalid_params = [&](const std::vector<std::string> &keys,
                                           const std::vector<std::uint64_t> &sizes,
                                           const BlockBuffers &buffers) {
        EXPECT_EQ(ER_INVALID_PARAMS, client_->SaveObjects("trace", keys, sizes, buffers));
    };
    const auto expect_invalid_buffers = [&](const BlockBuffers &buffers) {
        EXPECT_EQ(ER_INVALID_LOCAL_BUFFERS, client_->SaveObjects("trace", keys_, sizes_, buffers));
    };

    expect_invalid_params({}, {}, {});
    expect_invalid_params(keys_, {sizeof(first_)}, buffers_);
    expect_invalid_params(keys_, sizes_, {buffers_[0]});
    expect_invalid_params({"duplicate", "duplicate"}, sizes_, buffers_);
    expect_invalid_params(keys_, {0, sizeof(second_)}, buffers_);
    expect_invalid_params(keys_, {1025, sizeof(second_)}, buffers_);

    BlockBuffers malformed = buffers_;
    malformed[0].iovs.clear();
    expect_invalid_params(keys_, sizes_, malformed);

    malformed = buffers_;
    malformed[0].iovs[0].ignore = true;
    expect_invalid_buffers(malformed);

    malformed = buffers_;
    malformed[0].iovs[0].size = 0;
    expect_invalid_buffers(malformed);

    malformed = buffers_;
    malformed[0].iovs[0].base = nullptr;
    expect_invalid_buffers(malformed);

    malformed = buffers_;
    malformed[0].iovs[0].type = static_cast<MemoryType>(999);
    expect_invalid_buffers(malformed);

    malformed = buffers_;
    malformed[0].iovs[0].base =
        reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - sizeof(first_) + 1);
    expect_invalid_buffers(malformed);

    malformed = buffers_;
    malformed[0].iovs = {
        {MemoryType::CPU, first_, 3, false},
        {MemoryType::CPU, first_ + 3, 3, false},
    };
    expect_invalid_buffers(malformed);

    EXPECT_EQ(0, metadata_->start_calls);
    EXPECT_EQ(0, metadata_->get_calls);
    EXPECT_EQ(0, transfer_->save_calls);
    EXPECT_EQ(0, transfer_->load_calls);
}

TEST(KvMetaObjectClientDependencyTest, MissingInternalDependenciesFailClosed) {
    char payload = 0;
    KvMetaObjectClientImpl client(nullptr, nullptr, 1024, 30);
    const std::vector<std::string> keys{"key"};
    const std::vector<std::uint64_t> sizes{1};
    const BlockBuffers buffers{MakeBuffer(&payload, 1)};

    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.SaveObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.LoadObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.Remove("trace", keys));
}

TEST(KvMetaObjectClientDependencyTest, ExplicitCloseIsIdempotentAndDisablesValidOperations) {
    char payload = 0;
    auto metadata = std::make_unique<FakeKvMetaClient>();
    auto transfer = std::make_unique<FakeKvMetaTransferClient>();
    KvMetaObjectClientImpl client(std::move(metadata), std::move(transfer), 1024, 30);
    const std::vector<std::string> keys{"key"};
    const std::vector<std::uint64_t> sizes{1};
    const BlockBuffers buffers{MakeBuffer(&payload, 1)};

    client.Close();
    client.Close();

    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.SaveObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.LoadObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.Remove("trace", keys));
}

TEST(KvMetaObjectClientDependencyTest, ExplicitCloseWaitsForAnAdmittedOperation) {
    using namespace std::chrono_literals;
    char payload = 0;
    auto control = std::make_shared<BlockingStartControl>();
    auto metadata = std::make_unique<BlockingStartKvMetaClient>(control);
    auto transfer = std::make_unique<FakeKvMetaTransferClient>();
    KvMetaObjectClientImpl client(std::move(metadata), std::move(transfer), 1024, 30);
    const std::vector<std::string> keys{"key"};
    const std::vector<std::uint64_t> sizes{1};
    const BlockBuffers buffers{MakeBuffer(&payload, 1)};

    auto operation = std::async(std::launch::async,
                                [&]() { return client.SaveObjects("blocking-operation", keys, sizes, buffers); });
    bool entered = false;
    {
        std::unique_lock<std::mutex> lock(control->mutex);
        entered = control->condition.wait_for(lock, 2s, [&]() { return control->entered; });
        if (!entered) {
            control->released = true;
            control->condition.notify_all();
        }
    }
    ASSERT_TRUE(entered);
    auto close = std::async(std::launch::async, [&]() { client.Close(); });
    EXPECT_EQ(std::future_status::timeout, close.wait_for(50ms));
    {
        std::lock_guard<std::mutex> lock(control->mutex);
        control->released = true;
        control->condition.notify_all();
    }

    EXPECT_EQ(ER_SERVICE_NOT_READY, operation.get());
    EXPECT_EQ(std::future_status::ready, close.wait_for(2s));
    close.get();
    EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.SaveObjects("after-close", keys, sizes, buffers));
}

TEST(KvMetaObjectClientDependencyTest, CompletedTransferUnlocksBeforeFinishAndCloseDrainsEveryOutcome) {
    using namespace std::chrono_literals;
    struct FinishCase {
        ClientErrorCode result;
        ThrowMode exception;
        bool rewrite_uri;
        ClientErrorCode expected;
    };
    for (const auto &test : {FinishCase{ER_OK, ThrowMode::NONE, false, ER_OK},
                             FinishCase{ER_SERVICE_IO_ERROR, ThrowMode::NONE, false, ER_SERVICE_IO_ERROR},
                             FinishCase{ER_OK, ThrowMode::STANDARD, false, ER_INVALID_GRPCSTATUS},
                             FinishCase{ER_OK, ThrowMode::UNKNOWN, false, ER_INVALID_GRPCSTATUS},
                             FinishCase{ER_OK, ThrowMode::NONE, true, ER_SDKWRITE_ERROR}}) {
        SCOPED_TRACE(static_cast<int>(test.expected));
        char payload = 0, destination = 0;
        auto control = std::make_shared<BlockingStartControl>();
        auto metadata = std::make_unique<FakeKvMetaClient>();
        metadata->start_result.key_mask = {false};
        metadata->start_result.write_session_id = "session";
        metadata->start_result.locations = {MakeLocation(PaceUri(1, 1), 1)};
        metadata->get_result.hit_mask = {true};
        metadata->get_result.locations = {MakeLocation(PaceUri(2, 1), 1)};
        metadata->finish_ec = test.result;
        metadata->finish_throw = test.exception;
        metadata->finish_hook = [control]() {
            std::unique_lock<std::mutex> lock(control->mutex);
            control->entered = true;
            control->condition.notify_all();
            control->condition.wait(lock, [&]() { return control->released; });
        };
        auto transfer = std::make_unique<FakeKvMetaTransferClient>();
        transfer->actual_uris = {PaceUri(test.rewrite_uri ? 3 : 1, 1)};
        KvMetaObjectClientImpl client(std::move(metadata), std::move(transfer), 1024, 30);

        auto save = std::async(std::launch::async, [&]() {
            return client.SaveObjectsWithTransferState("save", {"write"}, {1}, {MakeBuffer(&payload, 1)});
        });
        bool finishing = false;
        {
            std::unique_lock<std::mutex> lock(control->mutex);
            finishing = control->condition.wait_for(lock, 2s, [&]() { return control->entered; });
        }
        EXPECT_TRUE(finishing);
        auto load = std::async(std::launch::async, [&]() {
            return client.LoadObjects("read", {"read"}, {1}, {MakeBuffer(&destination, 1)});
        });
        EXPECT_EQ(std::future_status::ready, load.wait_for(1s));
        std::promise<void> close_entered;
        auto close = std::async(std::launch::async, [&]() {
            close_entered.set_value();
            client.Close();
        });
        close_entered.get_future().wait();
        EXPECT_EQ(std::future_status::timeout, close.wait_for(20ms));
        {
            std::lock_guard<std::mutex> lock(control->mutex);
            control->released = true;
            control->condition.notify_all();
        }
        const auto result = save.get();
        EXPECT_EQ(test.expected, result.ec);
        EXPECT_FALSE(result.data_transfer_may_be_inflight);
        EXPECT_EQ(ER_OK, load.get());
        EXPECT_EQ(std::future_status::ready, close.wait_for(2s));
        close.get();
        EXPECT_EQ(ER_CLIENT_NOT_EXISTS, client.Remove("closed", {"write"}));
    }
}

TEST(KvMetaObjectClientDependencyTest, ConcurrentSavesReachServerArbitrationIndependently) {
    using namespace std::chrono_literals;
    char payload = 0;
    auto control = std::make_shared<BlockingStartControl>();
    auto metadata = std::make_unique<BlockingStartKvMetaClient>(control);
    auto transfer = std::make_unique<FakeKvMetaTransferClient>();
    KvMetaObjectClientImpl client(std::move(metadata), std::move(transfer), 1024, 30);
    const std::vector<std::string> keys{"key"};
    const std::vector<std::uint64_t> sizes{1};
    const BlockBuffers buffers{MakeBuffer(&payload, 1)};

    auto first = std::async(std::launch::async, [&]() { return client.SaveObjects("first", keys, sizes, buffers); });
    auto second = std::async(std::launch::async, [&]() { return client.SaveObjects("second", keys, sizes, buffers); });
    bool first_entered = false;
    {
        std::unique_lock<std::mutex> lock(control->mutex);
        first_entered = control->condition.wait_for(lock, 2s, [&]() { return control->entered_count == 2; });
        control->released = true;
        control->condition.notify_all();
    }

    EXPECT_TRUE(first_entered);
    EXPECT_EQ(ER_SERVICE_NOT_READY, first.get());
    EXPECT_EQ(ER_SERVICE_NOT_READY, second.get());
    EXPECT_EQ(2, control->entered_count);
}

TEST(KvMetaObjectClientDependencyTest, AnActiveLoadDoesNotBlockAnIndependentStartWrite) {
    using namespace std::chrono_literals;
    char payload = 0;
    auto control = std::make_shared<BlockingStartControl>();
    auto metadata = std::make_unique<FakeKvMetaClient>();
    metadata->get_result.hit_mask = {true};
    metadata->get_result.locations = {MakeLocation(PaceUri(1, 1), 1)};
    metadata->start_ec = ER_SERVICE_NOT_READY;
    auto transfer = std::make_unique<FakeKvMetaTransferClient>();
    transfer->load_hook = [control]() {
        std::unique_lock<std::mutex> lock(control->mutex);
        control->entered = true;
        control->condition.notify_all();
        control->condition.wait(lock, [&]() { return control->released; });
    };
    KvMetaObjectClientImpl client(std::move(metadata), std::move(transfer), 1024, 30);
    const std::vector<std::string> keys{"key"};
    const std::vector<std::uint64_t> sizes{1};
    const BlockBuffers buffers{MakeBuffer(&payload, 1)};

    auto load = std::async(std::launch::async, [&]() { return client.LoadObjects("load", keys, sizes, buffers); });
    bool entered = false;
    {
        std::unique_lock<std::mutex> lock(control->mutex);
        entered = control->condition.wait_for(lock, 2s, [&]() { return control->entered; });
        if (!entered) {
            control->released = true;
            control->condition.notify_all();
        }
    }
    ASSERT_TRUE(entered);
    auto save = std::async(std::launch::async, [&]() { return client.SaveObjects("save", keys, sizes, buffers); });
    EXPECT_EQ(std::future_status::ready, save.wait_for(2s));
    {
        std::lock_guard<std::mutex> lock(control->mutex);
        control->released = true;
        control->condition.notify_all();
    }

    EXPECT_EQ(ER_OK, load.get());
    EXPECT_EQ(ER_SERVICE_NOT_READY, save.get());
}

TEST(KvMetaObjectClientLimitTest, AcceptsExactBatchByteLimitAndRejectsTheNextObjectBeforeMetadata) {
    constexpr std::uint64_t kOneGiB = 1ULL * 1024 * 1024 * 1024;
    char byte = 0;
    auto metadata = std::make_unique<FakeKvMetaClient>();
    auto *metadata_ptr = metadata.get();
    metadata_ptr->start_ec = ER_SERVICE_NOT_READY;
    auto transfer = std::make_unique<FakeKvMetaTransferClient>();
    auto *transfer_ptr = transfer.get();
    KvMetaObjectClientImpl client(std::move(metadata), std::move(transfer), kOneGiB, 30);

    std::vector<std::string> keys;
    std::vector<std::uint64_t> sizes;
    BlockBuffers buffers;
    for (std::size_t i = 0; i < 4; ++i) {
        keys.push_back("key-" + std::to_string(i));
        sizes.push_back(kOneGiB);
        buffers.push_back(MakeBuffer(&byte, kOneGiB));
    }

    EXPECT_EQ(ER_SERVICE_NOT_READY, client.SaveObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(1, metadata_ptr->start_calls);

    keys.push_back("key-4");
    sizes.push_back(kOneGiB);
    buffers.push_back(MakeBuffer(&byte, kOneGiB));
    EXPECT_EQ(ER_INVALID_PARAMS, client.SaveObjects("trace", keys, sizes, buffers));
    EXPECT_EQ(1, metadata_ptr->start_calls);
    EXPECT_EQ(0, transfer_ptr->save_calls);
}

TEST(KvMetaObjectClientCreateTest, RejectsGroupIdentityMismatchBeforeMetadataRegistration) {
    KvMetaObjectClientConfig config;
    config.metadata.instance_id = "metadata-instance";
    // Deliberately leave addresses empty. If static transfer validation were
    // not performed first, Create would instead fail while initializing the
    // metadata client.
    config.instance_group = "metadata-group";
    config.transfer_client_config = R"({
        "instance_group": "different-group",
        "instance_id": "metadata-instance",
        "block_size": 1,
        "location_spec_infos": {"value": 1}
    })";
    config.transfer_init_params.role_type = RoleType::WORKER;
    config.transfer_init_params.self_location_spec_name = "value";

    auto [ec, client] = KvMetaObjectClient::Create("trace", config);
    EXPECT_EQ(ER_INVALID_CLIENT_CONFIG, ec);
    EXPECT_EQ(nullptr, client);
}

TEST(KvMetaObjectClientCreateTest, RejectsMalformedLocalRegistrationBeforeMetadataInitialization) {
    auto config = MakeStaticallyValidCreateConfig();
    RegistSpan span;
    config.transfer_init_params.regist_span = &span;

    span.base = reinterpret_cast<void *>(0x1000);
    auto [partial_span_ec, partial_span_client] = KvMetaObjectClient::Create("trace", config);
    EXPECT_EQ(ER_INVALID_PARAMS, partial_span_ec);
    EXPECT_EQ(nullptr, partial_span_client);

    span.base = reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 3);
    span.size = 4;
    auto [overflow_span_ec, overflow_span_client] = KvMetaObjectClient::Create("trace", config);
    EXPECT_EQ(ER_INVALID_PARAMS, overflow_span_ec);
    EXPECT_EQ(nullptr, overflow_span_client);

    config.transfer_init_params.regist_span = nullptr;
    SharedMemoryRegistration partial_registration;
    partial_registration.base = reinterpret_cast<void *>(0x1000);
    auto [partial_shm_ec, partial_shm_client] = KvMetaObjectClient::Create("trace", config, partial_registration);
    EXPECT_EQ(ER_INVALID_PARAMS, partial_shm_ec);
    EXPECT_EQ(nullptr, partial_shm_client);

    SharedMemoryRegistration invalid_fd_registration;
    invalid_fd_registration.base = reinterpret_cast<void *>(0x1000);
    invalid_fd_registration.size = 4096;
    invalid_fd_registration.fd = std::numeric_limits<int>::max();
    auto [invalid_fd_ec, invalid_fd_client] = KvMetaObjectClient::Create("trace", config, invalid_fd_registration);
    EXPECT_EQ(ER_INVALID_PARAMS, invalid_fd_ec);
    EXPECT_EQ(nullptr, invalid_fd_client);

    std::unique_ptr<FILE, decltype(&std::fclose)> backing_file(std::tmpfile(), &std::fclose);
    ASSERT_NE(nullptr, backing_file);
    ASSERT_EQ(0, ftruncate(fileno(backing_file.get()), 8));

    SharedMemoryRegistration overflowing_registration;
    overflowing_registration.base = reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 3);
    overflowing_registration.size = 4;
    overflowing_registration.fd = fileno(backing_file.get());
    auto [overflowing_registration_ec, overflowing_registration_client] =
        KvMetaObjectClient::Create("trace", config, overflowing_registration);
    EXPECT_EQ(ER_INVALID_PARAMS, overflowing_registration_ec);
    EXPECT_EQ(nullptr, overflowing_registration_client);

    SharedMemoryRegistration undersized_registration;
    undersized_registration.base = reinterpret_cast<void *>(0x1000);
    undersized_registration.size = 9;
    undersized_registration.fd = fileno(backing_file.get());
    auto [undersized_registration_ec, undersized_registration_client] =
        KvMetaObjectClient::Create("trace", config, undersized_registration);
    EXPECT_EQ(ER_INVALID_PARAMS, undersized_registration_ec);
    EXPECT_EQ(nullptr, undersized_registration_client);

    // The explicitly disabled registration remains valid and reaches the next
    // initialization stage. Empty metadata addresses then fail locally.
    SharedMemoryRegistration disabled_registration;
    auto [disabled_ec, disabled_client] = KvMetaObjectClient::Create("trace", config, disabled_registration);
    EXPECT_EQ(ER_METACLIENT_INIT_ERROR, disabled_ec);
    EXPECT_EQ(nullptr, disabled_client);
}

TEST(KvMetaObjectClientCreateTest, RejectsInstanceIdentityMismatchBeforeMetadataRegistration) {
    KvMetaObjectClientConfig config;
    config.metadata.instance_id = "metadata-instance";
    // Deliberately leave addresses empty for the same ordering assertion as
    // the group mismatch case above.
    config.instance_group = "metadata-group";
    config.transfer_client_config = R"({
        "instance_group": "metadata-group",
        "instance_id": "different-instance",
        "block_size": 1,
        "location_spec_infos": {"value": 1}
    })";
    config.transfer_init_params.role_type = RoleType::WORKER;
    config.transfer_init_params.self_location_spec_name = "value";

    auto [ec, client] = KvMetaObjectClient::Create("trace", config);
    EXPECT_EQ(ER_INVALID_CLIENT_CONFIG, ec);
    EXPECT_EQ(nullptr, client);
}

TEST(KvMetaObjectClientCreateTest, RejectsMissingSdkConfigBeforeMetadataRegistration) {
    KvMetaObjectClientConfig config;
    config.metadata.instance_id = "metadata-instance";
    config.instance_group = "metadata-group";
    config.transfer_client_config = R"({
        "instance_group": "metadata-group",
        "instance_id": "metadata-instance",
        "block_size": 1,
        "location_spec_infos": {"value": 1}
    })";
    config.transfer_init_params.role_type = RoleType::WORKER;
    config.transfer_init_params.self_location_spec_name = "value";

    auto [ec, client] = KvMetaObjectClient::Create("trace", config);
    EXPECT_EQ(ER_INVALID_SDKWRAPPER_CONFIG, ec);
    EXPECT_EQ(nullptr, client);
}

TEST(KvMetaObjectClientCreateTest, ValidatesGpuRegistrationsBeforeMetadata) {
    const auto config = MakeStaticallyValidCreateConfig();
    KvMetaMemoryRegistrations registrations;
    const auto check = [&](ClientErrorCode expected) {
        auto result = KvMetaObjectClient::CreateWithMemoryRegistrations("trace", config, registrations);
        EXPECT_EQ(expected, result.first);
        EXPECT_EQ(nullptr, result.second);
    };
    // Empty metadata addresses fail only after valid local registrations.
    check(ER_METACLIENT_INIT_ERROR);
    registrations.gpu = {{reinterpret_cast<void *>(0x1000), 4096, 0}};
    check(ER_METACLIENT_INIT_ERROR);
    registrations.gpu.push_back({reinterpret_cast<void *>(0x2000), 4096, 0});
    check(ER_METACLIENT_INIT_ERROR);
    registrations.gpu[1].base = reinterpret_cast<void *>(0x1fff);
    check(ER_INVALID_PARAMS);
    registrations.gpu.resize(1);
    registrations.gpu[0].device_id = -1;
    check(ER_INVALID_PARAMS);
    registrations.gpu[0].device_id = 0;
    registrations.gpu[0].size = 0;
    check(ER_INVALID_PARAMS);
    registrations.gpu[0] = {nullptr, 4096, 0};
    check(ER_INVALID_PARAMS);
    registrations.gpu[0] = {reinterpret_cast<void *>(std::numeric_limits<std::uintptr_t>::max() - 3), 4, 0};
    check(ER_INVALID_PARAMS);
    registrations.gpu.assign(65, {reinterpret_cast<void *>(0x1000), 4096, 0});
    check(ER_INVALID_PARAMS);
}

} // namespace
} // namespace kv_cache_manager
