#include <memory>
#include <string>
#include <unordered_map>

#include "src/master/common/standard_uri.h"
#include "src/master/common/unittest.h"
#include "src/master/config/coordination_memory_backend.h"
#include "src/master/config/leader_elector.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/service/server.h"

using namespace kv_cache_manager;

namespace {

class ReplicaCoordinationBackend : public CoordinationMemoryBackend {
public:
    ErrorCode ValidateEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) override {
        ++validations;
        last_key = key;
        if (validation_error != EC_OK) {
            return validation_error;
        }
        return owner == "source-boot" && epoch == 17 ? EC_OK : EC_MISMATCH;
    }

    ErrorCode GetValue(const std::string &key, std::string &value) override {
        return get_error == EC_OK ? CoordinationMemoryBackend::GetValue(key, value) : get_error;
    }

    ErrorCode GetEpochReady(const std::string &,
                            std::string &owner,
                            uint64_t &epoch,
                            std::string &payload,
                            int64_t *ttl_ms = nullptr,
                            std::string * = nullptr) override {
        if (get_error != EC_OK) {
            return get_error;
        }
        owner = "source-boot";
        epoch = 17;
        payload = "history\nempty-v1";
        if (ttl_ms) {
            *ttl_ms = 10000;
        }
        return EC_OK;
    }
    ErrorCode
    ClaimEpochBootstrap(const std::string &, const std::string &owner, uint64_t epoch, const std::string &) override {
        if (get_error != EC_OK) {
            return get_error;
        }
        return owner == "source-boot" && epoch == 17 ? EC_OK : EC_MISMATCH;
    }
    ErrorCode
    GetEpochBootstrap(const std::string &, const std::string &, std::string &owner, uint64_t &epoch) override {
        if (get_error != EC_OK) {
            return get_error;
        }
        owner = "source-boot";
        epoch = 17;
        return EC_OK;
    }

    ErrorCode UpdateEpochLease(const std::string &, const std::string &, LeaseAction, int64_t, uint64_t &) override {
        ++lease_updates;
        return EC_ERROR;
    }

    int validations = 0;
    int lease_updates = 0;
    ErrorCode validation_error = EC_OK;
    ErrorCode get_error = EC_OK;
    std::string last_key;
};

} // namespace

class ServerMetadataReplicationTest : public TESTBASE {
protected:
    void SetUp() override {
        backend_ = std::make_shared<ReplicaCoordinationBackend>();
        ASSERT_EQ(EC_OK, backend_->Init(StandardUri("memory://")));
        const std::unordered_map<std::string, std::string> settings{
            {"kvcm.meta_replication.enabled", "true"},
            {"kvcm.meta_replication.peer_endpoint", "127.0.0.1:6381"},
            {"kvcm.meta_replication.group_id", "column-0"},
            {"kvcm.meta_replication.baseline_id", "empty-v1"},
            {"kvcm.meta_replication.replica_storage_uri", "rocksdb:///tmp/replication-test?persistent_type=rocksdb"},
            {"kvcm.coordination.uri", "redis://127.0.0.1:6379"}};
        ASSERT_TRUE(server_.config_.Parse("", settings));
        ASSERT_TRUE(server_.config_.Check());
        server_.coordination_backend_ = backend_;
        server_.replication_lock_key_ = "column-lock";
        server_.leader_elector_ = std::make_shared<LeaderElector>(backend_, "column-lock", "replica-boot", 10000, 100);
        origin_.group_id = "column-0";
        origin_.baseline_id = "empty-v1";
        origin_.source_id = "source-boot";
        origin_.history_id = "history";
        origin_.leader_epoch = 17;
    }

    Server server_;
    std::shared_ptr<ReplicaCoordinationBackend> backend_;
    MetadataReplicationOrigin origin_;
};

TEST_F(ServerMetadataReplicationTest, ValidSourceChecksReadyAndBootstrapWithoutRenewingItsLease) {
    EXPECT_TRUE(server_.ValidateReplicationSource(origin_));
    EXPECT_EQ(1, backend_->validations);
    EXPECT_EQ("column-lock", backend_->last_key);
    EXPECT_EQ(0, backend_->lease_updates);
    EXPECT_TRUE(server_.leader_elector_->campaign_enabled_.load());
    EXPECT_FALSE(server_.leader_elector_->IsLeader());
}

TEST_F(ServerMetadataReplicationTest, UnknownExpiredOrMismatchedAuthorityFailsClosed) {
    for (const auto error : {EC_UNIMPLEMENTED, EC_NOENT, EC_MISMATCH, EC_TIMEOUT}) {
        backend_->validation_error = error;
        EXPECT_FALSE(server_.ValidateReplicationSource(origin_));
        EXPECT_TRUE(server_.leader_elector_->campaign_enabled_.load());
    }
    backend_->validation_error = EC_OK;
    origin_.baseline_id = "other-baseline";
    const auto validations = backend_->validations;
    EXPECT_FALSE(server_.ValidateReplicationSource(origin_));
    EXPECT_EQ(validations, backend_->validations);
}

TEST_F(ServerMetadataReplicationTest, BootstrapAuthorizationCannotBeReplacedByAFormerReplica) {
    EXPECT_EQ(EC_OK, server_.AuthorizeReplicationBootstrap("source-boot", 17));
    EXPECT_EQ(EC_OK, server_.AuthorizeReplicationBootstrap("source-boot", 17));
    EXPECT_EQ(EC_MISMATCH, server_.AuthorizeReplicationBootstrap("replica-boot", 18));
    EXPECT_EQ(EC_MISMATCH, server_.AuthorizeReplicationBootstrap("source-new-boot", 19));
    std::string owner;
    uint64_t epoch = 0;
    ASSERT_EQ(EC_OK, backend_->GetEpochBootstrap("column-lock", "empty-v1", owner, epoch));
    EXPECT_EQ("source-boot", owner);
    EXPECT_EQ(17, epoch);
}

TEST_F(ServerMetadataReplicationTest, BootstrapReadFailureDoesNotAuthorizeAnotherSource) {
    ASSERT_EQ(EC_OK, server_.AuthorizeReplicationBootstrap("source-boot", 17));
    backend_->get_error = EC_TIMEOUT;
    EXPECT_EQ(EC_TIMEOUT, server_.AuthorizeReplicationBootstrap("replica-boot", 18));
    backend_->get_error = EC_OK;
    EXPECT_EQ(EC_MISMATCH, server_.AuthorizeReplicationBootstrap("replica-boot", 18));
}

TEST_F(ServerMetadataReplicationTest, CachedSourceAuthorityExpiresAndCannotFollowThePromotedRole) {
    ASSERT_TRUE(server_.ValidateReplicationSource(origin_));
    ASSERT_TRUE(server_.ValidateReplicationStream(origin_));
    server_.metadata_role_.store(Server::MetadataRole::kPromoting);
    EXPECT_FALSE(server_.ValidateReplicationStream(origin_));
    server_.metadata_role_.store(Server::MetadataRole::kPreparing);
    auto expired = std::make_shared<Server::MetadataAuthority>();
    expired->source_id = origin_.source_id;
    expired->history_id = origin_.history_id;
    expired->epoch = origin_.leader_epoch;
    expired->deadline_us = server_.leader_elector_->GetLeaseClockTimeUs() - 1;
    std::atomic_store(&server_.metadata_authority_, std::shared_ptr<const Server::MetadataAuthority>(expired));
    EXPECT_FALSE(server_.ValidateReplicationStream(origin_));
}

TEST_F(ServerMetadataReplicationTest, NacosTransportLossOnlyPreservesExistingStreamUntilOriginalDeadline) {
    server_.config_.coordination_uri_ = "nacos://127.0.0.1:8848";
    ASSERT_TRUE(server_.ValidateReplicationSource(origin_));
    const auto deadline = server_.metadata_authority_->deadline_us;
    server_.metadata_read_generation_.store(1);
    backend_->get_error = EC_TIMEOUT;
    // Keep the role monitor out of the recovery path in this authority-only fixture.
    server_.metadata_role_.store(Server::MetadataRole::kPromoting);
    server_.RefreshMetadataRole();
    server_.RefreshMetadataRole();
    EXPECT_FALSE(server_.ValidateReplicationStream(origin_, true));
    server_.metadata_role_.store(Server::MetadataRole::kPreparing);
    ASSERT_TRUE(server_.metadata_authority_);
    EXPECT_EQ(deadline, server_.metadata_authority_->deadline_us);
    EXPECT_EQ(0, server_.metadata_read_generation_.load());
    EXPECT_TRUE(server_.ValidateReplicationStream(origin_, true));
    EXPECT_FALSE(server_.ValidateReplicationStream(origin_));
    EXPECT_FALSE(server_.ValidateReplicationSource(origin_));
    auto other = origin_;
    ++other.leader_epoch;
    EXPECT_FALSE(server_.ValidateReplicationStream(other, true));
    auto expired = std::make_shared<Server::MetadataAuthority>(*server_.metadata_authority_);
    expired->deadline_us = server_.leader_elector_->GetLeaseClockTimeUs() - 1;
    server_.metadata_authority_ = expired;
    EXPECT_FALSE(server_.ValidateReplicationStream(origin_, true));
}

TEST_F(ServerMetadataReplicationTest, RedisTimeoutAndInvalidNacosRecordsRevokeExistingStreams) {
    for (const auto error : {EC_TIMEOUT, EC_NOENT, EC_MISMATCH, EC_IO_ERROR}) {
        if (error != EC_TIMEOUT) {
            server_.config_.coordination_uri_ = "nacos://127.0.0.1:8848";
        }
        backend_->get_error = EC_OK;
        ASSERT_TRUE(server_.ValidateReplicationSource(origin_));
        backend_->get_error = error;
        server_.metadata_role_.store(Server::MetadataRole::kPromoting);
        server_.RefreshMetadataRole();
        server_.metadata_role_.store(Server::MetadataRole::kPreparing);
        EXPECT_FALSE(server_.ValidateReplicationStream(origin_, true));
    }
}

TEST_F(ServerMetadataReplicationTest, NoninitialHistoryCannotPretendToHaveAnEmptyReplicaBaseline) {
    origin_.history_id = "history-after-takeover";
    EXPECT_FALSE(server_.ValidateReplicationSource(origin_));
    origin_.source_id = "new-primary";
    origin_.leader_epoch = 18;
    EXPECT_FALSE(server_.ValidateReplicationSource(origin_));
}

TEST_F(ServerMetadataReplicationTest, HotActivationRequiresTheExactInheritedSourceRecord) {
    const auto payload = origin_.history_id + "\n" + origin_.baseline_id;
    EXPECT_TRUE(server_.IsHotActivationHistoryCompatible(origin_, "source-boot", 17, payload, 18));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "source-boot", 16, payload, 18));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "source-boot", 17, "other-history\nempty-v1", 18));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "source-boot", 17, "history\nother-baseline", 18));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "other-source", 17, payload, 18));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "", 17, payload, 18));
}

TEST_F(ServerMetadataReplicationTest, UnservedCandidateMayReuseItsOwnEarlierActivationAttempts) {
    // Epoch gaps alone do not prove that an intermediate candidate served.
    // The persisted last activation still belongs to this unique process.
    EXPECT_TRUE(server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 18, "attempt-18\nempty-v1", 25));
    EXPECT_TRUE(server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 23, "attempt-23\nempty-v1", 25));
    EXPECT_FALSE(
        server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 18, "attempt-18\nother-baseline", 25));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 18, "attempt-without-baseline", 25));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 18, "\nempty-v1", 25));
    EXPECT_FALSE(
        server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 18, "attempt-18\nempty-v1\nextra", 25));
}

TEST_F(ServerMetadataReplicationTest, HiddenForeignActivationAndAnotherProcessCannotReuseTheOldBranch) {
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "C-process", 19, "C-history\nempty-v1", 20));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "source-boot", 19, "C-history\nempty-v1", 20));
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(
        origin_, "replica-new-process", 19, "candidate-history\nempty-v1", 20));
}

TEST_F(ServerMetadataReplicationTest, CurrentOrFutureEpochCannotBeAnInheritedActivation) {
    for (const auto &owner : {"source-boot", "replica-boot"}) {
        EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, owner, 0, "history\nempty-v1", 18));
        EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, owner, 17, "history\nempty-v1", 0));
        EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, owner, 17, "history\nempty-v1", 17));
        EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, owner, 18, "history\nempty-v1", 17));
    }
}

TEST_F(ServerMetadataReplicationTest, AProcessThatServedCannotReuseSourceOrSelfActivation) {
    server_.metadata_ever_served_.store(true);
    EXPECT_FALSE(server_.IsHotActivationHistoryCompatible(origin_, "source-boot", 17, "history\nempty-v1", 20));
    EXPECT_FALSE(
        server_.IsHotActivationHistoryCompatible(origin_, "replica-boot", 18, "candidate-history\nempty-v1", 20));
}
