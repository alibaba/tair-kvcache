#include <cstring>
#include <filesystem>
#include <fstream>
#include <gmock/gmock.h>
#include <type_traits>

#include "kv_cache_manager/client/src/internal/stub/stub.h"
#include "kv_cache_manager/client/src/meta_client_impl.h"
#include "src/master/common/unittest.h"

using namespace kv_cache_manager;

// Legacy clients deduce the member pointer without specifying a signature.
static_assert(std::is_member_function_pointer_v<decltype(&MetaClient::StartWrite)>);

class MetaClientTest : public TESTBASE {
public:
    void SetUp() override {
        LoggerBroker::InitLoggerForClientOnce();
        root_path_ = GetPrivateTestRuntimeDataPath();
        client_config_ = R"({
            "instance_group": "test_group",
            "instance_id": "test_instance",
            "address": [
                "127.0.0.1:8080",
                "127.0.0.1:9191"
            ],
            "block_size": 16,
            "location_spec_infos": {
                "tp0": 1024
            },
            "model_deployment": {
                "model_name": "test_model",
                "dtype": "FP8",
                "use_mla": false,
                "tp_size": 1,
                "dp_size": 1,
                "pp_size": 1
            },
            "location_spec_groups": {
                "group0": ["tp0"]
            },
            "default_query_type": 4
        })";
        init_params_.role_type = RoleType::HYBRID;
    }

    void TearDown() override {}

protected:
    std::string root_path_;
    std::string client_config_;
    InitParams init_params_;
};

class MockStub : public Stub {
public:
    using KeyType = Stub::KeyType;
    using KeyVector = Stub::KeyVector;
    using TokenIds = Stub::TokenIds;
    using TokenIdsVector = Stub::TokenIdsVector;
    using LocationSpecInfoMap = Stub::LocationSpecInfoMap;
    using LocationSpecGroups = Stub::LocationSpecGroups;

    MOCK_METHOD(ClientErrorCode, AddConnection, (const std::string &address, uint32_t connection_timeout), (override));

    MOCK_METHOD(void, RemoveAllConnections, (), (override));

    MOCK_METHOD((std::pair<ClientErrorCode, std::string>),
                RegisterInstance,
                (const std::string &trace_id,
                 const std::string instance_group,
                 const std::string &instance_id,
                 int32_t block_size,
                 const LocationSpecInfoMap &location_spec_infos,
                 const ModelDeployment &model_deployment,
                 const LocationSpecGroups &location_spec_groups,
                 QueryType default_query_type),
                (override));

    MOCK_METHOD((std::pair<ClientErrorCode, InstanceInfo>),
                GetInstanceInfo,
                (const std::string &trace_id, const std::string &instance_id),
                (override));

    MOCK_METHOD((std::pair<ClientErrorCode, Metas>),
                GetCacheMeta,
                (const std::string &trace_id,
                 const std::string &instance_id,
                 const KeyVector &keys,
                 const TokenIdsVector &tokens,
                 const BlockMask &block_mask,
                 int32_t detail_level),
                (override));

    MOCK_METHOD((std::pair<ClientErrorCode, Locations>),
                GetCacheLocation,
                (const std::string &trace_id,
                 const std::string &instance_id,
                 QueryType query_type,
                 const KeyVector &keys,
                 const TokenIdsVector &tokens,
                 const BlockMask &block_mask,
                 int32_t sw_size,
                 const std::vector<std::string> &location_spec_names,
                 std::vector<std::string> *cache_key_metas),
                (override));

    MOCK_METHOD((std::pair<ClientErrorCode, int64_t>),
                GetCacheLocationLen,
                (const std::string &trace_id,
                 const std::string &instance_id,
                 QueryType query_type,
                 const KeyVector &keys,
                 const TokenIdsVector &tokens,
                 int32_t sw_size),
                (override));

    MOCK_METHOD((std::pair<ClientErrorCode, WriteLocation>),
                StartWriteCache,
                (const std::string &trace_id,
                 const std::string &instance_id,
                 const KeyVector &keys,
                 const TokenIdsVector &tokens,
                 const std::vector<std::string> &location_spec_group_names,
                 int64_t write_timeout_seconds,
                 int32_t min_replica_count,
                 std::optional<StorageReplicaRequirement> storage_replica_requirement,
                 const std::vector<std::string> &cache_key_metas,
                 const std::string &refresh_existing_key_meta,
                 const std::string &session_id),
                (override));

    MOCK_METHOD(ClientErrorCode,
                FinishWriteCache,
                (const std::string &trace_id,
                 const std::string &instance_id,
                 const std::string write_session_id,
                 const BlockMask &success_block,
                 const Locations &locations),
                (override));

    MOCK_METHOD(ClientErrorCode,
                RemoveCache,
                (const std::string &trace_id,
                 const std::string &instance_id,
                 const KeyVector &keys,
                 const TokenIdsVector &tokens,
                 const BlockMask &block_mask),
                (override));

    MOCK_METHOD((std::pair<ClientErrorCode, BackendLocations>),
                GetCacheLocationsByBackend,
                (const std::string&, const std::string&, const KeyVector&, const TokenIdsVector&,
                 const BlockMask&, const std::vector<std::string>&, StorageType, BackendSelectStrategy,
                 std::vector<std::vector<std::string>> *),
                (override));
    MOCK_METHOD((std::pair<ClientErrorCode, HostCacheState>),
                GetHostCacheState,
                (const std::string&, const std::string&, QueryType, const KeyVector&,
                 const std::vector<std::string>&, int32_t, const std::vector<StorageType>&),
                (override));
    MOCK_METHOD(bool, TrimCache, (), (override));

    MOCK_METHOD((std::pair<ClientErrorCode, ClusterInfo>),
                GetClusterInfo,
                (const std::string &trace_id, const std::string &instance_id),
                (override));
};

TEST_F(MetaClientTest, TestCreateSimple) {
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);
    // 期望 AddConnection 被调用一次，地址是 "127.0.0.1:8080"，timeout 任意，返回 ER_OK
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));
    // 期望 RegisterInstance 被调用一次，参数不逐个校验（使用 _），返回 (ER_OK, "session_id")
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 QueryType::QT_PREFIX_MATCH_WITH_MAMBA))
        .Times(1)
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("{fake_storage_config}"))));
    auto ec = client->Init(client_config_, init_params_);
    ASSERT_EQ(ec, ER_OK);
}

TEST_F(MetaClientTest, TestStartWriteStorageReplicaRequirement) {
    using ::testing::_;
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", _)).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("{}"))));
    ASSERT_EQ(ER_OK, client->Init(client_config_, init_params_));
    EXPECT_CALL(*mock_stub,
                StartWriteCache("target-write",
                                "test_instance",
                                _,
                                _,
                                _,
                                60,
                                0,
                                ::testing::Truly([](const std::optional<StorageReplicaRequirement> &requirement) {
                                    return requirement && requirement->storage_type == StorageType::ST_TAIRMEMPOOL &&
                                           requirement->min_location_count == 2;
                                }),
                                ::testing::IsEmpty(),
                                ::testing::IsEmpty(),
                                ::testing::IsEmpty()))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, WriteLocation{})));
    EXPECT_EQ(
        ER_OK,
        client
            ->StartWrite("target-write", {42}, {}, {}, 60, 0, StorageReplicaRequirement{StorageType::ST_TAIRMEMPOOL, 2})
            .first);
    EXPECT_CALL(*mock_stub,
                StartWriteCache("exclude-write",
                                "test_instance",
                                _,
                                _,
                                _,
                                60,
                                0,
                                ::testing::Truly([](const std::optional<StorageReplicaRequirement> &requirement) {
                                    return requirement && requirement->storage_type == StorageType::ST_UNSPECIFIED &&
                                           requirement->min_location_count == 1 &&
                                           requirement->excluded_storage_types ==
                                               std::vector<StorageType>{StorageType::ST_EVENT_REPORT_L1P5,
                                                                        StorageType::ST_EVENT_REPORT_L2};
                                }),
                                ::testing::IsEmpty(),
                                ::testing::IsEmpty(),
                                ::testing::IsEmpty()))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, WriteLocation{})));
    EXPECT_EQ(ER_OK,
              client
                  ->StartWrite(
                      "exclude-write",
                      {42},
                      {},
                      {},
                      60,
                      0,
                      StorageReplicaRequirement{StorageType::ST_UNSPECIFIED,
                                                1,
                                                {StorageType::ST_EVENT_REPORT_L1P5, StorageType::ST_EVENT_REPORT_L2}})
                  .first);
}

TEST_F(MetaClientTest, TestStartWriteMetadataAndStorageReplicaRequirement) {
    using ::testing::_;
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", _)).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("{}"))));
    ASSERT_EQ(ER_OK, client->Init(client_config_, init_params_));
    EXPECT_CALL(
        *mock_stub,
        StartWriteCache(
            "plain", "test_instance", _, _, _, 60, 0, _, ::testing::IsEmpty(), ::testing::IsEmpty(), "writer-a"))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, WriteLocation{})));
    EXPECT_EQ(ER_OK, client->StartWriteWithSession("plain", {42}, {}, {}, 60, 0, std::nullopt, "writer-a").first);
    EXPECT_CALL(
        *mock_stub,
        StartWriteCache("tagged", "test_instance", _, _, _, 60, 0, _, ::testing::ElementsAre("D"), "P", "writer-b"))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, WriteLocation{})));
    EXPECT_EQ(ER_OK,
              client->StartWriteWithMeta("tagged", {42}, {}, {}, 60, 0, {"D"}, std::nullopt, "P", "writer-b").first);
    const std::vector<std::string> metadata{"D"};
    EXPECT_CALL(*mock_stub,
                StartWriteCache("target-meta",
                                "test_instance",
                                _,
                                _,
                                _,
                                60,
                                0,
                                ::testing::Truly([](const std::optional<StorageReplicaRequirement> &requirement) {
                                    return requirement && requirement->storage_type == StorageType::ST_NFS &&
                                           requirement->min_location_count == 1;
                                }),
                                metadata,
                                ::testing::IsEmpty(),
                                ::testing::IsEmpty()))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, WriteLocation{})));
    EXPECT_EQ(ER_OK, client->StartWriteWithMeta("target-meta", {42}, {}, {}, 60, 0, metadata,
                                               StorageReplicaRequirement{StorageType::ST_NFS, 1}).first);
    EXPECT_CALL(*mock_stub,
                StartWriteCache("refresh-meta", "test_instance", _, _, _, 60, 0, _, _, "P", ::testing::IsEmpty()))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, WriteLocation{})));
    EXPECT_EQ(ER_OK, client->StartWriteWithMeta("refresh-meta", {42}, {}, {}, 60, 0, {"P"}, std::nullopt, "P").first);
}

TEST_F(MetaClientTest, TestCreateWithLeaderMode) {
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);
    // 127.0.0.1:9191是主，127.0.0.1:8080是从，双方都能正常连接上
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, RemoveAllConnections()).Times(1).WillOnce(::testing::Return());
    // 当向从节点RegisterInstance时，会返回非主错误
    ::testing::Sequence call_register_seq;
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_))
        .InSequence(call_register_seq)
        .WillOnce(::testing::Return(std::make_pair(ER_SERVICE_NOT_LEADER, std::string("{}"))));
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_))
        .InSequence(call_register_seq)
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("{fake_storage_config}"))));
    auto ec = client->Init(client_config_, init_params_);
    ASSERT_EQ(ec, ER_OK);
}

// 测试所有地址都不是Leader的情况
TEST_F(MetaClientTest, TestCreateWithAllNotLeader) {
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);

    // 期望所有地址都被尝试连接
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));

    // 期望每次RegisterInstance都返回非Leader错误
    EXPECT_CALL(*mock_stub, RemoveAllConnections()).Times(2).WillRepeatedly(::testing::Return());
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_))
        .Times(2)
        .WillRepeatedly(::testing::Return(std::make_pair(ER_SERVICE_NOT_LEADER, std::string("{}"))));

    auto ec = client->Init(client_config_, init_params_);
    // 根据当前实现，如果所有节点都不是Leader，最终会返回ER_SERVICE_NOT_LEADER
    ASSERT_EQ(ec, ER_SERVICE_NOT_LEADER);
}

TEST_F(MetaClientTest, UnreachableFirstAddressFallsThroughToLeader) {
    using ::testing::_;
    auto mock_stub = new MockStub();
    MetaClientImpl client;
    client.stub_.reset(mock_stub);
    ::testing::InSequence ordered;
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", _)).WillOnce(::testing::Return(ER_CONNECT_FAIL));
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", _)).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("storage"))));
    ASSERT_EQ(ER_OK, client.Init(client_config_, init_params_));
    EXPECT_EQ("storage", client.GetStorageConfig());
}

TEST_F(MetaClientTest, ConnectionFailureSurvivesLaterLeaderErrors) {
    using ::testing::_;
    for (auto status : {ER_SERVICE_NOT_LEADER, ER_SERVICE_NOT_READY}) {
        SCOPED_TRACE(status);
        auto mock_stub = new MockStub();
        MetaClientImpl client;
        client.stub_.reset(mock_stub);
        ::testing::InSequence ordered;
        EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", _)).WillOnce(::testing::Return(ER_CONNECT_FAIL));
        EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", _)).WillOnce(::testing::Return(ER_OK));
        EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
            .WillOnce(::testing::Return(std::make_pair(status, std::string())));
        EXPECT_CALL(*mock_stub, RemoveAllConnections());
        EXPECT_EQ(ER_CONNECT_FAIL, client.Init(client_config_, init_params_));
    }
}

TEST_F(MetaClientTest, ConnectionFailureBetweenLeaderErrorsDoesNotMaskTerminalRegistrationError) {
    using ::testing::_;
    const auto last = client_config_.find(R"("127.0.0.1:9191")");
    ASSERT_NE(last, std::string::npos);
    // Retry distinct addresses in order, skipping the repeated first peer.
    client_config_.insert(last, R"("127.0.0.1:8181", "127.0.0.1:8080", )");
    for (auto status : {ER_SERVICE_NOT_READY, ER_INVALID_GRPCSTATUS, ER_OK}) {
        SCOPED_TRACE(status);
        auto mock_stub = new MockStub();
        MetaClientImpl client;
        client.stub_.reset(mock_stub);
        ::testing::InSequence ordered;
        EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", _)).WillOnce(::testing::Return(ER_OK));
        EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
            .WillOnce(::testing::Return(std::make_pair(ER_SERVICE_NOT_LEADER, std::string())));
        EXPECT_CALL(*mock_stub, RemoveAllConnections());
        EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8181", _)).WillOnce(::testing::Return(ER_CONNECT_FAIL));
        EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", _)).WillOnce(::testing::Return(ER_OK));
        EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
            .WillOnce(::testing::Return(std::make_pair(status, std::string())));
        if (status == ER_SERVICE_NOT_READY) {
            EXPECT_CALL(*mock_stub, RemoveAllConnections());
        }
        EXPECT_EQ(status == ER_SERVICE_NOT_READY ? ER_CONNECT_FAIL : status, client.Init(client_config_, init_params_));
    }
}

TEST_F(MetaClientTest, DoesNotReplayRegistrationAfterTransportFailure) {
    using ::testing::_;
    auto mock_stub = new MockStub();
    MetaClientImpl client;
    client.stub_.reset(mock_stub);
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", _)).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", _)).Times(0);
    EXPECT_CALL(*mock_stub, RegisterInstance(_, _, _, _, _, _, _, _))
        .WillOnce(::testing::Return(std::make_pair(ER_INVALID_GRPCSTATUS, std::string())));
    EXPECT_EQ(ER_INVALID_GRPCSTATUS, client.Init(client_config_, init_params_));
}

TEST_F(MetaClientTest, TestCreateWithConnectFail) {
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);

    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_))
        .Times(1)
        .WillOnce(::testing::Return(ER_CONNECT_FAIL));
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:9191", ::testing::_))
        .Times(1)
        .WillOnce(::testing::Return(ER_CONNECT_FAIL));

    auto ec = client->Init(client_config_, init_params_);
    // 期望返回连接失败错误
    ASSERT_EQ(ec, ER_CONNECT_FAIL);
}

// 测试RegisterInstance返回其他错误的情况
TEST_F(MetaClientTest, TestCreateWithRegisterError) {
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);

    // 第一个地址连接成功
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));

    // RegisterInstance返回内部错误
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_))
        .Times(1)
        .WillOnce(::testing::Return(std::make_pair(ER_SERVICE_INTERNAL_ERROR, std::string("{}"))));

    auto ec = client->Init(client_config_, init_params_);
    // 期望返回内部错误
    ASSERT_EQ(ec, ER_SERVICE_INTERNAL_ERROR);
}

// 测试单个地址的情况（非主从模式）
TEST_F(MetaClientTest, TestCreateSingleAddress) {
    // 修改配置为单个地址
    client_config_ = R"({
        "instance_group": "test_group",
        "instance_id": "test_instance",
        "address": [
            "127.0.0.1:8080"
        ],
        "block_size": 16,
        "location_spec_infos": {
            "tp0": 1024
        },
        "model_deployment": {
            "model_name": "test_model",
            "dtype": "FP8",
            "use_mla": false,
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1
        },
        "location_spec_groups": {
            "group0": ["tp0"]
        }
    })";

    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);

    // 期望只调用一次AddConnection
    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));

    // 期望只调用一次RegisterInstance并返回成功
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_))
        .Times(1)
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("{fake_storage_config}"))));

    auto ec = client->Init(client_config_, init_params_);
    ASSERT_EQ(ec, ER_OK);
}

TEST_F(MetaClientTest, TestMatchLocationLen) {
    auto mock_stub = new MockStub();
    auto client = std::make_unique<MetaClientImpl>();
    client->stub_.reset(mock_stub);

    EXPECT_CALL(*mock_stub, AddConnection("127.0.0.1:8080", ::testing::_)).Times(1).WillOnce(::testing::Return(ER_OK));
    EXPECT_CALL(*mock_stub,
                RegisterInstance(::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_,
                                 ::testing::_))
        .Times(1)
        .WillOnce(::testing::Return(std::make_pair(ER_OK, std::string("{fake_storage_config}"))));

    auto ec = client->Init(client_config_, init_params_);
    ASSERT_EQ(ec, ER_OK);

    // Test successful MatchLocationLen call
    const std::string trace_id = "test_trace_id";
    const QueryType query_type = QueryType::QT_PREFIX_MATCH;
    const std::vector<int64_t> keys = {1, 2, 3};
    const std::vector<int64_t> tokens = {4, 5, 6};
    const int32_t sw_size = 0;
    const int64_t expected_len = 2;

    EXPECT_CALL(*mock_stub, GetCacheLocationLen(trace_id, "test_instance", query_type, keys, tokens, sw_size))
        .Times(1)
        .WillOnce(::testing::Return(std::make_pair(ER_OK, expected_len)));

    auto [result_ec, len] = client->MatchLocationLen(trace_id, query_type, keys, tokens, sw_size);
    ASSERT_EQ(result_ec, ER_OK);
    ASSERT_EQ(len, expected_len);

    // Test failed MatchLocationLen call
    const ClientErrorCode expected_error = ER_SERVICE_INTERNAL_ERROR;
    EXPECT_CALL(*mock_stub, GetCacheLocationLen(trace_id + "_fail", "test_instance", query_type, keys, tokens, sw_size))
        .Times(1)
        .WillOnce(::testing::Return(std::make_pair(expected_error, int64_t{0})));

    auto [fail_result_ec, fail_len] = client->MatchLocationLen(trace_id + "_fail", query_type, keys, tokens, sw_size);
    ASSERT_EQ(fail_result_ec, expected_error);
    // The value of 'len' is not checked when error code is not ER_OK
}
