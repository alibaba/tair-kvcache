#include <gtest/gtest.h>

#include "src/master/common/unittest.h"
#include "src/master/service/util/manager_message_proto_util.h"

using namespace kv_cache_manager;

class ManagerMessageProtoUtilTest : public TESTBASE {};

TEST_F(ManagerMessageProtoUtilTest, CacheKeyMetaRoundTripsThroughLocationAndQueryView) {
    CacheLocation location;
    const std::string bytes("\xff\0", 2);
    location.set_cache_key_meta(bytes);
    proto::meta::CacheLocation response;
    ProtoConvert::CacheLocationViewToProto(CacheLocationView(location), &response, false);
    ASSERT_EQ(bytes, response.cache_key_meta());
    CacheLocation parsed;
    ProtoConvert::CacheLocationFromProto(&response, parsed);
    proto::admin::CacheLocation admin;
    ProtoConvert::CacheLocationToProto(parsed, &admin);
    EXPECT_EQ(bytes, admin.cache_key_meta());
}

TEST_F(ManagerMessageProtoUtilTest, CellConfigRoundTripAndDefaults) {
    proto::admin::CacheConfig proto;
    proto.set_cell_size(8);
    proto.set_cell_prefer_policy("strict");
    CacheConfig config;
    ProtoConvert::CacheConfigFromProto(&proto, config);
    proto.Clear();
    ProtoConvert::CacheConfigToProto(config, &proto);
    EXPECT_EQ(8u, proto.cell_size());
    EXPECT_EQ("strict", proto.cell_prefer_policy());
    proto.Clear();
    ProtoConvert::CacheConfigFromProto(&proto, config);
    EXPECT_EQ(0u, config.cell_size());
    EXPECT_TRUE(config.cell_prefer_policy().empty());
}

TEST_F(ManagerMessageProtoUtilTest, EmbeddedNulChecksumSurvivesProtoAndQueryView) {
    CacheLocation loc;
    std::vector<LocationSpec> specs;
    specs.emplace_back("tp0", "file://x");
    const std::string checksum("crc\0tail", 8);
    specs.back().set_checksum(checksum);

    proto::meta::LocationSpec meta_spec;
    ProtoConvert::LocationSpecToProto(specs.front(), &meta_spec);
    loc.set_location_specs(std::move(specs));
    EXPECT_EQ(checksum, meta_spec.checksum());
    LocationSpec parsed;
    ProtoConvert::LocationSpecFromProto(&meta_spec, parsed);
    EXPECT_TRUE(parsed.has_checksum());
    EXPECT_EQ(checksum, parsed.checksum());

    proto::admin::LocationSpec admin_spec;
    ProtoConvert::LocationSpecToProto(parsed, &admin_spec);
    EXPECT_EQ(checksum, admin_spec.checksum());
    ProtoConvert::LocationSpecFromProto(&admin_spec, parsed);
    EXPECT_EQ(checksum, parsed.checksum());

    CacheLocationView view(loc);
    proto::meta::CacheLocation meta_loc;
    ProtoConvert::CacheLocationViewToProto(view, &meta_loc, true);
    ASSERT_EQ(1, meta_loc.location_specs_size());
    EXPECT_EQ(checksum, meta_loc.location_specs(0).checksum());

    proto::admin::CacheLocation admin_loc;
    ProtoConvert::CacheLocationViewToProto(view, &admin_loc, true);
    ASSERT_EQ(1, admin_loc.location_specs_size());
    EXPECT_EQ(checksum, admin_loc.location_specs(0).checksum());
}

TEST_F(ManagerMessageProtoUtilTest, LocationSpecChecksumsRoundTripThroughMetaProto) {
    CacheLocation loc;
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_spec_size(1);
    std::vector<LocationSpec> specs;
    specs.emplace_back("tp0", "file://test_nfs/key?offset=0&size=1024");
    specs.back().set_checksum("crc64:00001234");
    loc.set_location_specs(std::move(specs));

    proto::meta::CacheLocation proto_loc;
    ProtoConvert::CacheLocationToProto(loc, &proto_loc);
    ASSERT_EQ(proto_loc.location_specs_size(), 1);
    EXPECT_EQ(proto_loc.location_specs(0).checksum(), "crc64:00001234");

    CacheLocation parsed;
    ProtoConvert::CacheLocationFromProto(&proto_loc, parsed);
    EXPECT_EQ(parsed.type(), DataStorageType::DATA_STORAGE_TYPE_NFS);
    ASSERT_EQ(parsed.SpecCount(), 1u);
    EXPECT_EQ(parsed.SpecName(0), "tp0");
    EXPECT_EQ(parsed.SpecChecksum(0), "crc64:00001234");
    EXPECT_TRUE(parsed.HasSpecChecksum(0));
}

TEST_F(ManagerMessageProtoUtilTest, LocationSpecChecksumsRoundTripThroughAdminProto) {
    CacheLocation loc;
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_spec_size(1);
    std::vector<LocationSpec> specs;
    specs.emplace_back("tp1", "file://test_nfs/key?offset=1024&size=1024");
    specs.back().set_checksum("base64:AbCd+/==");
    loc.set_location_specs(std::move(specs));

    proto::admin::CacheLocation proto_loc;
    ProtoConvert::CacheLocationToProto(loc, &proto_loc);
    ASSERT_EQ(proto_loc.location_specs_size(), 1);
    EXPECT_EQ(proto_loc.location_specs(0).checksum(), "base64:AbCd+/==");

    CacheLocation parsed;
    ProtoConvert::CacheLocationFromProto(&proto_loc, parsed);
    EXPECT_EQ(parsed.type(), DataStorageType::DATA_STORAGE_TYPE_NFS);
    ASSERT_EQ(parsed.SpecCount(), 1u);
    EXPECT_EQ(parsed.SpecName(0), "tp1");
    EXPECT_EQ(parsed.SpecChecksum(0), "base64:AbCd+/==");
    EXPECT_TRUE(parsed.HasSpecChecksum(0));
}

TEST_F(ManagerMessageProtoUtilTest, EmptyChecksumRoundTripsAsAbsent) {
    CacheLocation loc;
    LocationSpec reused("tp0", "file://test");
    reused.set_checksum("");
    loc.set_location_specs({reused});

    proto::meta::CacheLocation proto_loc;
    ProtoConvert::CacheLocationToProto(loc, &proto_loc);
    ASSERT_EQ(proto_loc.location_specs_size(), 1);
    EXPECT_EQ(proto_loc.location_specs(0).checksum(), "");

    CacheLocation parsed;
    ProtoConvert::CacheLocationFromProto(&proto_loc, parsed);
    ASSERT_EQ(parsed.SpecCount(), 1u);
    EXPECT_FALSE(parsed.HasSpecChecksum(0));
    EXPECT_EQ(parsed.SpecChecksum(0), "");

    proto::admin::LocationSpec admin_spec;
    reused.set_checksum("previous");
    ProtoConvert::LocationSpecFromProto(&admin_spec, reused);
    EXPECT_FALSE(reused.has_checksum());
    loc.set_location_specs({reused});
    EXPECT_EQ(std::string::npos, loc.ToJsonString().find("checksum"));
}

TEST_F(ManagerMessageProtoUtilTest, ProtoWithoutChecksumRemainsAbsent) {
    proto::meta::CacheLocation proto_loc;
    proto_loc.add_location_specs()->set_name("tp0");
    CacheLocation parsed;

    ProtoConvert::CacheLocationFromProto(&proto_loc, parsed);

    ASSERT_EQ(parsed.SpecCount(), 1u);
    EXPECT_FALSE(parsed.HasSpecChecksum(0));
    EXPECT_EQ(parsed.SpecChecksum(0), "");
}

TEST_F(ManagerMessageProtoUtilTest, CacheLocationViewOnlySerializesChecksumWhenRequested) {
    CacheLocation location;
    const CacheLocationView view(location);
    EXPECT_FALSE(view.HasSpecs());
    std::vector<LocationSpec> specs;
    specs.emplace_back("tp0", "file://test");
    specs.back().set_checksum("-42");
    specs.emplace_back("tp1", "file://second");
    location.set_location_specs(std::move(specs));
    EXPECT_TRUE(view.HasSpecs());
    ASSERT_EQ(2u, view.SpecCount());
    EXPECT_EQ("tp0", view.SpecName(0));
    EXPECT_EQ("file://test", view.SpecUriString(0));
    EXPECT_TRUE(view.HasSpecChecksum(0));
    EXPECT_EQ("-42", view.SpecChecksum(0));
    EXPECT_FALSE(view.HasSpecChecksum(1));
    std::string uris;
    for (size_t i = 0; i < view.SpecCount(); ++i) {
        view.AppendSpecUri(i, uris);
    }
    EXPECT_EQ("file://testfile://second", uris);

    proto::meta::CacheLocation hidden;
    ProtoConvert::CacheLocationViewToProto(view, &hidden, false);
    ASSERT_EQ(hidden.location_specs_size(), 2);
    EXPECT_EQ("", hidden.location_specs(0).checksum());

    proto::meta::CacheLocation included;
    ProtoConvert::CacheLocationViewToProto(view, &included, true);
    ASSERT_EQ(included.location_specs_size(), 2);
    EXPECT_EQ("-42", included.location_specs(0).checksum());
    EXPECT_EQ("tp1", included.location_specs(1).name());
    EXPECT_EQ("file://second", included.location_specs(1).uri());
    EXPECT_TRUE(included.location_specs(1).checksum().empty());
}

TEST_F(ManagerMessageProtoUtilTest, ReusedProtoClearsChecksumWhenSourceHasNoValue) {
    LocationSpec source("tp0", "file://test");
    source.set_checksum("-42");
    proto::meta::LocationSpec proto_spec;
    ProtoConvert::LocationSpecToProto(source, &proto_spec);

    source.clear_checksum();
    ProtoConvert::LocationSpecToProto(source, &proto_spec);
    EXPECT_EQ("", proto_spec.checksum());

    LocationSpec restored;
    ProtoConvert::LocationSpecFromProto(&proto_spec, restored);
    EXPECT_FALSE(restored.has_checksum());
}

TEST_F(ManagerMessageProtoUtilTest, EmptyProtoChecksumClearsReusedObject) {
    proto::meta::LocationSpec proto_spec;
    proto_spec.set_checksum("0000");
    LocationSpec restored;
    ProtoConvert::LocationSpecFromProto(&proto_spec, restored);
    EXPECT_TRUE(restored.has_checksum());
    EXPECT_EQ("0000", restored.checksum());

    proto_spec.clear_checksum();
    ProtoConvert::LocationSpecFromProto(&proto_spec, restored);
    EXPECT_FALSE(restored.has_checksum());
    EXPECT_EQ("", restored.checksum());
}
