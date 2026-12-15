#include <gtest/gtest.h>

#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/meta/cache_location.h"

using namespace kv_cache_manager;

class CacheLocationTest : public TESTBASE {};

TEST_F(CacheLocationTest, OpaqueKeyMetaSurvivesCopyAndStorageRecovery) {
    CacheLocation loc;
    const auto legacy_json = loc.ToJsonString();
    for (const auto &meta : {std::string("P"), std::string("\0", 1), std::string("\xff\0D", 3), std::string(256, 'm')}) {
        loc.set_cache_key_meta(meta);
        CacheLocation copy(loc);
        loc.set_cache_key_meta("");
        ASSERT_EQ(meta, copy.cache_key_meta());
        CacheLocation moved(std::move(copy));
        EXPECT_EQ(meta, moved.cache_key_meta());
        const auto json = moved.ToJsonString();
        EXPECT_EQ(std::string::npos, json.find('\xff'));
        LocationIdInterner interner;
        ASSERT_TRUE(loc.FromJsonStringInterned(json, interner));
        EXPECT_EQ(meta, loc.cache_key_meta());
        ASSERT_TRUE(loc.FromJsonString(legacy_json));
        EXPECT_TRUE(loc.cache_key_meta().empty());
    }
}

TEST_F(CacheLocationTest, DefaultLocationSpecChecksumIsAbsent) {
    LocationSpec spec("tp0", "file://x/y?offset=0&size=1024");
    EXPECT_EQ(spec.checksum(), "");
    EXPECT_FALSE(spec.has_checksum());
}

TEST_F(CacheLocationTest, PerSpecChecksumsRoundTripThroughJson) {
    CacheLocation loc;
    loc.set_id("loc-1");
    loc.set_status(CacheLocationStatus::CLS_SERVING);
    loc.set_type(DataStorageType::DATA_STORAGE_TYPE_NFS);
    loc.set_spec_size(2);
    std::vector<LocationSpec> specs;
    specs.emplace_back("spec-a", "file://x/y?offset=0&size=1024");
    specs.back().set_checksum("crc64:0123456789abcdef");
    specs.emplace_back("spec-b", "file://x/z?offset=0&size=1024");
    specs.back().set_checksum("sha256:00000123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd");
    loc.set_location_specs(std::move(specs));

    const std::string json = loc.ToJsonString();
    EXPECT_NE(json.find("checksum"), std::string::npos);

    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    ASSERT_EQ(parsed.location_specs().size(), 2u);
    EXPECT_EQ(parsed.location_specs()[0].checksum(), "crc64:0123456789abcdef");
    EXPECT_TRUE(parsed.location_specs()[0].has_checksum());
    EXPECT_EQ(parsed.location_specs()[1].checksum(),
              "sha256:00000123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd");
    EXPECT_TRUE(parsed.location_specs()[1].has_checksum());
    EXPECT_EQ(parsed.id(), "loc-1");
}

TEST_F(CacheLocationTest, LegacyJsonWithoutChecksumKeepsPresenceFalse) {
    // Old metadata without checksum remains absent.
    const std::string legacy_json = R"({"id":"loc-1","status":3,"type":4,"spec_size":1,"create_time":0,)"
                                    R"("location_specs":[{"name":"spec-a","uri":"file://x/y?offset=0&size=1024"}]})";
    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(legacy_json));
    ASSERT_EQ(parsed.location_specs().size(), 1u);
    EXPECT_EQ(parsed.location_specs()[0].checksum(), "");
    EXPECT_FALSE(parsed.location_specs()[0].has_checksum());
    EXPECT_EQ(parsed.id(), "loc-1");
    EXPECT_EQ(parsed.status(), CacheLocationStatus::CLS_SERVING);
}

TEST_F(CacheLocationTest, UserDataRoundTripsAndOldRecordsClearPresence) {
    CacheLocation old;
    auto user_data = std::make_shared<KvMetaObjectUserData>();
    user_data->userdata1 = 0;
    user_data->userdata2 = std::string("a\0b", 3);
    CacheLocation current(old);
    current.set_object_user_data(user_data);
    ASSERT_TRUE(current.object_user_data());
    EXPECT_GT(current.EstimateMemUsage(), old.EstimateMemUsage());

    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(current.ToJsonString()));
    ASSERT_TRUE(parsed.object_user_data());
    EXPECT_EQ(user_data->userdata1, parsed.object_user_data()->userdata1);
    EXPECT_EQ(user_data->userdata2, parsed.object_user_data()->userdata2);
    ASSERT_TRUE(parsed.FromJsonString(old.ToJsonString()));
    EXPECT_FALSE(parsed.object_user_data());
}

TEST_F(CacheLocationTest, KeyMetaAndObjectUserDataSurviveIndependentUpdates) {
    CacheLocation original;
    original.set_cache_key_meta("producer");
    auto data = std::make_shared<KvMetaObjectUserData>();
    data->userdata1 = 17;
    original.set_object_user_data(data);

    CacheLocation decoded;
    ASSERT_TRUE(decoded.FromJsonString(original.ToJsonString()));
    EXPECT_EQ("producer", decoded.cache_key_meta());
    ASSERT_TRUE(decoded.object_user_data());
    EXPECT_EQ(17, decoded.object_user_data()->userdata1);

    CacheLocation copy = decoded;
    copy.set_cache_key_meta("p");
    copy.set_cache_key_meta("");
    EXPECT_EQ(data->userdata1, copy.object_user_data()->userdata1);
    decoded.set_object_user_data(nullptr);
    EXPECT_EQ("producer", decoded.cache_key_meta());
    EXPECT_FALSE(decoded.object_user_data());
}

TEST_F(CacheLocationTest, ObjectUserDataSurvivesIndependentLocationCopies) {
    CacheLocation original;
    auto data = std::make_shared<KvMetaObjectUserData>();
    data->userdata1 = 17;
    original.set_object_user_data(data);

    CacheLocation decoded;
    ASSERT_TRUE(decoded.FromJsonString(original.ToJsonString()));
    ASSERT_TRUE(decoded.object_user_data());
    EXPECT_EQ(17, decoded.object_user_data()->userdata1);

    CacheLocation copy = decoded;
    CacheLocation assigned;
    assigned = decoded;
    const auto parsed_data = decoded.object_user_data();
    decoded.set_object_user_data(nullptr);
    EXPECT_FALSE(decoded.object_user_data());
    EXPECT_EQ(parsed_data, copy.object_user_data());
    EXPECT_EQ(parsed_data, assigned.object_user_data());

    assigned.set_object_user_data(data);
    EXPECT_EQ(data, assigned.object_user_data());
    EXPECT_EQ(parsed_data, copy.object_user_data());
}

TEST_F(CacheLocationTest, OpaqueChecksumIsPreserved) {
    LocationSpec spec("tp0", "file://x");
    std::string checksum = "校验:00FF/+=\"\\\n";
    checksum.append("\0tail", 5);
    spec.set_checksum(checksum);
    const std::string json = spec.ToJsonString();
    LocationSpec parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    EXPECT_EQ(parsed.checksum(), checksum);
    EXPECT_TRUE(parsed.has_checksum());
}

TEST_F(CacheLocationTest, ZeroChecksumHasExplicitJsonPresence) {
    LocationSpec spec("tp0", "file://x");
    spec.set_checksum("0");
    EXPECT_TRUE(spec.has_checksum());

    const std::string json = spec.ToJsonString();
    EXPECT_NE(json.find("\"checksum\":\"0\""), std::string::npos);

    LocationSpec parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    EXPECT_TRUE(parsed.has_checksum());
    EXPECT_EQ(parsed.checksum(), "0");
}

TEST_F(CacheLocationTest, CopyConstructorPreservesChecksumPresence) {
    CacheLocation original;
    std::vector<LocationSpec> specs;
    specs.emplace_back("tp0", "file://x");
    specs.back().set_checksum("0");
    original.set_location_specs(std::move(specs));

    CacheLocation copied(original);

    ASSERT_EQ(copied.location_specs().size(), 1u);
    EXPECT_TRUE(copied.location_specs()[0].has_checksum());
    EXPECT_EQ(copied.location_specs()[0].checksum(), "0");

    original.mutable_location_specs()[0].clear_checksum();
    EXPECT_TRUE(copied.location_specs()[0].has_checksum());
}

TEST_F(CacheLocationTest, ChecksumCopiesOwnTheirStorage) {
    LocationSpec original("tp0", "file://x");
    const std::string checksum("crc\0tail", 8);
    original.set_checksum(checksum);

    LocationSpec copied(original);
    LocationSpec assigned("tp1", "file://y");
    assigned.set_checksum("old");
    assigned = original;
    EXPECT_EQ(original.name_handle().get(), copied.name_handle().get());
    EXPECT_EQ(original.name_handle().get(), assigned.name_handle().get());
    EXPECT_NE(original.checksum().data(), copied.checksum().data());
    EXPECT_NE(original.checksum().data(), assigned.checksum().data());

    original.set_checksum("changed");
    EXPECT_EQ(checksum, copied.checksum());
    EXPECT_EQ(checksum, assigned.checksum());
    EXPECT_EQ("tp0", assigned.name());
    EXPECT_EQ("file://x", assigned.uri());

    const auto &self = assigned;
    assigned = self;
    EXPECT_EQ(checksum, assigned.checksum());

    original.clear_checksum();
    assigned = original;
    EXPECT_FALSE(assigned.has_checksum());
    EXPECT_TRUE(assigned.checksum().empty());

    original.set_checksum("");
    assigned = original;
    EXPECT_FALSE(assigned.has_checksum());
    EXPECT_TRUE(assigned.checksum().empty());
}

TEST_F(CacheLocationTest, ChecksumSetterCanBorrowExistingBuffer) {
    LocationSpec spec("tp0", "file://x");
    spec.set_checksum("crc64:00001234");
    spec.set_checksum(spec.checksum());
    EXPECT_EQ("crc64:00001234", spec.checksum());

    spec.set_checksum(spec.checksum().substr(6));
    EXPECT_EQ("00001234", spec.checksum());

    spec.set_checksum(std::string_view{});
    EXPECT_FALSE(spec.has_checksum());
    EXPECT_TRUE(spec.checksum().empty());
}

TEST_F(CacheLocationTest, ChecksumMovePreservesValueAndPresence) {
    for (const std::string &checksum : {std::string{}, std::string("crc\0tail", 8)}) {
        LocationSpec original("tp0", "file://x");
        original.set_checksum(checksum);
        const auto *buffer = original.checksum().data();

        LocationSpec moved(std::move(original));
        EXPECT_EQ(!checksum.empty(), moved.has_checksum());
        EXPECT_EQ(checksum, moved.checksum());
        EXPECT_EQ(buffer, moved.checksum().data());
        EXPECT_FALSE(original.has_checksum());
        EXPECT_TRUE(original.checksum().empty());
        EXPECT_TRUE(original.name().empty());

        LocationSpec assigned("tp1", "file://y");
        assigned.set_checksum("old");
        assigned = std::move(moved);
        EXPECT_EQ(!checksum.empty(), assigned.has_checksum());
        EXPECT_EQ(checksum, assigned.checksum());
        EXPECT_EQ(buffer, assigned.checksum().data());
        EXPECT_FALSE(moved.has_checksum());
        EXPECT_TRUE(moved.checksum().empty());
        EXPECT_TRUE(moved.name().empty());

        original.set_checksum("reused");
        EXPECT_EQ("reused", original.checksum());
        assigned = LocationSpec("tp0", "file://x");
        EXPECT_FALSE(assigned.has_checksum());
        EXPECT_TRUE(assigned.checksum().empty());
    }
}

TEST_F(CacheLocationTest, MemoryEstimateIncludesChecksumAllocation) {
    CacheLocation location;
    std::vector<LocationSpec> specs;
    specs.emplace_back("tp0", "file://x");
    location.set_location_specs(std::move(specs));
    const auto without_checksum = location.EstimateMemUsage();

    const std::string_view checksum = "crc64:00001234";
    ASSERT_TRUE(location.set_location_spec_checksum("tp0", checksum));
    EXPECT_EQ(without_checksum + checksum.size() + 1, location.EstimateMemUsage());
    ASSERT_TRUE(location.set_location_spec_checksum("tp0", ""));
    EXPECT_EQ(without_checksum, location.EstimateMemUsage());
    location.mutable_location_specs()[0].clear_checksum();
    EXPECT_EQ(without_checksum, location.EstimateMemUsage());
}

TEST_F(CacheLocationTest, EmptyChecksumIsAbsentAndLegacyJsonClearsReusedValue) {
    LocationSpec spec("tp0", "file://x");
    spec.set_checksum("previous");
    spec.set_checksum("");
    const auto json = spec.ToJsonString();
    EXPECT_FALSE(spec.has_checksum());
    EXPECT_EQ(std::string::npos, json.find("checksum"));

    LocationSpec parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    EXPECT_FALSE(parsed.has_checksum());
    EXPECT_EQ("", parsed.checksum());

    parsed.set_checksum("previous");
    ASSERT_TRUE(parsed.FromJsonString(R"({"name":"tp0","uri":"file://x","checksum":""})"));
    EXPECT_FALSE(parsed.has_checksum());
    EXPECT_EQ(std::string::npos, parsed.ToJsonString().find("checksum"));

    parsed.set_checksum("previous");
    ASSERT_TRUE(parsed.FromJsonString(R"({"name":"tp0","uri":"file://x"})"));
    EXPECT_FALSE(parsed.has_checksum());
    EXPECT_EQ("", parsed.checksum());
    EXPECT_EQ(std::string::npos, parsed.ToJsonString().find("checksum"));
}

TEST_F(CacheLocationTest, NonStringChecksumIsRejected) {
    LocationSpec spec;
    EXPECT_FALSE(spec.FromJsonString(R"({"name":"tp0","uri":"file://x","checksum":123})"));
}

TEST_F(CacheLocationTest, InternedJsonPreservesChecksumAndSharesNames) {
    LocationIdInterner ids;
    LocationSpecNameInterner names;
    CacheLocation previous;
    for (const auto &checksum : {std::string("crc\0tail", 8), std::string("0"), std::string{}}) {
        CacheLocation source;
        source.set_id("reporter#mem");
        source.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        source.set_location_specs({LocationSpec("tp0", "event_report://host/mem?size=1")});
        source.mutable_location_specs()[0].set_checksum(checksum);
        CacheLocation parsed;
        ASSERT_TRUE(parsed.FromJsonStringInterned(source.ToJsonString(), ids, &names));
        ASSERT_EQ(1u, parsed.location_specs().size());
        const auto &spec = parsed.location_specs()[0];
        EXPECT_EQ(checksum, spec.checksum());
        EXPECT_EQ(!checksum.empty(), spec.has_checksum());
        if (!previous.location_specs().empty()) {
            EXPECT_EQ(previous.location_specs()[0].name_handle().get(), spec.name_handle().get());
        }
        previous = parsed;
    }

    LocationSpec reused("tp0", "file://x");
    reused.set_checksum("previous");
    rapidjson::Document doc;
    doc.Parse(R"({"name":"tp0","uri":"file://x","checksum":""})");
    ASSERT_TRUE(reused.FromRapidValueInterned(doc, names));
    EXPECT_FALSE(reused.has_checksum());
    EXPECT_EQ(std::string::npos, reused.ToJsonString().find("checksum"));
    doc.Parse(R"({"name":"tp0","uri":"file://x","checksum":123})");
    EXPECT_FALSE(reused.FromRapidValueInterned(doc, names));
}
