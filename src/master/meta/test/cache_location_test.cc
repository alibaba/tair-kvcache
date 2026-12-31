#include <gtest/gtest.h>
#include <type_traits>

#include "src/master/common/unittest.h"
#include "src/master/meta/cache_location.h"

using namespace kv_cache_manager;

static_assert(sizeof(LocationSpec) <= 48);
static_assert(sizeof(CacheLocation) == 64);
static_assert(!std::is_polymorphic_v<LocationSpec>);
static_assert(!std::is_polymorphic_v<CacheLocation>);

class CacheLocationTest : public TESTBASE {};

TEST_F(CacheLocationTest, SpecNameTryFindDoesNotInsert) {
    SpecNameTable &names = SpecNameTable::Default();
    uint32_t id = 0;
    EXPECT_FALSE(names.TryFind("lookup_only", id));
    ASSERT_TRUE(names.TryIntern("lookup_present", id));
    uint32_t found = 0;
    ASSERT_TRUE(names.TryFind("lookup_present", found));
    EXPECT_EQ(id, found);
    EXPECT_TRUE(names.TryFind("", found));
    EXPECT_EQ(0u, found);
    EXPECT_FALSE(names.TryFind("lookup_only", id));
}

TEST_F(CacheLocationTest, SpecAccessAndChecksumPreserveValidatedSize) {
    CacheLocation location;
    EXPECT_FALSE(location.HasSpecs());
    EXPECT_EQ(0u, location.SpecCount());
    LocationSpec first("tp0", "file://a");
    EXPECT_EQ("", first.checksum());
    EXPECT_FALSE(first.has_checksum());
    location.push_location_spec(std::move(first));
    EXPECT_TRUE(first.name().empty());
    location.push_location_spec(LocationSpec("tp1", "file://b"));
    const std::string checksum("a\0b", 3);
    location.set_validated_total_size(17);
    ASSERT_TRUE(location.set_location_spec_checksum("tp1", checksum));
    uint64_t size = 0;
    ASSERT_TRUE(location.GetValidatedTotalSize(size));
    EXPECT_EQ(17u, size);
    EXPECT_TRUE(location.HasSpecs());
    ASSERT_EQ(2u, location.SpecCount());
    EXPECT_EQ("tp1", location.SpecName(1));
    EXPECT_EQ("file://b", location.SpecUriString(1));
    EXPECT_TRUE(location.SpecChecksum(0).empty());
    EXPECT_EQ(checksum, location.SpecChecksum(1));
    std::string out = "prefix:";
    EXPECT_EQ("file://b", location.SpecUriView(1, out));
    const LocationSpec copy = location.CopyLocationSpec(1);
    EXPECT_EQ(location.SpecNameId(1), copy.name_id());
    EXPECT_EQ("file://b", copy.uri());
    EXPECT_EQ(checksum, copy.checksum());
    location.AppendSpecUri(1, out);
    EXPECT_EQ("prefix:file://b", out);
}

TEST_F(CacheLocationTest, OptionalSpecAccessors) {
    struct Storage final : LocationSpecStorage {
        size_t SpecCount() const noexcept override { return 2; }
        uint32_t SpecNameId(size_t) const noexcept override { return 0; }
        void AppendSpecUri(size_t, std::string &) const override { ADD_FAILURE(); }
        size_t EstimateMemUsage() const noexcept override { return sizeof(*this); }
        bool TryGetSpecHostName(size_t i, std::string_view &out) const noexcept override {
            out = "s";
            return i == 1;
        }
        bool TryGetSpecSize(size_t i, uint64_t &out) const noexcept override {
            out = 42;
            return i == 1;
        }
        bool TryGetSpecUriSize(size_t i, size_t &out) const noexcept override {
            out = 13;
            return i == 1;
        }
        bool TryHasSpecParam(size_t i, std::string_view key, bool &out) const noexcept override {
            out = key == "size";
            return i == 1;
        }
    };
    CacheLocation loc(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, {{"tp0", "file://s"}});
    std::string_view host;
    uint64_t size = 0;
    size_t uri_size = 0;
    bool has_param = true;
    EXPECT_FALSE(loc.TryGetSpecHostName(0, host) || loc.TryGetSpecSize(0, size));
    EXPECT_TRUE(loc.TryGetSpecUriSize(0, uri_size) && uri_size == std::string_view("file://s").size());
    EXPECT_FALSE(loc.TryHasSpecParam(0, "size", has_param));
    const auto storage = std::make_shared<Storage>();
    loc.set_spec_storage(storage);
    EXPECT_EQ(storage.get(), loc.spec_storage());
    EXPECT_TRUE(loc.TryGetSpecHostName(1, host) && host == "s");
    EXPECT_TRUE(loc.TryGetSpecSize(1, size) && size == 42);
    EXPECT_TRUE(loc.TryGetSpecUriSize(1, uri_size) && uri_size == 13u);
    EXPECT_TRUE(loc.TryHasSpecParam(1, "size", has_param) && has_param);
    EXPECT_TRUE(loc.TryHasSpecParam(1, "alloc_generation", has_param) && !has_param);
}

TEST_F(CacheLocationTest, EventReportSpecStorageCachedAccessors) {
    CacheLocation loc;
    const std::string with_size = "event_report://host/mem?size=64";
    const std::string no_size = "event_report://host/mem";
    const std::string zero_port = "event_report://host:0/mem?size=16";
    const std::string with_port = "event_report://host:8080/mem?size=32";
    const std::string bad_port = "event_report://host:-1/mem?size=16";
    loc.set_location_specs({
        {"s0", with_size},
        {"s1", no_size},
        {"s2", zero_port},
        {"s3", with_port},
        {"s4", bad_port},
    });
    std::string_view host;
    uint64_t size = 999;
    size_t uri_size = 0;
    EXPECT_TRUE(loc.TryGetSpecHostName(0, host) && host == "host");
    EXPECT_TRUE(loc.TryGetSpecSize(0, size) && size == 64u);
    EXPECT_TRUE(loc.TryGetSpecUriSize(0, uri_size) && uri_size == with_size.size());

    size = 999;
    EXPECT_TRUE(loc.TryGetSpecHostName(1, host) && host == "host");
    EXPECT_TRUE(loc.TryGetSpecSize(1, size) && size == 0u);
    EXPECT_TRUE(loc.TryGetSpecUriSize(1, uri_size) && uri_size == no_size.size());

    size = 999;
    EXPECT_TRUE(loc.TryGetSpecHostName(2, host) && host == "host");
    EXPECT_TRUE(loc.TryGetSpecSize(2, size) && size == 16u);
    EXPECT_TRUE(loc.TryGetSpecUriSize(2, uri_size) && uri_size == zero_port.size());

    size = 999;
    EXPECT_FALSE(loc.TryGetSpecHostName(3, host));
    EXPECT_TRUE(loc.TryGetSpecSize(3, size) && size == 32u);
    EXPECT_TRUE(loc.TryGetSpecUriSize(3, uri_size) && uri_size == with_port.size());

    size = 999;
    EXPECT_FALSE(loc.TryGetSpecHostName(4, host));
    EXPECT_FALSE(loc.TryGetSpecSize(4, size));
    EXPECT_TRUE(loc.TryGetSpecUriSize(4, uri_size) && uri_size == bad_port.size());
}

TEST_F(CacheLocationTest, EventReportSharingAndChargeAtUriLimit) {
    std::string uri = "event_report://host/";
    uri.resize(512, 'a');
    CacheLocation first, second;
    first.set_location_specs({{"tp0", uri}});
    second.set_location_specs({{"tp0", uri}});
    std::string scratch, other_scratch;
    const std::string_view view = first.SpecUriView(0, scratch);
    EXPECT_EQ(uri, view);
    EXPECT_EQ(view.data(), second.SpecUriView(0, other_scratch).data());
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(void *) * 2, first.EstimateMemUsage());
    std::weak_ptr<const LocationSpecStorage> weak = CreateLocationSpecStorage({{first.SpecNameId(0), uri}});
    first.set_validated_total_size(1);
    ASSERT_TRUE(first.set_location_spec_checksum("tp0", "old"));
    first.set_spec_storage(weak.lock());
    ASSERT_EQ(1u, first.SpecCount());
    EXPECT_FALSE(first.HasValidatedLocationSpecs());
    EXPECT_FALSE(first.HasSpecChecksum(0));
    EXPECT_EQ(view.data(), first.SpecUriView(0, scratch).data());
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(void *) * 2, first.EstimateMemUsage());
    second.set_location_specs({{"tp1", uri}});
    EXPECT_NE(view.data(), second.SpecUriView(0, other_scratch).data());
    EXPECT_EQ("tp1", second.SpecName(0));
    EXPECT_FALSE(weak.expired());

    uri.push_back('b');
    first.set_location_specs({{"tp0", uri}});
    EXPECT_TRUE(weak.expired());
    second.set_location_specs({{"tp0", uri}});
    EXPECT_EQ(uri, first.SpecUriString(0));
    EXPECT_NE(first.SpecUriView(0, scratch).data(), second.SpecUriView(0, other_scratch).data());
    EXPECT_GT(first.EstimateMemUsage(), sizeof(CacheLocation) + uri.size());

    CacheLocation multi_a, multi_b;
    const std::string multi_uri = "event_report://host/mem?size=2";
    multi_a.set_location_specs({{"tp0", multi_uri}, {"tp1", multi_uri}});
    multi_b.set_location_specs({{"tp0", multi_uri}, {"tp1", multi_uri}});
    EXPECT_EQ(multi_a.SpecUriView(1, scratch).data(), multi_b.SpecUriView(1, other_scratch).data());
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(void *) * 2, multi_a.EstimateMemUsage());
}

TEST_F(CacheLocationTest, EventReportIdChargeSurvivesJsonRoundTrip) {
    for (size_t length : {512u, 513u}) {
        CacheLocation location, parsed;
        location.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        location.set_location_specs({{"tp0", "event_report://host/mem?size=1"}});
        bool retained = false;
        InternedLocationId id = LocationIdInterner::Default().Intern(std::string(length, 'a'), &retained);
        EXPECT_EQ(length == 512, retained);
        location.set_id(std::move(id), retained);
        ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
        EXPECT_EQ(location.EstimateMemUsage(), parsed.EstimateMemUsage());
        EXPECT_EQ(retained, &location.id() == &parsed.id());
    }
}

TEST_F(CacheLocationTest, AppendAndReplaceOnlyChangeFirstMatchingChecksum) {
    CacheLocation location;
    const std::string uri = "event_report://host/mem?size=1";
    location.push_location_spec(LocationSpec("a", uri));
    ASSERT_TRUE(location.set_location_spec_checksum("a", "first"));
    location.set_validated_total_size(1);
    LocationSpec second("a", uri);
    second.set_checksum(std::string_view("s\0e", 3));
    location.push_location_spec(std::move(second));
    EXPECT_FALSE(location.HasValidatedLocationSpecs());
    EXPECT_FALSE(location.set_location_spec_checksum("missing", "x"));
    ASSERT_TRUE(location.set_location_spec_checksum("a", location.SpecChecksum(1).substr(1)));
    EXPECT_EQ(std::string("\0e", 2), location.SpecChecksum(0));
    EXPECT_EQ(std::string("s\0e", 3), location.SpecChecksum(1));
    ASSERT_TRUE(location.set_location_spec_checksum("a", ""));
    EXPECT_FALSE(location.HasSpecChecksum(0));
    EXPECT_TRUE(location.HasSpecChecksum(1));
    location.push_location_spec(LocationSpec("b", uri));
    location.set_validated_total_size(3);
    location.set_location_spec_checksums(
        {{"a", "old"}, {"missing", "x"}, {"b", "third"}, {"a", std::string("n\0w", 3)}, {"a", ""}});
    EXPECT_EQ(std::string("n\0w", 3), location.SpecChecksum(0));
    EXPECT_EQ(std::string("s\0e", 3), location.SpecChecksum(1));
    EXPECT_EQ("third", location.SpecChecksum(2));
    EXPECT_TRUE(location.HasValidatedLocationSpecs());
    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
    ASSERT_EQ(3u, parsed.SpecCount());
    EXPECT_EQ(location.SpecChecksum(0), parsed.SpecChecksum(0));
    EXPECT_EQ(location.SpecChecksum(1), parsed.SpecChecksum(1));
    EXPECT_EQ(location.SpecChecksum(2), parsed.SpecChecksum(2));
    location.set_location_specs({});
    EXPECT_FALSE(location.HasSpecs());
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(void *) * 2, location.EstimateMemUsage());
}

TEST_F(CacheLocationTest, AllocationSessionSurvivesCopyRefreshAndRecovery) {
    CacheLocation loc;
    const auto legacy = loc.ToJsonString();
    const std::string session("abc\0def", 7);
    loc.set_allocation_session_id(session);
    loc.set_cache_key_meta("producer");
    loc.set_cache_key_meta("");
    CacheLocation copy(loc);
    loc.set_allocation_session_id({});
    EXPECT_EQ(session, copy.allocation_session_id());
    ASSERT_TRUE(loc.FromJsonString(copy.ToJsonString()));
    EXPECT_EQ(session, loc.allocation_session_id());
    ASSERT_TRUE(loc.FromJsonString(legacy));
    EXPECT_TRUE(loc.allocation_session_id().empty());
}

TEST_F(CacheLocationTest, AllocationSessionLimitMatchesRecoveryLimit) {
    const std::string limit(CacheLocation::kMaxAllocationSessionBytes, 'a');
    const std::string oversized = limit + "b";
    CacheLocation loc;
    loc.set_location_specs({LocationSpec("TP0", "dummy://storage/file?size=128")});
    loc.set_spec_size(1);
    EXPECT_FALSE(loc.set_allocation_session_id(oversized));
    EXPECT_TRUE(loc.allocation_session_id().empty());
    ASSERT_TRUE(loc.set_allocation_session_id(limit));
    EXPECT_FALSE(loc.set_allocation_session_id(oversized));
    EXPECT_EQ(limit, loc.allocation_session_id());
    auto json = loc.ToJsonString();
    CacheLocation restored;
    ASSERT_TRUE(restored.FromJsonString(json));
    EXPECT_EQ(limit, restored.allocation_session_id());
    ASSERT_NE(std::string::npos, json.find(limit));
    json.replace(json.find(limit), limit.size(), oversized);
    EXPECT_FALSE(restored.FromJsonString(json));
}

TEST_F(CacheLocationTest, OpaqueKeyMetaSurvivesCopyAndStorageRecovery) {
    CacheLocation loc;
    const auto legacy_json = loc.ToJsonString();
    for (const auto &meta : {std::string("P"), std::string("\0", 1), std::string("\xff\0D", 3)}) {
        loc.set_cache_key_meta(meta);
        CacheLocation copy(loc);
        loc.set_cache_key_meta("");
        ASSERT_EQ(meta, copy.cache_key_meta());
        const auto json = copy.ToJsonString();
        EXPECT_EQ(std::string::npos, json.find('\xff'));
        ASSERT_TRUE(loc.FromJsonString(json));
        EXPECT_EQ(meta, loc.cache_key_meta());
        ASSERT_TRUE(loc.FromJsonString(legacy_json));
        EXPECT_TRUE(loc.cache_key_meta().empty());
    }
}

TEST_F(CacheLocationTest, PerSpecChecksumsRoundTripThroughJson) {
    std::vector<LocationSpec> specs{{"spec-a", "file://x/y?offset=0&size=1024"},
                                    {"spec-b", "file://x/z?offset=0&size=1024"}};
    specs[0].set_checksum("crc64:0123456789abcdef");
    specs[1].set_checksum("sha256:00000123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd");
    const CacheLocation loc("loc-1", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, 2, specs);
    const std::string json = loc.ToJsonString();
    EXPECT_NE(json.find("checksum"), std::string::npos);

    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(json));
    ASSERT_EQ(specs.size(), parsed.SpecCount());
    for (size_t i = 0; i < specs.size(); ++i) {
        EXPECT_EQ(specs[i].name(), parsed.SpecName(i));
        EXPECT_EQ(specs[i].uri(), parsed.SpecUriString(i));
        EXPECT_EQ(specs[i].checksum(), parsed.SpecChecksum(i));
        EXPECT_TRUE(parsed.HasSpecChecksum(i));
    }
    EXPECT_EQ(parsed.id(), "loc-1");
}

TEST_F(CacheLocationTest, LegacyJsonWithoutChecksumKeepsPresenceFalse) {
    // Old metadata without checksum remains absent.
    const std::string legacy_json = R"({"id":"loc-1","status":3,"type":4,"spec_size":1,"create_time":0,)"
                                    R"("location_specs":[{"name":"spec-a","uri":"file://x/y?offset=0&size=1024"}]})";
    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(legacy_json));
    EXPECT_EQ(legacy_json, parsed.ToJsonString());
    ASSERT_EQ(parsed.SpecCount(), 1u);
    EXPECT_EQ(parsed.SpecChecksum(0), "");
    EXPECT_FALSE(parsed.HasSpecChecksum(0));
    EXPECT_EQ(parsed.id(), "loc-1");
    EXPECT_EQ(parsed.status(), CacheLocationStatus::CLS_SERVING);
    ASSERT_TRUE(parsed.set_location_spec_checksum("spec-a", "0"));
    EXPECT_NE(std::string::npos, parsed.ToJsonString().find(R"("checksum":"0")"));
    ASSERT_TRUE(parsed.FromJsonString(R"({"location_specs":[{"name":"spec-a","uri":"file://x","checksum":""}]})"));
    EXPECT_FALSE(parsed.HasSpecChecksum(0));
    EXPECT_EQ(std::string::npos, parsed.ToJsonString().find("checksum"));
}

TEST_F(CacheLocationTest, JsonFieldOrderAndBinaryStringsAreStable) {
    const std::string json = R"({"id":"loc","status":259,"type":8,"spec_size":1,"create_time":-1,)"
                             R"("location_specs":[{"name":"a\u0000b","uri":"file://x","checksum":"c\u0000d"}],)"
                             R"("cache_key_meta":"UA==","userdata1":0,"userdata2":"x\u0000y"})";
    CacheLocation location;
    ASSERT_TRUE(location.FromJsonString(json));
    EXPECT_EQ(json, location.ToJsonString());
    const std::string &name = location.SpecName(0);
    ASSERT_TRUE(location.FromJsonString(json));
    EXPECT_EQ(std::string("a\0b", 3), location.SpecName(0));
    EXPECT_EQ(&name, &location.SpecName(0));
}

TEST_F(CacheLocationTest, RepeatedSerializationIsIndependentOfPreviousPayloadSize) {
    CacheLocation small;
    ASSERT_TRUE(small.FromJsonString(R"({"id":"small"})"));
    const auto expected = small.ToJsonString();
    CacheLocation large;
    large.set_id(std::string(128 * 1024, 'x'));
    const auto encoded = large.ToJsonString();
    EXPECT_EQ(expected, small.ToJsonString());
    CacheLocation decoded;
    ASSERT_TRUE(decoded.FromJsonString(encoded));
    EXPECT_EQ(large.id(), decoded.id());
    EXPECT_EQ(encoded, large.ToJsonString());
}

TEST_F(CacheLocationTest, InvalidJsonFieldsFail) {
    CacheLocation location;
    for (const char *json : {"[]",
                             R"({"id":0})",
                             R"({"type":false})",
                             R"({"status":1.5})",
                             R"({"spec_size":-1})",
                             R"({"create_time":"0"})",
                             R"({"location_specs":{}})",
                             R"({"location_specs":[null]})",
                             R"({"location_specs":[{"name":1}]})",
                             R"({"location_specs":[{"uri":false}]})",
                             R"({"location_specs":[{"checksum":0}]})",
                             R"({"userdata1":2147483648})",
                             R"({"userdata2":null})"}) {
        EXPECT_FALSE(location.FromJsonString(json)) << json;
    }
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
    const size_t metadata_usage = original.EstimateMemUsage();
    original.push_location_spec(LocationSpec("tp", "file://x"));
    ASSERT_TRUE(original.set_location_spec_checksum("tp", "crc"));
    const CacheLocation metadata = original.CloneMetadataWithoutSpecs();
    EXPECT_EQ("producer", metadata.cache_key_meta());
    EXPECT_EQ(data, metadata.object_user_data());
    EXPECT_FALSE(metadata.HasSpecs());
    EXPECT_EQ(metadata_usage, metadata.EstimateMemUsage());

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
    EXPECT_EQ("crc", decoded.SpecChecksum(0));
}

TEST_F(CacheLocationTest, CopyConstructorPreservesChecksumPresence) {
    CacheLocation original;
    original.set_location_specs({{"tp0", "file://x"}});
    ASSERT_TRUE(original.set_location_spec_checksum("tp0", "0"));
    CacheLocation copied(original);

    ASSERT_EQ(copied.SpecCount(), 1u);
    EXPECT_TRUE(copied.HasSpecChecksum(0));
    EXPECT_EQ(copied.SpecChecksum(0), "0");

    ASSERT_TRUE(original.set_location_spec_checksum("tp0", ""));
    EXPECT_TRUE(copied.HasSpecChecksum(0));
}

TEST_F(CacheLocationTest, ChecksumCopiesOwnTheirStorage) {
    LocationSpec original("tp0", "file://x");
    const std::string checksum("crc\0tail", 8);
    original.set_checksum(checksum);

    LocationSpec copied(original);
    LocationSpec assigned("tp1", "file://y");
    assigned.set_checksum("old");
    assigned = original;
    EXPECT_EQ(original.name_id(), copied.name_id());
    EXPECT_EQ(original.name_id(), assigned.name_id());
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
        EXPECT_EQ(0u, moved.name_id());
        EXPECT_TRUE(moved.name().empty());

        original.set_checksum("reused");
        EXPECT_EQ("reused", original.checksum());
        assigned = LocationSpec("tp0", "file://x");
        EXPECT_FALSE(assigned.has_checksum());
        EXPECT_TRUE(assigned.checksum().empty());
    }
}

TEST_F(CacheLocationTest, BinaryChecksumsAcrossEncodings) {
    const std::string checksum("a\0b\xff", 4);
    for (const char *uri : {"event_report://h/x", "file://x"}) {
        CacheLocation location, parsed;
        location.push_location_spec(LocationSpec("tp", uri));
        const size_t baseline = location.EstimateMemUsage();
        const std::string legacy = location.ToJsonString();
        location.set_location_spec_checksums({{"missing", "x"}, {"tp", checksum}});
        EXPECT_EQ(checksum, location.SpecChecksum(0));
        EXPECT_GT(location.EstimateMemUsage(), baseline);
        EXPECT_EQ(sizeof(CacheLocation) + sizeof(void *) * 2, location.CloneMetadataWithoutSpecs().EstimateMemUsage());
        ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
        ASSERT_EQ(1u, parsed.SpecCount());
        EXPECT_EQ(checksum, parsed.SpecChecksum(0));
        EXPECT_EQ(uri, parsed.SpecUriString(0));
        ASSERT_TRUE(parsed.FromJsonString(legacy));
        EXPECT_FALSE(parsed.HasSpecChecksum(0));
        ASSERT_TRUE(location.set_location_spec_checksum("tp", ""));
        EXPECT_EQ(baseline, location.EstimateMemUsage());
    }
}

TEST_F(CacheLocationTest, JsonPreservesChecksumAndSharesNames) {
    CacheLocation source;
    source.set_id("reporter#mem");
    source.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    source.set_location_specs({{"tp0", "event_report://host/mem?size=1"}});
    std::string opaque = "校验:00FF/+=\"\\\n";
    opaque.append("\0tail", 5);
    for (const std::string &checksum : {opaque, std::string("0"), std::string{}}) {
        ASSERT_TRUE(source.set_location_spec_checksum("tp0", checksum));
        CacheLocation parsed;
        ASSERT_TRUE(parsed.FromJsonString(source.ToJsonString()));
        ASSERT_EQ(1u, parsed.SpecCount());
        EXPECT_EQ(checksum, parsed.SpecChecksum(0));
        EXPECT_EQ(!checksum.empty(), parsed.HasSpecChecksum(0));
        EXPECT_EQ(&source.SpecName(0), &parsed.SpecName(0));
    }
}

TEST_F(CacheLocationTest, StructuralEqualsMatchesSerializedSemanticsAndStatusIgnore) {
    CacheLocation base("loc_eq",
                       CacheLocationStatus::CLS_SERVING,
                       DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                       2,
                       {{"tp0", "pace://pool/1?size=64"}, {"tp1", "pace://pool/2?size=64"}});
    base.set_create_time(123456);
    base.set_cache_key_meta("meta_tag");
    ASSERT_TRUE(base.set_location_spec_checksum("tp1", "crc:99"));
    auto ud = std::make_shared<KvMetaObjectUserData>();
    ud->userdata1 = 7;
    ud->userdata2 = "u2";
    base.set_object_user_data(ud);

    EXPECT_TRUE(base.Equals(base));
    CacheLocation cow_copy = base;
    EXPECT_TRUE(base.Equals(cow_copy));
    cow_copy.set_status(CacheLocationStatus::CLS_DELETING);
    EXPECT_FALSE(base.Equals(cow_copy));
    EXPECT_TRUE(base.Equals(cow_copy, /*ignore_status=*/true));

    CacheLocation roundtrip;
    ASSERT_TRUE(roundtrip.FromJsonString(base.ToJsonString()));
    EXPECT_TRUE(base.Equals(roundtrip));

    CacheLocation diff = roundtrip;
    ASSERT_TRUE(diff.set_location_spec_checksum("tp1", "crc:00"));
    EXPECT_FALSE(base.Equals(diff));

    diff = roundtrip;
    diff.set_location_specs({{"tp0", "pace://pool/1?size=64"}, {"tp1", "pace://pool/9?size=64"}});
    ASSERT_TRUE(diff.set_location_spec_checksum("tp1", "crc:99"));
    EXPECT_FALSE(base.Equals(diff));

    diff = roundtrip;
    diff.set_cache_key_meta("other");
    EXPECT_FALSE(base.Equals(diff));

    diff = roundtrip;
    auto ud2 = std::make_shared<KvMetaObjectUserData>(*ud);
    ud2->userdata2 = "u3";
    diff.set_object_user_data(ud2);
    EXPECT_FALSE(base.Equals(diff));
}
