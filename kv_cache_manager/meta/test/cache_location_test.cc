#include <gtest/gtest.h>
#include <type_traits>

#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/meta/cache_location.h"

using namespace kv_cache_manager;

static_assert(sizeof(LocationSpec) <= 48);
static_assert(sizeof(CacheLocation) <= 72);
static_assert(!std::is_polymorphic_v<LocationSpec>);
static_assert(!std::is_polymorphic_v<CacheLocation>);

class CacheLocationTest : public TESTBASE {};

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
    EXPECT_EQ(std::get<CacheLocation::GenericSpecs>(location.specs_)->entries[1].uri.data(),
              location.SpecUriView(1, out).data());
    const LocationSpec copy = location.CopySpec(1);
    EXPECT_EQ(location.SpecNameId(1), copy.name_id());
    EXPECT_EQ("file://b", copy.uri());
    EXPECT_EQ(checksum, copy.checksum());
    location.AppendSpecUri(1, out);
    EXPECT_EQ("prefix:file://b", out);
}

TEST_F(CacheLocationTest, StorageNameTableKeepsPublishedIdsWhenFull) {
    StorageNameTable table;
    uint16_t id = 1;
    ASSERT_TRUE(table.TryIntern("", id));
    EXPECT_EQ(0u, id);
    EXPECT_TRUE(table.Resolve(id).empty());
    for (uint32_t i = 1; i <= std::numeric_limits<uint16_t>::max(); ++i) {
        ASSERT_TRUE(table.TryIntern(std::to_string(i), id));
        ASSERT_EQ(i, id);
    }
    EXPECT_FALSE(table.TryIntern("overflow", id));
    EXPECT_EQ("65535", table.Resolve(65535));
    ASSERT_TRUE(table.TryIntern("1", id));
    EXPECT_EQ(1u, id);
}

TEST_F(CacheLocationTest, PaceSpecsRoundTripInCompactBlock) {
    const std::array<std::string, 4> uris{
        "pace://a/0?node_id=0&size=0",
        "pace://b/4294967296?media_type=1&node_id=42&size=4096",
        "pace://a/17?node_id=1&range_id=2&size=65536",
        "pace://c/18446744073709551615?media_type=65535&node_id=65535&range_id=65535&size=4294967295"};
    std::vector<LocationSpec> specs;
    size_t old_charge = sizeof(CacheLocation);
    for (size_t i = 0; i < 12; ++i) {
        specs.emplace_back("tp" + std::to_string(i), uris[i % uris.size()]);
        old_charge += sizeof(LocationSpec) + specs.back().name().size() + specs.back().uri().size();
    }
    CacheLocation location, parsed;
    location.set_location_specs(std::move(specs));
    ASSERT_TRUE(std::holds_alternative<CacheLocation::PaceSpecs>(location.specs_));
    ASSERT_EQ(12u, location.SpecCount());
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(CacheLocation::PaceSpecBlock) + 2 * sizeof(void *) + 12 * 24,
              location.EstimateMemUsage());
    EXPECT_LT(location.EstimateMemUsage(), old_charge / 2);
    ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
    ASSERT_TRUE(std::holds_alternative<CacheLocation::PaceSpecs>(parsed.specs_));
    ASSERT_EQ(location.SpecCount(), parsed.SpecCount());
    std::string scratch = "stale";
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        const std::string &expected = uris[i % uris.size()];
        EXPECT_EQ("tp" + std::to_string(i), parsed.SpecName(i));
        EXPECT_EQ(expected, location.SpecUriString(i));
        const std::string_view view = parsed.SpecUriView(i, scratch);
        EXPECT_EQ(expected, view);
        EXPECT_EQ(scratch.data(), view.data());
        std::string out = "prefix:";
        parsed.AppendSpecUri(i, out);
        EXPECT_EQ("prefix:" + expected, out);
    }
}

TEST_F(CacheLocationTest, NonCanonicalPaceFallsBackForWholeBlock) {
    const std::string valid = "pace://store/0?node_id=0&size=1";
    for (const char *uri : {"PACE://h/1?node_id=0&size=1",
                            "pace:///1?node_id=0&size=1",
                            "pace://h:80/1?node_id=0&size=1",
                            "pace://u@h/1?node_id=0&size=1",
                            "pace://h/01?node_id=0&size=1",
                            "pace://h/18446744073709551616?node_id=0&size=1",
                            "pace://h/1?media_type=0&node_id=0&size=1",
                            "pace://h/1?node_id=0&range_id=0&size=1",
                            "pace://h/1?node_id=65536&size=1",
                            "pace://h/1?node_id=00&size=1",
                            "pace://h/1?size=1&node_id=0",
                            "pace://h/1?node_id=0&node_id=1&size=1",
                            "pace://h/1?node_id=0&size=1&x=2",
                            "pace://h/1?node_id=0&size=1&",
                            "pace://h/1?node_id=0&size=4294967296"}) {
        CacheLocation location, parsed;
        location.set_location_specs({{"a", valid}, {"b", uri}});
        ASSERT_TRUE(std::holds_alternative<CacheLocation::GenericSpecs>(location.specs_)) << uri;
        EXPECT_EQ(valid, location.SpecUriString(0));
        EXPECT_EQ(uri, location.SpecUriString(1));
        ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
        EXPECT_EQ(uri, parsed.SpecUriString(1));
    }
}

TEST_F(CacheLocationTest, EventReportSharingAndChargeAtUriLimit) {
    using Entry = CacheLocation::EventReportSpec;
    std::string uri = "event_report://host/";
    uri.resize(512, 'a');
    CacheLocation first, second;
    first.set_location_specs({{"tp0", uri}});
    second.set_location_specs({{"tp0", uri}});
    const Entry &entry = std::get<Entry>(first.specs_);
    std::weak_ptr<const EventReportSpecEntry> weak = entry;
    std::string scratch;
    EXPECT_TRUE(entry->interned);
    EXPECT_EQ(sizeof(CacheLocation), first.EstimateMemUsage());
    EXPECT_EQ(entry->uri.data(), first.SpecUriView(0, scratch).data());
    EXPECT_EQ(entry, std::get<Entry>(second.specs_));
    second.set_location_specs({{"tp1", uri}});
    EXPECT_NE(entry, std::get<Entry>(second.specs_));
    EXPECT_EQ("tp1", second.SpecName(0));
    EXPECT_EQ(uri, second.SpecUriString(0));
    uri.push_back('b');
    first.set_location_specs({{"tp0", uri}});
    EXPECT_TRUE(weak.expired());
    const Entry &large = std::get<Entry>(first.specs_);
    EXPECT_FALSE(large->interned);
    EXPECT_EQ(uri, large->uri);
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(EventReportSpecEntry) + 2 * sizeof(void *) + large->uri.capacity() + 1,
              first.EstimateMemUsage());
}

TEST_F(CacheLocationTest, EventReportIdChargeSurvivesJsonRoundTrip) {
    for (size_t length : {512u, 513u}) {
        CacheLocation location, parsed;
        location.set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        location.set_location_specs({{"tp0", "event_report://host/mem?size=1"}});
        bool retained = false;
        auto id = LocationIdInterner::Default().Intern(std::string(length, 'a'), &retained);
        EXPECT_EQ(length == 512, retained);
        location.set_id(std::move(id), retained);
        ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
        EXPECT_EQ(location.EstimateMemUsage(), parsed.EstimateMemUsage());
        EXPECT_EQ(retained, &location.id() == &parsed.id());
    }
}

TEST_F(CacheLocationTest, EventReportFullShardReusesExpiredSlots) {
    using Pool = EventReportUriInterner;
    Pool pool;
    std::vector<CacheLocation::EventReportSpec> live;
    const std::string uri = "event_report://host/full";
    uint32_t id = 0;
    const auto next = [&] {
        do {
            ++id;
        } while (Pool::KeyHash{}({id, uri}) % Pool::kShardCount != 0);
        return pool.Intern(id, uri);
    };
    for (size_t i = 0; i < Pool::kMaxEntriesPerShard; ++i) {
        live.push_back(next());
    }
    CacheLocation location;
    const CacheLocation::EventReportSpec overflow = next();
    location.specs_ = overflow;
    EXPECT_FALSE(overflow->interned);
    EXPECT_EQ(sizeof(CacheLocation) + sizeof(EventReportSpecEntry) + 2 * sizeof(void *) + overflow->uri.capacity() + 1,
              location.EstimateMemUsage());
    for (size_t miss = 2; miss <= 2 * Pool::kSweepInterval; ++miss) {
        if (miss == Pool::kSweepInterval + 1) {
            live.pop_back();
        }
        EXPECT_EQ(live.front(), pool.Intern(live.front()->name_id, uri));
        EXPECT_EQ(miss == 2 * Pool::kSweepInterval, next()->interned) << miss;
    }
}

TEST_F(CacheLocationTest, AppendAndReplaceOnlyChangeFirstMatchingChecksum) {
    CacheLocation location;
    const std::string uri = "pace://h/0?node_id=0&size=1";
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
    location.set_location_specs({});
    EXPECT_FALSE(location.HasSpecs());
    EXPECT_EQ(sizeof(CacheLocation), location.EstimateMemUsage());
}

TEST_F(CacheLocationTest, OpaqueKeyMetaSurvivesCopyAndStorageRecovery) {
    CacheLocation loc;
    const auto legacy_json = loc.ToJsonString();
    for (const auto &meta :
         {std::string("P"), std::string("\0", 1), std::string("\xff\0D", 3), std::string(256, 'm')}) {
        loc.set_cache_key_meta(meta);
        CacheLocation copy(loc);
        loc.set_cache_key_meta("");
        ASSERT_EQ(meta, copy.cache_key_meta());
        CacheLocation moved(std::move(copy));
        EXPECT_EQ(meta, moved.cache_key_meta());
        const auto json = moved.ToJsonString();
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
    ASSERT_EQ(parsed.SpecCount(), 2u);
    EXPECT_EQ(parsed.SpecChecksum(0), "crc64:0123456789abcdef");
    EXPECT_TRUE(parsed.HasSpecChecksum(0));
    EXPECT_EQ(parsed.SpecChecksum(1), "sha256:00000123456789abcdef0123456789abcdef0123456789abcdef0123456789abcd");
    EXPECT_TRUE(parsed.HasSpecChecksum(1));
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
                             R"("cache_key_meta":"UA=="})";
    CacheLocation location;
    ASSERT_TRUE(location.FromJsonString(json));
    EXPECT_EQ(json, location.ToJsonString());
    const std::string &name = location.SpecName(0);
    ASSERT_TRUE(location.FromJsonString(json));
    EXPECT_EQ(std::string("a\0b", 3), location.SpecName(0));
    EXPECT_EQ(&name, &location.SpecName(0));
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
                             R"({"location_specs":[{"checksum":0}]})"}) {
        EXPECT_FALSE(location.FromJsonString(json)) << json;
    }
}

TEST_F(CacheLocationTest, KeyMetaAndChecksumsSurviveIndependentUpdates) {
    CacheLocation original;
    original.set_cache_key_meta("producer");
    original.push_location_spec(LocationSpec("tp", "file://x"));
    ASSERT_TRUE(original.set_location_spec_checksum("tp", "crc"));
    const CacheLocation metadata = original.CloneMetadataWithoutSpecs();
    EXPECT_EQ("producer", metadata.cache_key_meta());
    EXPECT_FALSE(metadata.HasSpecs());
    ASSERT_TRUE(metadata.extended_key_meta_.value);
    EXPECT_TRUE(metadata.extended_key_meta_.value->spec_checksums.offsets.empty());
    EXPECT_TRUE(metadata.extended_key_meta_.value->spec_checksums.data.empty());

    CacheLocation decoded;
    ASSERT_TRUE(decoded.FromJsonString(original.ToJsonString()));
    EXPECT_EQ("producer", decoded.cache_key_meta());
    CacheLocation copy = decoded;
    copy.set_cache_key_meta("p");
    copy.set_cache_key_meta("");
    EXPECT_EQ("crc", copy.SpecChecksum(0));
    EXPECT_EQ("producer", decoded.cache_key_meta());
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
    const std::pair<const char *, CacheLocation::SpecStorage> cases[] = {
        {"pace://h/1?node_id=0&size=1", CacheLocation::PaceSpecs{}},
        {"event_report://h/x", CacheLocation::EventReportSpec{}},
        {"file://x", CacheLocation::GenericSpecs{}}};
    for (const auto &[uri, encoding] : cases) {
        CacheLocation location, parsed;
        location.push_location_spec(LocationSpec("tp", uri));
        ASSERT_EQ(encoding.index(), location.specs_.index()) << uri;
        const size_t baseline = location.EstimateMemUsage();
        const std::string legacy = location.ToJsonString();
        ASSERT_TRUE(location.set_location_spec_checksum("tp", checksum));
        EXPECT_EQ(checksum, location.SpecChecksum(0));
        const CacheLocation::SpecChecksums &stored = location.extended_key_meta_.value->spec_checksums;
        EXPECT_EQ(baseline + sizeof(CacheLocation::ExtendedKeyMeta::Payload) +
                      stored.offsets.capacity() * sizeof(uint32_t) + checksum.size(),
                  location.EstimateMemUsage());
        EXPECT_EQ(sizeof(CacheLocation), location.CloneMetadataWithoutSpecs().EstimateMemUsage());
        ASSERT_TRUE(parsed.FromJsonString(location.ToJsonString()));
        ASSERT_EQ(encoding.index(), parsed.specs_.index()) << uri;
        EXPECT_EQ(checksum, parsed.SpecChecksum(0));
        EXPECT_EQ(uri, parsed.SpecUriString(0));
        ASSERT_TRUE(parsed.FromJsonString(legacy));
        EXPECT_FALSE(parsed.HasSpecChecksum(0));
        ASSERT_TRUE(location.set_location_spec_checksum("tp", ""));
        EXPECT_EQ(baseline, location.EstimateMemUsage());
        EXPECT_FALSE(location.extended_key_meta_.value);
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
