#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <rocksdb/db.h>
#include <rocksdb/merge_operator.h>
#include <rocksdb/write_batch.h>

#include "src/master/common/unittest.h"
#include "src/master/meta/meta_rocks_codec.h"

namespace kv_cache_manager::rocks_meta_detail {
namespace {
void AppendLittleEndian(std::string &bytes, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<char>(value >> (i * 8)));
    }
}
void AppendText(std::string &bytes, const std::string &text) {
    AppendLittleEndian(bytes, text.size(), 8);
    bytes.append(text);
}
void AppendChecksum(std::string &bytes) {
    uint32_t crc = 0xffffffffu;
    for (const unsigned char byte : bytes) {
        crc ^= byte;
        for (unsigned bit = 0; bit < 8; ++bit) {
            crc = crc & 1 ? (crc >> 1) ^ 0xedb88320u : crc >> 1;
        }
    }
    AppendLittleEndian(bytes, crc ^ 0xffffffffu, 4);
}
void RewriteNumber(std::string &bytes, size_t offset, uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        bytes[offset + i] = static_cast<char>(value >> (i * 8));
    }
    bytes.resize(bytes.size() - 4);
    AppendChecksum(bytes);
}
std::string RawFields(const std::vector<std::pair<std::string, std::string>> &fields, bool delta = false) {
    std::string bytes = delta ? "KFD1" : "KFM1";
    AppendLittleEndian(bytes, fields.size(), 4);
    if (delta) {
        AppendLittleEndian(bytes, 0, 4);
    }
    for (const auto &[name, value] : fields) {
        AppendText(bytes, name);
        AppendText(bytes, value);
    }
    AppendChecksum(bytes);
    return bytes;
}
std::string Hex(std::string_view bytes) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (const unsigned char byte : bytes) {
        result.push_back(digits[byte >> 4]);
        result.push_back(digits[byte & 15]);
    }
    return result;
}
class TemporaryDatabase {
public:
    TemporaryDatabase() {
        static std::atomic<unsigned> sequence{0};
        path = testing::TempDir() + "meta-rocks-codec-" + std::to_string(getpid()) + "-" + std::to_string(sequence++);
    }
    ~TemporaryDatabase() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    std::string path;
};

bool Merge(const std::string *base, const std::vector<std::string> &edits, std::string &result) {
    const rocksdb::Slice key("key");
    rocksdb::Slice before;
    if (base) {
        before = rocksdb::Slice(*base);
    }
    std::vector<rocksdb::Slice> operands;
    for (const auto &edit : edits) {
        operands.emplace_back(edit);
    }
    rocksdb::Slice existing;
    rocksdb::MergeOperator::MergeOperationOutput output(result, existing);
    const rocksdb::MergeOperator::MergeOperationInput input(key, base ? &before : nullptr, operands, nullptr);
    return CreateFieldMergeOperator()->FullMergeV2(input, &output);
}
TEST(MetaRocksCodecTest, OpaqueBytesAndSequentialFieldChanges) {
    const FieldMap original{{"L#location", std::string("raw\0data", 8)}, {"BP#property", "not JSON"}, {"", ""}};
    std::string full;
    ASSERT_TRUE(EncodeFields(original, &full));
    FieldMap decoded;
    ASSERT_TRUE(DecodeFields(full, &decoded));
    EXPECT_EQ(original, decoded);
    std::string first, second, third, merged;
    ASSERT_TRUE(EncodeDelta({{"L#other", "{invalid-json"}, {"BP#property", "new"}}, {}, &first));
    ASSERT_TRUE(EncodeDelta({}, {"L#location", "missing", ""}, &second));
    ASSERT_TRUE(EncodeDelta({{"L#location", ""}}, {"L#other"}, &third));
    ASSERT_TRUE(Merge(&full, {first, second, third}, merged));
    ASSERT_TRUE(DecodeFields(merged, &decoded));
    EXPECT_EQ((FieldMap{{"BP#property", "new"}, {"L#location", ""}}), decoded);
    EXPECT_STREQ(kFieldMergeOperatorName, CreateFieldMergeOperator()->Name());
    const rocksdb::Slice unused;
    EXPECT_FALSE(CreateFieldMergeOperator()->PartialMerge(unused, unused, unused, &merged, nullptr));
}
TEST(MetaRocksCodecTest, MissingBaseCreatesOnlyNewFieldsAndEmptyResultIsValid) {
    std::string operand, merged;
    ASSERT_TRUE(EncodeDelta({{"fresh", "one"}}, {}, &operand));
    ASSERT_TRUE(Merge(nullptr, {operand}, merged));
    FieldMap fields;
    ASSERT_TRUE(DecodeFields(merged, &fields));
    EXPECT_EQ((FieldMap{{"fresh", "one"}}), fields);
    ASSERT_TRUE(EncodeDelta({}, {"fresh"}, &operand));
    const auto base = merged;
    ASSERT_TRUE(Merge(&base, {operand}, merged));
    ASSERT_TRUE(DecodeFields(merged, &fields));
    EXPECT_TRUE(fields.empty());
}
TEST(MetaRocksCodecTest, StableWireVectorsAndBinaryFieldNames) {
    // These fixed vectors include independent IEEE CRC32 values. They cover
    // byte order as well as opaque zero/high-bit bytes, rather than roundtrip
    // testing a writer and reader that might share the same encoding mistake.
    std::string encoded;
    ASSERT_TRUE(EncodeFields({{"a", std::string("\0\xff", 2)}}, &encoded));
    EXPECT_EQ("4b464d3101000000010000000000000061020000000000000000ff62927f0f", Hex(encoded));
    ASSERT_TRUE(EncodeDelta({{"a", "b"}}, {"c"}, &encoded));
    EXPECT_EQ("4b4644310100000001000000010000000000000061010000000000000062010000000000000063ba2aea1e", Hex(encoded));

    const FieldMap binary{{std::string("\0name", 5), std::string("bytes\0\xff", 7)},
                          {std::string("\x80", 1), "high-bit"},
                          {std::string("\xff", 1), "last"}};
    ASSERT_TRUE(EncodeFields(binary, &encoded));
    FieldMap decoded;
    ASSERT_TRUE(DecodeFields(encoded, &decoded));
    EXPECT_EQ(binary, decoded);
}
TEST(MetaRocksCodecTest, CompatibleWithBitwiseCrcAcrossLengthsAndUnalignedReads) {
    std::string bytes(4097, '\0');
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<char>(i);
    }
    for (size_t length : {0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 255, 256, 4095, 4096, 4097}) {
        SCOPED_TRACE(length);
        const auto value = bytes.substr(0, length);
        const auto base = RawFields({{"k", value}});
        auto delta = RawFields({{"k", value}}, true);
        std::string encoded;
        ASSERT_TRUE(EncodeFields({{"k", value}}, &encoded));
        EXPECT_EQ(base, encoded);
        ASSERT_TRUE(EncodeDelta({{"k", value}}, {}, &encoded));
        EXPECT_EQ(delta, encoded);

        const auto padded = "!" + base;
        FieldMap fields;
        ASSERT_TRUE(DecodeFields(std::string_view(padded).substr(1), &fields));
        EXPECT_EQ(value, fields.at("k"));
        ASSERT_TRUE(Merge(nullptr, {delta}, encoded));
        EXPECT_EQ(base, encoded);
        if (length > 0) {
            delta[delta.size() - 5] ^= 1;
            EXPECT_FALSE(Merge(&base, {delta}, encoded));
            EXPECT_EQ(base, encoded);
        }
    }
}
TEST(MetaRocksCodecTest, ValidChecksumsDoNotHideMalformedValueStructure) {
    std::string good;
    ASSERT_TRUE(EncodeFields({{"a", "one"}}, &good));
    std::vector<std::string> malformed;
    auto bad = good;
    RewriteNumber(bad, 4, std::numeric_limits<uint32_t>::max(), 4);
    malformed.push_back(bad);
    bad = good;
    RewriteNumber(bad, 8, std::numeric_limits<uint64_t>::max(), 8);
    malformed.push_back(bad);
    bad = good;
    RewriteNumber(bad, 17, std::numeric_limits<uint64_t>::max(), 8);
    malformed.push_back(bad);
    malformed.push_back(RawFields({{"a", "one"}, {"a", "duplicate"}}));
    malformed.push_back(RawFields({{"b", "one"}, {"a", "out-of-order"}}));
    bad = good;
    bad.insert(bad.size() - 4, 1, '\0');
    RewriteNumber(bad, 4, 1, 4);
    malformed.push_back(bad);
    bad = good;
    bad[3] = '2';
    RewriteNumber(bad, 4, 1, 4);
    malformed.push_back(bad);

    for (const auto &wire : malformed) {
        SCOPED_TRACE(Hex(wire));
        FieldMap unchanged{{"old", "unchanged"}};
        EXPECT_FALSE(DecodeFields(wire, &unchanged));
        EXPECT_EQ((FieldMap{{"old", "unchanged"}}), unchanged);
    }
}
TEST(MetaRocksCodecTest, MalformedLaterOperandPreservesOutputAndRejectsBadLengths) {
    std::string base, first, delta, erases;
    ASSERT_TRUE(EncodeFields({{"a", "old"}}, &base));
    ASSERT_TRUE(EncodeDelta({{"a", "new"}}, {}, &first));
    ASSERT_TRUE(EncodeDelta({{"b", "next"}}, {}, &delta));
    ASSERT_TRUE(EncodeDelta({}, {"gone"}, &erases));
    std::vector<std::string> malformed;
    auto bad = delta;
    RewriteNumber(bad, 4, std::numeric_limits<uint32_t>::max(), 4);
    malformed.push_back(bad);
    bad = erases;
    RewriteNumber(bad, 8, std::numeric_limits<uint32_t>::max(), 4);
    malformed.push_back(bad);
    bad = delta;
    RewriteNumber(bad, 12, std::numeric_limits<uint64_t>::max(), 8);
    malformed.push_back(bad);
    bad = delta;
    RewriteNumber(bad, 21, std::numeric_limits<uint64_t>::max(), 8);
    malformed.push_back(bad);
    bad = erases;
    RewriteNumber(bad, 12, std::numeric_limits<uint64_t>::max(), 8);
    malformed.push_back(bad);
    malformed.push_back(RawFields({{"b", "one"}, {"b", "duplicate"}}, true));
    malformed.push_back(RawFields({{"z", "one"}, {"a", "out-of-order"}}, true));
    bad = delta;
    bad.insert(bad.size() - 4, 1, '\0');
    RewriteNumber(bad, 4, 1, 4);
    malformed.push_back(bad);

    for (const auto &wire : malformed) {
        SCOPED_TRACE(Hex(wire));
        std::string unchanged = "caller-output";
        EXPECT_FALSE(Merge(&base, {first, wire}, unchanged));
        EXPECT_EQ("caller-output", unchanged);
        EXPECT_FALSE(Merge(nullptr, {wire}, unchanged));
        EXPECT_EQ("caller-output", unchanged);
    }
}
TEST(MetaRocksCodecTest, EmptyOperandAndOutputAliasingPreserveTheMap) {
    FieldMap fields{{"a", "before"}, {"stable", "preserved"}};
    std::string encoded, delta;
    ASSERT_TRUE(EncodeFields(fields, &encoded));
    ASSERT_TRUE(EncodeDelta({}, {}, &delta));
    ASSERT_TRUE(Merge(&encoded, {delta}, encoded));
    ASSERT_TRUE(DecodeFields(encoded, &fields));
    EXPECT_EQ((FieldMap{{"a", "before"}, {"stable", "preserved"}}), fields);
    ASSERT_TRUE(EncodeDelta({{"a", "set-before-erase"}}, {"a", "a", "absent"}, &delta));
    ASSERT_TRUE(Merge(&encoded, {delta}, encoded));
    ASSERT_TRUE(DecodeFields(encoded, &fields));
    EXPECT_EQ((FieldMap{{"stable", "preserved"}}), fields);

    // The input bytes may reside in the very FieldMap being replaced.
    fields = {{"wire", encoded}};
    ASSERT_TRUE(DecodeFields(fields.at("wire"), &fields));
    EXPECT_EQ((FieldMap{{"stable", "preserved"}}), fields);
    EXPECT_FALSE(EncodeFields(fields, nullptr));
    EXPECT_FALSE(EncodeDelta(fields, {}, nullptr));
    EXPECT_FALSE(DecodeFields(encoded, nullptr));
}
TEST(MetaRocksCodecTest, RocksDeletionSeparatesOldOperandsFromRecreatedKey) {
    TemporaryDatabase temporary;
    rocksdb::Options options;
    options.create_if_missing = true;
    options.compression = rocksdb::kNoCompression;
    options.merge_operator = CreateFieldMergeOperator();
    rocksdb::DB *opened = nullptr;
    ASSERT_TRUE(rocksdb::DB::Open(options, temporary.path, &opened).ok());
    std::unique_ptr<rocksdb::DB> database(opened);
    std::string base, old_delta, fresh, next;
    ASSERT_TRUE(EncodeFields({{"old", "must-not-revive"}}, &base));
    ASSERT_TRUE(EncodeDelta({{"stale", "also-old"}}, {}, &old_delta));
    ASSERT_TRUE(EncodeDelta({{"fresh", "one"}}, {}, &fresh));
    ASSERT_TRUE(EncodeDelta({{"fresh", "two"}, {"kept", "value"}}, {"fresh"}, &next));
    rocksdb::WriteBatch batch;
    batch.Put("key", base);
    batch.Merge("key", old_delta);
    batch.Delete("key");
    batch.Merge("key", fresh);
    batch.Merge("key", next);
    rocksdb::WriteOptions write;
    write.sync = true;
    ASSERT_TRUE(database->Write(write, &batch).ok());
    const FieldMap expected{{"kept", "value"}};
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        std::string actual;
        ASSERT_TRUE(database->Get(rocksdb::ReadOptions{}, "key", &actual).ok());
        FieldMap fields;
        ASSERT_TRUE(DecodeFields(actual, &fields));
        EXPECT_EQ(expected, fields);
        if (attempt == 0) {
            database.reset();
            opened = nullptr;
            ASSERT_TRUE(rocksdb::DB::Open(options, temporary.path, &opened).ok());
            database.reset(opened);
        }
    }
}
TEST(MetaRocksCodecTest, MalformedVersionChecksumLengthAndTrailingBytesAreRejected) {
    std::string good;
    ASSERT_TRUE(EncodeFields({{"field", "bytes"}}, &good));
    for (const size_t size : {size_t{0}, size_t{3}, good.size() - 1}) {
        FieldMap unchanged{{"old", "value"}};
        EXPECT_FALSE(DecodeFields(good.substr(0, size), &unchanged));
        EXPECT_EQ((FieldMap{{"old", "value"}}), unchanged);
    }
    auto bad = good;
    bad[3] = '2';
    FieldMap fields;
    EXPECT_FALSE(DecodeFields(bad, &fields));
    bad = good;
    bad[10] ^= 0x20;
    EXPECT_FALSE(DecodeFields(bad, &fields));
    bad = good + "extra";
    EXPECT_FALSE(DecodeFields(bad, &fields));
    std::string operand, merged;
    ASSERT_TRUE(EncodeDelta({{"field", "next"}}, {}, &operand));
    operand[operand.size() - 1] ^= 1;
    EXPECT_FALSE(Merge(&good, {operand}, merged));
    EXPECT_FALSE(Merge(&bad, {}, merged));
}
} // namespace
} // namespace kv_cache_manager::rocks_meta_detail
