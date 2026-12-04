#include <rocksdb/merge_operator.h>

#include "src/master/common/unittest.h"
#include "src/master/meta/meta_rocks_codec.h"

namespace kv_cache_manager::rocks_meta_detail {
namespace {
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
    const FieldMap original{{"L#location", std::string("\0KV\1\0raw", 8)}, {"BP#property", "not JSON"}, {"", ""}};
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
