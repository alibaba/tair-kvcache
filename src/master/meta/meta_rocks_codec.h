#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/master/meta/types.h"

namespace rocksdb {
class MergeOperator;
}
namespace kv_cache_manager::rocks_meta_detail {
// Values are opaque RedisLocationCodec fields, including compact binary values.
// The codec never interprets a Location, property, or JSON document.
// KFM1 values and KFD1 operands use little-endian lengths and a CRC32 trailer.
// Failed encoding/decoding leaves the caller's output unchanged.
bool EncodeFields(const FieldMap &fields, std::string *encoded) noexcept;
bool DecodeFields(std::string_view encoded, FieldMap *fields) noexcept;
// Within one operand, sets precede erases; across operands, RocksDB order wins.
// A missing base starts with an empty map, so a post-Delete Merge cannot revive
// any fields from an earlier value. Empty maps are valid encoded values.
bool EncodeDelta(const FieldMap &set_fields,
                 const std::vector<std::string> &erase_fields,
                 std::string *encoded) noexcept;
std::shared_ptr<rocksdb::MergeOperator> CreateFieldMergeOperator();
inline constexpr const char *kFieldMergeOperatorName = "kv_cache_manager.FieldMapMerge.v1";
} // namespace kv_cache_manager::rocks_meta_detail
