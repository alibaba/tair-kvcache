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
bool EncodeFields(const FieldMap &fields, std::string *encoded) noexcept;
bool DecodeFields(std::string_view encoded, FieldMap *fields) noexcept;
bool EncodeDelta(const FieldMap &set_fields,
                 const std::vector<std::string> &erase_fields,
                 std::string *encoded) noexcept;
std::shared_ptr<rocksdb::MergeOperator> CreateFieldMergeOperator();
inline constexpr const char *kFieldMergeOperatorName = "kv_cache_manager.FieldMapMerge.v1";
} // namespace kv_cache_manager::rocks_meta_detail
