#include "src/master/meta/meta_rocks_codec.h"

#include <cstdint>
#include <limits>
#include <rocksdb/merge_operator.h>
#include <utility>

namespace kv_cache_manager::rocks_meta_detail {
namespace {
constexpr std::string_view kValueMagic = "KFM1";
constexpr std::string_view kDeltaMagic = "KFD1";
uint32_t Checksum(std::string_view value) {
    uint32_t crc = ~uint32_t{0};
    for (const unsigned char byte : value) {
        crc ^= byte;
        for (unsigned i = 0; i < 8; ++i) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}
void Append32(std::string &out, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>(value >> (8 * i)));
    }
}
void Append64(std::string &out, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) {
        out.push_back(static_cast<char>(value >> (8 * i)));
    }
}
class Reader {
public:
    explicit Reader(std::string_view bytes) : bytes_(bytes) {}
    bool Uint32(uint32_t &value) {
        if (bytes_.size() < 4) {
            return false;
        }
        value = 0;
        for (unsigned i = 0; i < 4; ++i) {
            value |= uint32_t{static_cast<unsigned char>(bytes_[i])} << (8 * i);
        }
        bytes_.remove_prefix(4);
        return true;
    }
    bool Uint64(uint64_t &value) {
        if (bytes_.size() < 8) {
            return false;
        }
        value = 0;
        for (unsigned i = 0; i < 8; ++i) {
            value |= uint64_t{static_cast<unsigned char>(bytes_[i])} << (8 * i);
        }
        bytes_.remove_prefix(8);
        return true;
    }
    bool Text(std::string &value) {
        uint64_t length = 0;
        if (!Uint64(length) || length > bytes_.size()) {
            return false;
        }
        value.assign(bytes_.data(), static_cast<size_t>(length));
        bytes_.remove_prefix(static_cast<size_t>(length));
        return true;
    }
    size_t remaining() const { return bytes_.size(); }

private:
    std::string_view bytes_;
};
void AppendText(std::string &out, const std::string &value) {
    Append64(out, value.size());
    out.append(value);
}
bool Body(std::string_view encoded, std::string_view magic, std::string_view &body) {
    if (encoded.size() < magic.size() + 4 || encoded.substr(0, magic.size()) != magic) {
        return false;
    }
    uint32_t expected = 0;
    Reader trailer(encoded.substr(encoded.size() - 4));
    if (!trailer.Uint32(expected) || expected != Checksum(encoded.substr(0, encoded.size() - 4))) {
        return false;
    }
    body = encoded.substr(magic.size(), encoded.size() - magic.size() - 4);
    return true;
}
bool ReadFields(Reader &reader, uint32_t count, FieldMap &fields) {
    // Every field needs two lengths even when both strings are empty.
    if (count > reader.remaining() / 16) {
        return false;
    }
    std::string previous;
    for (uint32_t i = 0; i < count; ++i) {
        std::string name, value;
        if (!reader.Text(name) || !reader.Text(value) || (i && name <= previous)) {
            return false;
        }
        previous = name;
        fields.insert_or_assign(std::move(name), std::move(value));
    }
    return true;
}
bool ApplyDelta(std::string_view encoded, FieldMap &fields) {
    std::string_view body;
    if (!Body(encoded, kDeltaMagic, body)) {
        return false;
    }
    Reader reader(body);
    uint32_t sets = 0, erases = 0;
    if (!reader.Uint32(sets) || !reader.Uint32(erases) || !ReadFields(reader, sets, fields) ||
        erases > reader.remaining() / 8) {
        return false;
    }
    for (uint32_t i = 0; i < erases; ++i) {
        std::string name;
        if (!reader.Text(name)) {
            return false;
        }
        fields.erase(name);
    }
    return reader.remaining() == 0;
}
class FieldMergeOperator final : public rocksdb::MergeOperator {
public:
    const char *Name() const override { return kFieldMergeOperatorName; }
    bool FullMergeV2(const MergeOperationInput &input, MergeOperationOutput *output) const override {
        try {
            FieldMap fields;
            if (input.existing_value && !DecodeFields(input.existing_value->ToStringView(), &fields)) {
                return false;
            }
            for (const auto &operand : input.operand_list) {
                if (!ApplyDelta(operand.ToStringView(), fields)) {
                    return false;
                }
            }
            return EncodeFields(fields, &output->new_value);
        } catch (...) {
            return false;
        }
    }
    bool PartialMerge(const rocksdb::Slice &,
                      const rocksdb::Slice &,
                      const rocksdb::Slice &,
                      std::string *,
                      rocksdb::Logger *) const override {
        return false;
    }
};
} // namespace
bool EncodeFields(const FieldMap &fields, std::string *encoded) noexcept {
    try {
        if (!encoded || fields.size() > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        std::string value(kValueMagic);
        Append32(value, static_cast<uint32_t>(fields.size()));
        for (const auto &[name, bytes] : fields) {
            AppendText(value, name);
            AppendText(value, bytes);
        }
        Append32(value, Checksum(value));
        *encoded = std::move(value);
        return true;
    } catch (...) {
        return false;
    }
}
bool DecodeFields(std::string_view encoded, FieldMap *fields) noexcept {
    try {
        if (!fields) {
            return false;
        }
        std::string_view body;
        if (!Body(encoded, kValueMagic, body)) {
            return false;
        }
        Reader reader(body);
        uint32_t count = 0;
        FieldMap decoded;
        if (!reader.Uint32(count) || !ReadFields(reader, count, decoded) || reader.remaining()) {
            return false;
        }
        *fields = std::move(decoded);
        return true;
    } catch (...) {
        return false;
    }
}
bool EncodeDelta(const FieldMap &set_fields,
                 const std::vector<std::string> &erase_fields,
                 std::string *encoded) noexcept {
    try {
        if (!encoded || set_fields.size() > std::numeric_limits<uint32_t>::max() ||
            erase_fields.size() > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        std::string value(kDeltaMagic);
        Append32(value, static_cast<uint32_t>(set_fields.size()));
        Append32(value, static_cast<uint32_t>(erase_fields.size()));
        for (const auto &[name, bytes] : set_fields) {
            AppendText(value, name);
            AppendText(value, bytes);
        }
        for (const auto &name : erase_fields) {
            AppendText(value, name);
        }
        Append32(value, Checksum(value));
        *encoded = std::move(value);
        return true;
    } catch (...) {
        return false;
    }
}
std::shared_ptr<rocksdb::MergeOperator> CreateFieldMergeOperator() { return std::make_shared<FieldMergeOperator>(); }
} // namespace kv_cache_manager::rocks_meta_detail
