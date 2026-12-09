#pragma once

#include <string>

#include "src/master/event/base_event.h"
#include "src/master/meta/cache_location.h"

namespace kv_cache_manager {
namespace optimizer_event {
using KeyType = int64_t;
using KeyVector = std::vector<KeyType>;
using TokenIds = int64_t;
using TokenIdsVector = std::vector<TokenIds>;

inline void FillBlockMaskProto(const BlockMask &mask, proto::event::BlockMaskProto *out) {
    if (!out) {
        return;
    }
    if (std::holds_alternative<BlockMaskOffset>(mask)) {
        out->set_offset(static_cast<uint64_t>(std::get<BlockMaskOffset>(mask)));
    } else if (std::holds_alternative<BlockMaskVector>(mask)) {
        const auto &vec = std::get<BlockMaskVector>(mask);
        auto *bs = out->mutable_bitset();
        bs->set_bit_count(static_cast<uint32_t>(vec.size()));
        if (!vec.empty()) {
            std::string bits((vec.size() + 7) / 8, '\0');
            for (size_t i = 0; i < vec.size(); ++i) {
                if (vec[i]) {
                    bits[i >> 3] = static_cast<char>(static_cast<unsigned char>(bits[i >> 3]) | (1u << (i & 7)));
                }
            }
            bs->set_packed_bits(std::move(bits));
        }
    }
}
} // namespace optimizer_event

class CacheGetEvent : public BaseEvent {
public:
    uint64_t capture_epoch() const { return capture_epoch_; }
    void set_capture_epoch(uint64_t epoch) { capture_epoch_ = epoch; }
    bool optimizer_observation() const { return optimizer_observation_; }
    void set_optimizer_observation(bool value) { optimizer_observation_ = value; }
    CacheGetEvent(const std::string &source) : BaseEvent(source, "cache_manager", "GetCacheLocation") {}

    // get and set
    const std::string &query_type() const { return query_type_; }
    const optimizer_event::KeyVector &get_keys() const { return keys_; }
    const optimizer_event::TokenIdsVector &get_tokens() const { return tokens_; }
    const BlockMask &get_block_mask() const { return block_mask_; }
    int32_t sw_size() const { return sw_size_; }
    const std::vector<std::string> &location_spec_names() const { return location_spec_names_; }
    int64_t input_token_len() const {
        return input_token_len_ > 0 ? input_token_len_ : static_cast<int64_t>(tokens_.size());
    }
    void set_input_token_len(int64_t input_token_len) { input_token_len_ = input_token_len; }
    int32_t block_size() const { return block_size_; }
    void set_block_size(int32_t block_size) { block_size_ = block_size; }
    // Trace id of the request that produced this event. BaseEvent only has a
    // randomly generated event id, which cannot be joined against the access
    // log; carrying the trace id makes a consumer-side anomaly traceable back
    // to the originating request. Set separately from SetAddtionalArgs so the
    // existing call signature stays untouched.
    const std::string &trace_id() const { return trace_id_; }
    void set_trace_id(const std::string &trace_id) { trace_id_ = trace_id; }

    void SetAddtionalArgs(const std::string &query_type,
                          const optimizer_event::KeyVector &keys,
                          const optimizer_event::TokenIdsVector &tokens,
                          const BlockMask &block_mask,
                          int32_t sw_size,
                          const std::vector<std::string> &location_spec_names) {
        query_type_ = query_type;
        keys_ = keys;
        tokens_ = tokens;
        block_mask_ = block_mask;
        sw_size_ = sw_size;
        location_spec_names_ = location_spec_names;
    }
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        BaseEvent::ToRapidWriter(writer);

        Put(writer, "trace_id", trace_id_);
        Put(writer, "query_type", query_type_);
        Put(writer, "keys", keys_);
        Put(writer, "tokens", tokens_);
        PutBlockMask(writer, "block_mask", block_mask_);
        Put(writer, "sw_size", sw_size_);
        Put(writer, "location_spec_names", location_spec_names_);
        Put(writer, "input_token_len", input_token_len());
        Put(writer, "block_size", block_size_);
    }

    void FillProto(proto::event::EventRecord *record, bool include_event_id = false) const override {
        if (!record) {
            return;
        }
        FillCommonProto(record, include_event_id);
        auto *payload = record->mutable_cache_get();
        payload->set_trace_id(trace_id_);
        payload->set_query_type(query_type_);
        payload->mutable_keys()->Reserve(static_cast<int>(keys_.size()));
        for (const auto k : keys_) {
            payload->add_keys(k);
        }
        payload->mutable_tokens()->Reserve(static_cast<int>(tokens_.size()));
        for (const auto t : tokens_) {
            payload->add_tokens(t);
        }
        optimizer_event::FillBlockMaskProto(block_mask_, payload->mutable_block_mask());
        payload->set_sw_size(sw_size_);
        payload->mutable_location_spec_names()->Reserve(static_cast<int>(location_spec_names_.size()));
        for (const auto &name : location_spec_names_) {
            payload->add_location_spec_names(name);
        }
        payload->set_input_token_len(input_token_len());
        payload->set_block_size(block_size_);
    }

private:
    uint64_t capture_epoch_ = 0;
    bool optimizer_observation_ = false;
    std::string trace_id_;
    std::string query_type_;
    optimizer_event::KeyVector keys_;
    optimizer_event::TokenIdsVector tokens_;
    BlockMask block_mask_;
    int32_t sw_size_{0};
    std::vector<std::string> location_spec_names_;
    int64_t input_token_len_{0};
    int32_t block_size_{0};
};

class StartWriteCacheEvent : public BaseEvent {
public:
    StartWriteCacheEvent(const std::string &source) : BaseEvent(source, "cache_manager", "StartWriteCache") {}
    // get and set
    const std::string &write_session_id() const { return write_session_id_; }
    void set_write_session_id(const std::string &id) { write_session_id_ = id; }

    const optimizer_event::KeyVector &keys() const { return keys_; }
    const BlockMask &block_mask() const { return block_mask_; }
    const optimizer_event::TokenIdsVector &tokens() const { return tokens_; }
    const std::vector<std::string> &location_spec_group_names() const { return location_spec_group_names_; }
    int64_t write_timeout_seconds() const { return write_timeout_seconds_; }

    void SetAddtionalArgs(const std::string &write_session_id,
                          const optimizer_event::KeyVector &keys,
                          const optimizer_event::TokenIdsVector &tokens,
                          const BlockMask &block_mask,
                          const std::vector<std::string> &location_spec_group_names,
                          int64_t write_timeout_seconds) {
        write_session_id_ = write_session_id;
        keys_ = keys;
        block_mask_ = block_mask;
        tokens_ = tokens;
        location_spec_group_names_ = location_spec_group_names;
        write_timeout_seconds_ = write_timeout_seconds;
    }

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        BaseEvent::ToRapidWriter(writer);
        Put(writer, "write_session_id", write_session_id_);
        Put(writer, "keys", keys_);
        Put(writer, "tokens", tokens_);
        PutBlockMask(writer, "block_mask", block_mask_);
        Put(writer, "location_spec_group_names", location_spec_group_names_);
        Put(writer, "write_timeout_seconds", write_timeout_seconds_);
    }

    void FillProto(proto::event::EventRecord *record, bool include_event_id = false) const override {
        if (!record) {
            return;
        }
        FillCommonProto(record, include_event_id);
        auto *payload = record->mutable_start_write_cache();
        payload->set_write_session_id(write_session_id_);
        payload->mutable_keys()->Reserve(static_cast<int>(keys_.size()));
        for (const auto k : keys_) {
            payload->add_keys(k);
        }
        payload->mutable_tokens()->Reserve(static_cast<int>(tokens_.size()));
        for (const auto t : tokens_) {
            payload->add_tokens(t);
        }
        optimizer_event::FillBlockMaskProto(block_mask_, payload->mutable_block_mask());
        payload->mutable_location_spec_group_names()->Reserve(static_cast<int>(location_spec_group_names_.size()));
        for (const auto &name : location_spec_group_names_) {
            payload->add_location_spec_group_names(name);
        }
        payload->set_write_timeout_seconds(write_timeout_seconds_);
    }

private:
    std::string write_session_id_;
    optimizer_event::KeyVector keys_;
    optimizer_event::TokenIdsVector tokens_;
    BlockMask block_mask_;
    std::vector<std::string> location_spec_group_names_;
    int64_t write_timeout_seconds_{0};
};

class FinishWriteCacheEvent : public BaseEvent {
public:
    FinishWriteCacheEvent(const std::string &source) : BaseEvent(source, "cache_manager", "FinishWriteCache") {}
    // get and set
    const std::string &write_session_id() const { return write_session_id_; }
    const BlockMask &success_block() const { return success_block_; }

    void SetAddtionalArgs(const std::string &write_session_id, const BlockMask &success_block) {
        write_session_id_ = write_session_id;
        success_block_ = success_block;
    }
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        BaseEvent::ToRapidWriter(writer);
        Put(writer, "write_session_id", write_session_id_);
        PutBlockMask(writer, "success_block", success_block_);
    }

    void FillProto(proto::event::EventRecord *record, bool include_event_id = false) const override {
        if (!record) {
            return;
        }
        FillCommonProto(record, include_event_id);
        auto *payload = record->mutable_finish_write_cache();
        payload->set_write_session_id(write_session_id_);
        optimizer_event::FillBlockMaskProto(success_block_, payload->mutable_success_block());
    }

private:
    std::string write_session_id_;
    BlockMask success_block_;
};
} // namespace kv_cache_manager
