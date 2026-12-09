#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kv_cache_manager/event/base_event.h"

namespace kv_cache_manager {

class CacheReclaimSubmitEvent : public BaseEvent {
public:
    explicit CacheReclaimSubmitEvent(const std::string &source)
        : BaseEvent(source, "cache_reclaimer", "CacheReclaimSubmit") {}

    void SetAdditionalArgs(const std::vector<std::int64_t> &block_keys,
                           const std::vector<std::vector<std::string>> &location_ids,
                           std::uint64_t delay_us) {
        block_keys_ = block_keys;
        location_ids_ = location_ids;
        delay_us_ = delay_us;
    }

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        BaseEvent::ToRapidWriter(writer);
        Put(writer, "block_keys", block_keys_);
        Put(writer, "location_ids", location_ids_);
        Put(writer, "delay_us", delay_us_);
    }

    void FillProto(proto::event::EventRecord *record, bool include_event_id = false) const override {
        if (!record) {
            return;
        }
        FillCommonProto(record, include_event_id);
        auto *payload = record->mutable_cache_reclaim_submit();
        payload->mutable_block_keys()->Reserve(static_cast<int>(block_keys_.size()));
        for (const auto k : block_keys_) {
            payload->add_block_keys(k);
        }
        payload->mutable_location_ids()->Reserve(static_cast<int>(location_ids_.size()));
        for (const auto &locs : location_ids_) {
            auto *list = payload->add_location_ids();
            list->mutable_values()->Reserve(static_cast<int>(locs.size()));
            for (const auto &loc : locs) {
                list->add_values(loc);
            }
        }
        payload->set_delay_us(delay_us_);
    }

private:
    std::vector<std::int64_t> block_keys_;
    std::vector<std::vector<std::string>> location_ids_;
    std::uint64_t delay_us_{0};
};

} // namespace kv_cache_manager
