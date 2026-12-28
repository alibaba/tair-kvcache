#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "src/master/meta/cache_location.h"

namespace kv_cache_manager {

struct SerializationStats {
    std::atomic<size_t> count{0};
    std::atomic<size_t> thread{0};
};

// Each serialization of this single-spec location reads its URI exactly once.
class CountingSpecStorage final : public LocationSpecStorage {
public:
    CountingSpecStorage(std::string uri, std::shared_ptr<SerializationStats> stats)
        : uri_(std::move(uri)), stats_(std::move(stats)) {}

    size_t SpecCount() const noexcept override { return 1; }
    uint32_t SpecNameId(size_t) const noexcept override { return name_id_; }
    void AppendSpecUri(size_t, std::string &out) const override {
        stats_->count.fetch_add(1);
        stats_->thread.store(std::hash<std::thread::id>{}(std::this_thread::get_id()));
        out += uri_;
    }
    size_t EstimateMemUsage() const noexcept override { return sizeof(*this) + uri_.capacity(); }

private:
    const uint32_t name_id_ = SpecNameTable::Default().Intern("default");
    std::string uri_;
    std::shared_ptr<SerializationStats> stats_;
};

inline std::shared_ptr<CacheLocation> MakeCountingLocation(const std::string &id,
                                                           const std::shared_ptr<SerializationStats> &stats) {
    auto location = std::make_shared<CacheLocation>();
    location->set_id(id);
    location->set_status(CLS_SERVING);
    location->set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
    location->set_spec_size(1);
    location->set_spec_storage(std::make_shared<CountingSpecStorage>("file:///cache/" + id, stats));
    return location;
}

} // namespace kv_cache_manager
