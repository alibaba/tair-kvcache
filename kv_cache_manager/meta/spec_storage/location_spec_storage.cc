#include "kv_cache_manager/meta/spec_storage/location_spec_storage.h"

#include <utility>

#include "kv_cache_manager/meta/spec_storage/event_report_spec_storage.h"

namespace kv_cache_manager {
namespace {

class GenericLocationSpecStorage final : public LocationSpecStorage {
public:
    explicit GenericLocationSpecStorage(std::vector<LocationSpecEntry> &&entries) : entries_(std::move(entries)) {}

    size_t SpecCount() const noexcept override { return entries_.size(); }
    uint32_t SpecNameId(size_t index) const noexcept override { return entries_[index].name_id; }
    void AppendSpecUri(size_t index, std::string &out) const override { out.append(entries_[index].uri); }
    std::string_view SpecUriView(size_t index, std::string &) const override { return entries_[index].uri; }
    bool TryGetSpecUriSize(size_t index, size_t &out_size) const noexcept override {
        out_size = entries_[index].uri.size();
        return true;
    }
    size_t EstimateMemUsage() const noexcept override {
        size_t usage =
            sizeof(GenericLocationSpecStorage) + sizeof(void *) * 2 + entries_.capacity() * sizeof(LocationSpecEntry);
        for (const LocationSpecEntry &entry : entries_) {
            usage += EstimateStringPayloadCharge(entry.uri);
        }
        return usage;
    }

private:
    std::vector<LocationSpecEntry> entries_;
};

} // namespace

std::shared_ptr<const LocationSpecStorage> CreateLocationSpecStorage(std::vector<LocationSpecEntry> &&entries) {
    if (entries.empty()) {
        return nullptr;
    }
    if (std::shared_ptr<const LocationSpecStorage> ext = CreateLocationSpecStorageExtension(entries)) {
        return ext;
    }
    if (std::shared_ptr<const LocationSpecStorage> report = TryCreateEventReportSpecStorage(entries)) {
        return report;
    }
    return std::make_shared<const GenericLocationSpecStorage>(std::move(entries));
}

} // namespace kv_cache_manager
