#include "src/master/config/registry_local_backend.h"

#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "src/master/common/jsonizable.h"
#include "src/master/common/logger.h"

namespace kv_cache_manager {

RegistryLocalBackend::~RegistryLocalBackend() {}

ErrorCode RegistryLocalBackend::Init(const StandardUri &standard_uri) noexcept {
    table_.Clear();
    path_ = standard_uri.GetPath();

    enable_persistence_ = !path_.empty();
    auto ec = Recover();
    if (ec != EC_OK) {
        KVCM_LOG_ERROR("fail to recover table, file path: %s", path_.c_str());
    }
    return ec;
}

ErrorCode RegistryLocalBackend::Recover() {
    if (!enable_persistence_) {
        return EC_OK;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    std::error_code ec;
    bool exists = std::filesystem::exists(path_, ec);
    if (ec) {
        KVCM_LOG_ERROR("file exists error[%s] file[%s]", ec.message().c_str(), path_.c_str());
        return EC_IO_ERROR;
    }
    if (!exists) {
        return EC_OK;
    }

    std::ifstream ifs(path_);
    if (!ifs.is_open()) {
        KVCM_LOG_ERROR("fail to open file[%s], errno=%d", path_.c_str(), errno);
        return EC_IO_ERROR;
    }

    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::map<std::string, std::string> tmp_table;
    if (!Jsonizable::FromJsonString(content, tmp_table)) {
        KVCM_LOG_ERROR("fail to parse full json from file[%s]", path_.c_str());
        return EC_ERROR;
    }
    for (auto &pair : tmp_table) {
        std::map<std::string, std::string> tmp_field_table;
        if (!Jsonizable::FromJsonString(pair.second, tmp_field_table)) {
            KVCM_LOG_ERROR("Invalid registry record key=[%s] path=[%s]", pair.first.c_str(), path_.c_str());
            return EC_CONFIG_ERROR;
        }
        table_.Emplace(pair.first, std::move(tmp_field_table));
    }
    return EC_OK;
}

// Publish the candidate before exposing it to readers. A failed write must
// leave the previous snapshot (including its bootstrap marker) intact.
ErrorCode RegistryLocalBackend::Commit(const std::string &key, const Fields *value) {
    if (enable_persistence_) {
        Fields snapshot;
        table_.ForEachKV([&](const std::string &name, const Fields &fields) {
            if (name != key) {
                snapshot[name] = Jsonizable::ToJsonString(fields);
            }
            return true;
        });
        if (value) {
            snapshot[key] = Jsonizable::ToJsonString(*value);
        }
        const auto data = Jsonizable::ToJsonString(snapshot);
        auto tmp = path_ + ".tmp.XXXXXX";
        const int fd = mkstemp(tmp.data());
        if (fd < 0) {
            KVCM_LOG_ERROR("Cannot create registry temporary file path=[%s] errno=%d", path_.c_str(), errno);
            return EC_IO_ERROR;
        }
        const auto written = write(fd, data.data(), data.size());
        const bool synced = written == static_cast<ssize_t>(data.size()) && fsync(fd) == 0;
        if (close(fd) != 0 || !synced || rename(tmp.c_str(), path_.c_str()) != 0) {
            KVCM_LOG_ERROR("Cannot publish registry path=[%s] written=%zd bytes=%zu errno=%d",
                           path_.c_str(),
                           written,
                           data.size(),
                           errno);
            unlink(tmp.c_str());
            return EC_IO_ERROR;
        }
    }
    if (value) {
        table_.Upsert(key, *value);
    } else {
        table_.Erase(key);
    }
    return EC_OK;
}

ErrorCode RegistryLocalBackend::Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept {
    if (!table_.Get(key, out_value)) {
        return EC_NOENT;
    }
    return EC_OK;
}

ErrorCode RegistryLocalBackend::Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return Commit(key, &value);
}

ErrorCode RegistryLocalBackend::Delete(const std::string &key) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    Fields existing;
    return table_.Get(key, existing) ? Commit(key, nullptr) : EC_NOENT;
}

ErrorCode
RegistryLocalBackend::UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    std::map<std::string, std::string> fields;
    table_.Get(key, fields);
    fields[field] = value;
    return Commit(key, &fields);
}

ErrorCode RegistryLocalBackend::DeleteField(const std::string &key, const std::string &field) noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    std::map<std::string, std::string> fields;
    if (!table_.Get(key, fields) || fields.erase(field) == 0) {
        return EC_OK;
    }
    return Commit(key, fields.empty() ? nullptr : &fields);
}

} // namespace kv_cache_manager
