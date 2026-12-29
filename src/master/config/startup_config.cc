#include "src/master/config/startup_config.h"

#include <cerrno>
#include <fstream>
#include <sstream>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

static const std::string DEFAULT_STARTUP_CONFIG = R"(
{
    "storage_config": {
        "type": "file",
        "global_unique_name": "nfs_01",
        "storage_spec": {
            "root_path": "/tmp/nfs/",
            "key_count_per_file": 8
        }
    },
    "instance_group": {
        "name": "default",
        "storage_candidates": [
            "nfs_01"
        ],
        "global_quota_group_name": "default_quota_group",
        "max_instance_count": 100,
        "quota": {
            "capacity": 30000000000,
            "quota_config": [
                {
                    "storage_type": "file",
                    "capacity": 10000000000
                },
                {
                    "storage_type": "hf3fs",
                    "capacity": 10000000000
                },
                {
                    "storage_type": "pace",
                    "capacity": 10000000000
                }
            ]
        },
        "cache_config": {
            "reclaim_strategy": {
                "storage_unique_name": "nfs_01",
                "reclaim_policy": 1,
                "trigger_strategy": {
                    "used_percentage": 0.8
                },
                "delay_before_delete_ms": 1000
            },
            "cache_prefer_strategy": 2,
            "meta_indexer_config": {
                "max_key_count": 1000000,
                "mutex_shard_num": 16,
                "batch_key_size": 16,
                "meta_storage_backend_config": {
                    "storage_type": "local",
                    "storage_uri": "local://?capacity=64"
                }
            }
        },
        "user_data": "{\"description\": \"Default instance group for KV Cache Manager\"}",
        "version": 1
    }
}
)";

bool StartupConfig::FromRapidValue(const rapidjson::Value &rapid_value) {
    KVCM_JSON_GET_MACRO(rapid_value, "storage_config", storage_config_);
    KVCM_JSON_GET_MACRO(rapid_value, "instance_group", instance_group_);
    KVCM_JSON_GET_DEFAULT_MACRO(
        rapid_value, "bootstrap_instance", bootstrap_instance_, std::shared_ptr<InstanceInfo>{});
    return true;
}

void StartupConfig::ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept {
    Put(writer, "storage_config", storage_config_);
    Put(writer, "instance_group", instance_group_);
    if (bootstrap_instance_) {
        Put(writer, "bootstrap_instance", bootstrap_instance_);
    }
}

bool StartupConfig::Load(const std::string &path) {
    if (path.empty()) {
        return FromJsonString(DEFAULT_STARTUP_CONFIG);
    }
    std::ifstream file(path, std::ios::in | std::ios::binary);
    if (!file) {
        KVCM_LOG_ERROR("Read startup config file [%s] failed, errno=%d", path.c_str(), errno);
        return false;
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    if (!FromJsonString(contents.str())) {
        KVCM_LOG_ERROR("Parse startup config failed, path=[%s]", path.c_str());
        return false;
    }
    return true;
}

} // namespace kv_cache_manager
