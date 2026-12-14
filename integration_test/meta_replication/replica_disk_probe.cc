#include <iostream>
#include <memory>
#include <rocksdb/env.h>
#include <rocksdb/perf_context.h>
#include <string>
#include <vector>

#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/meta_rocks_backend.h"

int main(int argc, char **argv) {
    using namespace kv_cache_manager;
    if (argc != 6) {
        std::cerr << "usage: replica_disk_probe URI INSTANCE KEY EXPECTED_URI DURABLE_RECORDS\n";
        return 2;
    }
    (void)rocksdb::get_perf_context();
    (void)rocksdb::Env::Default();
    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri(argv[1]);
    MetaRocksBackend rocks;
    if (rocks.Init(argv[2], config) != EC_OK || rocks.Open() != EC_OK) {
        std::cerr << "cannot open the stopped replica database\n";
        return 1;
    }
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    const auto results = rocks.Get(nullptr, {std::stoll(argv[3])}, locations, properties);
    if (results != std::vector<ErrorCode>{EC_OK} || locations.size() != 1 || locations[0].size() != 1) {
        std::cerr << "replica does not contain the expected key/location\n";
        return 1;
    }
    const auto &location = locations[0].begin()->second;
    if (location->location_specs().size() != 1 || location->location_specs()[0].uri() != argv[4] ||
        location->status() != CLS_SERVING) {
        std::cerr << "replica location URI or finished-write status differs\n";
        return 1;
    }
    uint64_t total = 0;
    std::string expected_history;
    for (uint32_t lane = 0; lane < 4; ++lane) {
        std::string history;
        uint64_t durable = 0;
        if (rocks.GetReplicationProgress(lane, history, durable) != EC_OK || history.empty() ||
            (!expected_history.empty() && history != expected_history)) {
            std::cerr << "replica durable history is missing or inconsistent\n";
            return 1;
        }
        expected_history = history;
        total += durable;
    }
    if (total != std::stoull(argv[5]) || rocks.Close() != EC_OK) {
        std::cerr << "replica durable position differs from the observed progress\n";
        return 1;
    }
    std::cout << "replica persisted location and " << total << " mutation records\n";
    return 0;
}
