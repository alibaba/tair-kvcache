#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "kv_cache_manager/client/include/manager_client.h"

namespace {

using namespace kv_cache_manager;

struct Options {
    std::string config_path;
    std::string phase;
    std::string spec = "tp0";
    size_t blocks = 4;
    size_t block_bytes = 4096;
    int64_t key_base = 100000;
    uint64_t seed = 17;
    int timeout_seconds = 30;
};

template <typename T>
T ParseNumber(std::string_view text) {
    T value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::runtime_error("invalid numeric argument");
    }
    return value;
}

Options ParseOptions(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) {
            throw std::runtime_error("every option requires a value");
        }
        const std::string_view flag = argv[i];
        const std::string_view value = argv[i + 1];
        if (flag == "--config") {
            options.config_path = value;
        } else if (flag == "--phase") {
            options.phase = value;
        } else if (flag == "--spec") {
            options.spec = value;
        } else if (flag == "--blocks") {
            options.blocks = ParseNumber<size_t>(value);
        } else if (flag == "--block-bytes") {
            options.block_bytes = ParseNumber<size_t>(value);
        } else if (flag == "--key-base") {
            options.key_base = ParseNumber<int64_t>(value);
        } else if (flag == "--seed") {
            options.seed = ParseNumber<uint64_t>(value);
        } else if (flag == "--timeout-seconds") {
            options.timeout_seconds = ParseNumber<int>(value);
        } else {
            throw std::runtime_error("unknown option");
        }
    }
    if (options.config_path.empty() || options.spec.empty() ||
        (options.phase != "register" && options.phase != "write" && options.phase != "read" &&
         options.phase != "remove" && options.phase != "miss")) {
        throw std::runtime_error("config and phase (register/write/read/remove/miss) are required");
    }
    constexpr size_t max_payload_bytes = 16 * 1024 * 1024;
    if (options.blocks == 0 || options.blocks > 64 || options.block_bytes == 0 ||
        options.block_bytes > max_payload_bytes / options.blocks || options.timeout_seconds <= 0 ||
        options.timeout_seconds > 120 ||
        options.key_base > std::numeric_limits<int64_t>::max() - static_cast<int64_t>(options.blocks - 1)) {
        throw std::runtime_error("argument exceeds probe resource limits");
    }
    return options;
}

std::string ReadConfig(const std::string &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (!input || size <= 0 || size > 1024 * 1024) {
        throw std::runtime_error("cannot read a nonempty client config of at most 1 MiB");
    }
    std::string config(static_cast<size_t>(size), '\0');
    input.seekg(0);
    if (!input.read(config.data(), static_cast<std::streamsize>(config.size()))) {
        throw std::runtime_error("client config read failed");
    }
    return config;
}

void Require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void RequireOk(ClientErrorCode error, const char *operation) {
    if (error != ER_OK) {
        throw std::runtime_error(std::string(operation) + " failed, client error=" + std::to_string(error));
    }
}

std::vector<int64_t> Keys(const Options &options) {
    std::vector<int64_t> keys(options.blocks);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = options.key_base + static_cast<int64_t>(i);
    }
    return keys;
}

unsigned char PayloadByte(uint64_t seed, int64_t key, size_t offset) {
    uint64_t mixed = seed + static_cast<uint64_t>(key) * uint64_t{0x9e3779b97f4a7c15};
    mixed ^= (static_cast<uint64_t>(offset) + 1) * uint64_t{0xbf58476d1ce4e5b9};
    mixed = (mixed ^ (mixed >> 30)) * uint64_t{0xbf58476d1ce4e5b9};
    mixed = (mixed ^ (mixed >> 27)) * uint64_t{0x94d049bb133111eb};
    mixed ^= mixed >> 31;
    return static_cast<unsigned char>(mixed & 0xff);
}

using Payload = std::vector<std::vector<unsigned char>>;

Payload AllocatePayload(const Options &options) {
    return Payload(options.blocks, std::vector<unsigned char>(options.block_bytes));
}

BlockBuffers Buffers(Payload &payload) {
    BlockBuffers buffers(payload.size());
    for (size_t i = 0; i < payload.size(); ++i) {
        Iov iov;
        iov.type = MemoryType::CPU;
        iov.base = payload[i].data();
        iov.size = payload[i].size();
        buffers[i].iovs.push_back(iov);
    }
    return buffers;
}

UriStrVec FileUris(const Locations &locations, const Options &options) {
    Require(locations.size() == options.blocks, "metadata did not return every requested block");
    UriStrVec uris;
    uris.reserve(locations.size());
    for (const auto &row : locations) {
        Require(row.size() == 1 && row[0].spec_name == options.spec,
                "probe requires exactly one matching spec per block");
        Require(row[0].uri.compare(0, 7, "file://") == 0, "probe requires the real file storage backend");
        uris.push_back(row[0].uri);
    }
    return uris;
}

Locations Match(ManagerClient &client, const Options &options, const std::vector<int64_t> &keys) {
    auto result = client.MatchLocation(
        "rocks-client-probe-match", QueryType::QT_PREFIX_MATCH, keys, {}, BlockMaskOffset{0}, 0, {options.spec});
    RequireOk(result.first, "MatchLocation");
    return std::move(result.second);
}

void ReadAndCompare(ManagerClient &client, const Options &options, const std::vector<int64_t> &keys) {
    const auto uris = FileUris(Match(client, options, keys), options);
    auto payload = AllocatePayload(options);
    RequireOk(client.LoadKvCaches(uris, Buffers(payload)), "LoadKvCaches");
    for (size_t i = 0; i < payload.size(); ++i) {
        for (size_t j = 0; j < payload[i].size(); ++j) {
            if (payload[i][j] != PayloadByte(options.seed, keys[i], j)) {
                throw std::runtime_error("payload mismatch at block " + std::to_string(i) + " byte " +
                                         std::to_string(j));
            }
        }
    }
}

void WriteAndRead(ManagerClient &client, const Options &options, const std::vector<int64_t> &keys) {
    auto started = client.StartWrite("rocks-client-probe-start", keys, {}, {}, options.timeout_seconds);
    RequireOk(started.first, "StartWrite");
    auto locations = std::move(started.second.locations);
    Require(!started.second.write_session_id.empty(), "StartWrite returned no write session");
    const auto uris = FileUris(locations, options);
    auto payload = AllocatePayload(options);
    for (size_t i = 0; i < payload.size(); ++i) {
        for (size_t j = 0; j < payload[i].size(); ++j) {
            payload[i][j] = PayloadByte(options.seed, keys[i], j);
        }
    }
    auto saved = client.SaveKvCaches(uris, Buffers(payload));
    RequireOk(saved.first, "SaveKvCaches");
    Require(saved.second == uris, "file SDK changed the allocated URI list");
    RequireOk(
        client.FinishWrite(
            "rocks-client-probe-finish", started.second.write_session_id, BlockMaskOffset{options.blocks}, locations),
        "FinishWrite");
    ReadAndCompare(client, options, keys);
}

void WaitMissing(ManagerClient &client, const Options &options, const std::vector<int64_t> &keys) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(options.timeout_seconds);
    do {
        bool all_missing = true;
        for (const auto key : keys) {
            if (!Match(client, options, {key}).empty()) {
                all_missing = false;
                break;
            }
        }
        if (all_missing) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error("metadata still matches after the missing-state deadline");
}

} // namespace

int main(int argc, char **argv) {
    try {
        const auto options = ParseOptions(argc, argv);
        InitParams init;
        init.role_type = RoleType::HYBRID;
        init.self_location_spec_name = options.spec;
        auto client = ManagerClient::Create(ReadConfig(options.config_path), init);
        Require(client != nullptr, "ManagerClient::Create failed");
        const auto keys = Keys(options);
        if (options.phase == "write") {
            WriteAndRead(*client, options, keys);
        } else if (options.phase == "read") {
            ReadAndCompare(*client, options, keys);
        } else if (options.phase != "register") {
            if (options.phase == "remove") {
                RequireOk(client->RemoveCache("rocks-client-probe-remove", keys, {}, BlockMaskOffset{0}),
                          "RemoveCache");
            }
            WaitMissing(*client, options, keys);
        }
        const auto verified_bytes =
            options.phase == "write" || options.phase == "read" ? options.blocks * options.block_bytes : 0;
        client.reset();
        std::cout << "{\"status\":\"PASS\",\"phase\":\"" << options.phase << "\",\"blocks\":" << options.blocks
                  << ",\"block_bytes\":" << options.block_bytes << ",\"verified_bytes\":" << verified_bytes
                  << ",\"seed\":" << options.seed << "}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "rocksdb_client_probe: " << error.what() << '\n';
        return 1;
    }
}
