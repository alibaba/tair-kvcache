#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
using Clock = std::chrono::steady_clock;
constexpr uint32_t kLaneCount = 16;
constexpr const char *kInstanceId = "benchmark-instance";

struct Options {
    size_t records_per_thread = 20000;
    size_t batch_size = 100;
    size_t payload_bytes = 128;
    size_t rounds = 3;
    std::string input_placement = "main";
};

struct Sample {
    size_t threads = 0;
    uint64_t elapsed_ns = 0;
    uint64_t batch_p50_ns = 0;
    uint64_t batch_p99_ns = 0;
};

uint64_t Percentile(std::vector<uint64_t> &values, size_t percentile) {
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) * percentile / 100];
}

MetadataReplicationOrigin Origin() {
    MetadataReplicationOrigin origin;
    origin.group_id = "benchmark-group";
    origin.source_id = "benchmark-process";
    origin.history_id = "benchmark-history";
    origin.instance_id = kInstanceId;
    origin.instance_generation = "benchmark-generation";
    origin.baseline_id = "benchmark-baseline";
    origin.leader_epoch = 1;
    origin.lane_count = kLaneCount;
    return origin;
}

Sample Run(size_t thread_count, const Options &options) {
    MetadataReplicationBuffer window;
    if (window.RegisterInstance(kInstanceId, Origin()) != EC_OK) {
        throw std::runtime_error("cannot register benchmark instance");
    }
    using Batch = std::vector<MetadataMutation>;
    std::vector<std::vector<Batch>> inputs(thread_count);
    std::vector<std::vector<uint64_t>> timings(thread_count);
    const size_t batch_count = options.records_per_thread / options.batch_size;
    const std::string payload(options.payload_bytes, 'x');
    const auto prepare_input = [&](size_t thread) {
        KeyVector keys;
        for (KeyType key = 0; keys.size() < options.batch_size; ++key) {
            if (HashKey(key) % kLaneCount == thread) {
                keys.push_back(key);
            }
        }
        timings[thread].reserve(batch_count);
        inputs[thread].reserve(batch_count);
        for (size_t batch_index = 0; batch_index < batch_count; ++batch_index) {
            Batch batch;
            batch.reserve(options.batch_size);
            for (const auto key : keys) {
                batch.push_back({MetadataMutationKind::kUpsert, key, {{"BP#value", payload}}, {}});
            }
            inputs[thread].push_back(std::move(batch));
        }
    };
    if (options.input_placement == "main") {
        for (size_t thread = 0; thread < thread_count; ++thread) {
            prepare_input(thread);
        }
    }

    std::mutex mutex;
    std::condition_variable changed;
    size_t ready = 0;
    bool started = false;
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    try {
        for (size_t thread = 0; thread < thread_count; ++thread) {
            workers.emplace_back([&, thread] {
                try {
                    if (options.input_placement == "worker") {
                        prepare_input(thread);
                    }
                } catch (...) {
                    failed.store(true);
                }
                {
                    std::unique_lock lock(mutex);
                    ++ready;
                    changed.notify_all();
                    changed.wait(lock, [&] { return started; });
                }
                if (failed.load()) {
                    return;
                }
                try {
                    uint64_t applied = 0;
                    for (auto &batch : inputs[thread]) {
                        const auto begin = Clock::now();
                        {
                            window.OnMutations(kInstanceId, std::move(batch));
                            const auto result =
                                window.ReadAfter(kInstanceId, thread, applied, options.batch_size, 16u << 20);
                            if (result.status != MetadataReplicationReadStatus::kBatch ||
                                result.records.size() != options.batch_size ||
                                result.records.front()->sequence != applied + 1 ||
                                result.records.back()->sequence != applied + options.batch_size ||
                                !window.Acknowledge(kInstanceId, thread, applied + options.batch_size)) {
                                failed.store(true);
                                return;
                            }
                        }
                        applied += options.batch_size;
                        timings[thread].push_back(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
                    }
                } catch (...) {
                    failed.store(true);
                }
            });
        }
    } catch (...) {
        failed.store(true);
        {
            std::lock_guard lock(mutex);
            started = true;
        }
        changed.notify_all();
        for (auto &worker : workers) {
            worker.join();
        }
        throw;
    }
    Clock::time_point begin;
    {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return ready == thread_count; });
        begin = Clock::now();
        started = true;
    }
    changed.notify_all();
    for (auto &worker : workers) {
        worker.join();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    const auto stats = window.Stats();
    if (failed.load() || stats.capture_failed || stats.buffered_records != 0 || stats.buffered_bytes != 0) {
        throw std::runtime_error("window failed or did not acknowledge every record");
    }
    const auto instance_stats = window.Stats(kInstanceId);
    for (size_t lane = 0; lane < kLaneCount; ++lane) {
        const auto expected = lane < thread_count ? options.records_per_thread : 0;
        if (instance_stats.lanes[lane].published_sequence != expected ||
            instance_stats.lanes[lane].acknowledged_sequence != expected) {
            throw std::runtime_error("published or acknowledged sequence differs from the expected workload");
        }
    }
    std::vector<uint64_t> combined;
    combined.reserve(thread_count * batch_count);
    for (const auto &thread_timings : timings) {
        combined.insert(combined.end(), thread_timings.begin(), thread_timings.end());
    }
    return {thread_count,
            static_cast<uint64_t>(std::max<int64_t>(1, elapsed)),
            Percentile(combined, 50),
            Percentile(combined, 99)};
}

Options ParseOptions(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        const auto separator = argument.find('=');
        if (separator == std::string_view::npos) {
            throw std::runtime_error("arguments require --name=value");
        }
        const auto name = argument.substr(0, separator);
        const auto text = argument.substr(separator + 1);
        if (name == "--input-placement") {
            if (text != "main" && text != "worker") {
                throw std::runtime_error("input placement must be main or worker");
            }
            options.input_placement = text;
            continue;
        }
        size_t value = 0;
        const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0) {
            throw std::runtime_error("benchmark arguments must be positive integers");
        }
        if (name == "--records-per-thread") {
            options.records_per_thread = value;
        } else if (name == "--batch-size") {
            options.batch_size = value;
        } else if (name == "--payload-bytes") {
            options.payload_bytes = value;
        } else if (name == "--rounds") {
            options.rounds = value;
        } else {
            throw std::runtime_error("unknown benchmark argument");
        }
    }
    if (options.batch_size > 4096 || options.payload_bytes > 4096 || options.rounds > 20 ||
        options.records_per_thread > 1000000 || options.records_per_thread % options.batch_size != 0 ||
        options.records_per_thread * 8 * (options.payload_bytes + 512) > (512u << 20) ||
        options.batch_size * 8 * (options.payload_bytes + 1024) > (64u << 20)) {
        throw std::runtime_error("invalid workload, prepared inputs exceed 512 MiB, or live batches exceed the window");
    }
    return options;
}
} // namespace
} // namespace kv_cache_manager

int main(int argc, char **argv) {
    using namespace kv_cache_manager;
    try {
        const auto options = ParseOptions(argc, argv);
        std::vector<Sample> samples;
        for (const auto threads : {1u, 4u, 8u}) {
            (void)Run(threads, options);
            for (size_t round = 0; round < options.rounds; ++round) {
                samples.push_back(Run(threads, options));
            }
        }
        std::cout << "{\"benchmark\":\"metadata_replication_window\",\"input_preparation_timed\":false,"
                  << "\"input_placement\":\"" << options.input_placement << "\","
                  << "\"lane_count\":" << kLaneCount << ",\"records_per_thread\":" << options.records_per_thread
                  << ",\"batch_size\":" << options.batch_size << ",\"payload_bytes\":" << options.payload_bytes
                  << ",\"rounds\":" << options.rounds << ",\"samples\":[";
        for (size_t i = 0; i < samples.size(); ++i) {
            const auto &sample = samples[i];
            if (i != 0) {
                std::cout << ',';
            }
            const auto records = sample.threads * options.records_per_thread;
            const double throughput = static_cast<double>(records) * 1e9 / sample.elapsed_ns;
            std::cout << "{\"threads\":" << sample.threads << ",\"round\":" << i % options.rounds
                      << ",\"records\":" << records << ",\"elapsed_ns\":" << sample.elapsed_ns
                      << ",\"records_per_second\":" << throughput << ",\"batch_cycle_p50_ns\":" << sample.batch_p50_ns
                      << ",\"batch_cycle_p99_ns\":" << sample.batch_p99_ns << '}';
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "metadata replication benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
