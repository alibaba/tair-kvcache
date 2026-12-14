#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace grpc {
class ServerBuilder;
}

namespace kv_cache_manager {

class MetricsRegistry;
class MetricsReporter;

inline constexpr int kDefaultGrpcMaxReceiveMessageSizeBytes = 64 * 1024 * 1024;

// Resolve 0 to hardware concurrency, with at least a poller and a handler,
// plus one thread per allowed long-lived synchronous stream.
// -1 keeps the framework default; positive values are explicit limits.
int ResolveGrpcMaxThreads(int configured_max_threads,
                          unsigned int hardware_threads,
                          std::size_t reserved_stream_threads = 0);

// Apply per-server quotas and receive message size limit, and count the final
// status prepared for each RPC, including framework rejections. A zero memory
// quota keeps the framework default; max_receive_message_size_bytes accepts a
// positive byte limit or -1 for unlimited.
// Returns the resolved thread limit, or -1 for the framework default.
int ConfigureGrpcServer(grpc::ServerBuilder &builder,
                        int configured_max_threads,
                        std::size_t memory_quota_bytes,
                        const std::string &server_name,
                        const std::shared_ptr<MetricsRegistry> &metrics_registry,
                        const std::shared_ptr<MetricsReporter> &metrics_reporter,
                        std::size_t reserved_stream_threads = 0,
                        int max_receive_message_size_bytes = kDefaultGrpcMaxReceiveMessageSizeBytes);

} // namespace kv_cache_manager
