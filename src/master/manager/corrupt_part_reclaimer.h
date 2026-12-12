#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>

#include "src/master/common/error_code.h"

namespace kv_cache_manager {

struct MetricsLifecycle;
class MetaSearcher;
class MetaSearcherManager;
class RegistryManager;
class RequestContext;

// Record the intent before detaching a spec. Only the exact quarantined
// allocation can be handed to a backend that checks local corruption evidence.
class CorruptPartReclaimer {
public:
    CorruptPartReclaimer(std::shared_ptr<RegistryManager> registry, std::shared_ptr<MetaSearcherManager> searchers,
                         std::shared_ptr<MetricsLifecycle> lifecycle);
    ~CorruptPartReclaimer();
    ErrorCode Recover();
    void Stop();
    ErrorCode Submit(RequestContext *context, const std::shared_ptr<MetaSearcher> &searcher,
                     const std::string &instance, int64_t key, const std::string &location,
                     const std::string &spec, const std::string &digest, const std::string &uri);

private:
    using Clock = std::chrono::steady_clock;
    struct Task {
        std::string instance;
        int64_t key;
        std::string location;
        std::string spec;
        std::string digest;
        std::string uri;

        std::string Encode() const;
        bool Decode(const std::string &id);
        bool Valid() const;
    };
    enum class Phase { Pending, Detached, Retired, Done };
    struct Work {
        Task task;
        Phase phase = Phase::Pending;
        Clock::time_point next{};
        unsigned retries = 0;
    };
    ErrorCode Detach(RequestContext *context, const std::shared_ptr<MetaSearcher> &searcher,
                     const std::string &id, Work &work);
    ErrorCode Process(const std::string &id, Work &work);
    void WakeLocked();
    void Run();

    const std::shared_ptr<RegistryManager> registry_;
    const std::shared_ptr<MetaSearcherManager> searchers_;
    const std::shared_ptr<MetricsLifecycle> lifecycle_;
    std::shared_mutex admissions_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::map<std::string, Work> tasks_;
    bool stopped_ = false;
    std::thread worker_;
};

} // namespace kv_cache_manager
