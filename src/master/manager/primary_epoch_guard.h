#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

namespace kv_cache_manager {

// An empty provider preserves standalone behavior; zero revokes current authority.
class PrimaryEpochGuard {
public:
    using Provider = std::function<uint64_t()>;

    void SetProvider(Provider provider) {
        std::shared_ptr<const Provider> value;
        if (provider) {
            value = std::make_shared<const Provider>(std::move(provider));
        }
        std::atomic_store(&provider_, std::move(value));
    }
    uint64_t Capture() const noexcept {
        const auto provider = std::atomic_load(&provider_);
        try {
            return provider ? (*provider)() : 1;
        } catch (...) {
            return 0;
        }
    }
    bool IsCurrent(uint64_t epoch) const noexcept { return epoch != 0 && Capture() == epoch; }

private:
    std::shared_ptr<const Provider> provider_;
};

} // namespace kv_cache_manager
