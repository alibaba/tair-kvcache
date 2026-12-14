#pragma once

#include <cstdint>
#include <string>

#include "src/master/common/error_code.h"

namespace kv_cache_manager {
class StandardUri;

/**
 * @brief Coordination backend interface
 *
 * Provides distributed coordination capabilities including distributed locks and
 * key-value storage, supporting multiple backend implementations (e.g., local
 * filesystem, Redis, etc.). All interfaces are thread-safe, and implementations
 * should ensure atomicity of operations.
 */
class CoordinationBackend {
public:
    virtual ~CoordinationBackend() = default;

    /**
     * @brief Initialize the distributed lock backend
     *
     * @param standard_uri Standardized URI for configuring backend connection parameters
     *                     For local backend: file:///path/to/lock/dir
     *                     For Redis backend: redis://[auth_token@]host:port/?db=<index>[&param=value...]
     * @return ErrorCode error code
     *         - EC_OK: Initialization successful
     *         - EC_BADARGS: Invalid arguments (e.g., unsupported URI protocol)
     *         - EC_IO_ERROR: IO error (e.g., cannot create directory or connection failed)
     *         - EC_ERROR: Other errors
     */
    virtual ErrorCode Init(const StandardUri &standard_uri) noexcept = 0;

    /**
     * @brief Attempt to acquire a distributed lock
     *
     * Attempts to acquire a lock for the specified key. If the lock is already held by
     * another client and not expired, acquisition fails. If the lock does not exist or
     * has expired, acquisition succeeds.
     *
     * @param lock_key The lock key used to uniquely identify a lock
     * @param lock_value The lock value used to identify the lock holder, typically a
     *                   client unique identifier
     * @param ttl_ms Time-to-live in milliseconds, the lock will automatically expire
     *               after the specified time
     * @return ErrorCode error code
     *         - EC_OK: Lock acquisition successful
     *         - EC_EXIST: Lock is already held by another client (and not expired)
     *         - EC_BADARGS: Invalid arguments (e.g., lock_key or lock_value is empty, or ttl_ms <= 0)
     *         - EC_ERROR: Other errors (e.g., backend connection failure)
     */
    virtual ErrorCode TryLock(const std::string &lock_key, const std::string &lock_value, int64_t ttl_ms) = 0;

    /**
     * @brief Renew a distributed lock
     *
     * Renews an already held lock, extending its expiration time. Only the current
     * holder of the lock can successfully renew it.
     *
     * @param lock_key The lock key
     * @param lock_value The lock value, must match the current lock's value
     * @param ttl_ms New time-to-live in milliseconds
     * @return ErrorCode error code
     *         - EC_OK: Renewal successful
     *         - EC_NOENT: Lock does not exist or has expired
     *         - EC_MISMATCH: Lock value mismatch (not the current holder)
     *         - EC_BADARGS: Invalid arguments
     *         - EC_ERROR: Other errors
     */
    virtual ErrorCode RenewLock(const std::string &lock_key, const std::string &lock_value, int64_t ttl_ms) = 0;

    /**
     * @brief Release a distributed lock
     *
     * Releases an already held lock. Only the current holder of the lock can
     * successfully release it.
     *
     * @param lock_key The lock key
     * @param lock_value The lock value, must match the current lock's value
     * @return ErrorCode error code
     *         - EC_OK: Release successful
     *         - EC_NOENT: Lock does not exist
     *         - EC_MISMATCH: Lock value mismatch (not the current holder)
     *         - EC_BADARGS: Invalid arguments
     *         - EC_ERROR: Other errors
     */
    virtual ErrorCode Unlock(const std::string &lock_key, const std::string &lock_value) = 0;

    /**
     * @brief Get current lock holder information
     *
     * Queries the current status of the specified lock, including holder identifier
     * and expiration time. If the lock does not exist or has expired,
     * returns EC_NOENT.
     *
     * @param lock_key The lock key
     * @param out_current_value [out] Current lock value (holder identifier)
     * @param out_expire_time_ms [out] Lock expiration time as a Unix timestamp in
     *        milliseconds (milliseconds since 1970-01-01 00:00:00 UTC).
     * @return ErrorCode error code
     *         - EC_OK: Query successful, lock exists and is not expired
     *         - EC_NOENT: Lock does not exist or has expired
     *         - EC_BADARGS: Invalid arguments
     *         - EC_ERROR: Other errors
     */
    virtual ErrorCode
    GetLockHolder(const std::string &lock_key, std::string &out_current_value, int64_t &out_expire_time_ms) = 0;

    enum class LeaseAction {
        Acquire,
        Renew,
        Release
    };
    // For fenced elections. Acquire returns the durable epoch of this lease;
    // Renew and Release require both the same process incarnation and epoch.
    virtual ErrorCode UpdateEpochLease(
        const std::string &key, const std::string &owner, LeaseAction action, int64_t ttl_ms, uint64_t &epoch) {
        return EC_UNIMPLEMENTED;
    }
    // Read-only authorization check. A replica must never renew its source's lease.
    virtual ErrorCode ValidateEpochLease(const std::string &key, const std::string &owner, uint64_t epoch) {
        return EC_UNIMPLEMENTED;
    }

    // Ready information is valid only while the matching epoch lease is live.
    virtual ErrorCode
    PublishEpochReady(const std::string &key, const std::string &owner, uint64_t epoch, const std::string &payload) {
        return EC_UNIMPLEMENTED;
    }
    virtual ErrorCode GetEpochReady(const std::string &key,
                                    std::string &owner,
                                    uint64_t &epoch,
                                    std::string &payload,
                                    int64_t *remaining_ttl_ms = nullptr,
                                    std::string *standby_generation = nullptr) {
        return EC_UNIMPLEMENTED;
    }
    // Control-plane history only: this record may belong to an expired lease.
    // Never use it for discovery or authorization. A current candidate can
    // compare it under its own lease before reusing an inherited hot baseline.
    virtual ErrorCode GetLastEpochReady(const std::string &key,
                                        std::string &owner,
                                        uint64_t &epoch,
                                        std::string &payload,
                                        std::string *standby_generation = nullptr) {
        return EC_UNIMPLEMENTED;
    }
    // Only the live Ready publisher can replace the designated standby.
    virtual ErrorCode SelectEpochStandby(const std::string &key,
                                         const std::string &owner,
                                         uint64_t epoch,
                                         const std::string &generation) {
        return EC_UNIMPLEMENTED;
    }
    // A persistent first-baseline marker prevents a restarted empty node from
    // replacing an existing dataset. Creation requires a current epoch lease.
    virtual ErrorCode
    ClaimEpochBootstrap(const std::string &key, const std::string &owner, uint64_t epoch, const std::string &baseline) {
        return EC_UNIMPLEMENTED;
    }
    virtual ErrorCode
    GetEpochBootstrap(const std::string &key, const std::string &baseline, std::string &owner, uint64_t &epoch) {
        return EC_UNIMPLEMENTED;
    }

    // ---- Key-Value Storage ----

    /**
     * @brief Set a key-value pair
     *
     * Stores a string value associated with the given key. If the key already
     * exists, its value is overwritten. No TTL is applied.
     *
     * @param key The key
     * @param value The value to store
     * @return ErrorCode error code
     *         - EC_OK: Set successful
     *         - EC_BADARGS: Invalid arguments (e.g., key is empty)
     *         - EC_ERROR: Other errors
     */
    virtual ErrorCode SetValue(const std::string &key, const std::string &value) = 0;

    // Atomically create a key. Existing keys retain their value and return EC_EXIST.
    virtual ErrorCode CreateValue(const std::string &key, const std::string &value) = 0;

    /**
     * @brief Get the value associated with a key
     *
     * Retrieves the string value stored for the given key.
     *
     * @param key The key to look up
     * @param out_value [out] The retrieved value
     * @return ErrorCode error code
     *         - EC_OK: Get successful
     *         - EC_NOENT: Key does not exist
     *         - EC_BADARGS: Invalid arguments (e.g., key is empty)
     *         - EC_ERROR: Other errors
     */
    virtual ErrorCode GetValue(const std::string &key, std::string &out_value) = 0;
};

} // namespace kv_cache_manager
