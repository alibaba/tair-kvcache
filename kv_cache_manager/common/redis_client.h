#pragma once

#include <hiredis.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kv_cache_manager/common/error_code.h"
#include "kv_cache_manager/common/standard_uri.h"

namespace kv_cache_manager {

class RedisClient {
public:
    static constexpr int64_t kDefaultRandomKeyBatchNum = 250;
    static constexpr int64_t kDefaultRandomKeyEarlyReturnPct = 90;

    enum class ConnectionType {
        kDefault,
        kCoordination,
        kMetaStorage
    };

    RedisClient(const StandardUri &storage_uri, ConnectionType connection_type = ConnectionType::kDefault);
    virtual ~RedisClient(); // virtual for test

    RedisClient(const RedisClient &) = delete;
    RedisClient &operator=(const RedisClient &) = delete;
    RedisClient(RedisClient &&) = default;
    RedisClient &operator=(RedisClient &&) = default;

    bool Open();
    void Close();
    std::vector<ErrorCode> Set(const std::vector<std::string> &keys,
                               const std::vector<std::map<std::string, std::string>> &field_maps);
    std::vector<ErrorCode> Update(const std::vector<std::string> &keys,
                                  const std::vector<std::map<std::string, std::string>> &field_maps);
    std::vector<ErrorCode> Upsert(const std::vector<std::string> &keys,
                                  const std::vector<std::map<std::string, std::string>> &field_maps);
    std::vector<ErrorCode> Delete(const std::vector<std::string> &keys);
    std::vector<ErrorCode> DeleteFields(const std::vector<std::string> &keys,
                                        const std::vector<std::vector<std::string>> &field_names_vec);
    std::vector<ErrorCode> Get(const std::vector<std::string> &keys,
                               const std::vector<std::string> &field_names,
                               std::vector<std::map<std::string, std::string>> &out_field_maps);
    std::vector<ErrorCode> Get(const std::vector<std::string> &keys,
                               const std::vector<std::vector<std::string>> &field_names_vec,
                               std::vector<std::map<std::string, std::string>> &out_field_maps);
    std::vector<ErrorCode> GetAllFields(const std::vector<std::string> &keys,
                                        std::vector<std::map<std::string, std::string>> &out_field_maps);
    std::vector<ErrorCode> Exists(const std::vector<std::string> &keys, std::vector<bool> &out_is_exist_vec);
    std::vector<ErrorCode> ExistsFieldWithPrefix(const std::vector<std::string> &keys,
                                                 const std::string &field_prefix,
                                                 std::vector<bool> &out_exists_vec);
    std::vector<ErrorCode> GetFieldNamesWithPrefix(const std::vector<std::string> &keys,
                                                   const std::string &field_prefix,
                                                   std::vector<std::vector<std::string>> &out_field_names_vec);
    // Idle probes use the same synchronous scan calls as recovery. Scope the short
    // timeout and literal matching to the calling thread, never to a pooled client.
    class ScopedIdleScan {
    public:
        explicit ScopedIdleScan(int64_t timeout_ms = 2000) : previous_(idle_scan_timeout_ms_) {
            idle_scan_timeout_ms_ = timeout_ms;
        }
        ~ScopedIdleScan() { idle_scan_timeout_ms_ = previous_; }
        ScopedIdleScan(const ScopedIdleScan &) = delete;
        ScopedIdleScan &operator=(const ScopedIdleScan &) = delete;

    private:
        const int64_t previous_;
    };

    static bool ParseClusterNodeCount(const std::string &info_output, int32_t &out_node_count);
    ErrorCode GetClusterNodeCount(int32_t &out_node_count);
    ErrorCode IScan(int32_t shard_idx,
                    const std::string &matching_prefix,
                    const std::string &cursor,
                    int64_t limit,
                    std::string &out_next_cursor,
                    std::vector<std::string> &out_keys);
    ErrorCode Scan(const std::string &matching_prefix,
                   const std::string &cursor,
                   const int64_t limit,
                   std::string &out_next_cursor,
                   std::vector<std::string> &out_keys);
    ErrorCode Rand(const std::string &matching_prefix, const int64_t count, std::vector<std::string> &out_keys);

    using ReplyUPtr = std::unique_ptr<redisReply, void (*)(void *)>;
    using CmdArgs = std::vector<std::string>;

    // Batch-execute write commands (DEL/HSET/HDEL) via pipeline.
    // All commands are expected to return REDIS_REPLY_INTEGER.
    // Returns per-command ErrorCode; empty vector on total connection failure.
    // Sets all_ok to true if every command succeeded.
    std::vector<ErrorCode> BatchWrite(const std::vector<CmdArgs> &cmds, bool &out_all_ok);
    ErrorCode CompareAndSetHashFields(const std::string &key,
                                      const std::map<std::string, std::string> &expected,
                                      const std::map<std::string, std::string> &replacement);

    // --- Static command builders ---
    // Pure utility functions that construct Redis CmdArgs without any connection or state.
    // Callers use these to build command sequences, then execute via BatchExecute/CommandPipeline.

    // DEL + HSET per key (overwrite semantics). Skips keys with empty field_maps.
    static void BuildSetCmds(const std::vector<std::string> &keys,
                             const std::vector<std::map<std::string, std::string>> &field_maps,
                             std::vector<CmdArgs> &out_cmds);

    // HSET per key (merge/upsert semantics). Skips keys with empty field_maps.
    static void BuildHashSetCmds(const std::vector<std::string> &keys,
                                 const std::vector<std::map<std::string, std::string>> &field_maps,
                                 std::vector<CmdArgs> &out_cmds);

    // DEL per key.
    static void BuildDeleteCmds(const std::vector<std::string> &keys, std::vector<CmdArgs> &out_cmds);

    // HDEL per key. Skips keys with empty field_names.
    static void BuildHashDeleteCmds(const std::vector<std::string> &keys,
                                    const std::vector<std::vector<std::string>> &field_names_vec,
                                    std::vector<CmdArgs> &out_cmds);

protected:
    bool IsReplyOk(const redisReply *reply) const;
    bool CheckReplyInteger(const redisReply *reply) const;
    bool CheckReplyArray(const redisReply *reply) const;
    bool GetReplyStrOrNil(const redisReply *reply, std::string &out_str) const;
    bool Connect();
    void Disconnect();
    std::vector<ReplyUPtr> CommandPipeline(const std::vector<CmdArgs> &cmds);
    ErrorCode CommandPipeline(const std::vector<CmdArgs> &cmds, std::vector<ReplyUPtr> &out_replies);

    // virtual for test
    virtual bool IsContextOk() const;
    virtual bool DoConnect();
    virtual bool Reconnect();
    virtual std::vector<ReplyUPtr> TryExecPipeline(const std::vector<CmdArgs> &cmds);

private:
    inline static thread_local int64_t idle_scan_timeout_ms_ = 0;
    static std::string ScanPattern(const std::string &prefix);
    ErrorCode RunScanCommand(const CmdArgs &cmd, std::vector<ReplyUPtr> &replies);
    ErrorCode ExecuteScan(const CmdArgs &cmd, std::string &out_next_cursor, std::vector<std::string> &out_keys);

    ConnectionType connection_type_;
    redisContext *context_ = nullptr;
    std::string user_info_;
    std::string host_;
    int64_t port_ = 0;
    int64_t db_ = 0;
    int64_t timeout_ms_ = 2000;
    int64_t retry_count_ = 2;
    int64_t randomkey_batch_num_ = kDefaultRandomKeyBatchNum;
    int64_t randomkey_early_return_pct_ = kDefaultRandomKeyEarlyReturnPct;
};
} // namespace kv_cache_manager
