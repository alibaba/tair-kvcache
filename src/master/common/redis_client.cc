#include "src/master/common/redis_client.h"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string_view>
#include <unordered_set>

#include "src/master/common/env_util.h"
#include "src/master/common/logger.h"
#include "unistd.h"

namespace kv_cache_manager {

namespace {

// Keep coordination handshakes independent of metadata recovery.
class RedisConnectLimiter {
public:
    explicit RedisConnectLimiter(int32_t limit) : limit_(limit) {}

    static RedisConnectLimiter &Instance(RedisClient::ConnectionType connection_type) {
        if (connection_type == RedisClient::ConnectionType::kCoordination) {
            static RedisConnectLimiter limiter(4);
            return limiter;
        }
        static RedisConnectLimiter limiter(GetDefaultLimit());
        return limiter;
    }

    class Permit {
    public:
        Permit(RedisConnectLimiter &limiter, int64_t timeout_ms) : limiter_(limiter) {
            std::unique_lock<std::mutex> lock(limiter_.mutex_);
            acquired_ = limiter_.available_.wait_for(
                lock, std::chrono::milliseconds(timeout_ms), [&] { return limiter_.active_ < limiter_.limit_; });
            if (acquired_) {
                ++limiter_.active_;
            }
        }

        ~Permit() {
            if (!acquired_) {
                return;
            }
            std::lock_guard<std::mutex> lock(limiter_.mutex_);
            --limiter_.active_;
            limiter_.available_.notify_one();
        }

        Permit(const Permit &) = delete;
        Permit &operator=(const Permit &) = delete;
        explicit operator bool() const { return acquired_; }

    private:
        RedisConnectLimiter &limiter_;
        bool acquired_ = false;
    };

private:
    static int32_t GetDefaultLimit() {
        constexpr int32_t kDefaultLimit = 64;
        const int32_t limit =
            EnvUtil::GetEnv("kvcm.redis_client.max_concurrent_connects",
                            EnvUtil::GetEnv("kvcm_redis_client_max_concurrent_connects", kDefaultLimit));
        if (limit <= 0 || limit > 4096) {
            KVCM_LOG_WARN("invalid Redis connection concurrency[%d], using default[%d]", limit, kDefaultLimit);
            return kDefaultLimit;
        }
        return limit;
    }

    std::mutex mutex_;
    std::condition_variable available_;
    int32_t limit_;
    int32_t active_ = 0;
};

} // namespace

#define KVCM_REDIS_LOG(level, format, ...)                                                                             \
    do {                                                                                                               \
        if (!suppress_scan_logs_) {                                                                                    \
            KVCM_LOG_##level("redis client addr[%s:%ld] user[%s] " format,                                             \
                             host_.c_str(),                                                                            \
                             port_,                                                                                    \
                             user_info_.c_str(),                                                                       \
                             ##__VA_ARGS__);                                                                           \
        }                                                                                                              \
    } while (0)
#define KVCM_REDIS_LOG_INFO(...) KVCM_REDIS_LOG(INFO, __VA_ARGS__)
#define KVCM_REDIS_LOG_WARN(...) KVCM_REDIS_LOG(WARN, __VA_ARGS__)
#define KVCM_REDIS_LOG_ERROR(...) KVCM_REDIS_LOG(ERROR, __VA_ARGS__)

RedisClient::RedisClient(const StandardUri &storage_uri, ConnectionType connection_type)
    : connection_type_(connection_type)
    , user_info_(storage_uri.GetUserInfo())
    , host_(storage_uri.GetHostName())
    , port_(storage_uri.GetPort()) {
    if (connection_type == ConnectionType::kMetaStorage) {
        timeout_ms_ = 1000;
        retry_count_ = 3;
    }
    int64_t tmp_db = 0;
    storage_uri.GetParamAs("db", tmp_db);
    if (tmp_db >= 0) {
        db_ = tmp_db;
    }
    int64_t tmp_timeout_ms = 0;
    storage_uri.GetParamAs("timeout_ms", tmp_timeout_ms);
    if (tmp_timeout_ms > 0) {
        timeout_ms_ = tmp_timeout_ms;
    }
    int64_t tmp_retry_count = 0;
    storage_uri.GetParamAs("retry_count", tmp_retry_count);
    if (tmp_retry_count > 0) {
        retry_count_ = tmp_retry_count;
    }
    int64_t tmp_randomkey_batch_num = 0;
    storage_uri.GetParamAs("randomkey_batch_num", tmp_randomkey_batch_num);
    if (tmp_randomkey_batch_num > 0) {
        randomkey_batch_num_ = tmp_randomkey_batch_num;
    }
    int64_t tmp_randomkey_early_return_pct = -1;
    storage_uri.GetParamAs("randomkey_early_return_pct", tmp_randomkey_early_return_pct);
    if (tmp_randomkey_early_return_pct >= 0 && tmp_randomkey_early_return_pct <= 100) {
        randomkey_early_return_pct_ = tmp_randomkey_early_return_pct;
    }
}

RedisClient::~RedisClient() { Close(); }

bool RedisClient::IsContextOk() const {
    if (!context_ || context_->err) {
        std::string msg = (context_ ? context_->errstr : "Cannot allocate redis context");
        KVCM_REDIS_LOG_WARN("redis context error[%s]", msg.c_str());
        return false;
    }
    return true;
}

bool RedisClient::IsReplyOk(const redisReply *reply) const {
    if (!reply || reply->type == REDIS_REPLY_ERROR) {
        std::string msg = (reply ? reply->str : "invalid nullptr redis reply");
        KVCM_REDIS_LOG_WARN("redis reply error[%s]", msg.c_str());
        return false;
    }
    return true;
}

bool RedisClient::CheckReplyInteger(const redisReply *reply) const {
    if (!reply) {
        KVCM_REDIS_LOG_ERROR("redis check reply integer, reply is nullptr");
        return false;
    }
    if (reply->type != REDIS_REPLY_INTEGER || reply->integer < 0) {
        KVCM_REDIS_LOG_ERROR(
            "redis reply check integer type fail, type[%d] integer[%lld] ", reply->type, reply->integer);
        return false;
    }
    return true;
}

bool RedisClient::CheckReplyArray(const redisReply *reply) const {
    if (!reply) {
        KVCM_REDIS_LOG_ERROR("redis check reply array fail, reply is nullptr");
        return false;
    }
    if (reply->type != REDIS_REPLY_ARRAY) {
        KVCM_REDIS_LOG_ERROR("redis reply check array type fail, type[%d]", reply->type);
        return false;
    }
    return true;
}

// out_str is empty if it is nil
bool RedisClient::GetReplyStrOrNil(const redisReply *reply, std::string &out_str) const {
    out_str.clear();
    if (!reply) {
        KVCM_REDIS_LOG_ERROR("redis get reply str or nil fail, reply is nullptr");
        return false;
    }
    if (reply->type != REDIS_REPLY_STRING && reply->type != REDIS_REPLY_NIL) {
        KVCM_REDIS_LOG_ERROR("redis get reply str or nil fail, unexpected reply type[%d]", reply->type);
        return false;
    }
    out_str = (reply->type == REDIS_REPLY_STRING ? std::string(reply->str, reply->len) : std::string());
    return true;
}

bool RedisClient::Connect() {
    RedisConnectLimiter::Permit permit(RedisConnectLimiter::Instance(connection_type_), timeout_ms_);
    if (!permit) {
        KVCM_REDIS_LOG_WARN("timed out waiting for Redis connection concurrency permit");
        return false;
    }
    return DoConnect();
}

bool RedisClient::DoConnect() {
    Disconnect();

    struct timeval timeout;
    timeout.tv_sec = timeout_ms_ / 1000;
    timeout.tv_usec = (timeout_ms_ % 1000) * 1000;
    context_ = redisConnectWithTimeout(host_.c_str(), port_, timeout);
    if (!IsContextOk()) {
        KVCM_REDIS_LOG_WARN("fail to connect to redis");
        return false;
    }
    // Apply the connection timeout to PING/AUTH/SELECT I/O as well.
    if (redisSetTimeout(context_, timeout) != REDIS_OK) {
        KVCM_REDIS_LOG_WARN("fail to set redis I/O timeout");
        return false;
    }

    ReplyUPtr ping_reply_1((redisReply *)redisCommand(context_, "PING"), freeReplyObject);
    if (!ping_reply_1) {
        KVCM_REDIS_LOG_WARN("want to ping first to check if auth needed, but ping fail, get nullptr reply");
        return false;
    }
    if (IsReplyOk(ping_reply_1.get())) {
        // no need to auth, do nothing
    } else {
        assert(ping_reply_1->type == REDIS_REPLY_ERROR);
        std::string error_str(ping_reply_1->str);
        static const std::string auth_str = "NOAUTH";
        if (error_str.size() >= auth_str.size() && error_str.compare(0, auth_str.size(), auth_str.c_str()) == 0) {
            // do auth
            ReplyUPtr auth_reply((redisReply *)redisCommand(context_, "AUTH %s", user_info_.c_str()), freeReplyObject);
            if (!IsReplyOk(auth_reply.get())) {
                KVCM_REDIS_LOG_WARN("auth fail");
                return false;
            }
            ReplyUPtr ping_reply_2((redisReply *)redisCommand(context_, "PING"), freeReplyObject);
            if (!IsReplyOk(ping_reply_2.get())) {
                KVCM_REDIS_LOG_WARN("ping fail after auth");
                return false;
            }
            KVCM_REDIS_LOG_INFO("connect to redis, auth successfully");
        } else {
            KVCM_REDIS_LOG_WARN("unexpected ping error str[%s]", error_str.c_str());
            return false;
        }
    }

    if (db_ > 0) {
        ReplyUPtr select_reply((redisReply *)redisCommand(context_, "SELECT %ld", db_), freeReplyObject);
        if (!IsReplyOk(select_reply.get())) {
            KVCM_REDIS_LOG_WARN("fail to select redis db[%ld]", db_);
            return false;
        }
    }

    // Leave normal commands without an I/O timeout, as before.
    const timeval no_timeout{0, 0};
    if (redisSetTimeout(context_, no_timeout) != REDIS_OK) {
        KVCM_REDIS_LOG_WARN("fail to restore redis command I/O timeout");
        Disconnect();
        return false;
    }

    KVCM_REDIS_LOG_INFO("connect to redis db[%ld] timeout_ms[%ld] retry_count[%ld]", db_, timeout_ms_, retry_count_);
    return true;
}

void RedisClient::Disconnect() {
    if (context_) {
        redisFree(context_);
        context_ = nullptr;
    }
}

bool RedisClient::Reconnect() {
    for (int32_t count = 0; count < retry_count_; ++count) {
        if (Connect()) {
            return true;
        }
        usleep(50 * 1000);
    }
    KVCM_REDIS_LOG_ERROR("fail to reconnect redis after [%ld] times", retry_count_);
    return false;
}

// return empty vector if failed
std::vector<RedisClient::ReplyUPtr> RedisClient::TryExecPipeline(const std::vector<CmdArgs> &cmds) {
    std::vector<ReplyUPtr> replies;
    for (const CmdArgs &cmd : cmds) {
        std::vector<const char *> argv;
        std::vector<size_t> argvlen;
        argv.reserve(cmd.size());
        argvlen.reserve(cmd.size());
        for (const auto &cmd_arg : cmd) {
            argv.push_back(cmd_arg.data());
            argvlen.push_back(cmd_arg.size());
        }
        if (redisAppendCommandArgv(context_, (int)argv.size(), argv.data(), argvlen.data()) != REDIS_OK) {
            KVCM_REDIS_LOG_WARN("redisAppendCommandArgv failed: %s", context_->errstr);
            return replies;
        }
    }

    replies.reserve(cmds.size());
    for (size_t i = 0; i < cmds.size(); ++i) {
        redisReply *r = nullptr;
        if (redisGetReply(context_, (void **)&r) != REDIS_OK) {
            KVCM_REDIS_LOG_WARN("redisGetReply failed: %s", context_->errstr);
            freeReplyObject(r);
            replies.clear();
            return replies;
        }
        replies.emplace_back(r, freeReplyObject);
    }
    return replies;
}

// return empty vector if failed
std::vector<RedisClient::ReplyUPtr> RedisClient::CommandPipeline(const std::vector<CmdArgs> &cmds) {
    std::vector<ReplyUPtr> replies;
    (void)CommandPipeline(cmds, replies);
    return replies;
}

ErrorCode RedisClient::CommandPipeline(const std::vector<CmdArgs> &cmds, std::vector<ReplyUPtr> &out_replies) {
    out_replies.clear();
    if (cmds.empty()) {
        return EC_BADARGS;
    }
    for (int32_t count = 0; count < retry_count_; ++count) {
        if (!IsContextOk() && !Reconnect()) {
            KVCM_REDIS_LOG_ERROR("fail to reconnect before pipeline, try count[%d]", count);
            return EC_IO_ERROR;
        }

        out_replies = TryExecPipeline(cmds);
        if (!out_replies.empty()) {
            return EC_OK;
        }
        if (IsContextOk()) {
            KVCM_REDIS_LOG_ERROR("pipeline fail but connection is ok, try count[%d]", count);
            return EC_ERROR;
        }
        KVCM_REDIS_LOG_WARN("pipeline fail, connection not ok, try count[%d]", count);
        usleep(50 * 1000);
    }

    KVCM_REDIS_LOG_ERROR("pipeline all fail, try count[%ld]", retry_count_);
    return EC_IO_ERROR;
}

std::vector<ErrorCode> RedisClient::BatchWrite(const std::vector<CmdArgs> &cmds, bool &out_all_ok) {
    out_all_ok = false;
    auto replies = CommandPipeline(cmds);
    if (replies.size() != cmds.size()) {
        return std::vector<ErrorCode>(cmds.size(), EC_ERROR);
    }
    std::vector<ErrorCode> error_codes;
    error_codes.reserve(replies.size());
    bool has_error = false;
    for (auto &reply : replies) {
        if (!IsReplyOk(reply.get()) || !CheckReplyInteger(reply.get())) {
            error_codes.push_back(EC_ERROR);
            has_error = true;
        } else {
            error_codes.push_back(EC_OK);
        }
    }
    out_all_ok = !has_error;
    return error_codes;
}

bool RedisClient::Open() {
    if (!Reconnect()) {
        KVCM_REDIS_LOG_ERROR("fail to connect in open");
        return false;
    }
    return true;
}

void RedisClient::Close() { Disconnect(); }

// --- Static command builders ---

void RedisClient::BuildSetCmds(const std::vector<std::string> &keys,
                               const std::vector<std::map<std::string, std::string>> &field_maps,
                               std::vector<CmdArgs> &out_cmds) {
    assert(keys.size() == field_maps.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        out_cmds.push_back({"DEL", keys[i]});
        if (!field_maps[i].empty()) {
            CmdArgs hset_cmd;
            hset_cmd.reserve(field_maps[i].size() * 2 + 2);
            hset_cmd.emplace_back("HSET");
            hset_cmd.emplace_back(keys[i]);
            for (const auto &[field_name, field_value] : field_maps[i]) {
                hset_cmd.emplace_back(field_name);
                hset_cmd.emplace_back(field_value);
            }
            out_cmds.emplace_back(std::move(hset_cmd));
        }
    }
}

void RedisClient::BuildHashSetCmds(const std::vector<std::string> &keys,
                                   const std::vector<std::map<std::string, std::string>> &field_maps,
                                   std::vector<CmdArgs> &out_cmds) {
    assert(keys.size() == field_maps.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (field_maps[i].empty())
            continue;
        CmdArgs hset_cmd;
        hset_cmd.reserve(field_maps[i].size() * 2 + 2);
        hset_cmd.emplace_back("HSET");
        hset_cmd.emplace_back(keys[i]);
        for (const auto &[field_name, field_value] : field_maps[i]) {
            hset_cmd.emplace_back(field_name);
            hset_cmd.emplace_back(field_value);
        }
        out_cmds.emplace_back(std::move(hset_cmd));
    }
}

void RedisClient::BuildDeleteCmds(const std::vector<std::string> &keys, std::vector<CmdArgs> &out_cmds) {
    for (const auto &key : keys) {
        out_cmds.push_back({"DEL", key});
    }
}

void RedisClient::BuildHashDeleteCmds(const std::vector<std::string> &keys,
                                      const std::vector<std::vector<std::string>> &field_names_vec,
                                      std::vector<CmdArgs> &out_cmds) {
    assert(keys.size() == field_names_vec.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (field_names_vec[i].empty())
            continue;
        CmdArgs hdel_cmd;
        hdel_cmd.reserve(field_names_vec[i].size() + 2);
        hdel_cmd.emplace_back("HDEL");
        hdel_cmd.emplace_back(keys[i]);
        for (const auto &field_name : field_names_vec[i]) {
            hdel_cmd.emplace_back(field_name);
        }
        out_cmds.emplace_back(std::move(hdel_cmd));
    }
}

// cover old key-fields
std::vector<ErrorCode> RedisClient::Set(const std::vector<std::string> &keys,
                                        const std::vector<std::map<std::string, std::string>> &field_maps) {
    if (keys.size() != field_maps.size()) {
        KVCM_REDIS_LOG_ERROR("redis set fail, keys.size[%lu] != field_maps.size[%lu]", keys.size(), field_maps.size());
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    std::vector<CmdArgs> cmds;
    cmds.reserve(keys.size() * 2);
    BuildSetCmds(keys, field_maps, cmds);

    std::vector<ReplyUPtr> replies = CommandPipeline(cmds);
    if (cmds.size() != replies.size()) {
        KVCM_REDIS_LOG_ERROR(
            "redis set fail, pipeline cmds.size[%lu] != replies.size[%lu]", cmds.size(), replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    size_t reply_idx = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        const ReplyUPtr &del_reply = replies[reply_idx++];
        if (!IsReplyOk(del_reply.get()) || !CheckReplyInteger(del_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis set fail, key[%s] DEL fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
            if (!field_maps[i].empty()) {
                ++reply_idx;
            }
        } else if (!field_maps[i].empty()) {
            const ReplyUPtr &hset_reply = replies[reply_idx++];
            if (!IsReplyOk(hset_reply.get()) || !CheckReplyInteger(hset_reply.get())) {
                KVCM_REDIS_LOG_ERROR("redis set fail, key[%s] HSET fail", keys[i].c_str());
                ec_per_key.emplace_back(EC_ERROR);
            } else {
                ec_per_key.emplace_back(EC_OK);
            }
        } else {
            ec_per_key.emplace_back(EC_OK);
        }
    }
    return ec_per_key;
}

// return EC_NOENT if key not exist
std::vector<ErrorCode> RedisClient::Update(const std::vector<std::string> &keys,
                                           const std::vector<std::map<std::string, std::string>> &field_maps) {
    if (keys.size() != field_maps.size()) {
        KVCM_REDIS_LOG_ERROR(
            "redis update fail, keys.size[%lu] != field_maps.size[%lu]", keys.size(), field_maps.size());
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    std::vector<bool> is_exist_vec;
    std::vector<ErrorCode> ec_per_key = Exists(keys, is_exist_vec);
    std::vector<CmdArgs> hset_cmds;
    hset_cmds.reserve(keys.size());
    size_t exist_count = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (ec_per_key[i] != EC_OK) {
            KVCM_REDIS_LOG_ERROR("redis update fail, key[%s] fail in exists", keys[i].c_str());
        } else if (!is_exist_vec[i]) {
            ec_per_key[i] = EC_NOENT;
        } else if (field_maps[i].empty()) {
            // nothing to update
        } else {
            const std::map<std::string, std::string> &field_map = field_maps[i];
            CmdArgs hset_cmd;
            hset_cmd.reserve((field_map.size() + 1) * 2);
            hset_cmd.emplace_back("HSET");
            hset_cmd.emplace_back(keys[i]);
            for (const auto &[field_name, field_value] : field_map) {
                hset_cmd.emplace_back(field_name);
                hset_cmd.emplace_back(field_value);
            }
            hset_cmds.emplace_back(std::move(hset_cmd));
            ++exist_count;
        }
    }
    if (exist_count <= 0) {
        return ec_per_key;
    }

    std::vector<ReplyUPtr> hset_replies = CommandPipeline(hset_cmds);
    if (hset_cmds.size() != hset_replies.size()) {
        KVCM_REDIS_LOG_ERROR("redis update fail, pipeline hset_cmds.size[%lu] != hset_replies.size[%lu]",
                             hset_cmds.size(),
                             hset_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    size_t hset_reply_index = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (ec_per_key[i] != EC_OK || field_maps[i].empty()) {
            continue;
        }
        const ReplyUPtr &hset_reply = hset_replies[hset_reply_index++];
        if (!IsReplyOk(hset_reply.get()) || !CheckReplyInteger(hset_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis update fail, key[%s] HSET fail", keys[i].c_str());
            ec_per_key[i] = EC_ERROR;
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::Upsert(const std::vector<std::string> &keys,
                                           const std::vector<std::map<std::string, std::string>> &field_maps) {
    if (keys.size() != field_maps.size()) {
        KVCM_REDIS_LOG_ERROR(
            "redis upsert fail, keys.size[%lu] != field_maps.size[%lu]", keys.size(), field_maps.size());
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    std::vector<CmdArgs> hset_cmds;
    hset_cmds.reserve(keys.size());
    BuildHashSetCmds(keys, field_maps, hset_cmds);

    std::vector<ReplyUPtr> hset_replies = CommandPipeline(hset_cmds);
    if (hset_cmds.size() != hset_replies.size()) {
        KVCM_REDIS_LOG_ERROR("redis upsert fail, pipeline hset_cmds.size[%lu] != hset_replies.size[%lu]",
                             hset_cmds.size(),
                             hset_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    size_t reply_idx = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (field_maps[i].empty()) {
            ec_per_key.emplace_back(EC_OK);
            continue;
        }
        const ReplyUPtr &hset_reply = hset_replies[reply_idx++];
        if (!IsReplyOk(hset_reply.get()) || !CheckReplyInteger(hset_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis upsert fail, key[%s] HSET fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
        } else {
            ec_per_key.emplace_back(EC_OK);
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::Delete(const std::vector<std::string> &keys) {
    std::vector<CmdArgs> del_cmds;
    del_cmds.reserve(keys.size());
    BuildDeleteCmds(keys, del_cmds);

    std::vector<ReplyUPtr> del_replies = CommandPipeline(del_cmds);
    if (del_cmds.size() != del_replies.size()) {
        KVCM_REDIS_LOG_ERROR("redis delete fail, pipeline del_cmds.size[%lu] != del_replies.size[%lu]",
                             del_cmds.size(),
                             del_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const ReplyUPtr &del_reply = del_replies[i];
        if (!IsReplyOk(del_reply.get()) || !CheckReplyInteger(del_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis delete fail, key[%s] DEL fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
        } else if (del_reply->integer == 0) {
            ec_per_key.emplace_back(EC_NOENT);
        } else {
            ec_per_key.emplace_back(EC_OK);
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::DeleteFields(const std::vector<std::string> &keys,
                                                 const std::vector<std::vector<std::string>> &field_names_vec) {
    if (keys.size() != field_names_vec.size()) {
        KVCM_REDIS_LOG_ERROR("redis delete fields fail, keys.size[%lu] != field_names_vec.size[%lu]",
                             keys.size(),
                             field_names_vec.size());
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    std::vector<CmdArgs> hdel_cmds;
    std::vector<size_t> original_indexes;
    std::vector<ErrorCode> ec_per_key(keys.size(), EC_OK);
    hdel_cmds.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (field_names_vec[i].empty()) {
            continue;
        }
        original_indexes.emplace_back(i);
    }
    BuildHashDeleteCmds(keys, field_names_vec, hdel_cmds);
    if (hdel_cmds.empty()) {
        return ec_per_key;
    }

    std::vector<ReplyUPtr> hdel_replies = CommandPipeline(hdel_cmds);
    if (hdel_cmds.size() != hdel_replies.size()) {
        KVCM_REDIS_LOG_ERROR("redis delete fields fail, pipeline hdel_cmds.size[%lu] != hdel_replies.size[%lu]",
                             hdel_cmds.size(),
                             hdel_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }
    assert(original_indexes.size() == hdel_replies.size());
    for (size_t i = 0; i < original_indexes.size(); ++i) {
        const size_t original_idx = original_indexes[i];
        const ReplyUPtr &hdel_reply = hdel_replies[i];
        if (!IsReplyOk(hdel_reply.get()) || !CheckReplyInteger(hdel_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis delete fields fail, key[%s] HDEL fail", keys[original_idx].c_str());
            ec_per_key[original_idx] = EC_ERROR;
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::Get(const std::vector<std::string> &keys,
                                        const std::vector<std::string> &field_names,
                                        std::vector<std::map<std::string, std::string>> &out_field_maps) {
    if (field_names.empty()) {
        KVCM_REDIS_LOG_ERROR("invalid empty field names");
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }
    out_field_maps = std::vector<std::map<std::string, std::string>>(keys.size());

    std::vector<CmdArgs> hmget_cmds;
    hmget_cmds.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        CmdArgs hmget_cmd;
        hmget_cmd.reserve(field_names.size() + 2);
        hmget_cmd.emplace_back("HMGET");
        hmget_cmd.emplace_back(keys[i]);
        for (const auto &field_name : field_names) {
            hmget_cmd.emplace_back(field_name);
        }
        hmget_cmds.emplace_back(std::move(hmget_cmd));
    }
    std::vector<ReplyUPtr> hmget_replies = CommandPipeline(hmget_cmds);
    if (keys.size() != hmget_replies.size()) {
        KVCM_REDIS_LOG_ERROR(
            "redis get fail, pipeline keys.size[%lu] != hmget_replies.size[%lu]", keys.size(), hmget_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const ReplyUPtr &hmget_reply = hmget_replies[i];
        if (!IsReplyOk(hmget_reply.get()) || !CheckReplyArray(hmget_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis get fail, key[%s] HMGET fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
            continue;
        }
        if (hmget_reply->elements != field_names.size()) {
            KVCM_REDIS_LOG_ERROR("redis get fail, key[%s] HMGET reply elements[%lu] != field_names[%lu]",
                                 keys[i].c_str(),
                                 hmget_reply->elements,
                                 field_names.size());
            ec_per_key.emplace_back(EC_ERROR);
            continue;
        }

        bool hasError = false;
        std::map<std::string, std::string> &out_field_map = out_field_maps[i];
        for (size_t j = 0; j < hmget_reply->elements; ++j) {
            const std::string &field_name = field_names[j];
            const redisReply *field_value_reply = hmget_reply->element[j];
            std::string field_value;
            if (!GetReplyStrOrNil(field_value_reply, field_value)) {
                KVCM_REDIS_LOG_ERROR(
                    "redis get fail, key[%s] field_name[%s] get reply str fail", keys[i].c_str(), field_name.c_str());
                out_field_map.clear();
                hasError = true;
                break;
            }
            // Skip nil values: treat them as non-existent fields
            if (!field_value.empty()) {
                out_field_map.emplace(field_name, std::move(field_value));
            }
        }
        if (hasError) {
            ec_per_key.emplace_back(EC_ERROR);
        } else if (out_field_map.empty()) {
            // All fields are nil: key does not exist or has no matching fields
            ec_per_key.emplace_back(EC_NOENT);
        } else {
            ec_per_key.emplace_back(EC_OK);
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::Get(const std::vector<std::string> &keys,
                                        const std::vector<std::vector<std::string>> &field_names_vec,
                                        std::vector<std::map<std::string, std::string>> &out_field_maps) {
    if (keys.size() != field_names_vec.size()) {
        KVCM_REDIS_LOG_ERROR(
            "redis get fail, keys.size[%lu] != field_names_vec.size[%lu]", keys.size(), field_names_vec.size());
        return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
    }

    out_field_maps = std::vector<std::map<std::string, std::string>>(keys.size());

    std::vector<CmdArgs> hmget_cmds;
    hmget_cmds.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::vector<std::string> &field_names = field_names_vec[i];
        if (field_names.empty()) {
            KVCM_REDIS_LOG_ERROR("invalid empty field names for key[%s]", keys[i].c_str());
            return std::vector<ErrorCode>(keys.size(), EC_BADARGS);
        }
        CmdArgs hmget_cmd;
        hmget_cmd.reserve(field_names.size() + 2);
        hmget_cmd.emplace_back("HMGET");
        hmget_cmd.emplace_back(keys[i]);
        for (const auto &field_name : field_names) {
            hmget_cmd.emplace_back(field_name);
        }
        hmget_cmds.emplace_back(std::move(hmget_cmd));
    }
    std::vector<ReplyUPtr> hmget_replies = CommandPipeline(hmget_cmds);
    if (keys.size() != hmget_replies.size()) {
        KVCM_REDIS_LOG_ERROR(
            "redis get fail, pipeline keys.size[%lu] != hmget_replies.size[%lu]", keys.size(), hmget_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::vector<std::string> &field_names = field_names_vec[i];
        const ReplyUPtr &hmget_reply = hmget_replies[i];
        if (!IsReplyOk(hmget_reply.get()) || !CheckReplyArray(hmget_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis get fail, key[%s] HMGET fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
            continue;
        }
        if (hmget_reply->elements != field_names.size()) {
            KVCM_REDIS_LOG_ERROR("redis get fail, key[%s] HMGET reply elements[%lu] != field_names[%lu]",
                                 keys[i].c_str(),
                                 hmget_reply->elements,
                                 field_names.size());
            ec_per_key.emplace_back(EC_ERROR);
            continue;
        }

        bool hasError = false;
        std::map<std::string, std::string> &out_field_map = out_field_maps[i];
        for (size_t j = 0; j < hmget_reply->elements; ++j) {
            const std::string &field_name = field_names[j];
            const redisReply *field_value_reply = hmget_reply->element[j];
            std::string field_value;
            if (!GetReplyStrOrNil(field_value_reply, field_value)) {
                KVCM_REDIS_LOG_ERROR(
                    "redis get fail, key[%s] field_name[%s] get reply str fail", keys[i].c_str(), field_name.c_str());
                out_field_map.clear();
                hasError = true;
                break;
            }
            if (!field_value.empty()) {
                out_field_map.emplace(field_name, std::move(field_value));
            }
        }
        if (hasError) {
            ec_per_key.emplace_back(EC_ERROR);
        } else if (out_field_map.empty()) {
            ec_per_key.emplace_back(EC_NOENT);
        } else {
            ec_per_key.emplace_back(EC_OK);
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::GetAllFields(const std::vector<std::string> &keys,
                                                 std::vector<std::map<std::string, std::string>> &out_field_maps) {
    out_field_maps = std::vector<std::map<std::string, std::string>>(keys.size());

    std::vector<CmdArgs> hgetall_cmds;
    hgetall_cmds.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        CmdArgs hgetall_cmd{"HGETALL", keys[i]};
        hgetall_cmds.emplace_back(std::move(hgetall_cmd));
    }
    std::vector<ReplyUPtr> hgetall_replies = CommandPipeline(hgetall_cmds);
    if (hgetall_cmds.size() != hgetall_replies.size()) {
        KVCM_REDIS_LOG_ERROR("redis get all fields fail, pipeline hgetall_cmds.size[%lu] != hgetall_replies.size[%lu]",
                             hgetall_cmds.size(),
                             hgetall_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const ReplyUPtr &hgetall_reply = hgetall_replies[i];
        if (!IsReplyOk(hgetall_reply.get()) || !CheckReplyArray(hgetall_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis get all fields fail, key[%s] HGETALL fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
            continue;
        }
        if (hgetall_reply->elements == 0) {
            ec_per_key.emplace_back(EC_NOENT);
            continue;
        }
        if ((hgetall_reply->elements) & 1) { // elements should be even number
            KVCM_REDIS_LOG_ERROR("redis get all fields fail, key[%s] HGETALL reply elements[%lu] is not even",
                                 keys[i].c_str(),
                                 hgetall_reply->elements);
            ec_per_key.emplace_back(EC_ERROR);
            continue;
        }

        bool hasError = false;
        std::map<std::string, std::string> &out_field_map = out_field_maps[i];
        for (size_t j = 0; j < hgetall_reply->elements; j += 2) {
            const redisReply *field_name_reply = hgetall_reply->element[j];
            std::string field_name;
            if (!GetReplyStrOrNil(field_name_reply, field_name)) {
                KVCM_REDIS_LOG_ERROR(
                    "redis get all fields fail, key[%s] field name idx[%lu] get reply str fail", keys[i].c_str(), j);
                hasError = true;
                out_field_map.clear();
                break;
            }
            const redisReply *field_value_reply = hgetall_reply->element[j + 1];
            std::string field_value;
            if (!GetReplyStrOrNil(field_value_reply, field_value)) {
                KVCM_REDIS_LOG_ERROR(
                    "redis get all fields fail, key[%s] field value idx[%lu] get reply str fail", keys[i].c_str(), j);
                hasError = true;
                out_field_map.clear();
                break;
            }
            out_field_map.emplace(std::move(field_name), std::move(field_value));
        }
        ec_per_key.emplace_back(hasError ? EC_ERROR : EC_OK);
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::Exists(const std::vector<std::string> &keys, std::vector<bool> &out_is_exist_vec) {
    out_is_exist_vec.assign(keys.size(), false);

    std::vector<CmdArgs> exists_cmds;
    exists_cmds.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        CmdArgs exist_cmd{"EXISTS", keys[i]};
        exists_cmds.emplace_back(std::move(exist_cmd));
    }

    std::vector<ReplyUPtr> exists_replies = CommandPipeline(exists_cmds);
    if (exists_cmds.size() != exists_replies.size()) {
        KVCM_REDIS_LOG_ERROR("redis exists fail, pipeline exists_cmds.size[%lu] != exists_replies.size[%lu]",
                             exists_cmds.size(),
                             exists_replies.size());
        return std::vector<ErrorCode>(keys.size(), EC_ERROR);
    }

    std::vector<ErrorCode> ec_per_key;
    ec_per_key.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const ReplyUPtr &exists_reply = exists_replies[i];
        if (!IsReplyOk(exists_reply.get()) || !CheckReplyInteger(exists_reply.get())) {
            KVCM_REDIS_LOG_ERROR("redis exists fail, key[%s] EXISTS fail", keys[i].c_str());
            ec_per_key.emplace_back(EC_ERROR);
            out_is_exist_vec[i] = false;
        } else {
            ec_per_key.emplace_back(EC_OK);
            out_is_exist_vec[i] = (exists_reply->integer > 0);
        }
    }
    return ec_per_key;
}

std::vector<ErrorCode> RedisClient::ExistsFieldWithPrefix(const std::vector<std::string> &keys,
                                                          const std::string &field_prefix,
                                                          std::vector<bool> &out_exists_vec) {
    out_exists_vec.assign(keys.size(), false);

    // First check which keys exist. Non-existent keys get EC_NOENT immediately.
    std::vector<bool> key_exists_vec;
    std::vector<ErrorCode> ec_per_key = Exists(keys, key_exists_vec);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (ec_per_key[i] == EC_OK && !key_exists_vec[i]) {
            ec_per_key[i] = EC_NOENT;
        }
    }

    const std::string pattern = field_prefix + "*";
    const std::string count_hint = "1000";
    struct PendingKey {
        size_t original_index;
        std::string cursor;
    };
    std::vector<PendingKey> pending;
    pending.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (ec_per_key[i] == EC_OK) {
            pending.push_back({i, "0"});
        }
    }
    while (!pending.empty()) {
        std::vector<CmdArgs> hscan_cmds;
        hscan_cmds.reserve(pending.size());
        for (const auto &entry : pending) {
            hscan_cmds.push_back(
                {"HSCAN", keys[entry.original_index], entry.cursor, "MATCH", pattern, "COUNT", count_hint});
        }

        std::vector<ReplyUPtr> replies = CommandPipeline(hscan_cmds);
        if (replies.size() != hscan_cmds.size()) {
            KVCM_REDIS_LOG_ERROR(
                "redis exists field with prefix fail, pipeline hscan_cmds.size[%lu] != replies.size[%lu]",
                hscan_cmds.size(),
                replies.size());
            for (auto &entry : pending) {
                ec_per_key[entry.original_index] = EC_ERROR;
            }
            break;
        }

        std::vector<PendingKey> next_pending;
        for (size_t i = 0; i < pending.size(); ++i) {
            size_t original_idx = pending[i].original_index;
            const ReplyUPtr &hscan_reply = replies[i];
            if (!IsReplyOk(hscan_reply.get()) || !CheckReplyArray(hscan_reply.get()) || hscan_reply->elements != 2) {
                KVCM_REDIS_LOG_ERROR("redis exists field with prefix fail, key[%s] HSCAN fail",
                                     keys[original_idx].c_str());
                ec_per_key[original_idx] = EC_ERROR;
                continue;
            }

            const redisReply *next_cursor_reply = hscan_reply->element[0];
            const redisReply *fields_reply = hscan_reply->element[1];
            std::string next_cursor;
            if (!GetReplyStrOrNil(next_cursor_reply, next_cursor)) {
                KVCM_REDIS_LOG_ERROR("redis exists field with prefix fail, key[%s] get next cursor fail",
                                     keys[original_idx].c_str());
                ec_per_key[original_idx] = EC_ERROR;
                continue;
            }
            if (!CheckReplyArray(fields_reply)) {
                KVCM_REDIS_LOG_ERROR("redis exists field with prefix fail, key[%s] check fields reply fail",
                                     keys[original_idx].c_str());
                ec_per_key[original_idx] = EC_ERROR;
                continue;
            }
            // HSCAN returns [field1, value1, field2, value2, ...].
            // Skip tombstones (empty value) — they are not valid locations.
            bool found_non_empty = false;
            for (size_t j = 0; j + 1 < fields_reply->elements; j += 2) {
                std::string value;
                if (GetReplyStrOrNil(fields_reply->element[j + 1], value) && !value.empty()) {
                    found_non_empty = true;
                    break;
                }
            }
            if (found_non_empty) {
                out_exists_vec[original_idx] = true;
            } else if (next_cursor != "0") {
                next_pending.push_back({original_idx, std::move(next_cursor)});
            }
        }
        pending = std::move(next_pending);
    }
    return ec_per_key;
}

std::vector<ErrorCode>
RedisClient::GetFieldNamesWithPrefix(const std::vector<std::string> &keys,
                                     const std::string &field_prefix,
                                     std::vector<std::vector<std::string>> &out_field_names_vec) {
    out_field_names_vec.resize(keys.size());

    // First check which keys exist. Non-existent keys get EC_NOENT immediately.
    std::vector<bool> key_exists_vec;
    std::vector<ErrorCode> ec_per_key = Exists(keys, key_exists_vec);
    for (size_t i = 0; i < keys.size(); ++i) {
        if (ec_per_key[i] == EC_OK && !key_exists_vec[i]) {
            ec_per_key[i] = EC_NOENT;
        }
    }

    const std::string pattern = field_prefix + "*";
    const std::string count_hint = "1000";
    struct PendingKey {
        size_t original_index;
        std::string cursor;
    };
    std::vector<PendingKey> pending;
    pending.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (ec_per_key[i] == EC_OK) {
            pending.push_back({i, "0"});
        }
    }
    while (!pending.empty()) {
        std::vector<CmdArgs> hscan_cmds;
        hscan_cmds.reserve(pending.size());
        for (const auto &entry : pending) {
            hscan_cmds.push_back(
                {"HSCAN", keys[entry.original_index], entry.cursor, "MATCH", pattern, "COUNT", count_hint});
        }

        std::vector<ReplyUPtr> replies = CommandPipeline(hscan_cmds);
        if (replies.size() != hscan_cmds.size()) {
            KVCM_REDIS_LOG_ERROR(
                "redis list field names with prefix fail, pipeline hscan_cmds.size[%lu] != replies.size[%lu]",
                hscan_cmds.size(),
                replies.size());
            for (auto &entry : pending) {
                ec_per_key[entry.original_index] = EC_ERROR;
            }
            break;
        }

        std::vector<PendingKey> next_pending;
        for (size_t i = 0; i < pending.size(); ++i) {
            size_t original_idx = pending[i].original_index;
            const ReplyUPtr &hscan_reply = replies[i];
            if (!IsReplyOk(hscan_reply.get()) || !CheckReplyArray(hscan_reply.get()) || hscan_reply->elements != 2) {
                KVCM_REDIS_LOG_ERROR("redis list field names with prefix fail, key[%s] HSCAN fail",
                                     keys[original_idx].c_str());
                ec_per_key[original_idx] = EC_ERROR;
                continue;
            }

            const redisReply *next_cursor_reply = hscan_reply->element[0];
            const redisReply *fields_reply = hscan_reply->element[1];
            std::string next_cursor;
            if (!GetReplyStrOrNil(next_cursor_reply, next_cursor)) {
                KVCM_REDIS_LOG_ERROR("redis list field names with prefix fail, key[%s] get next cursor fail",
                                     keys[original_idx].c_str());
                ec_per_key[original_idx] = EC_ERROR;
                continue;
            }
            if (!CheckReplyArray(fields_reply)) {
                KVCM_REDIS_LOG_ERROR("redis list field names with prefix fail, key[%s] check fields reply fail",
                                     keys[original_idx].c_str());
                ec_per_key[original_idx] = EC_ERROR;
                continue;
            }
            // HSCAN returns [field1, value1, field2, value2, ...]; collect only
            // field names (even indices) whose value is non-empty (skip tombstones).
            for (size_t j = 0; j + 1 < fields_reply->elements; j += 2) {
                std::string field_name;
                std::string field_value;
                if (GetReplyStrOrNil(fields_reply->element[j], field_name) && !field_name.empty() &&
                    GetReplyStrOrNil(fields_reply->element[j + 1], field_value) && !field_value.empty()) {
                    out_field_names_vec[original_idx].emplace_back(std::move(field_name));
                }
            }
            if (next_cursor != "0") {
                next_pending.push_back({original_idx, std::move(next_cursor)});
            }
        }
        pending = std::move(next_pending);
    }
    return ec_per_key;
}

static ErrorCode ParseClusterNodeCountField(std::string_view remaining, int32_t &out_node_count) {
    out_node_count = 0;
    constexpr std::string_view prefix = "nodecount:";
    int32_t parsed_count = 0;
    while (!remaining.empty()) {
        const size_t newline = remaining.find('\n');
        std::string_view line = remaining.substr(0, newline);
        if (newline != std::string_view::npos && !line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        if (line.substr(0, prefix.size()) == prefix) {
            int32_t count = 0;
            const char *end = line.data() + line.size();
            const std::from_chars_result result = std::from_chars(line.data() + prefix.size(), end, count);
            if (result.ec != std::errc{} || result.ptr != end || count <= 0 ||
                (parsed_count != 0 && parsed_count != count)) {
                return EC_ERROR;
            }
            parsed_count = count;
        }
        if (newline == std::string_view::npos) {
            break;
        }
        remaining.remove_prefix(newline + 1);
    }
    out_node_count = parsed_count;
    return EC_OK;
}

bool RedisClient::ParseClusterNodeCount(const std::string &info_output, int32_t &out_node_count) {
    return ParseClusterNodeCountField(info_output, out_node_count) == EC_OK && out_node_count > 0;
}

ErrorCode RedisClient::GetClusterNodeCount(int32_t &out_node_count) {
    out_node_count = 0;
    std::vector<ReplyUPtr> replies;
    if (CommandPipeline({{"INFO", "cluster"}}, replies) != EC_OK || replies.size() != 1 || !replies[0] ||
        replies[0]->type != REDIS_REPLY_STRING) {
        return EC_ERROR;
    }
    const redisReply &reply = *replies[0];
    if (!reply.str) {
        return reply.len == 0 ? EC_OK : EC_ERROR;
    }
    return ParseClusterNodeCountField(std::string_view(reply.str, reply.len), out_node_count);
}

ErrorCode RedisClient::IScan(int32_t shard_idx,
                             const std::string &matching_prefix,
                             const std::string &cursor,
                             int64_t limit,
                             std::string &out_next_cursor,
                             std::vector<std::string> &out_keys) {
    return ExecuteScan(
        {"ISCAN", std::to_string(shard_idx), cursor, "MATCH", matching_prefix + "*", "COUNT", std::to_string(limit)},
        out_next_cursor,
        out_keys);
}

ErrorCode RedisClient::Scan(const std::string &matching_prefix,
                            const std::string &cursor,
                            const int64_t limit,
                            std::string &out_next_cursor,
                            std::vector<std::string> &out_keys,
                            int64_t idle_reclaim_timeout_ms) {
    return ExecuteScan({"SCAN", cursor, "MATCH", matching_prefix + "*", "COUNT", std::to_string(limit)},
                       out_next_cursor,
                       out_keys,
                       idle_reclaim_timeout_ms);
}

namespace {

// The cursor travels with the probe, not the pooled connection. Tair cursors
// carry the shard count, the current offset and one run ID per visited shard.
// After the last ISCAN, recheck prior shards in reverse order, one per page.
struct IdleScanCursor {
    int32_t shards = 0;
    std::string offset = "0";
    std::string ids;

    bool Parse(const std::string &cursor) {
        if (cursor == "0") {
            return true;
        }
        if (cursor.empty()) {
            return false;
        }
        if (cursor.front() != '@') {
            const auto split = cursor.find(':');
            if (split == std::string::npos || !split) {
                return false;
            }
            ids = cursor.substr(0, split);
            offset = cursor.substr(split + 1);
        } else {
            const char *end = cursor.data() + cursor.size();
            const auto [p, ec] = std::from_chars(cursor.data() + 1, end, shards);
            if (ec != std::errc{} || p == end || *p != ':' || shards <= 0) {
                return false;
            }
            const auto split = cursor.find(':', p + 1 - cursor.data());
            if (split == std::string::npos) {
                return false;
            }
            offset.assign(p + 1, cursor.data() + split);
            ids = cursor.substr(split + 1);
            if (ids.empty() || ids.back() != ':' || Shard() < 0 || Shard() >= shards) {
                return false;
            }
        }
        return (shards && offset == "check") ||
               (!offset.empty() && offset.find_first_not_of("0123456789") == std::string::npos);
    }

    // At offset zero all saved IDs belong to completed shards. Otherwise
    // the first ID identifies the shard being scanned or checked.
    int32_t Shard() const { return std::count(ids.begin(), ids.end(), ':') - (offset == "0" ? 0 : 1); }

    std::string Next(const std::string &next) {
        if (!shards) {
            return next == "0" ? next : ids + ":" + next;
        }
        if (offset == "check" || (next == "0" && std::count(ids.begin(), ids.end(), ':') == shards)) {
            ids.erase(0, ids.find(':') + 1);
            return ids.empty() ? "0" : "@" + std::to_string(shards) + ":check:" + ids;
        }
        return "@" + std::to_string(shards) + ":" + next + ":" + ids;
    }
};

ErrorCode IdleShardCount(const redisReply &reply, int32_t &count) {
    if (reply.type != REDIS_REPLY_STRING) {
        return EC_IO_ERROR;
    }
    const std::string_view topology(reply.str, reply.len);
    if (ParseClusterNodeCountField(topology, count) != EC_OK) {
        return EC_MISMATCH;
    }
    if (count > 0) {
        return EC_OK;
    }
    if (topology.find("cluster_enabled:1") != std::string_view::npos) {
        return EC_UNIMPLEMENTED;
    }
    return topology.find("cluster_enabled:0") != std::string_view::npos ? EC_OK : EC_MISMATCH;
}

std::string_view IdleRunId(const redisReply &reply) {
    if (reply.type != REDIS_REPLY_STRING) {
        return {};
    }
    const std::string_view info(reply.str, reply.len);
    constexpr std::string_view field = "\nrun_id:";
    const auto start = info.find(field);
    if (start == std::string_view::npos) {
        return {};
    }
    const auto value = info.substr(start + field.size());
    const auto id = value.substr(0, value.find_first_of("\r\n"));
    return id.find_first_of(":@") == std::string_view::npos ? id : std::string_view{};
}

} // namespace

ErrorCode RedisClient::ExecuteScan(CmdArgs cmd,
                                   std::string &out_next_cursor,
                                   std::vector<std::string> &out_keys,
                                   int64_t idle_reclaim_timeout_ms) {
    // The idle scanner reports bounded SCAN failures with the instance ID.
    struct RestoreLogFlag {
        bool &flag;
        bool previous;
        ~RestoreLogFlag() { flag = previous; }
    } restore_log_flag{suppress_scan_logs_, suppress_scan_logs_};
    suppress_scan_logs_ = idle_reclaim_timeout_ms > 0;

    out_next_cursor.clear();
    out_keys.clear();
    IdleScanCursor page;
    std::vector<ReplyUPtr> scan_replies;
    if (idle_reclaim_timeout_ms > 0) {
        if (!page.Parse(cmd[1])) {
            return EC_BADARGS;
        }
        timeval timeout{};
        timeout.tv_sec = idle_reclaim_timeout_ms / 1000;
        timeout.tv_usec = (idle_reclaim_timeout_ms % 1000) * 1000;
        if ((!IsContextOk() && !Connect()) || redisSetTimeout(context_, timeout) != REDIS_OK) {
            Disconnect();
            return EC_IO_ERROR;
        }
        const auto pipeline = [&](const std::vector<CmdArgs> &commands) {
            auto replies = TryExecPipeline(commands);
            // Never let a late reply or the scan timeout escape to the pool.
            if (replies.empty() || redisSetTimeout(context_, timeval{0, 0}) != REDIS_OK) {
                Disconnect();
            }
            return replies;
        };
        // Discover the topology before issuing a SCAN. Never use a proxy's
        // ordinary SCAN, even when it reports just one shard.
        if (cmd[1] == "0") {
            auto info = pipeline({{"INFO", "cluster"}});
            if (info.size() != 1) {
                return EC_IO_ERROR;
            }
            const auto ec = IdleShardCount(*info.front(), page.shards);
            if (ec != EC_OK) {
                return ec;
            }
            if (!IsContextOk() || redisSetTimeout(context_, timeout) != REDIS_OK) {
                Disconnect();
                return EC_IO_ERROR;
            }
        }
        cmd[1] = page.offset;
        const bool verify = page.offset == "check";
        const auto shard = page.shards ? std::to_string(page.Shard()) : "";
        const CmdArgs identity = page.shards ? CmdArgs{"IINFO", shard, "server"} : CmdArgs{"INFO", "server"};
        std::vector<CmdArgs> batch{identity};
        if (!verify) {
            if (page.shards) {
                cmd[0] = "ISCAN";
                cmd.insert(cmd.begin() + 1, shard);
            }
            batch.push_back(std::move(cmd));
            if (page.shards) {
                batch.push_back(identity);
            }
        }
        batch.push_back({"INFO", "cluster"});
        scan_replies = pipeline(batch);
        if (scan_replies.size() != batch.size()) {
            return EC_IO_ERROR;
        }
        int32_t count = 0;
        if (IdleShardCount(*scan_replies.back(), count) != EC_OK || count != page.shards) {
            return EC_MISMATCH;
        }
        scan_replies.pop_back();
        const auto id = IdleRunId(*scan_replies.front());
        if (id.empty() || (page.offset != "0" && id != std::string_view(page.ids).substr(0, page.ids.find(':')))) {
            return EC_MISMATCH;
        }
        if (verify) {
            out_next_cursor = page.Next("0");
            return EC_OK;
        }
        if (page.shards) {
            if (id != IdleRunId(*scan_replies.back())) {
                return EC_MISMATCH;
            }
            scan_replies.pop_back();
            if (page.offset == "0") {
                const auto token = std::string(id) + ":";
                if (page.ids.find(token) == 0 || page.ids.find(":" + token) != std::string::npos) {
                    return EC_MISMATCH; // Two shard indexes resolved to the same server.
                }
                page.ids.insert(0, token);
            }
        } else {
            page.ids = id;
        }
    } else if (CommandPipeline({cmd}, scan_replies) != EC_OK || scan_replies.size() != 1) {
        return EC_ERROR;
    }
    const ReplyUPtr &scan_reply = scan_replies.back();
    if (!IsReplyOk(scan_reply.get()) || !CheckReplyArray(scan_reply.get())) {
        KVCM_REDIS_LOG_ERROR("redis scan fail");
        return EC_ERROR;
    }
    if ((scan_reply->elements) != 2) { // [next_cursor, [keys...]]
        KVCM_REDIS_LOG_ERROR("redis scan fail, scan reply elements[%lu] is not 2", scan_reply->elements);
        return EC_ERROR;
    }

    const redisReply *next_cursor_reply = scan_reply->element[0];
    const redisReply *keys_reply = scan_reply->element[1];
    if (!IsReplyOk(next_cursor_reply) || !GetReplyStrOrNil(next_cursor_reply, out_next_cursor) ||
        out_next_cursor.empty()) {
        KVCM_REDIS_LOG_ERROR("redis scan fail, get next cursor fail");
        out_next_cursor.clear();
        return EC_ERROR;
    }
    if (!IsReplyOk(keys_reply) || !CheckReplyArray(keys_reply)) {
        KVCM_REDIS_LOG_ERROR("redis scan fail, check keys reply fail");
        out_next_cursor.clear();
        return EC_ERROR;
    }
    for (size_t i = 0; i < keys_reply->elements; ++i) {
        const redisReply *key_reply = keys_reply->element[i];
        std::string key;
        if (!IsReplyOk(key_reply) || !GetReplyStrOrNil(key_reply, key) || key.empty()) {
            KVCM_REDIS_LOG_ERROR("redis scan fail, get key from reply fail");
            out_next_cursor.clear();
            out_keys.clear();
            return EC_ERROR;
        }
        out_keys.emplace_back(std::move(key));
    }
    if (idle_reclaim_timeout_ms > 0) {
        if (out_next_cursor.find_first_not_of("0123456789") != std::string::npos) {
            out_next_cursor.clear();
            return EC_ERROR;
        }
        out_next_cursor = page.Next(out_next_cursor);
    }
    return EC_OK;
}

ErrorCode
RedisClient::Rand(const std::string &matching_prefix, const int64_t count, std::vector<std::string> &out_keys) {
    out_keys.clear();
    if (count <= 0) {
        return EC_OK;
    }

    const size_t target_count = static_cast<size_t>(count);
    const size_t early_return_threshold =
        (randomkey_early_return_pct_ > 0 && randomkey_early_return_pct_ < 100)
            ? static_cast<size_t>((static_cast<unsigned __int128>(target_count) *
                                       static_cast<unsigned __int128>(randomkey_early_return_pct_) +
                                   99) /
                                  100)
            : target_count;

    std::vector<CmdArgs> randomkey_cmds(randomkey_batch_num_, CmdArgs{"RANDOMKEY"});
    std::unordered_set<std::string> seen;
    seen.reserve(std::min<size_t>(target_count, static_cast<size_t>(randomkey_batch_num_)));
    size_t consecutive_misses = 0;
    while (out_keys.size() < target_count && consecutive_misses < 3) {
        std::vector<ReplyUPtr> randomkey_replies = CommandPipeline(randomkey_cmds);
        if (randomkey_cmds.size() != randomkey_replies.size()) {
            KVCM_REDIS_LOG_ERROR("redis rand fail, pipeline randomkey_cmds.size[%lu] != randomkey_replies.size[%lu]",
                                 randomkey_cmds.size(),
                                 randomkey_replies.size());
            out_keys.clear();
            return EC_ERROR;
        }
        bool found = false;
        for (size_t i = 0; i < randomkey_replies.size(); ++i) {
            const ReplyUPtr &randomkey_reply = randomkey_replies[i];
            std::string key;
            if (!IsReplyOk(randomkey_reply.get()) || !GetReplyStrOrNil(randomkey_reply.get(), key)) {
                KVCM_REDIS_LOG_ERROR("redis rand fail, get rand key from reply fail");
                out_keys.clear();
                return EC_ERROR;
            }
            if (key.size() >= matching_prefix.size() && key.compare(0, matching_prefix.size(), matching_prefix) == 0) {
                if (seen.insert(key).second) {
                    out_keys.emplace_back(std::move(key));
                    found = true;
                    if (out_keys.size() >= target_count) {
                        break;
                    }
                }
            }
        }
        if (found) {
            consecutive_misses = 0;
            if (out_keys.size() >= early_return_threshold) {
                break;
            }
        } else {
            ++consecutive_misses;
        }
    }
    return EC_OK;
}

#undef KVCM_REDIS_LOG_INFO
#undef KVCM_REDIS_LOG_WARN
#undef KVCM_REDIS_LOG_ERROR

} // namespace kv_cache_manager
