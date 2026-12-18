#pragma once

#include "src/master/meta/types.h"

namespace kv_cache_manager {

// Applies only to the per-instance statistics hash. Block operations and
// unfenced backends retain their existing commands.
struct RedisMetadataFence {
    std::string registration;
    std::string epoch;

    std::vector<std::string> Command(const std::string &key, const std::string &op, const FieldMap &fields = {}) const {
        static const std::string script = R"(
            local key, op, generation, epoch = KEYS[1], ARGV[1], ARGV[2], ARGV[3]
            local old = redis.call('HGET', key, 'registration_id')
            local term = redis.call('HGET', key, 'registration_epoch')
            if op == 'bind' or op == 'resume' then
                if op == 'resume' and redis.call('EXISTS', key) == 0 then return 1 end
                if (old and old ~= generation) or
                   (term and (#term > #epoch or (#term == #epoch and term > epoch))) then
                    return redis.error_reply('stale metadata owner')
                end
                if redis.call('EXISTS', key) == 0 then redis.call('HSET', key, '__key_count__', '0') end
                return redis.call('HSET', key, 'registration_id', generation, 'registration_epoch', epoch)
            end
            if op == 'delete' and redis.call('EXISTS', key) == 0 then return 1 end
            if old ~= generation or term ~= epoch then
                -- An async statistics save may outlive its owner. Discard it
                -- without poisoning the queue or recreating a retired hash.
                if op == 'put' then return 0 end
                return redis.error_reply('stale metadata owner')
            end
            if op == 'delete' then return redis.call('DEL', key) end
            if op == 'put' and #ARGV == 3 then return 0 end
            return redis.call('HSET', key, unpack(ARGV, 4))
        )";
        std::vector<std::string> cmd{"EVAL", script, "1", key, op, registration, epoch};
        for (const auto &[field, value] : fields) {
            cmd.insert(cmd.end(), {field, value});
        }
        return cmd;
    }
};

} // namespace kv_cache_manager
