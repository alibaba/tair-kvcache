#include "kv_cache_manager/routing/routing_table.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <random>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>
#include <stdexcept>

#include "kv_cache_manager/common/hash/hash.h"

namespace kv_cache_manager {

std::optional<BucketId> HashBucketPolicy::GetBucket(std::string_view key, uint32_t bucket_count) const {
    if (key.empty() || bucket_count == 0) {
        return std::nullopt;
    }
    return Hash64(key.data(), key.size(), 0) % bucket_count;
}

RoutingTable::RoutingTable(std::shared_ptr<const BucketPolicy> policy) : policy_(std::move(policy)) {
    if (!policy_) {
        throw std::invalid_argument("missing bucket policy");
    }
}

bool RoutingTable::Report(ReplicaReport report, Clock::time_point now) {
    if (report.process_id.empty() || report.endpoint.empty() || !report.sequence ||
        report.partition >= report.partition_count) {
        return false;
    }
    std::unique_lock lock(mutex_);
    if (!columns_) {
        columns_ = report.partition_count;
    }
    // A process only has one latest report, even if it changes its claimed partition.
    for (auto &part : replicas_) {
        const auto it = part.second.find(report.process_id);
        if (it != part.second.end()) {
            if (it->second.report.sequence >= report.sequence) {
                return false;
            }
            part.second.erase(it);
            break;
        }
    }
    const auto id = report.process_id;
    auto &entries = replicas_[report.partition];
    entries.emplace(id, Entry{std::move(report), now});
    if (entries.at(id).report.partition_count != columns_) {
        last_conflicting_report_ = std::max(now, last_conflicting_report_.value_or(now));
    } else if (last_conflicting_report_) {
        last_conflicting_report_.reset();
        for (const auto &[part, members] : replicas_) {
            for (const auto &[process, entry] : members) {
                if (entry.report.partition_count != columns_ &&
                    (!last_conflicting_report_ || entry.received > *last_conflicting_report_)) {
                    last_conflicting_report_ = entry.received;
                }
            }
        }
    }
    return true;
}

std::vector<Route> RoutingTable::Resolve(const RouteKey &key, Clock::time_point now, Clock::duration lease) const {
    std::shared_lock lock(mutex_);
    std::vector<Route> routes;
    if (!columns_ || (last_conflicting_report_ && now - *last_conflicting_report_ < lease &&
                      (key.placement == Placement::Hash || key.placement == Placement::All))) {
        return routes;
    }
    if (key.placement == Placement::Hash || key.placement == Placement::RoleZero) {
        PartitionId partition = 0;
        if (key.placement == Placement::Hash) {
            auto bucket = policy_->GetBucket(key.key, columns_);
            if (!bucket || *bucket >= columns_) {
                return {};
            }
            partition = *bucket;
        }
        if (auto route = Leader(partition, now, lease)) {
            routes.push_back(std::move(*route));
        }
        return routes;
    }
    for (const auto &partition : replicas_) {
        if (partition.first >= columns_) {
            continue;
        }
        auto route = Leader(partition.first, now, lease);
        if (route) {
            routes.push_back(std::move(*route));
        } else if (key.placement == Placement::All) {
            return {}; // A missing member cannot turn a broadcast into a successful partial write.
        }
    }
    if (key.placement == Placement::All && routes.size() != columns_) {
        return {};
    }
    if (key.placement == Placement::RandomReady && !routes.empty()) {
        thread_local std::mt19937 random(std::random_device{}());
        return {routes[std::uniform_int_distribution<size_t>(0, routes.size() - 1)(random)]};
    }
    std::sort(routes.begin(), routes.end(), [](const Route &a, const Route &b) { return a.partition < b.partition; });
    return routes;
}

std::optional<Route> RoutingTable::Leader(PartitionId partition, Clock::time_point now, Clock::duration lease) const {
    const auto part = replicas_.find(partition);
    if (part == replicas_.end()) {
        return std::nullopt;
    }
    const Entry *leader = nullptr;
    for (const auto &item : part->second) {
        const auto &entry = item.second;
        if (entry.report.partition_count == columns_ && entry.report.serving_leader && now - entry.received < lease) {
            if (leader) {
                return std::nullopt; // conflicting live claims: wait for demotion or expiry
            }
            leader = &entry;
        }
    }
    if (!leader) {
        return std::nullopt;
    }
    return Route{kRouteProtocolVersion, partition, leader->report.endpoint};
}

bool RoutingTable::HasCountConflict(Clock::time_point now, Clock::duration lease) const {
    std::shared_lock lock(mutex_);
    return last_conflicting_report_ && now - *last_conflicting_report_ < lease;
}

std::string RoutingTable::Snapshot(Clock::time_point now, Clock::duration lease) const {
    uint32_t columns;
    bool count_conflict;
    std::map<PartitionId, std::map<std::string, ReplicaReport>> live;
    {
        std::shared_lock lock(mutex_);
        columns = columns_;
        count_conflict = last_conflicting_report_ && now - *last_conflicting_report_ < lease;
        for (const auto &[part, members] : replicas_) {
            for (const auto &[id, entry] : members) {
                if (now - entry.received < lease) {
                    live[part].emplace(id, entry.report);
                }
            }
        }
    }
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> out(buffer);
    out.StartObject();
    out.Key("partition_count");
    if (columns) {
        out.Uint(columns);
    } else {
        out.Null();
    }
    out.Key("count_conflict");
    out.Bool(count_conflict);
    out.Key("partitions");
    out.StartArray();
    for (const auto &[part, members] : live) {
        out.StartObject();
        out.Key("part_id");
        out.Uint(part);
        out.Key("replicas");
        out.StartArray();
        size_t leaders = 0;
        const ReplicaReport *leader = nullptr;
        for (const auto &[id, report] : members) {
            out.StartObject();
            out.Key("process_id");
            out.String(id.c_str());
            out.Key("endpoint");
            out.String(report.endpoint.c_str());
            out.Key("partition_count");
            out.Uint(report.partition_count);
            out.Key("serving_leader");
            out.Bool(report.serving_leader);
            out.EndObject();
            if (report.serving_leader && report.partition_count == columns) {
                ++leaders;
                leader = &report;
            }
        }
        out.EndArray();
        out.Key("state");
        out.String(leaders == 0 ? "no_leader" : (leaders == 1 ? "ready" : "conflicting_leaders"));
        out.Key("leader");
        if (leaders == 1) {
            out.String(leader->endpoint.c_str());
        } else {
            out.Null();
        }
        out.EndObject();
    }
    out.EndArray();
    // Ranges also describe completely missing columns without allocating N entries.
    out.Key("unreported_ranges");
    out.StartArray();
    uint32_t next = 0;
    auto range = [&](uint32_t begin, uint32_t end) {
        out.StartObject();
        out.Key("first");
        out.Uint(begin);
        out.Key("last");
        out.Uint(end);
        out.Key("state");
        out.String("no_leader");
        out.EndObject();
    };
    for (const auto &[part, members] : live) {
        if (part >= columns) {
            break;
        }
        if (part > next) {
            range(next, part - 1);
        }
        next = part + 1;
    }
    if (next < columns) {
        range(next, columns - 1);
    }
    out.EndArray();
    out.EndObject();
    return {buffer.GetString(), buffer.GetSize()};
}

void RoutingTable::Expire(Clock::time_point now, Clock::duration lease) {
    std::unique_lock lock(mutex_);
    for (auto &partition : replicas_) {
        auto &entries = partition.second;
        for (auto it = entries.begin(); it != entries.end();) {
            if (now - it->second.received >= lease) {
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
    }
}
} // namespace kv_cache_manager
