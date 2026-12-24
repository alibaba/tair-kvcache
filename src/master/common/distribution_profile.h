#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "src/master/common/distribution_profile_generated.h"

namespace kv_cache_manager::distribution {

struct Profile {
    std::string_view product_name;
    std::string_view short_name;
    std::string_view display_config_prefix;
    std::string_view env_prefix;
    std::string_view default_metrics_prefix;
    const std::string_view *config_prefixes;
    std::size_t config_prefix_count;
    bool use_default_banner;
    std::string_view banner;
};

// Product-wide shared profile (used by shared common facilities such as logger).
const Profile &CommonProfile();

// Per-component profiles derived from components.{master,server,client}.
const Profile &MasterProfile();
const Profile &ServerProfile();
const Profile &ClientProfile();

struct StrippedConfigKey {
    // Prefix-free relative key when matched == true, otherwise raw_key.
    std::string_view key;
    // Index in profile.config_prefixes (lower value means higher precedence).
    std::size_t precedence = 0;
    bool matched = false;
};

// Strips the longest matching prefix from profile.config_prefixes ("<prefix>.<rest>" -> "<rest>"),
// recording its declaration index in precedence. Returns raw_key unchanged with matched == false
// when no configured prefix matches.
StrippedConfigKey StripConfigPrefix(std::string_view raw_key, const Profile &profile = MasterProfile());

// Formats "<display_config_prefix>.<relative_key>".
std::string FormatDisplayConfigKey(std::string_view relative_key, const Profile &profile = MasterProfile());

// Derives environment variable names in descending priority order for a
// prefix-free config key (e.g. "service.rpc_port") using profile.config_prefixes
// and profile.env_prefix.
std::vector<std::string> BuildConfigEnvCandidates(std::string_view relative_key,
                                                  const Profile &profile = MasterProfile());

// Derives environment variable names in descending priority order for an
// EnvUtil lookup key ("kvcm.a.b", "kvcm_a_b", "KVCM_FOO", or an arbitrary key).
// Keys that do not use the kvcm/KVCM namespace pass through unchanged.
std::vector<std::string> BuildEnvLookupCandidates(std::string_view key, const Profile &profile = MasterProfile());

} // namespace kv_cache_manager::distribution
