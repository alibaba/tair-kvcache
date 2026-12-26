#include "src/master/common/distribution_profile.h"

#include <algorithm>
#include <cctype>

namespace kv_cache_manager::distribution {

namespace {

constexpr std::string_view kLegacyDotPrefix = "kvcm.";
constexpr std::string_view kLegacyLowerUnderscorePrefix = "kvcm_";
constexpr std::string_view kLegacyUpperUnderscorePrefix = "KVCM_";
constexpr std::string_view kOptimizerPrefix = "kvcm_optimizer";

std::string ToUpper(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (char ch : input) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string ToFlatUnderscore(std::string_view dotted, bool uppercase) {
    std::string out;
    out.reserve(dotted.size());
    for (char ch : dotted) {
        if (ch == '.') {
            out.push_back('_');
        } else if (uppercase) {
            out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

// Encodes dot-separated snake_case path using ES-style shell escaping:
// '_' -> "__", '.' -> '_', letters uppercased.
std::string ToEscapedUpperEnv(std::string_view dotted) {
    std::string out;
    out.reserve(dotted.size() + 8);
    for (char ch : dotted) {
        if (ch == '_') {
            out.append("__");
        } else if (ch == '.') {
            out.push_back('_');
        } else {
            out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
        }
    }
    return out;
}

void AppendUnique(std::vector<std::string> &out, std::string candidate) {
    if (candidate.empty()) {
        return;
    }
    if (std::find(out.begin(), out.end(), candidate) == out.end()) {
        out.push_back(std::move(candidate));
    }
}

bool HasPrefix(std::string_view text, std::string_view prefix) {
    return text.size() > prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

} // namespace

const Profile &CommonProfile() {
    static const Profile kCommon = {
        std::string_view(kProductName),
        std::string_view(kShortName),
        std::string_view(kConfigPrefix),
        std::string_view(kEnvPrefix),
        std::string_view(kDefaultMetricsPrefix),
        kCommonConfigPrefixes,
        kCommonConfigPrefixCount,
        kUseDefaultBanner,
        std::string_view(kBanner),
    };
    return kCommon;
}

const Profile &MasterProfile() {
    static const Profile kMaster = {
        std::string_view(kProductName),
        std::string_view(kShortName),
        std::string_view(master::kDisplayConfigPrefix),
        std::string_view(master::kEnvPrefix),
        std::string_view(master::kDefaultMetricsPrefix),
        master::kConfigPrefixes,
        master::kConfigPrefixCount,
        master::kUseDefaultBanner,
        std::string_view(master::kBanner),
    };
    return kMaster;
}

const Profile &ServerProfile() {
    static const Profile kServer = {
        std::string_view(kProductName),
        std::string_view(kShortName),
        std::string_view(server::kDisplayConfigPrefix),
        std::string_view(server::kEnvPrefix),
        std::string_view(server::kDefaultMetricsPrefix),
        server::kConfigPrefixes,
        server::kConfigPrefixCount,
        server::kUseDefaultBanner,
        std::string_view(server::kBanner),
    };
    return kServer;
}

const Profile &ClientProfile() {
    static const Profile kClient = {
        std::string_view(kProductName),
        std::string_view(kShortName),
        std::string_view(client::kDisplayConfigPrefix),
        std::string_view(client::kEnvPrefix),
        std::string_view(client::kDefaultMetricsPrefix),
        client::kConfigPrefixes,
        client::kConfigPrefixCount,
        client::kUseDefaultBanner,
        std::string_view(client::kBanner),
    };
    return kClient;
}

StrippedConfigKey StripConfigPrefix(std::string_view raw_key, const Profile &profile) {
    StrippedConfigKey best = {raw_key, profile.config_prefix_count, false};
    std::size_t best_prefix_len = 0;
    for (std::size_t i = 0; i < profile.config_prefix_count; ++i) {
        const std::string_view prefix = profile.config_prefixes[i];
        if (raw_key.size() > prefix.size() + 1 && raw_key.compare(0, prefix.size(), prefix) == 0 &&
            raw_key[prefix.size()] == '.') {
            const std::string_view suffix = raw_key.substr(prefix.size() + 1);
            if (suffix.front() == '.' || suffix.back() == '.') {
                continue;
            }
            if (!best.matched || prefix.size() > best_prefix_len) {
                best = {suffix, i, true};
                best_prefix_len = prefix.size();
            }
        }
    }
    return best;
}

std::string FormatDisplayConfigKey(std::string_view relative_key, const Profile &profile) {
    std::string out;
    out.reserve(profile.display_config_prefix.size() + 1 + relative_key.size());
    out.append(profile.display_config_prefix);
    out.push_back('.');
    out.append(relative_key);
    return out;
}

std::vector<std::string> BuildConfigEnvCandidates(std::string_view relative_key, const Profile &profile) {
    if (relative_key.empty()) {
        return {};
    }
    const std::string rest_es = ToEscapedUpperEnv(relative_key);
    const std::string rest_flat_upper = ToFlatUnderscore(relative_key, true);
    const std::string rest_flat_lower = ToFlatUnderscore(relative_key, false);

    std::vector<std::string> candidates;
    for (std::size_t i = 0; i < profile.config_prefix_count; ++i) {
        const std::string_view prefix = profile.config_prefixes[i];
        std::string dotted;
        dotted.reserve(prefix.size() + 1 + relative_key.size());
        dotted.append(prefix);
        dotted.push_back('.');
        dotted.append(relative_key);
        AppendUnique(candidates, std::move(dotted));

        const std::string prefix_es = ToEscapedUpperEnv(prefix);
        AppendUnique(candidates, prefix_es + "_" + rest_es);

        const std::string prefix_flat_upper = ToFlatUnderscore(prefix, true);
        AppendUnique(candidates, prefix_flat_upper + "_" + rest_flat_upper);

        const std::string prefix_flat_lower = ToFlatUnderscore(prefix, false);
        AppendUnique(candidates, prefix_flat_lower + "_" + rest_flat_lower);

        if (i == 0 && !profile.env_prefix.empty()) {
            const std::string env_prefix(profile.env_prefix);
            AppendUnique(candidates, env_prefix + "_" + rest_es);
            AppendUnique(candidates, env_prefix + "_" + rest_flat_upper);
        }
    }
    if (profile.config_prefix_count == 0 && !profile.env_prefix.empty()) {
        const std::string env_prefix(profile.env_prefix);
        AppendUnique(candidates, env_prefix + "_" + rest_es);
        AppendUnique(candidates, env_prefix + "_" + rest_flat_upper);
    }
    return candidates;
}

std::vector<std::string> BuildEnvLookupCandidates(std::string_view key, const Profile &profile) {
    if (key.empty()) {
        return {};
    }

    if (HasPrefix(key, kLegacyDotPrefix)) {
        return BuildConfigEnvCandidates(key.substr(kLegacyDotPrefix.size()), profile);
    }

    if (HasPrefix(key, kLegacyUpperUnderscorePrefix)) {
        if (profile.env_prefix.empty()) {
            return {std::string(key)};
        }
        const std::string_view rest = key.substr(kLegacyUpperUnderscorePrefix.size());
        std::string candidate;
        candidate.reserve(profile.env_prefix.size() + 1 + rest.size());
        candidate.append(profile.env_prefix);
        candidate.push_back('_');
        candidate.append(rest);
        return {std::move(candidate)};
    }

    if (HasPrefix(key, kLegacyLowerUnderscorePrefix) && key.find('.') == std::string_view::npos &&
        !HasPrefix(key, kOptimizerPrefix)) {
        const std::string_view rest = key.substr(kLegacyLowerUnderscorePrefix.size());
        const std::string rest_upper = ToUpper(rest);
        std::vector<std::string> candidates;
        for (std::size_t i = 0; i < profile.config_prefix_count; ++i) {
            const std::string_view prefix = profile.config_prefixes[i];
            AppendUnique(candidates, ToFlatUnderscore(prefix, true) + "_" + rest_upper);
            AppendUnique(candidates, ToFlatUnderscore(prefix, false) + "_" + std::string(rest));
            if (i == 0 && !profile.env_prefix.empty()) {
                AppendUnique(candidates, std::string(profile.env_prefix) + "_" + rest_upper);
            }
        }
        if (candidates.empty() && !profile.env_prefix.empty()) {
            AppendUnique(candidates, std::string(profile.env_prefix) + "_" + rest_upper);
        }
        return candidates;
    }

    return {std::string(key)};
}

} // namespace kv_cache_manager::distribution
