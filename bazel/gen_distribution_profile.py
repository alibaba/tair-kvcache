#!/usr/bin/env python3
"""Generate C++ branding constants from a distribution profile JSON."""

import argparse
import json
import pathlib
import re
import sys

COMPONENT_NAMES = ("master", "server", "client")

ALLOWED_TOP_KEYS = frozenset(
    {
        "product_name",
        "short_name",
        "config_prefix",
        "env_prefix",
        "default_metrics_prefix",
        "banner",
        "components",
    }
)

ALLOWED_COMPONENT_KEYS = frozenset(
    {
        "config_prefixes",
        "display_config_prefix",
        "env_prefix",
        "default_metrics_prefix",
        "banner",
    }
)

SHORT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,14}$")
CONFIG_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
ENV_PREFIX_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
METRICS_PREFIX_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
OS_THREAD_NAME_MAX_LEN = 15


def fail(message):
    sys.stderr.write(f"Invalid distribution profile: {message}\n")
    raise SystemExit(1)


def validate_non_empty_ascii(field, value, max_len=64):
    if not isinstance(value, str) or not value or len(value) > max_len:
        fail(f"'{field}' must be a non-empty string (max {max_len} chars)")
    if not all(32 <= ord(ch) < 127 for ch in value):
        fail(f"'{field}' must contain printable ASCII characters only")
    return value


def validate_pattern(field, value, pattern, desc):
    if not isinstance(value, str) or not pattern.match(value):
        fail(f"'{field}' must match {desc}: got {value!r}")
    return value


def parse_banner(field, container, inherited=None):
    if "banner" not in container:
        if inherited is not None:
            return inherited
        return (True, "")
    if container["banner"] is None:
        return (True, "")
    if not isinstance(container["banner"], str):
        fail(f"'{field}' must be a string or null")
    return (False, container["banner"])


def load_component(role, raw_comp, top):
    prefix_label = f"components.{role}"
    if not isinstance(raw_comp, dict):
        fail(f"'{prefix_label}' must be a JSON object")

    unknown = sorted(set(raw_comp.keys()) - ALLOWED_COMPONENT_KEYS)
    if unknown:
        fail(
            f"unknown field(s) in '{prefix_label}': {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(ALLOWED_COMPONENT_KEYS))}"
        )

    default_prefixes = [top["config_prefix"]] if role == "master" else [f"{top['config_prefix']}.{role}"]
    has_explicit_prefixes = "config_prefixes" in raw_comp
    raw_prefixes = raw_comp.get("config_prefixes", default_prefixes)
    if not isinstance(raw_prefixes, list) or not raw_prefixes:
        fail(f"'{prefix_label}.config_prefixes' must be a non-empty JSON array of strings")

    config_prefixes = []
    seen = set()
    for item in raw_prefixes:
        prefix = validate_pattern(
            f"{prefix_label}.config_prefixes[]",
            item,
            CONFIG_PREFIX_RE,
            "dot-separated lowercase snake_case identifiers without trailing dot",
        )
        if prefix in seen:
            fail(f"duplicate entry in '{prefix_label}.config_prefixes': {prefix!r}")
        seen.add(prefix)
        config_prefixes.append(prefix)

    display_config_prefix = validate_pattern(
        f"{prefix_label}.display_config_prefix",
        raw_comp.get("display_config_prefix", config_prefixes[0]),
        CONFIG_PREFIX_RE,
        "dot-separated lowercase snake_case identifiers",
    )
    if display_config_prefix not in seen:
        fail(
            f"'{prefix_label}.display_config_prefix' ({display_config_prefix!r}) "
            f"must be one of '{prefix_label}.config_prefixes' ({config_prefixes!r})"
        )

    if "env_prefix" in raw_comp:
        default_env = raw_comp["env_prefix"]
    elif has_explicit_prefixes or role != "master":
        default_env = config_prefixes[0].replace(".", "_").upper()
    else:
        default_env = top["env_prefix"]

    env_prefix = validate_pattern(
        f"{prefix_label}.env_prefix",
        default_env,
        ENV_PREFIX_RE,
        "^[A-Z][A-Z0-9_]*$",
    )
    default_metrics_prefix = validate_pattern(
        f"{prefix_label}.default_metrics_prefix",
        raw_comp.get("default_metrics_prefix", top["default_metrics_prefix"]),
        METRICS_PREFIX_RE,
        "^[a-zA-Z_][a-zA-Z0-9_]*$",
    )
    use_default_banner, banner = parse_banner(
        f"{prefix_label}.banner",
        raw_comp,
        inherited=(top["use_default_banner"], top["banner"]),
    )

    return {
        "config_prefixes": config_prefixes,
        "display_config_prefix": display_config_prefix,
        "env_prefix": env_prefix,
        "default_metrics_prefix": default_metrics_prefix,
        "use_default_banner": use_default_banner,
        "banner": banner,
    }


def load_profile(path):
    try:
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"failed to parse JSON {path}: {exc}")

    if not isinstance(raw, dict):
        fail("top-level value must be a JSON object")

    unknown = sorted(set(raw.keys()) - ALLOWED_TOP_KEYS)
    if unknown:
        fail(f"unknown field(s): {', '.join(unknown)}; allowed: {', '.join(sorted(ALLOWED_TOP_KEYS))}")

    product_name = validate_non_empty_ascii("product_name", raw.get("product_name", "KVCM"))
    short_name = validate_pattern(
        "short_name",
        raw.get("short_name", product_name.lower()),
        SHORT_NAME_RE,
        "^[a-z][a-z0-9_]{0,14}$",
    )
    config_prefix = validate_pattern(
        "config_prefix",
        raw.get("config_prefix", short_name),
        CONFIG_PREFIX_RE,
        "dot-separated lowercase snake_case identifiers without trailing dot",
    )
    env_prefix = validate_pattern(
        "env_prefix",
        raw.get("env_prefix", short_name.upper()),
        ENV_PREFIX_RE,
        "^[A-Z][A-Z0-9_]*$",
    )
    default_metrics_prefix = validate_pattern(
        "default_metrics_prefix",
        raw.get("default_metrics_prefix", short_name),
        METRICS_PREFIX_RE,
        "^[a-zA-Z_][a-zA-Z0-9_]*$",
    )
    use_default_banner, banner = parse_banner("banner", raw)

    top = {
        "product_name": product_name,
        "short_name": short_name,
        "config_prefix": config_prefix,
        "env_prefix": env_prefix,
        "default_metrics_prefix": default_metrics_prefix,
        "use_default_banner": use_default_banner,
        "banner": banner,
    }

    raw_components = raw.get("components", {})
    if not isinstance(raw_components, dict):
        fail("'components' must be a JSON object")
    unknown_components = sorted(set(raw_components.keys()) - set(COMPONENT_NAMES))
    if unknown_components:
        fail(f"unknown component(s): {', '.join(unknown_components)}; allowed: {', '.join(COMPONENT_NAMES)}")

    components = {}
    for role in COMPONENT_NAMES:
        components[role] = load_component(role, raw_components.get(role, {}), top)

    top["components"] = components
    return top


def cpp_escape(text):
    out = []
    for ch in text:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 32 <= code < 127:
            out.append(ch)
        else:
            for byte in ch.encode("utf-8"):
                # Fixed 3-digit octal escapes never consume following hex or digit characters.
                out.append(f"\\{byte:03o}")
    return '"' + "".join(out) + '"'


def os_thread_name(short_name, suffix):
    return f"{short_name}_{suffix}"[:OS_THREAD_NAME_MAX_LEN]


def render_component_cpp(role, comp):
    prefixes = comp["config_prefixes"]
    lines = [
        f"namespace {role} {{",
        "",
        f"inline constexpr const char *kDisplayConfigPrefix = {cpp_escape(comp['display_config_prefix'])};",
        f"inline constexpr const char *kEnvPrefix = {cpp_escape(comp['env_prefix'])};",
        f"inline constexpr const char *kDefaultMetricsPrefix = {cpp_escape(comp['default_metrics_prefix'])};",
        f"inline constexpr bool kUseDefaultBanner = {'true' if comp['use_default_banner'] else 'false'};",
        f"inline constexpr const char *kBanner = {cpp_escape(comp['banner'])};",
        "",
        f"inline constexpr std::array<std::string_view, {len(prefixes)}> kConfigPrefixesStorage = {{",
    ]
    for prefix in prefixes:
        lines.append(f"    std::string_view({cpp_escape(prefix)}),")
    lines.extend(
        [
            "};",
            "inline constexpr std::size_t kConfigPrefixCount = kConfigPrefixesStorage.size();",
            "inline constexpr const std::string_view *kConfigPrefixes = kConfigPrefixesStorage.data();",
            "",
            f"}} // namespace {role}",
            "",
        ]
    )
    return lines


def render_cpp(profile):
    short_name = profile["short_name"]
    lines = [
        "// Auto-generated by bazel/gen_distribution_profile.py. Do not edit.",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <string_view>",
        "",
        "namespace kv_cache_manager::distribution {",
        "",
        f"inline constexpr const char *kProductName = {cpp_escape(profile['product_name'])};",
        f"inline constexpr const char *kShortName = {cpp_escape(short_name)};",
        f"inline constexpr const char *kConfigPrefix = {cpp_escape(profile['config_prefix'])};",
        f"inline constexpr const char *kEnvPrefix = {cpp_escape(profile['env_prefix'])};",
        f"inline constexpr const char *kDefaultMetricsPrefix = {cpp_escape(profile['default_metrics_prefix'])};",
        f"inline constexpr bool kUseDefaultBanner = {'true' if profile['use_default_banner'] else 'false'};",
        f"inline constexpr const char *kBanner = {cpp_escape(profile['banner'])};",
        "",
        f"inline constexpr const char *kThreadNameMetaCq = {cpp_escape(os_thread_name(short_name, 'meta_cq'))};",
        f"inline constexpr const char *kThreadNameParallel = {cpp_escape(os_thread_name(short_name, 'parallel'))};",
        f"inline constexpr const char *kThreadNameConsumer = {cpp_escape(os_thread_name(short_name, 'consumer'))};",
        "inline constexpr const char *kThreadNameReplicationSnapshot = "
        f"{cpp_escape(f'{short_name}_replication_snapshot')};",
        "",
        "inline constexpr std::array<std::string_view, 1> kCommonConfigPrefixesStorage = {",
        f"    std::string_view({cpp_escape(profile['config_prefix'])}),",
        "};",
        "inline constexpr std::size_t kCommonConfigPrefixCount = kCommonConfigPrefixesStorage.size();",
        "inline constexpr const std::string_view *kCommonConfigPrefixes = kCommonConfigPrefixesStorage.data();",
        "",
    ]

    for role in COMPONENT_NAMES:
        lines.extend(render_component_cpp(role, profile["components"][role]))

    lines.extend(
        [
            "} // namespace kv_cache_manager::distribution",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to distribution profile JSON file")
    parser.add_argument("--output", required=True, help="Output C++ header path")
    args = parser.parse_args()

    profile = load_profile(args.input)
    rendered = render_cpp(profile)

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
