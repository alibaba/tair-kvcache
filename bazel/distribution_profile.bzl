"""Reusable Bazel macro for compile-time distribution profile injection.

Downstream workspaces can override all build-time branding and namespace
settings with a single JSON data file and one Bazel flag:

    build --@kv_cache_manager//bazel:distribution_profile=//config:distribution_profile.json
"""

_GENERATOR = Label("//bazel:gen_distribution_profile.py")
_DEFAULT_PROFILE = Label("//bazel:distribution_profile")

def distribution_profile_cc(
        name,
        profile = _DEFAULT_PROFILE,
        header_name = "distribution_profile_generated.h",
        **kwargs):
    """Generate a header-only cc_library exposing constexpr distribution constants."""
    gen_name = name + "_gen"
    native.genrule(
        name = gen_name,
        srcs = [profile, _GENERATOR],
        outs = [header_name],
        cmd = "python3 $(location %s) --input=$(location %s) --output=$(OUTS)" % (
            _GENERATOR,
            profile,
        ),
    )
    native.cc_library(
        name = name,
        hdrs = [":" + header_name],
        **kwargs
    )
