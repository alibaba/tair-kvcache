package(default_visibility = ["//visibility:public"])

exports_files([
    "default_distribution_profile.json",
    "gen_distribution_profile.py",
    "gen_version_info.py",
    "workspace_status.sh",
])

label_flag(
    name = "distribution_profile",
    build_setting_default = ":default_distribution_profile.json",
    visibility = ["//visibility:public"],
)
