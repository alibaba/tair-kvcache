workspace(name = "kv_cache_manager")

load("//bazel:build_rules.bzl", "build_rules_dependencies")

build_rules_dependencies()

load("//bazel:dependencies.bzl", "public_dependencies")

public_dependencies()

load("@bazel_skylib//:workspace.bzl", "bazel_skylib_workspace")

bazel_skylib_workspace()

load("@rules_proto//proto:repositories.bzl", "rules_proto_dependencies")

rules_proto_dependencies()

load("@bazel_features//:deps.bzl", "bazel_features_deps")

bazel_features_deps()

load("@rules_proto//proto:toolchains.bzl", "rules_proto_toolchains")

rules_proto_toolchains()

load("@rules_python//python:repositories.bzl", "py_repositories")

py_repositories()

load("//bazel:toolchains.bzl", "public_toolchains")

public_toolchains()

load("//open_source/deps:pip.bzl", "pip_deps")

pip_deps()

load("@pip_cpu//:requirements.bzl", pip_cpu_install_deps = "install_deps")

pip_cpu_install_deps()
