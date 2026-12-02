"""Initialize repositories required when loading later setup stages."""

load("@bazel_skylib//:workspace.bzl", "bazel_skylib_workspace")
load("@rules_proto//proto:repositories.bzl", "rules_proto_dependencies", "rules_proto_toolchains")
load("@rules_python//python:repositories.bzl", "py_repositories")

def workspace_bootstrap():
    bazel_skylib_workspace()
    rules_proto_dependencies()
    rules_proto_toolchains()
    # In particular, pip.bzl loads rules_python_internal created here.
    py_repositories()
