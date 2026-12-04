"""Repository configuration; MODULE.bazel owns toolchain registration."""

load("//3rdparty/cuda_config:cuda_configure.bzl", "cuda_configure")
load("//3rdparty/gpus:musa_configure.bzl", "musa_configure")
load("@rules_cuda//cuda:repositories.bzl", "local_cuda")
load("@rules_pkg//toolchains:rpmbuild_configure.bzl", "find_system_rpmbuild")

def _python_headers_impl(ctx):
    ctx.file("BUILD.bazel", """
alias(
    name = "python_headers",
    actual = "@rules_python//python/cc:current_py_cc_headers",
    visibility = ["//visibility:public"],
)
""")

_python_headers = repository_rule(implementation = _python_headers_impl)

def _python_abi_impl(ctx):
    ctx.file("BUILD.bazel", 'exports_files(["abi.bzl"])\n')
    ctx.file("abi.bzl", """
def python_abi():
    return select({
        Label("@kv_cache_manager//open_source/deps:py311"): "cp311",
        Label("@kv_cache_manager//open_source/deps:py312"): "cp312",
        "//conditions:default": "cp310",
    })
""")

_python_abi = repository_rule(implementation = _python_abi_impl)

def _python_platform_impl(ctx):
    # All supported CPython releases support the manylinux_X_Y tag form.
    platform = "none"
    if ctx.os.name == "linux":
        result = ctx.execute(["getconf", "GNU_LIBC_VERSION"])
        if result.return_code:
            fail("Cannot determine the build host's glibc version: " + result.stderr)
        platform = "manylinux_" + result.stdout.strip().split(" ")[-1].replace(".", "_")
    ctx.file("BUILD.bazel", 'exports_files(["platform.bzl"])\n')
    ctx.file("platform.bzl", "def python_platform():\n    return %r\n" % platform)

_python_platform = repository_rule(implementation = _python_platform_impl, local = True)

def _toolchains_impl(module_ctx):
    cuda_configure(name = "local_config_cuda")
    musa_configure(name = "local_config_musa")
    local_cuda(name = "local_cuda")
    _python_headers(name = "local_config_python")
    _python_abi(name = "python_abi")
    _python_platform(name = "python_platform")
    find_system_rpmbuild(name = "rules_pkg_rpmbuild", register = False)

toolchains = module_extension(implementation = _toolchains_impl)
