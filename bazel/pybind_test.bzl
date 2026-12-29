"""Python tests that load an instrumented native extension."""

load("@rules_python//python:py_test.bzl", "py_test")

def pybind_test(name, src, extension, deps, data = [], **kwargs):
    """Pass the extension and the package's leak suppressions to the test launcher."""
    runner = Label("//bazel:asan_runner.py")
    py_test(
        name = name,
        srcs = [runner, src],
        main = runner,
        # A generated kv_cache_manager/__init__.py at the runfiles root would
        # shadow the Python package when this repo is an external dependency.
        legacy_create_init = False,
        args = [
            "$(location %s)" % extension,
            "$(location lsan_suppressions.txt)",
            "$(location %s)" % src,
        ],
        data = data + [extension, "lsan_suppressions.txt"],
        deps = deps,
        **kwargs
    )
