exports_files(
    ["LICENSE", "MODULE.bazel"],
    visibility = ["//visibility:public"],
)

config_setting(
    name = "using_cuda",
    values = {"define": "using_cuda=true"},
)

py_runtime(
    name = "python3",
    interpreter_path = "/usr/bin/python3",
    visibility = ["//visibility:public"],
    python_version = "PY3",
    stub_shebang = "#!/usr/bin/python3"
)

py_runtime(
    name = "python310",
    interpreter_path = "/opt/conda310/bin/python",
    visibility = ["//visibility:public"],
    python_version = "PY3",
    stub_shebang = "#!/opt/conda310/bin/python"
)

py_runtime(
    name = "python311",
    interpreter_path = "/usr/bin/python3.11",
    visibility = ["//visibility:public"],
    python_version = "PY3",
    stub_shebang = "#!/usr/bin/python3.11"
)

py_runtime(
    name = "python312",
    interpreter_path = "/usr/bin/python3.12",
    visibility = ["//visibility:public"],
    python_version = "PY3",
    stub_shebang = "#!/usr/bin/python3.12"
)
