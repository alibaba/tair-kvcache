"""Pinned public dependencies shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive", "http_file")
load("//bazel:tf_http_archive.bzl", "tf_http_archive")
load("//bazel/repositories:vendored.bzl", "vendored_repository")

def com_google_absl_repository(**overrides):
    if native.existing_rule("com_google_absl"):
        return
    attrs = dict(
        name = "com_google_absl",
        sha256 = "62c27e7a633e965a2f40ff16b487c3b778eae440bab64cad83b34ef1cbe3aa93",
        strip_prefix = "abseil-cpp-6f9d96a1f41439ac172ee2ef7ccd8edf0e5d068c",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/abseil/abseil-cpp/tar.gz/6f9d96a1f41439ac172ee2ef7ccd8edf0e5d068c",
            "https://github.com/abseil/abseil-cpp/archive/6f9d96a1f41439ac172ee2ef7ccd8edf0e5d068c.tar.gz",
        ],
        patches = [Label("//3rdparty/abseil:platforms-and-string-view.patch")],
        patch_args = ["-p1"],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def boringssl_repository(**overrides):
    if native.existing_rule("boringssl"):
        return
    attrs = dict(
        name = "boringssl",
        sha256 = "1188e29000013ed6517168600fc35a010d58c5d321846d6a6dfee74e4c788b45",
        strip_prefix = "boringssl-7f634429a04abc48e2eb041c81c5235816c96514",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/google/boringssl/tar.gz/7f634429a04abc48e2eb041c81c5235816c96514",
            "https://github.com/google/boringssl/archive/7f634429a04abc48e2eb041c81c5235816c96514.tar.gz",
            "https://mirror.bazel.build/github.com/google/boringssl/archive/7f634429a04abc48e2eb041c81c5235816c96514.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def curl_repository(**overrides):
    if native.existing_rule("curl"):
        return
    attrs = dict(
        name = "curl",
        build_file = Label("//3rdparty/curl:curl.BUILD"),
        sha256 = "e9c37986337743f37fd14fe8737f246e97aec94b39d1b71e8a5973f72a9fc4f5",
        strip_prefix = "curl-7.60.0",
        urls = [
            "https://github.com/curl/curl/releases/download/curl-7_60_0/curl-7.60.0.tar.gz",
            "https://mirror.bazel.build/curl.haxx.se/download/curl-7.60.0.tar.gz",
            "https://curl.haxx.se/download/curl-7.60.0.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def com_google_googletest_repository(**overrides):
    if native.existing_rule("com_google_googletest"):
        return
    attrs = dict(
        name = "com_google_googletest",
        sha256 = "7ff5db23de232a39cbb5c9f5143c355885e30ac596161a6b9fc50c4538bfbf01",
        strip_prefix = "googletest-f8d7d77c06936315286eb55f8de22cd23c188571",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/google/googletest/tar.gz/f8d7d77c06936315286eb55f8de22cd23c188571",
            "https://github.com/google/googletest/archive/f8d7d77c06936315286eb55f8de22cd23c188571.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def grpc_repository():
    if native.existing_rule("grpc"):
        return
    http_archive(
        name = "grpc",
        sha256 = "ddd5c9c42bc609108c2e9494e9cfa34ea42d0efd0eb4b183db8a4124dabdc1c2",
        strip_prefix = "grpc-109c570727c3089fef655edcdd0dd02cc5958010",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/grpc/grpc/tar.gz/109c570727c3089fef655edcdd0dd02cc5958010",
            "https://github.com/grpc/grpc/archive/109c570727c3089fef655edcdd0dd02cc5958010.tar.gz",
        ],
        patches = [
            Label("//patches/grpc:0001-Rename-gettid-functions.patch"),
            Label("//patches/grpc:0002-shutdown-server-on-first-bind-failure.patch"),
            Label("//patches/grpc:0003-match-pending-calls-before-publishing-receives.patch"),
            Label("//patches/grpc:0004-queue-transport-writes-before-later-arrivals.patch"),
            Label("//patches/grpc:0005-refresh-clock-for-incoming-deadlines.patch"),
            Label("//3rdparty/grpc:0006-explicit-dependency-labels.patch"),
        ],
    )

def havenask_repository(**overrides):
    if native.existing_rule("havenask"):
        return
    attrs = dict(
        name = "havenask",
        sha256 = "e03d63fa06095b612c5ba77e6b668dba4102ee90fdc79f7b45df545e64893b8b",
        strip_prefix = "havenask-3c973500afbd40933eb0a80cfdfb6592274377fb",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/alibaba/havenask/tar.gz/3c973500afbd40933eb0a80cfdfb6592274377fb",
            "https://github.com/alibaba/havenask/archive/3c973500afbd40933eb0a80cfdfb6592274377fb.tar.gz",
        ],
        patches = [
            Label("//patches/havenask:havenask.patch"),
            Label("//patches/havenask:anet.patch"),
            Label("//patches/havenask:0002-fix-Thread-create-exception-safety.patch"),
            Label("//patches/havenask:0003-alog-reopen.patch"),
        ],
        build_file = Label("//3rdparty/havenask:havenask.BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)

def mooncake_repository(**overrides):
    if native.existing_rule("mooncake"):
        return
    attrs = dict(
        name = "mooncake",
        sha256 = "eb3f3f53d873d441cbd04cebd76506b56d7526c805da25b8525ed54abc2a06ba",
        strip_prefix = "Mooncake-211b75742b6d1fee739ad9a486f2ae9ce2695847",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/openanolis/Mooncake/tar.gz/211b75742b6d1fee739ad9a486f2ae9ce2695847",
            "https://github.com/openanolis/Mooncake/archive/211b75742b6d1fee739ad9a486f2ae9ce2695847.tar.gz",
        ],
        build_file = Label("//3rdparty/mooncake:mooncake.BUILD"),
        patches = [
            Label("//patches/mooncake:0001-fix-spinlock-gcc10-compat.patch"),
            Label("//patches/mooncake:0002-fix-missing-gflags-include.patch"),
            Label("//patches/mooncake:0003-fix-linux-memfd-header-compat.patch"),
        ],
        patch_args = ["-p1"],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def com_github_nanopb_nanopb_repository(**overrides):
    if native.existing_rule("com_github_nanopb_nanopb"):
        return
    attrs = dict(
        name = "com_github_nanopb_nanopb",
        sha256 = "8bbbb1e78d4ddb0a1919276924ab10d11b631df48b657d960e0c795a25515735",
        build_file = "@grpc//third_party:nanopb.BUILD",
        strip_prefix = "nanopb-f8ac463766281625ad710900479130c7fcb4d63b",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/nanopb/nanopb/tar.gz/f8ac463766281625ad710900479130c7fcb4d63b",
            "https://github.com/nanopb/nanopb/archive/f8ac463766281625ad710900479130c7fcb4d63b.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def rapidjson_repository(**overrides):
    if native.existing_rule("rapidjson"):
        return
    attrs = dict(
        name = "rapidjson",
        sha256 = "4a76453d36770c9628d7d175a2e9baccbfbd2169ced44f0cb72e86c5f5f2f7cd",
        strip_prefix = "rapidjson-f54b0e47a08782a6131cc3d60f94d038fa6e0a51",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/Tencent/rapidjson/tar.gz/f54b0e47a08782a6131cc3d60f94d038fa6e0a51",
            "https://github.com/Tencent/rapidjson/archive/f54b0e47a08782a6131cc3d60f94d038fa6e0a51.tar.gz",
        ],
        patches = [Label("//3rdparty/rapidjson:0001-document_h.patch")],
        build_file = Label("//3rdparty/rapidjson:rapidjson.BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)

def six_repository():
    if native.existing_rule("six_archive"):
        return
    http_archive(
        name = "six_archive",
        build_file = Label("//3rdparty/six:six.BUILD"),
        sha256 = "105f8d68616f8248e24bf0e9372ef04d3cc10104f1980f54d57b2ce73a5ad56a",
        strip_prefix = "six-1.10.0",
        urls = ["https://files.pythonhosted.org/packages/source/s/six/six-1.10.0.tar.gz"],
    )

def yaml_cpp_repository(**overrides):
    if native.existing_rule("yaml-cpp"):
        return
    attrs = dict(
        name = "yaml-cpp",
        sha256 = "e39f54bd2927692603378e373009e56b4891701cee8af7c27370c36978a43ffa",
        strip_prefix = "yaml-cpp-9a3624205e8774953ef18f57067b3426c1c5ada6",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/jbeder/yaml-cpp/tar.gz/9a3624205e8774953ef18f57067b3426c1c5ada6",
            "https://github.com/jbeder/yaml-cpp/archive/9a3624205e8774953ef18f57067b3426c1c5ada6.tar.gz",
        ],
        build_file = Label("//3rdparty/yaml-cpp:BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)

def zlib_archive_repository(**overrides):
    if native.existing_rule("zlib_archive"):
        return
    attrs = dict(
        name = "zlib_archive",
        build_file = Label("//3rdparty/zlib:zlib.BUILD"),
        strip_prefix = "zlib-1.2.11",
        type = "tar.gz",
        urls = [
            "https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.2.11",
            "https://github.com/madler/zlib/archive/refs/tags/v1.2.11.tar.gz",
        ],
        sha256 = "629380c90a77b964d896ed37163f5c3a34f6e6d897311f1df2a7016355c45eff",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def vendored_dependencies():
    for name, path in {
        "com_google_protobuf": "3rdparty/protobuf",
        "httplib": "3rdparty/httplib",
        "cpp_stub": "3rdparty/cpp_stub",
    }.items():
        if not native.existing_rule(name):
            vendored_repository(name = name, root = Label("//:WORKSPACE"), path = path)

def git_deps():
    com_google_absl_repository()
    boringssl_repository()
    curl_repository()
    com_google_googletest_repository()
    grpc_repository()
    havenask_repository()
    mooncake_repository()
    com_github_nanopb_nanopb_repository()
    rapidjson_repository()
    six_repository()
    yaml_cpp_repository()
    zlib_archive_repository()
    vendored_dependencies()
