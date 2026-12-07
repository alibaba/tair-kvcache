"""Pinned public dependencies shared by standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive", "http_file")
load(
    "//3rdparty/rocksdb:rocksdb_repository.bzl",
    "ROCKSDB_SHA256",
    "ROCKSDB_URL",
    "ROCKSDB_VERSION",
    _rocksdb_repository = "rocksdb_repository",
)
load("//bazel:tf_http_archive.bzl", "tf_http_archive")
load("//bazel/repositories:vendored.bzl", "vendored_repository")

def rocksdb_repository(**overrides):
    if native.existing_rule("rocksdb"):
        return
    attrs = dict(
        name = "rocksdb",
        version = ROCKSDB_VERSION,
        urls = [ROCKSDB_URL],
        sha256 = ROCKSDB_SHA256,
        strip_prefix = "rocksdb-" + ROCKSDB_VERSION,
        build_file = Label("//3rdparty/rocksdb:rocksdb.BUILD"),
    )
    attrs.update(overrides)
    _rocksdb_repository(**attrs)

def hf3fs_rpm_aarch64_repository(**overrides):
    if native.existing_rule("hf3fs_rpm_aarch64"):
        return
    attrs = dict(
        name = "hf3fs_rpm_aarch64",
        urls = ["https://github.com/alibaba/tair-kvcache/releases/download/__binary-dependency-0.0.2/libhf3fs_api_shared-1.2.1-1.aarch64.rpm"],
        sha256 = "94c10e4aa3916600b6e2fcb531f137a53ecc38bf7e19662ce09b6bec16ee7462",
    )
    attrs.update(overrides)
    http_file(**attrs)

def hf3fs_rpm_x86_64_repository(**overrides):
    if native.existing_rule("hf3fs_rpm_x86_64"):
        return
    attrs = dict(
        name = "hf3fs_rpm_x86_64",
        urls = ["https://github.com/alibaba/tair-kvcache/releases/download/__binary-dependency-0.0.2/libhf3fs_api_shared-1.2.1-1.x86_64.rpm"],
        sha256 = "48e0b91a8851b1b86d779c6c52dc7336bcc902795ac77558941ba1ba09321e50",
    )
    attrs.update(overrides)
    http_file(**attrs)

def boost_repository(**overrides):
    if native.existing_rule("boost"):
        return
    attrs = dict(
        name = "boost",
        urls = [
            "https://downloads.sourceforge.net/project/boost/boost/1.70.0/boost_1_70_0.tar.gz",
            "https://archives.boost.io/release/1.70.0/source/boost_1_70_0.tar.gz",
        ],
        build_file = Label("//3rdparty/boost:boost.BUILD"),
        # https://github.com/boostorg/hana/issues/446
        patches = [Label("//patches/boost:boost.patch")],
        strip_prefix = "boost_1_70_0",
        sha256 = "882b48708d211a5f48e60b0124cf5863c1534cd544ecd0664bb534a4b5d506e9",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def com_github_gflags_gflags_repository(**overrides):
    if native.existing_rule("com_github_gflags_gflags"):
        return
    attrs = dict(
        name = "com_github_gflags_gflags",
        urls = ["https://github.com/gflags/gflags/archive/refs/tags/v2.2.2.tar.gz"],
        strip_prefix = "gflags-2.2.2",
        sha256 = "34af2f15cf7367513b352bdcd2493ab14ce43692d2dcd9dfc499492966c64dcf",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def glog_repository(**overrides):
    if native.existing_rule("glog"):
        return
    attrs = dict(
        name = "glog",
        urls = ["https://github.com/google/glog/archive/refs/tags/v0.7.1.tar.gz"],
        strip_prefix = "glog-0.7.1",
        sha256 = "00e4a87e87b7e7612f519a41e491f16623b12423620006f59f5688bfd8d13b08",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def hedron_compile_commands_repository(**overrides):
    if native.existing_rule("hedron_compile_commands"):
        return
    attrs = dict(
        # Hedron's Compile Commands Extractor for Bazel
        name = "hedron_compile_commands",
        patches = [
            Label("//3rdparty/hedron_compile_commands:support_cppm_file.patch"),
        ],
        sha256 = "658122cfb1f25be76ea212b00f5eb047d8e2adc8bcf923b918461f2b1e37cdf2",
        strip_prefix = "bazel-compile-commands-extractor-4f28899228fb3ad0126897876f147ca15026151e",
        urls = [
            "https://github.com/hedronvision/bazel-compile-commands-extractor/archive/4f28899228fb3ad0126897876f147ca15026151e.tar.gz",
        ],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def hiredis_repository(**overrides):
    if native.existing_rule("hiredis"):
        return
    attrs = dict(
        name = "hiredis",
        urls = [
            "https://github.com/redis/hiredis/archive/refs/tags/v1.3.0.tar.gz",
        ],
        strip_prefix = "hiredis-1.3.0",
        sha256 = "25cee4500f359cf5cad3b51ed62059aadfc0939b05150c1f19c7e2829123631c",
        build_file = Label("//3rdparty/hiredis:hiredis.BUILD"),
    )
    attrs.update(overrides)
    http_archive(**attrs)

def jsoncpp_git_repository(**overrides):
    if native.existing_rule("jsoncpp_git"):
        return
    attrs = dict(
        name = "jsoncpp_git",
        build_file = Label("//3rdparty/jsoncpp:jsoncpp.BUILD"),
        sha256 = "c49deac9e0933bcb7044f08516861a2d560988540b23de2ac1ad443b219afdb6",
        strip_prefix = "jsoncpp-1.8.4",
        system_build_file = Label("//3rdparty/jsoncpp:jsoncpp-systemlib.BUILD"),
        urls = [
            "http://github.com/open-source-parsers/jsoncpp/archive/1.8.4.tar.gz",
            "http://mirror.bazel.build/github.com/open-source-parsers/jsoncpp/archive/1.8.4.tar.gz",
        ],
    )
    attrs.update(overrides)
    tf_http_archive(**attrs)

def numactl_libs_rpm_x86_64_repository(**overrides):
    if native.existing_rule("numactl-libs_rpm_x86_64"):
        return
    attrs = dict(
        name = "numactl-libs_rpm_x86_64",
        sha256 = "78c84113dcdca65722d33fd53ddf80289ca6768262e61e228ed093425164c135",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/x86_64/Packages/numactl-libs-2.0.9-7.1.al7.x86_64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def numactl_devel_rpm_x86_64_repository(**overrides):
    if native.existing_rule("numactl-devel_rpm_x86_64"):
        return
    attrs = dict(
        name = "numactl-devel_rpm_x86_64",
        sha256 = "129093692024261b099092600d35b48ee10ad56dd8d940102b370a59ee80055d",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/x86_64/Packages/numactl-devel-2.0.9-7.1.al7.x86_64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def numactl_libs_rpm_aarch64_repository(**overrides):
    if native.existing_rule("numactl-libs_rpm_aarch64"):
        return
    attrs = dict(
        name = "numactl-libs_rpm_aarch64",
        sha256 = "7128e98667be7c74353034a9f3e0ea2c49334a1b9633be068c227d281e9b7b35",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/aarch64/Packages/numactl-libs-2.0.12-3.1.al7.aarch64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def numactl_devel_rpm_aarch64_repository(**overrides):
    if native.existing_rule("numactl-devel_rpm_aarch64"):
        return
    attrs = dict(
        name = "numactl-devel_rpm_aarch64",
        sha256 = "5cc78943b328ec96f4e334733f4e783a86b134cb954ce7ebdf129958c3e3be03",
        urls = [
            "https://mirrors.aliyun.com/alinux/2.1903/os/aarch64/Packages/numactl-devel-2.0.12-3.1.al7.aarch64.rpm",
        ],
    )
    attrs.update(overrides)
    http_file(**attrs)

def msgpack_cxx_repository(**overrides):
    if native.existing_rule("msgpack_cxx"):
        return
    attrs = dict(
        name = "msgpack_cxx",
        urls = ["https://github.com/msgpack/msgpack-c/releases/download/cpp-3.3.0/msgpack-3.3.0.tar.gz"],
        build_file = Label("//3rdparty/msgpack:msgpack.BUILD"),
        strip_prefix = "msgpack-3.3.0",
        sha256 = "6e114d12a5ddb8cb11f669f83f32246e484a8addd0ce93f274996f1941c1f07b",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def com_github_jupp0r_prometheus_cpp_repository(**overrides):
    if native.existing_rule("com_github_jupp0r_prometheus_cpp"):
        return
    attrs = dict(
        name = "com_github_jupp0r_prometheus_cpp",
        urls = ["https://codeload.github.com/jupp0r/prometheus-cpp/tar.gz/refs/tags/v1.1.0"],
        type = "tar.gz",
        sha256 = "397544fe91e183029120b4eebcfab24ed9ec833d15850aae78fd5db19062d13a",
        strip_prefix = "prometheus-cpp-1.1.0",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def pybind11_repository(**overrides):
    if native.existing_rule("pybind11"):
        return
    attrs = dict(
        name = "pybind11",
        build_file = Label("@pybind11_bazel//:pybind11-BUILD.bazel"),
        sha256 = "20fb420fe163d0657a262a8decb619b7c3101ea91db35f1a7227e67c426d4c7e",
        strip_prefix = "pybind11-3.0.1",
        urls = ["https://github.com/pybind/pybind11/archive/v3.0.1.zip"],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def pybind11_bazel_repository(**overrides):
    if native.existing_rule("pybind11_bazel"):
        return
    attrs = dict(
        name = "pybind11_bazel",
        sha256 = "9c7ffea05a5f2bd9211fdf7c5c685617fa93a801ebd814aed5a32617b7193ed6",
        patches = [Label("//patches/pybind11_bazel:0001-replace-current_py_cc_headers.patch")],
        strip_prefix = "pybind11_bazel-3.0.0",
        urls = ["https://github.com/pybind/pybind11_bazel/archive/v3.0.0.zip"],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def io_bazel_rules_closure_repository(**overrides):
    if native.existing_rule("io_bazel_rules_closure"):
        return
    attrs = dict(
        name = "io_bazel_rules_closure",
        sha256 = "5b00383d08dd71f28503736db0500b6fb4dda47489ff5fc6bed42557c07c6ba9",
        strip_prefix = "rules_closure-308b05b2419edb5c8ee0471b67a40403df940149",
        urls = ["https://github.com/bazelbuild/rules_closure.git"],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def rules_cuda_repository(**overrides):
    if native.existing_rule("rules_cuda"):
        return
    attrs = dict(
        name = "rules_cuda",
        sha256 = "fe8d3d8ed52b9b433f89021b03e3c428a82e10ed90c72808cc4988d1f4b9d1b3",
        strip_prefix = "rules_cuda-v0.2.5",
        urls = ["https://github.com/bazel-contrib/rules_cuda/releases/download/v0.2.5/rules_cuda-v0.2.5.tar.gz"],
    )
    attrs.update(overrides)
    http_archive(**attrs)

def rules_pkg_repository(**overrides):
    if native.existing_rule("rules_pkg"):
        return
    attrs = dict(
        name = "rules_pkg",
        urls = [
            "https://github.com/bazelbuild/rules_pkg/releases/download/0.6.0/rules_pkg-0.6.0.tar.gz",
            "https://mirror.bazel.build/github.com/bazelbuild/rules_pkg/releases/download/0.6.0/rules_pkg-0.6.0.tar.gz",
        ],
        sha256 = "62eeb544ff1ef41d786e329e1536c1d541bb9bcad27ae984d57f18f314018e66",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def xxhash_repository(**overrides):
    if native.existing_rule("xxhash"):
        return
    attrs = dict(
        name = "xxhash",
        urls = ["https://github.com/Cyan4973/xxHash/archive/refs/tags/v0.8.2.tar.gz"],
        build_file = Label("//3rdparty/xxhash:xxhash.BUILD"),
        strip_prefix = "xxHash-0.8.2",
        sha256 = "baee0c6afd4f03165de7a4e67988d16f0f2b257b51d0e3cb91909302a26a79c4",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def yalantinglibs_repository(patches = []):
    if native.existing_rule("yalantinglibs"):
        return
    http_archive(
        name = "yalantinglibs",
        urls = ["https://github.com/alibaba/yalantinglibs/archive/refs/tags/0.5.5.tar.gz"],
        strip_prefix = "yalantinglibs-0.5.5",
        sha256 = "7962579c1414d1ade4fd22316476723d54112c919514bf1e6015a1870e5e68f7",
        patches = patches,
        patch_args = ["-p1"],
        # Preserve source files that do not end in a newline.
        patch_tool = "patch",
    )

def zstd_lib_repository(**overrides):
    if native.existing_rule("zstd_lib"):
        return
    attrs = dict(
        name = "zstd_lib",
        urls = ["https://github.com/facebook/zstd/releases/download/v1.5.5/zstd-1.5.5.tar.gz"],
        build_file = Label("//3rdparty/zstd:zstd.BUILD"),
        strip_prefix = "zstd-1.5.5",
        sha256 = "9c4396cc829cfae319a6e2615202e82aad41372073482fce286fac78646d3ee4",
    )
    attrs.update(overrides)
    http_archive(**attrs)

def http_deps():
    rocksdb_repository()
    hf3fs_rpm_aarch64_repository()
    hf3fs_rpm_x86_64_repository()
    boost_repository()
    com_github_gflags_gflags_repository()
    glog_repository()
    hedron_compile_commands_repository()
    hiredis_repository()
    jsoncpp_git_repository()
    numactl_libs_rpm_x86_64_repository()
    numactl_devel_rpm_x86_64_repository()
    numactl_libs_rpm_aarch64_repository()
    numactl_devel_rpm_aarch64_repository()
    msgpack_cxx_repository()
    com_github_jupp0r_prometheus_cpp_repository()
    pybind11_repository()
    pybind11_bazel_repository()
    io_bazel_rules_closure_repository()
    rules_cuda_repository()
    rules_pkg_repository()
    xxhash_repository()
    yalantinglibs_repository()
    zstd_lib_repository()
