"""One pinned gRPC archive and patch set for standalone and embedding builds."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def grpc_repository():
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
            Label("//thirdparty/grpc:0001-Rename-gettid-functions.patch"),
            Label("//thirdparty/grpc:0002-shutdown-server-on-first-bind-failure.patch"),
            Label("//thirdparty/grpc:0003-match-pending-calls-before-publishing-receives.patch"),
            Label("//thirdparty/grpc:0004-queue-transport-writes-before-later-arrivals.patch"),
            Label("//thirdparty/grpc:0005-refresh-clock-for-incoming-deadlines.patch"),
            Label("//thirdparty/grpc:0006-explicit-dependency-labels.patch"),
        ],
    )
