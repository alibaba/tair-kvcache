package(default_visibility = ["//visibility:private"])

cc_binary(
    name = "replica_disk_probe",
    testonly = True,
    srcs = ["replica_disk_probe.cc"],
    deps = [
        "//src/master/config",
        "//src/master/meta:meta_rocks_backend",
        "@rocksdb",
    ],
)

py_test(
    name = "server_replication_test",
    size = "large",
    srcs = ["server_replication_test.py"],
    args = [
        "$(location //src/master:kv_cache_manager_bin)",
        "$(location :replica_disk_probe)",
    ],
    data = [
        ":replica_disk_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_standby_read_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_replication_test.py",
        "server_standby_read_test.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = [
        "//integration_test/testlib:test_base",
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)

py_test(
    name = "server_failover_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_replication_test.py",
    ],
    args = [
        "$(location //src/master:kv_cache_manager_bin)",
        "$(location :replica_disk_probe)",
    ],
    data = [
        ":replica_disk_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_recovery_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_recovery_test.py",
        "server_replication_test.py",
    ],
    args = [
        "$(location //src/master:kv_cache_manager_bin)",
        "$(location :replica_disk_probe)",
    ],
    data = [
        ":replica_disk_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "tcp_relay_test",
    size = "small",
    srcs = [
        "tcp_relay.py",
        "tcp_relay_test.py",
    ],
    tags = ["no-remote-exec"],
)

py_test(
    name = "server_network_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_network_test.py",
        "server_replication_test.py",
        "tcp_relay.py",
    ],
    args = [
        "$(location //src/master:kv_cache_manager_bin)",
        "$(location :replica_disk_probe)",
    ],
    data = [
        ":replica_disk_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_recovery_fault_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_recovery_fault_test.py",
        "server_recovery_test.py",
        "server_replication_test.py",
    ],
    args = [
        "$(location //src/master:kv_cache_manager_bin)",
        "$(location :replica_disk_probe)",
    ],
    data = [
        ":replica_disk_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_handoff_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_handoff_test.py",
        "server_replication_test.py",
        "tcp_relay.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_restart_lease_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_replication_test.py",
        "server_restart_lease_test.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_redis_failover_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_redis_failover_test.py",
        "server_replication_test.py",
        "tcp_relay.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_file_payload_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_file_payload_test.py",
        "server_replication_test.py",
        "tcp_relay.py",
    ],
    args = [
        "$(location //src/master:kv_cache_manager_bin)",
        "$(location //integration_test/client_test:rocksdb_client_probe)",
    ],
    data = [
        "//integration_test/client_test:rocksdb_client_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_storage_fault_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_recovery_fault_test.py",
        "server_recovery_test.py",
        "server_replication_test.py",
        "server_storage_fault_test.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "server_activation_fault_test",
    size = "large",
    srcs = [
        "server_activation_fault_test.py",
        "server_failover_test.py",
        "server_replication_test.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = [
        "//integration_test/redis_coordination:redis_fault_proxy",
        "//integration_test/testlib:test_base",
    ],
)

py_test(
    name = "server_worker_stall_test",
    size = "large",
    srcs = [
        "server_failover_test.py",
        "server_recovery_fault_test.py",
        "server_recovery_test.py",
        "server_replication_test.py",
        "server_worker_stall_test.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "no-remote-exec",
        "redis",
    ],
    deps = [
        "//integration_test/redis_coordination:redis_fault_proxy",
        "//integration_test/testlib:test_base",
    ],
)

py_test(
    name = "server_nacos_failover_test",
    size = "large",
    srcs = [
        "server_nacos_failover_test.py",
        "server_replication_test.py",
        "tcp_relay.py",
    ],
    args = ["$(location //src/master:kv_cache_manager_bin)"],
    data = ["//src/master:kv_cache_manager_bin"],
    tags = [
        "manual",
        "nacos",
        "no-remote-exec",
    ],
    deps = ["//integration_test/testlib:test_base"],
)
