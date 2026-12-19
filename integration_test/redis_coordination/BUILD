package(default_visibility = ["//integration_test/redis_coordination:__subpackages__"])

py_library(
    name = "redis_fault_proxy",
    testonly = True,
    srcs = ["redis_fault_proxy.py"],
    visibility = ["//integration_test/meta_replication:__pkg__"],
)

py_test(
    name = "redis_epoch_cluster_test",
    srcs = ["redis_epoch_cluster_test.py"],
    args = ["$(location //src/master/config/test:coordination_redis_epoch_cluster_test)"],
    data = ["//src/master/config/test:coordination_redis_epoch_cluster_test"],
    tags = ["manual", "no-remote-exec", "redis"],
    deps = ["//integration_test/testlib:redis_server"],
)

cc_binary(
    name = "leader_lock_deletion_test_driver",
    testonly = True,
    srcs = ["leader_lock_deletion_test_driver.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:redis_client_ext",
        "//src/master/common:standard_uri",
        "//src/master/common:unittest",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
    ],
)

py_test(
    name = "redis_leader_recovery_test",
    size = "large",
    srcs = [
        "redis_fault_proxy.py",
        "redis_leader_recovery_test.py",
    ],
    data = [
        ":leader_lock_deletion_test_driver",
        "//src/master:kv_cache_manager_bin",
    ],
    main = "redis_leader_recovery_test.py",
    tags = [
        "manual",
        "no-remote-exec",
        "redis",
    ],
    deps = ["//integration_test/testlib:test_base"],
)

py_test(
    name = "redis_cluster_isolation_test",
    srcs = ["redis_cluster_isolation_test.py"],
    data = [
        "//src/master:kv_cache_manager_bin",
    ],
    tags = [
        "manual",
        "no-remote-exec",
        "redis",
    ],
    deps = [
        "//integration_test/testlib:test_base",
    ],
)
