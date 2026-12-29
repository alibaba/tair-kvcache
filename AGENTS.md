# AGENTS.md

项目文档见 [docs/README.md](docs/README.md)。
提交前检查和 commit message 格式见 [docs/develop/commit_requirements.md](docs/develop/commit_requirements.md)。
参与 PR 协作时的可评审性、表达、标题和双语正文要求见 [docs/develop/pull_request_guidelines.md](docs/develop/pull_request_guidelines.md)。
性能指南见 [docs/develop/performance_guidelines.md](docs/develop/performance_guidelines.md)。

## 模块关系（缩略图）

修改功能前先确认当前模块的上下游约束，避免遗漏关联模块。完整职责说明、运行时数据流/控制流、以及各模块的关联性检查清单见 **[模块架构与关联关系](docs/design/module_architecture.md)**。

服务端核心依赖链（单向下降）：`service → manager → meta → config → data_storage → common`。

```mermaid
flowchart TD
    main["main.cpp"] --> service["service（接入层/装配入口/Request 工作池/请求门禁）"]
    main --> command["CommandLine（进程生命周期）"]
    command --> process_extension["ProcessExtension（可选进程扩展）"]
    process_extension -. "CreateServiceExtensions" .-> service
    service --> manager["manager（CacheManager / KvMetaManager）"]
    service --> replication["replication（可选主备异步复制 / 热接管 / 后台恢复）"]
    replication --> meta
    replication --> protocol
    manager --> meta["meta（索引/CacheLocation/后台编码/热存储转交）"]
    meta --> config["config（注册表/启动配置/选主任期/Ready）"]
    config --> data_storage["data_storage（存储后端）"]
    data_storage --> common["common"]
    manager -->|"回收任务读取存储负载基准与结构化 Delete 结果；ReplicationTrigger 读取节点排空截止时间"| data_storage

    manager --> event["event"]
    event --> protocol["protocol（proto/grpc）"]
    manager --> metrics["metrics"]
    service --> metrics
    process_extension -. "OnServerReady 借入 / OnServerShutdown 释放" .-> metrics
    service --> config
    service --> data_storage
    manager --> protocol

    %% 有意的反向边（近似环，改动需谨慎）
    common -. request_context .-> metrics
    metrics -. metrics_reporter .-> manager

    %% 对外分支与 optimizer
    py_connector["py_connector（vLLM/SGLang/TRT-LLM）"] --> client["client SDK（C++/pybind）"]
    client -. KvMetaClient / 主 gRPC listener .-> service
    client -.-> config
    client_java["client_java（gRPC/HTTP）"] -. 元数据面 .-> service
    manager_client["manager_client（Python HTTP）"] -. 元数据面 .-> service
    optimizer["optimizer（仿真与优化）"] -. cache_location .-> meta
    optimizer --> protocol
    optimizer -. SubscribeEvents .-> service
    ops["kvcm_ops / Admin CLI"] -. AdminService .-> service
```

> 若模块职责、依赖方向或调用关系变动，或新增/删除模块，请同步更新本图与 [docs/design/module_architecture.md](docs/design/module_architecture.md)。

## 约束

- `CommandLine` 在 Server 初始化前启动可选 `ProcessExtension`，通过 `RegisterConfigSettings` 与 `CreateServiceExtensions` 为 `Server` 注入配置键与可选 `ServiceExtension`（复用主 gRPC/HTTP 端口与 `ServiceRequestExecutor`），在 Server 停止、等待并销毁后关闭扩展；扩展不改变分片选主与 Storage 生命周期。默认扩展为空实现；需要定制功能时，可通过公开的 Bazel label flag 选择实现，详见 [进程扩展](docs/develop/process_extensions.md)。
- 本仓库必须能够独立构建。扩展接口及默认实现定义在本仓；需要定制功能时，由独立的扩展工程绑定其依赖、配置和实现。本仓不读取父目录、不注册扩展工程仓库、不导入扩展工程构建文件，详见 [构建与依赖](docs/develop/build_dependencies.md)。

- **Instance 隔离**：KVCache 仅在同一个 `instance_id` 内复用，跨 Instance 不匹配。
- **主备复制**：备机内存应用与尽力磁盘备份分开，磁盘失败不等于内存失败。`MetadataStoreRuntime` 的热接入只转交存储。Server 取得当前 Redis 或 [Nacos](docs/design/nacos.md#元数据主备复制) 任期租约 并条件激活 Ready 后才能开放主节点请求。已确认的热备仅允许 [四类只读查询](docs/design/metadata_replication.md#热备只读与-proxy-接入)，使用独立读资格和复制代次，不能修改 LRU、触发清理或获得写权限。旧主与缺少合法基线的节点保持待恢复。恢复期 Q 仅表示临时接收，不能替代基线加载和内存应用完成。D/S 不代表可完整恢复的持久化前缀。
- **热路径性能要求**：改动主读写链路或异步回收链路的热路径代码前，参考 [性能指南](docs/develop/performance_guidelines.md)。

<!--
约束收录原则：只放会导致方向性错误的系统级约束，不放通用工程实践。
组件级实现细节放在对应模块文档中。
-->
