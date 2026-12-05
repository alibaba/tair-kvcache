#pragma once

#include <memory>
#include <string>

#include "src/master/common/service_discovery.h"

namespace kv_cache_manager {

/**
 * 按 URL 形式的服务发现配置创建并初始化对应的 ServiceDiscovery 实例。
 *
 * 默认支持的 URL：
 *   - static://<ip:port>[,<ip:port>...]
 *       例：static://11.22.33.44:8080,33.55.66.77:8080
 *   - 空字符串：返回 nullptr，调用方按"不使用服务发现"语义降级（走静态 domain）
 *
 * 其他 scheme 由构建时选择的 service_discovery_extension_impl 提供。
 * vipserver://、spectrum:// 等需要对应扩展；默认扩展打印 warning 并返回 nullptr。
 *
 * 行为：
 *   - URL 为空：直接返回 nullptr；解析失败 / 子类 Init 失败：返回 nullptr 并打印 warning
 *   - URL 中的可选参数缺失时各实现使用默认值
 *
 * 调用方需要把「nullptr」当作合法的"不使用服务发现"语义来处理。
 */
class ServiceDiscoveryFactory {
public:
    static std::unique_ptr<ServiceDiscovery> CreateServiceDiscovery(const std::string &url);
};

} // namespace kv_cache_manager
