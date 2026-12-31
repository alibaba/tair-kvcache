#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "src/master/common/error_code.h"
#include "src/master/config/lease.h"

namespace kv_cache_manager {

class LoopThread;
class CoordinationBackend;
class NodeEndpointInfo;

// 角色状态枚举
enum class RoleState {
    FOLLOWER,  // 稳定的备节点状态
    PROMOTING, // 正在晋升为主的过渡状态
    LEADER,    // 稳定的主节点状态
    DEMOTING,  // 正在降级为备的过渡状态
};

class LeaderElector {
public:
    using HandlerFuncType = std::function<void()>;

    LeaderElector(const std::shared_ptr<CoordinationBackend> &coordination_backend,
                  const std::string &lock_key,
                  const std::string &lock_value,
                  int64_t lease_ms = 60,
                  int64_t loop_interval_ms = 6);
    ~LeaderElector();
    LeaderElector(const LeaderElector &) = delete;
    LeaderElector &operator=(const LeaderElector &) = delete;

    // All promotions must succeed before serving. Only partition publishers
    // and backends with a local lease require durable epochs on the wire.
    void ConfigurePromotion(std::function<bool()> promote, std::function<void(uint64_t, bool)> publish = {});
    uint64_t ReadyEpoch() const;
    // Configure before Start. Replication leases must survive wall-clock jumps
    // and count system suspension toward their local expiry.
    void EnableBootTimeLeaseClock() noexcept;
    int64_t GetLeaseClockTimeUs() const noexcept { return LeaseNowUs(); }
    uint64_t ServingEpoch() const noexcept;
    bool IsServingEpoch(uint64_t epoch) const noexcept;
    // Also exposes a valid lease while its promotion callback is running.
    uint64_t CurrentLeaseEpoch() const;
    // A completed activation step extends the promotion budget, never the lease.
    bool AdvancePromotion(uint64_t epoch);
    // Gates future acquisitions without revoking or interrupting the current lease.
    void SetCampaignEnabled(bool enabled);
    // Set before Start. The predicate runs under transition_mutex_ and must
    // only read local state; it must not call back into the elector or do I/O.
    void SetCampaignEligibility(std::function<bool()> predicate);
    // Set before Start. Called outside transition_mutex_ only for a vacant fenced lease.
    void SetCampaignPreference(std::function<bool()> predicate) { campaign_preference_ = std::move(predicate); }
    bool Start();
    bool Start(const std::string &assigned_lock_key);
    void Stop();

    // 角色状态查询
    bool IsLeader() const;
    LeaseTerm CurrentTerm() const { return LeaseTerm(lease_); }
    RoleState GetRoleState() const;
    bool IsStableState() const;

    // 等待状态稳定（主要用于测试和优雅关闭）
    bool WaitForStableState(int64_t timeout_ms = -1);

    // 租约信息
    int64_t GetLeaseExpirationTime() const;

    // 主动降级
    void Demote();
    // Revoke the specified serving lease and suspend campaigning before the
    // conditional backend release. A failed release does not restore authority.
    ErrorCode HandoffRelease(uint64_t epoch);

    // 设置回调（必须在 Start 之前调用）
    void SetNoLongerLeaderHandler(const HandlerFuncType &handler);
    void SetBecomeLeaderHandler(const HandlerFuncType &handler);
    // 快速关闭业务入口，在失锁线程持有 transition_mutex_ 时执行；不得阻塞或重入 LeaderElector。
    // 尤其不能调用 IsStableState、WaitForStableState、Demote、Stop、SetCampaignEnabled 或 RunIfCurrentPromotionValid：
    // 它们会再次获取同一把非递归锁，即使是查询也会自锁。
    void SetLeadershipLostHandler(const HandlerFuncType &handler);
    // 仅在恢复回调的成功路径调用。与失锁处理串行，避免旧恢复重新开放业务。
    // handler 同样持有 transition_mutex_，遵守上述快速回调的限制；不改变恢复失败的处理方式。
    bool RunIfCurrentPromotionValid(const HandlerFuncType &handler);
    // Runs a fast callback under the same restrictions as promotion callbacks.
    bool RunIfServingEpoch(uint64_t epoch, const HandlerFuncType &handler);

    // Leader 信息
    std::string GetLeaderNodeID() const;
    std::string GetSelfNodeID() const;

    // 节点连接信息存储（通过 CoordinationBackend KV）
    ErrorCode SetSelfNodeInfo(const NodeEndpointInfo &node_info);
    ErrorCode GetSelfNodeInfo(NodeEndpointInfo &out_node_info) const;
    ErrorCode GetNodeInfo(const std::string &node_id, NodeEndpointInfo &out_node_info);
    ErrorCode GetLeaderNodeInfo(NodeEndpointInfo &out_node_info);

    // 选主控制
    static constexpr int64_t kDefaultGracefulReleaseWaitMs = 3000;
    void SetForbidCampaignLeaderTimeMs(int64_t forbid_time);
    int64_t GetForbidCampaignLeaderTimeMs() const;
    // Upper bound for waiting on cleanup before releasing the lock on Demote()/Stop().
    void SetGracefulReleaseWaitMs(int64_t wait_ms);
    int64_t GetGracefulReleaseWaitMs() const;
    int64_t GetLastLoopTimeUs() const;
    static const char *RoleStateToString(const RoleState state);

private:
    // 选主相关
    int64_t LeaseNowUs() const noexcept;
    int64_t ToWallTimeUs(int64_t lease_time_us) const noexcept;
    bool WorkLoop();
    void DoWorkLoop(int64_t currentTime);
    void CampaignLeader(int64_t current_time);
    void HoldLeader(int64_t current_time);
    ErrorCode DoDemote(int64_t current_time, uint64_t expected_serving_epoch = 0);
    bool DoCheckLeaseTimeout(int64_t current_time);
    void CheckLeaseTimeout();

    // 状态机相关
    void StateTransitionWorker();
    bool ReconcileState();
    bool TransitionToState(RoleState target_state);
    bool HasPendingTransitionLocked() const;
    bool IsStableStateLocked() const;
    bool CanCampaignLocked(int64_t current_time) const;
    bool AcceptLease(int64_t current_time, int64_t expiration, uint64_t request_epoch, uint64_t granted_epoch = 0);
    bool CheckLeaseLocked(int64_t current_time);
    bool PromotionStalledLocked(int64_t now) const;
    void AbortPromotionLocked(std::unique_lock<std::mutex> &lock, int64_t now);
    int64_t ComputeGracefulReleaseWaitUsLocked(int64_t current_time) const;
    void LoseLeaseLocked(int64_t current_time);
    ErrorCode ReleaseLock(uint64_t granted_epoch);
    void InvokeHandler(const HandlerFuncType &handler);
    void ProcessStateTransitionsForTest();

    // 节点信息存储（内部实现）
    ErrorCode SetNodeInfo(const std::string &node_id, const NodeEndpointInfo &node_info);

private:
    // === 分布式锁相关 ===
    std::shared_ptr<CoordinationBackend> coordination_backend_;
    std::shared_ptr<Lease> lease_;
    std::string lock_key_;
    std::string lock_value_;
    int64_t lease_timeout_us_;
    int64_t loop_interval_us_;

    // 锁状态的修改由 transition_mutex_ 串行，原子变量供查询接口读取。
    std::atomic<bool> lock_acquired_{false}; // 是否持有锁
    std::atomic<int64_t> lease_expiration_time_us_{-1};
    std::atomic<bool> boot_time_lease_clock_{false};
    std::atomic<uint64_t> serving_epoch_{0};
    std::atomic<uint64_t> lease_epoch_snapshot_{0};
    std::atomic<uint64_t> lease_snapshot_version_{0};

    std::string current_lock_holder_;
    mutable std::mutex current_lock_holder_mutex_;

    // === 角色状态机相关 ===
    std::atomic<RoleState> role_state_{RoleState::FOLLOWER};
    // 只保存当前事实，不保存历史任务。失锁及释放收尾推进轮次，旧轮次不能提交。
    uint64_t lock_epoch_ = 0;
    uint64_t promotion_epoch_ = 0;
    int64_t promotion_progress_us_ = -1;
    bool release_in_progress_ = false;
    mutable std::mutex transition_mutex_;
    std::condition_variable transition_cv_;

    // === 线程管理 ===
    std::shared_ptr<LoopThread> leader_lock_thread_ptr_;   // 选主和续约线程
    std::shared_ptr<LoopThread> lease_check_thread_ptr_;   // 租约检查线程
    std::unique_ptr<std::thread> state_transition_thread_; // 状态转换线程

    std::atomic<bool> stop_flag_{false};
    std::atomic<int64_t> last_loop_time_{-1};

    // === 回调函数 ===
    std::function<bool()> promote_;
    bool Fenced() const { return lease_ || publish_epoch_; }
    std::function<void(uint64_t, bool)> publish_epoch_;
    uint64_t granted_epoch_ = 0; // last accepted fenced lease; guarded by transition_mutex_
    HandlerFuncType no_longer_leader_handler_;
    HandlerFuncType leadership_lost_handler_;

    // === 其他配置 ===
    std::atomic<int64_t> next_can_campaign_time_us_{0};
    std::atomic<int64_t> forbid_campaign_time_ms_{0};
    std::atomic<int64_t> graceful_release_wait_us_{kDefaultGracefulReleaseWaitMs * 1000};
    std::atomic<bool> campaign_enabled_{true};
    std::function<bool()> campaign_eligibility_;
    std::function<bool()> campaign_preference_;

    // === 自身节点信息缓存 ===
    std::unique_ptr<NodeEndpointInfo> self_node_info_cache_;
    mutable std::mutex self_node_info_mutex_;
};

typedef std::shared_ptr<LeaderElector> LeaderElectorPtr;

} // namespace kv_cache_manager
