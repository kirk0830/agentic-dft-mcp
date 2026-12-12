#pragma once

#include <atomic>
#include <cstddef>

// 热路径分配计数探针（tests-only；ADR-0019 零分配 / ADR-0023 禁 ng×ng 旁证）。
//
// 全局 operator new/delete 的替换定义放在独立的 tests/allocation_probe.cpp：new/delete 替换定义
// 与测试调用同处一个翻译单元时，GCC -O3 会对着 new→malloc / delete→free 的配对报
// mismatched-new-delete（同 TU 误报）。拆到独立 TU 即消除该误报，不需要 -Wno-*
// 抑制（BL-release-strict-build「压制警告≠修复」）。
//
// 每个测试可执行文件各链接一份本 TU（adm_test_main），故计数 atomic 仍是 per-exe 的。
extern std::atomic<std::size_t> allocation_count;
extern std::atomic<std::size_t> deallocation_count;
extern std::atomic<std::size_t> allocation_bytes;
extern std::atomic<std::size_t> allocation_largest;
extern std::atomic<bool> tracking_enabled;

// RAII 计数窗口：构造清零并开始计数，析构停止计数。count/outstanding/bytes/largest 只读窗口内累计。
class AllocationProbe {
public:
    AllocationProbe() {
        allocation_count.store(0, std::memory_order_relaxed);
        deallocation_count.store(0, std::memory_order_relaxed);
        allocation_bytes.store(0, std::memory_order_relaxed);
        allocation_largest.store(0, std::memory_order_relaxed);
        tracking_enabled.store(true, std::memory_order_relaxed);
    }
    ~AllocationProbe() {
        tracking_enabled.store(false, std::memory_order_relaxed);
    }
    AllocationProbe(const AllocationProbe&) = delete;
    AllocationProbe& operator=(const AllocationProbe&) = delete;

    std::size_t count() const {
        return allocation_count.load(std::memory_order_relaxed);
    }
    std::size_t allocations() const {
        return count();
    }
    std::size_t deallocations() const {
        return deallocation_count.load(std::memory_order_relaxed);
    }
    std::size_t outstanding() const {
        return count() - deallocations();
    }
    std::size_t bytes() const {
        return allocation_bytes.load(std::memory_order_relaxed);
    }
    std::size_t largest() const {
        return allocation_largest.load(std::memory_order_relaxed);
    }
};
