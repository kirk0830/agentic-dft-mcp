#include "allocation_probe.h"

#include <cstdlib>
#include <new>

// 探针变量的唯一一份定义（exe 级）：由 adm_test_main 链进每个测试可执行文件。
std::atomic<std::size_t> allocation_count{0};
std::atomic<std::size_t> deallocation_count{0};
std::atomic<std::size_t> allocation_bytes{0};
std::atomic<std::size_t> allocation_largest{0};
std::atomic<bool> tracking_enabled{false};

// 替换全局 operator new/delete 只做计数（分配本身仍走 malloc/free）。记录单次分配的最大字节数：
// 物化一张 ng×ng 复数矩阵至少需要一次 16·ng² 字节的分配，故「最大单次分配 < 16·ng²」就是
// 「没有 ng×ng」的可判据形式。
void* operator new(std::size_t size) {
    if (tracking_enabled.load(std::memory_order_relaxed)) {
        allocation_count.fetch_add(1, std::memory_order_relaxed);
        allocation_bytes.fetch_add(size, std::memory_order_relaxed);
        std::size_t observed = allocation_largest.load(std::memory_order_relaxed);
        while (observed < size && !allocation_largest.compare_exchange_weak(
                                      observed, size, std::memory_order_relaxed)) {
        }
    }
    void* memory = std::malloc(size == 0 ? 1 : size);
    if (memory == nullptr) {
        throw std::bad_alloc();
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    if (memory != nullptr && tracking_enabled.load(std::memory_order_relaxed)) {
        deallocation_count.fetch_add(1, std::memory_order_relaxed);
    }
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    ::operator delete(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    ::operator delete(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    ::operator delete(memory);
}
