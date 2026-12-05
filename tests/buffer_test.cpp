#include <array>
#include <complex>
#include <cstddef>
#include <gtest/gtest.h>
#include <type_traits>
#include <utility>

#include "abk/core/buffer.h"
#include "abk/core/buffer_view.h"

namespace {

// 测试局部探针：靠"活体计数"验证 Buffer 的 RAII（构造净增、析构净减、作用域外归零）。
struct ProbeCounter {
    static inline std::size_t alive_count = 0; // 仅测试用仪表，不属内核状态

    ProbeCounter() noexcept {
        ++alive_count;
    }
    ProbeCounter(const ProbeCounter&) noexcept {
        ++alive_count;
    }
    ProbeCounter& operator=(const ProbeCounter&) noexcept = default;
    ~ProbeCounter() {
        --alive_count;
    }
};

TEST(BufferTest, DefaultConstructedIsEmpty) {
    const abk::Buffer<double> buf;
    EXPECT_EQ(buf.size(), 0U);
}

TEST(BufferTest, HoldsContiguousElements) {
    abk::Buffer<std::complex<double>> buf(5);
    ASSERT_EQ(buf.size(), 5U);
    ASSERT_NE(buf.data(), nullptr);

    for (std::size_t ig = 0; ig < buf.size(); ++ig) {
        buf.data()[ig] = std::complex<double>(static_cast<double>(ig), -1.0);
    }
    // 连续内存：相邻元素地址差恰为一个元素（GPU-friendly / 零拷贝绑定前提，ADR-0014）。
    EXPECT_EQ(&buf.data()[3] - &buf.data()[2], 1);
    EXPECT_EQ(buf.data()[4], std::complex<double>(4.0, -1.0));
}

TEST(BufferTest, ConstAccessIsReadOnly) {
    abk::Buffer<double> buf(3);
    buf.data()[0] = 1.5;
    const abk::Buffer<double>& read_only = buf;
    EXPECT_DOUBLE_EQ(read_only.data()[0], 1.5);
}

TEST(BufferTest, ReleasesStorageOnDestruction) {
    ASSERT_EQ(ProbeCounter::alive_count, 0U);
    {
        abk::Buffer<ProbeCounter> probe(7);
        EXPECT_EQ(probe.size(), 7U);
        EXPECT_EQ(ProbeCounter::alive_count, 7U);
    }
    EXPECT_EQ(ProbeCounter::alive_count, 0U);
}

TEST(BufferTest, MoveTransfersStorage) {
    abk::Buffer<double> buf(4);
    buf.data()[0] = 2.0;
    abk::Buffer<double> moved = std::move(buf);
    EXPECT_EQ(moved.size(), 4U);
    EXPECT_DOUBLE_EQ(moved.data()[0], 2.0);
}

TEST(BufferTest, ExposesScalarNameForBinding) {
    EXPECT_EQ(abk::Buffer<double>::scalar_name(), "float64");
    EXPECT_EQ(abk::Buffer<std::complex<double>>::scalar_name(), "complex128");
    EXPECT_EQ(abk::scalar_name<double>(), "float64");
    EXPECT_EQ(abk::scalar_name<std::complex<double>>(), "complex128");
}

TEST(BufferViewTest, EmptyViewHasNoElements) {
    const abk::BufferView<double> vw;
    EXPECT_EQ(vw.rank, 0U);
    EXPECT_EQ(abk::view_size(vw), 0U);
}

TEST(BufferViewTest, ContiguousTwoDimensionalViewUsesRowMajorStride) {
    abk::Buffer<double> buf(12);
    const std::array<std::size_t, 2> shape = {3, 4};
    abk::BufferView<double> vw = abk::make_view(buf, shape);

    EXPECT_EQ(vw.rank, 2U);
    EXPECT_EQ(vw.shape[0], 3U);
    EXPECT_EQ(vw.shape[1], 4U);
    EXPECT_EQ(vw.stride[0], 4U); // 行主：末维步长 1，上一维等于后续维元素数
    EXPECT_EQ(vw.stride[1], 1U);
    EXPECT_EQ(abk::view_size(vw), 12U);

    abk::view_at(vw, 2, 3) = 7.0;
    EXPECT_DOUBLE_EQ(buf.data()[11], 7.0);
    EXPECT_DOUBLE_EQ(abk::view_at(vw, 1, 0), 0.0);
}

TEST(BufferViewTest, StridedViewIndexesWithExplicitStride) {
    abk::Buffer<double> buf(12);
    for (std::size_t ig = 0; ig < buf.size(); ++ig) {
        buf.data()[ig] = static_cast<double>(ig);
    }
    // 取 4x3 缓冲的前 3 列：shape {3,3}、stride {4,1}（列切片，非连续）。
    const std::array<std::size_t, 2> shape = {3, 3};
    const std::array<std::size_t, 2> stride = {4, 1};
    const abk::BufferView<double> vw = abk::make_view(buf, shape, stride);

    EXPECT_EQ(abk::view_size(vw), 9U);
    EXPECT_DOUBLE_EQ(abk::view_at(vw, 0, 0), 0.0);
    EXPECT_DOUBLE_EQ(abk::view_at(vw, 2, 1), 9.0); // offset = 2*4 + 1
    EXPECT_DOUBLE_EQ(abk::view_at(vw, 1, 2), 6.0); // offset = 1*4 + 2
}

TEST(BufferViewTest, ConstBufferYieldsReadOnlyView) {
    abk::Buffer<double> buf(6);
    buf.data()[1] = 4.0;
    const abk::Buffer<double>& read_only = buf;
    const std::array<std::size_t, 2> shape = {2, 3};
    const abk::BufferView<const double> vw = abk::make_view(read_only, shape);

    EXPECT_EQ(vw.rank, 2U);
    EXPECT_DOUBLE_EQ(abk::view_at(vw, 0, 1), 4.0);
    static_assert(std::is_same_v<decltype(vw.data), const double*>);
}

TEST(BufferViewTest, FourDimensionalViewCoversCoefficientLayout) {
    // 系数布局 [k][band][spin][G] 是 4 维上限（wave-0/01 事实）。
    abk::Buffer<std::complex<double>> buf(2 * 2 * 1 * 3);
    const std::array<std::size_t, 4> shape = {2, 2, 1, 3};
    abk::BufferView<std::complex<double>> vw = abk::make_view(buf, shape);

    EXPECT_EQ(vw.rank, 4U);
    EXPECT_EQ(vw.stride[0], 6U);
    EXPECT_EQ(vw.stride[3], 1U);
    abk::view_at(vw, 1, 1, 0, 2) = std::complex<double>(1.0, 2.0);
    EXPECT_EQ(buf.data()[1 * 6 + 1 * 3 + 2], std::complex<double>(1.0, 2.0));
}

} // namespace
