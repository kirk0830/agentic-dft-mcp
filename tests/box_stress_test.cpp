#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <span>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"
#include "adm/scf/stress.h"

// C21（ADR-0077 D5 步骤2）：CPU box 应力 part1-only 纯场注入胶水（两薄 context 变体）。
// 硬门：注入 canonical 场（rho_g() / stress_vxc_g()）时 _box 变体输出与 canonical 原语逐位
// 相等（同一 stress.cpp 核、同一 span 内容与调用序）；换场必须改变输出（场确实被消费）；
// 场长度不符返回 BAD_SHAPE（核守卫零改）。
namespace {

using Complex = std::complex<double>;

struct StressScope {
    adm::CpuCalculationContext context;
    std::vector<int> angular{0};
    std::vector<int> radial_indices{0};
    std::vector<std::size_t> radial_sizes{8};

    StressScope() {
        context.init(1);
        const std::array<double, 9> cell = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};
        const std::array<double, 3> k_cart = {0.0, 0.0, 0.0};
        context.setup(std::span<const double>(cell.data(), 9), 4.0,
                      std::span<const double>(k_cart.data(), 3));
        context.prepare_eigensolve(1, 2);
        const std::vector<int> angular_per_atom{0};
        context.prepare_kb(std::span<const int>(angular_per_atom), 1);
        context.prepare_rho();
        context.prepare_potential();
        const std::vector<std::span<const int>> angular_views{std::span<const int>(angular)};
        const std::vector<std::span<const int>> index_views{
            std::span<const int>(radial_indices)};
        const std::vector<std::uint8_t> presence{0};
        context.prepare_forces(1, angular_views, radial_sizes, presence,
                               std::span<const std::int32_t>(), 4.0);
        context.prepare_pwproj(1, angular_views, index_views, radial_sizes);
        fill_pwproj();
        context.prepare_stress(0.5, 1);
        fill_staging();
    }

    void fill_pwproj() {
        const auto radial = context.pwproj_radial(0);
        for (std::size_t index = 0; index < radial.size(); ++index) {
            radial[index] = 0.05 * static_cast<double>(index + 1U);
        }
        const auto radius = context.pwproj_grid_radius(0);
        const auto weights = context.pwproj_grid_weights(0);
        for (std::size_t index = 0; index < radius.size(); ++index) {
            radius[index] = 0.15 * static_cast<double>(index + 1U);
            weights[index] = 0.02 * static_cast<double>(index + 1U);
        }
    }

    void fill_staging() {
        const std::span<const double> radius = context.pwproj_grid_radius(0);
        const auto local = context.stress_local_radial(0);
        const auto core = context.stress_core_radial(0);
        for (std::size_t index = 0; index < local.size(); ++index) {
            const double radius_value = radius[index];
            local[index] = -1.0 / (1.0 + radius_value);
            core[index] = 0.3 * std::exp(-0.5 * radius_value);
        }
        context.stress_valence_charge(0)[0] = 1.5;
        const std::span<double> g_cart = context.stress_g_cart();
        const std::span<double> g_squared = context.stress_g_squared();
        const std::size_t ng = g_cart.size() / 3U;
        for (std::size_t ig = 0; ig < ng; ++ig) {
            g_cart[3U * ig] = 0.1 * static_cast<double>(ig % 5U + 1U);
            g_cart[3U * ig + 1U] = 0.07 * static_cast<double>(ig % 3U + 1U);
            g_cart[3U * ig + 2U] = 0.05 * static_cast<double>(ig % 7U + 1U);
            g_squared[ig] = g_cart[3U * ig] * g_cart[3U * ig] +
                            g_cart[3U * ig + 1U] * g_cart[3U * ig + 1U] +
                            g_cart[3U * ig + 2U] * g_cart[3U * ig + 2U];
        }
        const std::span<Complex> structure = context.stress_structure_factor(0);
        const std::span<Complex> rho = context.rho_g();
        const std::span<Complex> vxc = context.stress_vxc_g();
        for (std::size_t ig = 0; ig < ng; ++ig) {
            const double angle = 0.3 * static_cast<double>(ig + 1U);
            structure[ig] = Complex(std::cos(angle), std::sin(angle));
            rho[ig] = Complex(0.4 + 0.02 * static_cast<double>(ig % 4U),
                              -0.15 + 0.01 * static_cast<double>(ig % 3U));
            vxc[ig] = Complex(-0.6 + 0.03 * static_cast<double>(ig % 5U),
                              0.12 - 0.02 * static_cast<double>(ig % 2U));
        }
    }
};

template <std::size_t Size>
bool bitwise_equal(const std::array<double, Size>& left, const std::array<double, Size>& right) {
    return std::memcmp(left.data(), right.data(), Size * sizeof(double)) == 0;
}

} // namespace

TEST(BoxStressTest, LocalBoxInjectionMatchesCanonicalBitwise) {
    StressScope scope;
    adm::CpuCalculationContext& context = scope.context;
    const std::span<const double> radius = context.pwproj_grid_radius(0);
    const std::span<const double> weights = context.pwproj_grid_weights(0);
    std::array<double, 6> canonical{};
    std::array<double, 6> box{};
    ASSERT_EQ(adm::context_stress_local(context, -1.25, radius, weights, canonical, 0),
              adm::StressStatus::OK);
    ASSERT_EQ(adm::context_stress_local_box(context, -1.25, context.rho_g(), radius, weights,
                                            box, 0),
              adm::StressStatus::OK);
    EXPECT_TRUE(bitwise_equal(canonical, box)) << "注入 canonical 场时 _box 变体须逐位相等";

    const std::span<const Complex> rho = context.rho_g();
    std::vector<Complex> perturbed(rho.begin(), rho.end());
    for (Complex& value : perturbed) {
        value *= 1.5;
    }
    std::array<double, 6> altered{};
    ASSERT_EQ(adm::context_stress_local_box(context, -1.25, perturbed, radius, weights, altered,
                                            0),
              adm::StressStatus::OK);
    EXPECT_FALSE(bitwise_equal(canonical, altered)) << "盒场必须真被消费（换场应改输出）";

    std::vector<Complex> short_field(rho.size() > 0 ? rho.size() - 1U : 0U);
    std::array<double, 6> bad{};
    EXPECT_EQ(adm::context_stress_local_box(context, -1.25, short_field, radius, weights, bad, 0),
              adm::StressStatus::BAD_SHAPE);
}

TEST(BoxStressTest, NlccBoxInjectionMatchesCanonicalBitwise) {
    StressScope scope;
    adm::CpuCalculationContext& context = scope.context;
    const std::span<const double> radius = context.pwproj_grid_radius(0);
    const std::span<const double> weights = context.pwproj_grid_weights(0);
    std::array<double, 6> canonical{};
    std::array<double, 6> box{};
    ASSERT_EQ(adm::context_stress_nlcc(context, 0.35, radius, weights, canonical, 0),
              adm::StressStatus::OK);
    ASSERT_EQ(adm::context_stress_nlcc_box(context, 0.35, context.stress_vxc_g(), radius, weights,
                                           box, 0),
              adm::StressStatus::OK);
    EXPECT_TRUE(bitwise_equal(canonical, box)) << "注入 canonical v_xc(G) 时须逐位相等";

    const std::span<const Complex> vxc = context.stress_vxc_g();
    std::vector<Complex> perturbed(vxc.begin(), vxc.end());
    for (Complex& value : perturbed) {
        value = Complex(value.real() * 0.5, value.imag() * 2.0);
    }
    std::array<double, 6> altered{};
    ASSERT_EQ(adm::context_stress_nlcc_box(context, 0.35, perturbed, radius, weights, altered, 0),
              adm::StressStatus::OK);
    EXPECT_FALSE(bitwise_equal(canonical, altered)) << "v_xc 盒场必须真被消费";

    std::vector<Complex> short_field(vxc.size() > 0 ? vxc.size() - 1U : 0U);
    std::array<double, 6> bad{};
    EXPECT_EQ(adm::context_stress_nlcc_box(context, 0.35, short_field, radius, weights, bad, 0),
              adm::StressStatus::BAD_SHAPE);
}
