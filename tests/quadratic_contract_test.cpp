#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/quadratic_contract.h"

namespace {

using Complex = std::complex<double>;

std::vector<Complex> random_complex(std::mt19937_64& engine, std::size_t count) {
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    std::vector<Complex> values(count);
    for (Complex& value : values) {
        value = Complex(distribution(engine), distribution(engine));
    }
    return values;
}

std::vector<double> random_real(std::mt19937_64& engine, std::size_t count) {
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    std::vector<double> values(count);
    for (double& value : values) {
        value = distribution(engine);
    }
    return values;
}

struct CaseData {
    std::size_t nband = 3;
    std::size_t natom = 2;
    std::vector<std::vector<double>> blocks;
    std::vector<std::size_t> offsets{0, 2, 5};
    std::vector<std::int32_t> columns{0, 1, 0, 1, 0};
    std::vector<double> weights;
    std::vector<Complex> projection;
    std::vector<Complex> gradient;
    double normalization = -0.37;
    std::size_t ncomp = 3;
};

CaseData make_case(std::size_t ncomp) {
    std::mt19937_64 engine(20261227);
    CaseData data;
    data.ncomp = ncomp;
    data.weights = random_real(engine, data.nband);
    data.projection = random_complex(engine, data.nband * 5);
    data.gradient = random_complex(engine, data.nband * 5 * ncomp);
    for (const std::size_t width : {2U, 3U}) {
        std::vector<double> block(width * width, 0.0);
        for (std::size_t row = 0; row < width; ++row) {
            for (std::size_t column = row; column < width; ++column) {
                const double value = random_real(engine, 1U)[0];
                block[row * width + column] = value;
                block[column * width + row] = value;
            }
        }
        data.blocks.push_back(block);
    }
    return data;
}

std::vector<std::span<const double>> block_spans(const CaseData& data) {
    std::vector<std::span<const double>> spans;
    for (const std::vector<double>& block : data.blocks) {
        spans.push_back(block);
    }
    return spans;
}

// 与生产核独立的逐 band/逐列参考实现（不复用 adm::calc_quadratic_*）。
std::pair<double, std::vector<double>> reference_quadratic(const CaseData& data) {
    const std::size_t rank = data.columns.size();
    std::vector<Complex> applied(data.projection.size(), Complex{});
    for (std::size_t band = 0; band < data.nband; ++band) {
        for (std::size_t block = 0; block < data.blocks.size(); ++block) {
            const std::size_t begin = data.offsets[block];
            const std::size_t width = data.offsets[block + 1U] - begin;
            for (std::size_t target = 0; target < width; ++target) {
                Complex sum{};
                for (std::size_t source = 0; source < width; ++source) {
                    sum += data.blocks[block][target * width + source] *
                           data.projection[band * rank + begin + source];
                }
                applied[band * rank + begin + target] = sum;
            }
        }
    }
    double energy = 0.0;
    std::vector<double> force(data.natom * data.ncomp, 0.0);
    for (std::size_t band = 0; band < data.nband; ++band) {
        const double weight = data.weights[band];
        for (std::size_t column = 0; column < rank; ++column) {
            const std::size_t index = band * rank + column;
            const Complex applied_conjugate = std::conj(applied[index]);
            energy += weight * (data.projection[index] * applied_conjugate).real();
            const std::size_t atom = static_cast<std::size_t>(data.columns[column]);
            for (std::size_t component = 0; component < data.ncomp; ++component) {
                const Complex derivative =
                    data.gradient[(band * rank + column) * data.ncomp + component];
                force[atom * data.ncomp + component] +=
                    weight * (applied_conjugate * derivative).real();
            }
        }
    }
    energy *= data.normalization;
    for (double& value : force) {
        value *= data.normalization;
    }
    return {energy, force};
}

struct FormData {
    std::size_t natom = 2;
    std::size_t npt = 7;
    double volume = 12.3;
    double normalization = 0.83;
    std::vector<double> positions{0.2, -0.4, 0.7, -1.1, 0.35, 0.9};
    std::vector<double> g_cart;
    std::vector<Complex> field_g;
    std::vector<Complex> form_factor;
};

FormData make_form_data() {
    std::mt19937_64 engine(20261228);
    FormData data;
    data.g_cart = random_real(engine, 3U * data.npt);
    data.field_g = random_complex(engine, data.npt);
    data.form_factor = random_complex(engine, data.npt);
    return data;
}

double form_energy(const FormData& data, const std::vector<double>& positions) {
    double sum = 0.0;
    for (std::size_t ig = 0; ig < data.npt; ++ig) {
        const double* g_row = data.g_cart.data() + 3U * ig;
        Complex phase_sum{};
        for (std::size_t atom = 0; atom < data.natom; ++atom) {
            const double* row = positions.data() + 3U * atom;
            const double theta = g_row[0] * row[0] + g_row[1] * row[1] + g_row[2] * row[2];
            phase_sum += Complex(std::cos(theta), -std::sin(theta));
        }
        sum += (std::conj(data.field_g[ig]) * data.form_factor[ig] * phase_sum).real();
    }
    return -data.normalization * data.volume * sum;
}

std::vector<double> reference_form_force(const FormData& data) {
    std::vector<double> force(3U * data.natom, 0.0);
    for (std::size_t ig = 0; ig < data.npt; ++ig) {
        const double* g_row = data.g_cart.data() + 3U * ig;
        const Complex weight =
            -data.normalization * data.volume * std::conj(data.field_g[ig]) * data.form_factor[ig];
        for (std::size_t atom = 0; atom < data.natom; ++atom) {
            const double* row = data.positions.data() + 3U * atom;
            const double theta = g_row[0] * row[0] + g_row[1] * row[1] + g_row[2] * row[2];
            const Complex phase(std::cos(theta), -std::sin(theta));
            const double scale = (weight * phase).imag();
            for (std::size_t component = 0; component < 3U; ++component) {
                force[3U * atom + component] += scale * g_row[component];
            }
        }
    }
    return force;
}

} // namespace

TEST(QuadraticContractTest, EnergyAndDerivativeMatchIndependentReference) {
    for (const std::size_t ncomp : {1U, 3U, 6U}) {
        const CaseData data = make_case(ncomp);
        const auto spans = block_spans(data);
        const auto expected = reference_quadratic(data);
        std::vector<double> energy(1U, 99.0);
        EXPECT_EQ(adm::calc_quadratic_form_value(data.projection, spans, data.offsets,
                                                 data.weights, data.normalization, energy),
                  adm::BoxForceStatus::OK);
        EXPECT_NEAR(energy[0], expected.first, 1e-12 * std::max(1.0, std::abs(expected.first)));
        std::vector<double> force(data.natom * ncomp, 99.0);
        EXPECT_EQ(adm::calc_quadratic_force_contraction(
                      data.projection, data.gradient, spans, data.offsets, data.columns,
                      data.weights, data.normalization, data.natom, force, ncomp),
                  adm::BoxForceStatus::OK);
        ASSERT_EQ(force.size(), expected.second.size());
        for (std::size_t index = 0; index < force.size(); ++index) {
            EXPECT_NEAR(force[index], expected.second[index], 1e-12);
        }
    }
}

TEST(QuadraticContractTest, GuardsRejectBadOffsetsColumnsAndNonFinite) {
    CaseData data = make_case(3U);
    const auto spans = block_spans(data);
    std::vector<double> energy(1U, 0.0);
    std::vector<double> force(3U * data.natom, 0.0);
    std::vector<std::size_t> bad_offsets{0, 3, 5};
    EXPECT_EQ(adm::calc_quadratic_form_value(data.projection, spans, bad_offsets, data.weights,
                                             data.normalization, energy),
              adm::BoxForceStatus::BAD_SHAPE);
    EXPECT_EQ(adm::calc_quadratic_force_contraction(
                  data.projection, data.gradient, spans, bad_offsets, data.columns, data.weights,
                  data.normalization, data.natom, force, 3U),
              adm::BoxForceStatus::BAD_SHAPE);
    std::vector<std::int32_t> bad_columns = data.columns;
    bad_columns[2] = 9;
    EXPECT_EQ(adm::calc_quadratic_force_contraction(
                  data.projection, data.gradient, spans, data.offsets, bad_columns, data.weights,
                  data.normalization, data.natom, force, 3U),
              adm::BoxForceStatus::BAD_VALUE);
    auto bad_projection = data.projection;
    bad_projection[0] = Complex(std::numeric_limits<double>::quiet_NaN(), 0.0);
    EXPECT_EQ(adm::calc_quadratic_form_value(bad_projection, spans, data.offsets, data.weights,
                                             data.normalization, energy),
              adm::BoxForceStatus::BAD_VALUE);
}

TEST(QuadraticContractTest, FormFactorForceEnergyAndFiniteDifferenceAgree) {
    const FormData data = make_form_data();
    adm::CommunicationDomain cd;
    std::vector<double> work(3U * data.natom, 0.0);
    std::vector<double> force(3U * data.natom, 99.0);
    std::vector<double> energy(1U, 99.0);
    const adm::FormFactorForceStatus status = adm::calc_field_form_factor(
        cd, data.positions, data.g_cart, data.field_g, data.form_factor, data.volume,
        data.normalization, work, force, energy);
    EXPECT_EQ(status, adm::FormFactorForceStatus::OK);
    const auto expected_force = reference_form_force(data);
    const double expected_energy = form_energy(data, data.positions);
    EXPECT_NEAR(energy[0], expected_energy, 1e-12 * std::max(1.0, std::abs(expected_energy)));
    for (std::size_t index = 0; index < force.size(); ++index) {
        EXPECT_NEAR(force[index], expected_force[index], 1e-12);
    }
    // 中心差分钉死能量对位置的导数关系（不用被测核自身做参考）。
    const double step = 1e-6;
    for (const std::size_t index : {0U, 4U}) {
        auto plus = data.positions;
        auto minus = data.positions;
        plus[index] += step;
        minus[index] -= step;
        const double fd = (form_energy(data, plus) - form_energy(data, minus)) / (2.0 * step);
        EXPECT_NEAR(fd, force[index], 1e-6 * std::max(1.0, std::abs(force[index])));
    }
}
