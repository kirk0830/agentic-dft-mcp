#include "adm/scf/quadratic_contract.h"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "adm/parallel/communication_domain.h"
#include "adm/scf/box_force.h"
#include "adm/scf/forces.h"
#include "span_bridge.h"

namespace py = pybind11;

namespace adm::binding {
namespace {

using Complex = std::complex<double>;

std::vector<std::span<const double>> parse_blocks(const py::handle& block_data,
                                                  std::span<const std::size_t> offsets) {
    py::array data = checked_array(block_data, py::dtype::of<double>(), "block_data");
    if (data.ndim() != 1 || offsets.size() < 2U || offsets[0] != 0U) {
        throw py::value_error("block_data 须为 1-D float64，block_offsets 首项须为 0");
    }
    std::size_t total = 0U;
    std::vector<std::span<const double>> blocks;
    blocks.reserve(offsets.size() - 1U);
    for (std::size_t block = 0; block + 1U < offsets.size(); ++block) {
        if (offsets[block + 1U] < offsets[block]) {
            throw py::value_error("block_offsets 须非降");
        }
        const std::size_t width = offsets[block + 1U] - offsets[block];
        blocks.push_back({static_cast<const double*>(data.data()) + total, width * width});
        total += width * width;
    }
    if (total != static_cast<std::size_t>(data.size())) {
        throw py::value_error("block_data 长度与 block_offsets 块宽平方和不一致");
    }
    return blocks;
}

std::vector<std::size_t> parse_offsets(const py::handle& object) {
    py::array array = checked_array(object, py::dtype::of<std::int64_t>(), "block_offsets");
    if (array.ndim() != 1) {
        throw py::value_error("block_offsets 必须是一维 int64 数组");
    }
    std::vector<std::size_t> offsets;
    offsets.reserve(static_cast<std::size_t>(array.size()));
    for (const std::int64_t* item = static_cast<const std::int64_t*>(array.data());
         item != static_cast<const std::int64_t*>(array.data()) + array.size(); ++item) {
        if (*item < 0) {
            throw py::value_error("block_offsets 不得为负");
        }
        offsets.push_back(static_cast<std::size_t>(*item));
    }
    return offsets;
}

} // namespace

// ADR-0085 A3.3 G-C/G-D：去算符语义通用收缩原语（零 KB/UPF 依赖，normalization 显式透传）。
void expose_generic(py::module_& scope) {
    scope.def(
        "calc_quadratic_form_value",
        [](py::handle projection, py::handle block_data, py::handle block_offsets,
           py::handle band_weights, double normalization) {
            py::array projection_array = checked_array(projection, py::dtype::of<Complex>(), "projection");
            if (projection_array.ndim() != 2) {
                throw py::value_error("projection 须为 (nband, rank) complex128");
            }
            const std::size_t rank = static_cast<std::size_t>(projection_array.shape(1));
            const std::size_t band_count = static_cast<std::size_t>(projection_array.shape(0));
            std::vector<std::size_t> offsets = parse_offsets(block_offsets);
            if (offsets.empty() || offsets.back() != rank) {
                throw py::value_error("block_offsets 末项须等于 projection 的 rank");
            }
            const std::vector<std::span<const double>> blocks = parse_blocks(block_data, offsets);
            const std::span<const double> weights =
                const_flat_span<double>(band_weights, "band_weights", band_count);
            py::array_t<double> energy = zeroed_array<double>(1);
            BoxForceStatus status;
            {
                py::gil_scoped_release release;
                status = calc_quadratic_form_value(
                    {static_cast<const Complex*>(projection_array.data()), static_cast<std::size_t>(projection_array.size())}, blocks, offsets,
                    weights, normalization, {energy.mutable_data(), 1U});
            }
            if (status != BoxForceStatus::OK) {
                throw py::value_error("calc_quadratic_form_value 输入非法（status=" +
                                      std::to_string(static_cast<int>(status)) + "）");
            }
            return energy.at(0);
        },
        py::arg("projection"), py::arg("block_data"), py::arg("block_offsets"),
        py::arg("band_weights"), py::arg("normalization") = 1.0,
        "通用二次型能量 normalization·Σ_n f_n Re(A_n† D A_n)：block_data 为逐块行主序平铺，"
        "block_offsets 为长 nblocks+1 的列偏移前缀和（首 0 末 rank）。");

    scope.def(
        "calc_quadratic_force_contraction",
        [](py::handle projection, py::handle projection_gradient, py::handle block_data,
           py::handle block_offsets, py::handle atom_of_column, py::handle band_weights,
           double normalization, std::size_t natom, std::size_t ncomp) {
            py::array projection_array = checked_array(projection, py::dtype::of<Complex>(), "projection");
            py::array gradient_array =
                checked_array(projection_gradient, py::dtype::of<Complex>(), "projection_gradient");
            if (projection_array.ndim() != 2 || gradient_array.ndim() != 3) {
                throw py::value_error("projection 须 (nband, rank)，projection_gradient 须 "
                                      "(nband, rank, ncomp)");
            }
            const std::size_t band_count = static_cast<std::size_t>(projection_array.shape(0));
            const std::size_t rank = static_cast<std::size_t>(projection_array.shape(1));
            if (static_cast<std::size_t>(gradient_array.shape(0)) != band_count ||
                static_cast<std::size_t>(gradient_array.shape(1)) != rank ||
                static_cast<std::size_t>(gradient_array.shape(2)) != ncomp) {
                throw py::value_error("projection_gradient 形状与 projection/ncomp 不符");
            }
            const std::vector<std::size_t> offsets = parse_offsets(block_offsets);
            if (offsets.empty() || offsets.back() != rank) {
                throw py::value_error("block_offsets 末项须等于 projection 的 rank");
            }
            const std::vector<std::span<const double>> blocks = parse_blocks(block_data, offsets);
            const std::span<const std::int32_t> columns =
                const_flat_span<std::int32_t>(atom_of_column, "atom_of_column", rank);
            const std::span<const double> weights =
                const_flat_span<double>(band_weights, "band_weights", band_count);
            py::array_t<double> force = zeroed_matrix<double>(natom, ncomp);
            BoxForceStatus status;
            {
                py::gil_scoped_release release;
                status = calc_quadratic_force_contraction(
                    {static_cast<const Complex*>(projection_array.data()), static_cast<std::size_t>(projection_array.size())},
                    {static_cast<const Complex*>(gradient_array.data()), static_cast<std::size_t>(gradient_array.size())}, blocks, offsets,
                    columns, weights, normalization, natom, {force.mutable_data(), natom * ncomp},
                    ncomp);
            }
            if (status != BoxForceStatus::OK) {
                throw py::value_error("calc_quadratic_force_contraction 输入非法（status=" +
                                      std::to_string(static_cast<int>(status)) + "）");
            }
            return force;
        },
        py::arg("projection"), py::arg("projection_gradient"), py::arg("block_data"),
        py::arg("block_offsets"), py::arg("atom_of_column"), py::arg("band_weights"),
        py::arg("normalization") = 1.0, py::arg("natom"), py::arg("ncomp") = 3U,
        "通用二次型位置/应变导数收缩（薄封装既有 C++ 核，纯本地零通信），返回 (natom, ncomp)。");

    scope.def(
        "calc_field_form_factor",
        [](py::handle atom_positions, py::handle g_cart, py::handle field_g,
           py::handle form_factor, double volume, double normalization) {
            py::array positions =
                checked_array(atom_positions, py::dtype::of<double>(), "atom_positions");
            py::array vectors = checked_array(g_cart, py::dtype::of<double>(), "g_cart");
            py::array field = checked_array(field_g, py::dtype::of<Complex>(), "field_g");
            py::array factor =
                checked_array(form_factor, py::dtype::of<Complex>(), "form_factor");
            if (positions.ndim() != 2 || positions.shape(1) != 3 || vectors.ndim() != 2 ||
                vectors.shape(1) != 3) {
                throw py::value_error("atom_positions/g_cart 须为 (n, 3) float64");
            }
            const std::size_t natom = static_cast<std::size_t>(positions.shape(0));
            const std::size_t npt = static_cast<std::size_t>(vectors.shape(0));
            if (field.ndim() != 1 || factor.ndim() != 1 ||
                static_cast<std::size_t>(field.size()) != npt ||
                static_cast<std::size_t>(factor.size()) != npt) {
                throw py::value_error("field_g/form_factor 须为长度 npt 的 1-D complex128");
            }
            py::array_t<double> force = zeroed_matrix<double>(natom, 3);
            py::array_t<double> energy = zeroed_array<double>(1);
            std::vector<double> work(3U * natom, 0.0);
            CommunicationDomain cd;
            FormFactorForceStatus status;
            {
                py::gil_scoped_release release;
                status = calc_field_form_factor(
                    cd, {static_cast<const double*>(positions.data()), 3U * natom},
                    {static_cast<const double*>(vectors.data()), 3U * npt},
                    {static_cast<const Complex*>(field.data()), npt},
                    {static_cast<const Complex*>(factor.data()), npt}, volume, normalization,
                    work, {force.mutable_data(), 3U * natom}, {energy.mutable_data(), 1U});
            }
            if (status != FormFactorForceStatus::OK) {
                throw py::value_error("calc_field_form_factor 输入非法（status=" +
                                      std::to_string(static_cast<int>(status)) + "）");
            }
            return py::make_tuple(force, energy.at(0));
        },
        py::arg("atom_positions"), py::arg("g_cart"), py::arg("field_g"),
        py::arg("form_factor"), py::arg("volume"), py::arg("normalization") = 1.0,
        "通用 G 空间形式因子力与能量（薄封装既有 C++ 核），返回 (force(natom,3), energy)。");
}

} // namespace adm::binding
