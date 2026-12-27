#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/scf/box_force.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/linear_algebra.h"
#include "adm/scf/pwproj.h"

#include "bindings.h"
#include "span_bridge.h"

// T4（ADR-0039 D1-D5）：9 个热点核原语绑为 CpuCalculationContext 的类方法（名 = C++ 名去
// `context_` 前缀）。本层只做三件事：O(1) 前置校验（Release/NDEBUG 下核内 assert 全失效）→
// 零拷贝借用视图造参 → `py::gil_scoped_release` 后调既有包装。**无编排、无数值、无 fusion**：
// 暖启动旁路 / psi_init 选择 / 残差护栏比较一律留 Python（context_kernels.h:13-17 已裁）。
namespace py = pybind11;

namespace adm::binding {
namespace {

using Complex = std::complex<double>;

void require_ready(bool ready, const char* what) {
    if (!ready) {
        throw std::runtime_error(std::string(what) + " 所需的 prepare_* 尚未完成");
    }
}

void require_k_point(const CpuCalculationContext& context, std::size_t ik, const char* what) {
    require_ready(context.eigensolve_ready(), what);
    require_ready(context.kb_ready(), what);
    if (ik >= context.nk()) {
        throw py::value_error(std::string(what) +
                              " 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
    }
}

std::size_t wave_count(const CpuCalculationContext& context, std::size_t ik) {
    return context.map_wave(ik).ngmax;
}

std::size_t slab_count(const CpuCalculationContext& context) {
    return context.nplane_local() * context.ngrid_x() * context.ngrid_y();
}

// 输入/输出缓冲不得别名（否则核读到已写坏的数据，静默错；ADR-0014 借用契约）。
void require_disjoint(const void* left, std::size_t left_bytes, const void* right,
                      std::size_t right_bytes, const char* names) {
    const std::uintptr_t left_begin = reinterpret_cast<std::uintptr_t>(left);
    const std::uintptr_t right_begin = reinterpret_cast<std::uintptr_t>(right);
    const bool overlap =
        left_begin < right_begin + right_bytes && right_begin < left_begin + left_bytes;
    if (overlap) {
        throw py::value_error(std::string(names) + " 不得别名（输入与输出须为不同缓冲）");
    }
}

void require_stress(const CpuCalculationContext& context, const char* what) {
    if (!context.setup_done()) {
        throw std::runtime_error(std::string(what) + " 须先 setup");
    }
    require_ready(context.eigensolve_ready(), what);
    require_ready(context.kb_ready(), what);
    require_ready(context.forces_ready(), what);
    require_ready(context.stress_ready(), what);
}

// (nb_occ,) 占据数：带数可少不可多（evals 升序前缀），故长度只给上界不给定值。
std::span<const double> band_occupation(const CpuCalculationContext& context, py::handle object,
                                        const char* what) {
    py::array array = checked_array(object, py::dtype::of<double>(), what);
    if (array.ndim() != 1) {
        throw py::value_error(std::string(what) + " 必须是一维数组");
    }
    const auto count = static_cast<std::size_t>(array.size());
    if (count > context.nband()) {
        throw py::value_error(std::string(what) + " 的带数不得超过 nband（" +
                              std::to_string(context.nband()) + "）");
    }
    return {static_cast<const double*>(array.data()), count};
}

// becp (nb_occ, rank) complex：调用方给该物种的列块（hpsi_kb 已归约），本层只验形状。
std::span<const Complex> kb_overlap_span(py::handle object, std::size_t occupied,
                                         std::size_t rank) {
    py::array array = checked_array(object, py::dtype::of<Complex>(), "kb_overlap");
    const bool matches = array.ndim() == 2 &&
                         static_cast<std::size_t>(array.shape(0)) == occupied &&
                         static_cast<std::size_t>(array.shape(1)) == rank;
    if (!matches) {
        throw py::value_error("kb_overlap 形状必须为 (nb_occ, rank_kappa) = (" +
                              std::to_string(occupied) + ", " + std::to_string(rank) + ")");
    }
    return {static_cast<const Complex*>(array.data()), occupied * rank};
}

// 6 分量输出（小量跨界，非热路径）。
std::span<double> stress_output(py::array_t<double>& result) {
    if (result.size() != 6) {
        throw py::value_error("stress_6 输出长度必须为 6");
    }
    return {result.mutable_data(), 6U};
}

// 18f：应力 per-channel 场的扁平借用（C 连续 float64；2-D/3-D 打包均可，元素数须精确）。
// 布局约定与 context_kernels.h 的 18f 段一致：channel/分量 **行主序**（[up, down]、
// [x, y, z]、[up_xyz, down_xyz]）。元素数 = 通道数×slab，slab 由 binding 复算给出。
std::span<const double> stress_flat_field(py::handle object, std::size_t expected,
                                          const char* what) {
    py::array array = checked_array(object, py::dtype::of<double>(), what);
    if (static_cast<std::size_t>(array.size()) != expected) {
        throw py::value_error(std::string(what) + " 的元素数必须为 " +
                              std::to_string(expected) + "，实际 " +
                              std::to_string(static_cast<std::size_t>(array.size())));
    }
    return {static_cast<const double*>(array.data()), expected};
}

BoxHpsiLayout parse_box_layout(const py::object& layout) {
    BoxHpsiLayout result;
    if (layout.is_none()) {
        return result;
    }
    const py::dict entries = py::cast<py::dict>(layout);
    const auto extract = [&entries](const char* key) {
        if (!entries.contains(key)) {
            throw std::invalid_argument(std::string("box_layout 缺少键 ") + key);
        }
        py::array array = py::cast<py::array>(entries[key]);
        auto typed = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(array);
        if (!typed || typed.ndim() != 1) {
            throw std::invalid_argument(std::string("box_layout[") + key + "] 须为 1D int64 数组");
        }
        const auto* data = typed.data();
        return std::vector<std::int64_t>(data, data + typed.size());
    };
    result.flat_index = extract("flat_index");
    result.row_offsets = extract("row_offsets");
    result.row_counts = extract("row_counts");
    return result;
}

} // namespace

void expose_binding_kernels(py::class_<CpuCalculationContext>& wrapper) {
    wrapper
        .def(
            "eigensolve",
            [](CpuCalculationContext& context, std::size_t ik, std::size_t nband,
               double energy_tolerance, std::size_t max_iterations, std::size_t expansion_factor,
               std::size_t max_subspace, double residual_tolerance, std::string strategy,
               bool kb_spherical, py::object box_layout) {
                require_k_point(context, ik, "eigensolve");
                if (nband != context.nband()) {
                    throw py::value_error("eigensolve 的 nband 必须等于 prepare_eigensolve 的值（" +
                                          std::to_string(context.nband()) + "）");
                }
                if (expansion_factor != context.expansion_factor()) {
                    throw py::value_error(
                        "eigensolve 的 expansion_factor 必须等于 prepare_eigensolve 的值（" +
                        std::to_string(context.expansion_factor()) + "）");
                }
                if (!(energy_tolerance > 0.0)) {
                    throw py::value_error("energy_tolerance 必须为正（Hartree）");
                }
                if (!(residual_tolerance > 0.0)) {
                    throw py::value_error("residual_tolerance 必须为正（Hartree）");
                }
                if (max_iterations < 1) {
                    throw py::value_error("max_iterations 至少为 1");
                }
                py::array_t<bool> converged = zeroed_array<bool>(nband);
                std::span<bool> converged_view(converged.mutable_data(), nband);
                py::array_t<double> residual_norms = zeroed_array<double>(nband);
                std::span<double> residual_view(residual_norms.mutable_data(), nband);
                std::size_t niter = 0;
                DavidsonStatus status = DavidsonStatus::BAD_PARAM;
                const BoxHpsiLayout layout = parse_box_layout(box_layout);
                {
                    py::gil_scoped_release release;
                    status = context_eigensolve(
                        context, ik, nband, energy_tolerance, residual_tolerance, max_iterations,
                        expansion_factor, max_subspace, converged_view, residual_view, niter,
                        strategy, kb_spherical, layout);
                }
                return py::make_tuple(status, converged, niter, residual_norms);
            },
            py::arg("ik"), py::arg("nband"), py::arg("energy_tolerance"), py::arg("max_iterations"),
            py::arg("expansion_factor"), py::arg("max_subspace"),
            py::arg("residual_tolerance") = adm::DEFAULT_RESIDUAL_TOLERANCE, py::kw_only(),
            py::arg("strategy") = "canonical", py::arg("kb_spherical") = false,
            py::arg("box_layout") = py::none(),
            "一次 block Davidson（psi_init = wfc(ik)，Ritz 矢量写 wfc_back(ik)）。\n"
            "返回 (status, converged[nband] bool, niter, residual_norms[nband] float64)。\n"
            "**OK 与 NOT_CONVERGED 都在内部已 accept_wfc(ik)**（末轮 Ritz 矢量是有效最佳估计）⇒\n"
            "之后 wfc(ik) 视图须重取；其余非 OK 保持 front 不动。须 setup + prepare_eigensolve +\n"
            "prepare_kb。")
        .def(
            "hpsi",
            [](CpuCalculationContext& context, std::size_t ik, py::handle psi, py::handle result,
               std::string strategy, bool kb_spherical, py::object box_layout) {
                require_k_point(context, ik, "hpsi");
                const std::size_t nband = context.nband();
                const std::size_t ng_w = wave_count(context, ik);
                if (nband < 1) {
                    throw std::runtime_error("hpsi 需要先 prepare_eigensolve");
                }
                const std::span<const Complex> psi_values =
                    const_matrix_span<Complex>(psi, "psi", nband, ng_w);
                const std::span<Complex> result_values =
                    mutable_matrix_span<Complex>(result, "result", nband, ng_w);
                require_disjoint(psi_values.data(), psi_values.size_bytes(), result_values.data(),
                                 result_values.size_bytes(), "psi 与 result");
                DenseMatrix psi_view(
                    nband, ng_w, ng_w,
                    std::span<Complex>(const_cast<Complex*>(psi_values.data()), nband * ng_w));
                DenseMatrix result_view(nband, ng_w, ng_w, result_values);
                const BoxHpsiLayout layout = parse_box_layout(box_layout);
                {
                    py::gil_scoped_release release;
                    context_hpsi(context, ik, psi_view, result_view, strategy, kb_spherical, layout);
                }
            },
            py::arg("ik"), py::arg("psi"), py::arg("result"), py::kw_only(),
            py::arg("strategy") = "canonical", py::arg("kb_spherical") = false,
            py::arg("box_layout") = py::none(),
            "独立 Hψ 作用：result ← H·psi（两者均 (nband, ng_w(ik)) complex128 C 连续）。\n"
            "暖启动 RR 典型用法：hpsi(ik, wfc(ik), hpsi_apply(ik))。重叠写的结果缓冲当前非驻留\n"
            "（psi/result 指针范围相交即 ValueError）。须 setup + prepare_eigensolve + "
            "prepare_kb。")
        .def(
            "rayleigh_ritz",
            [](CpuCalculationContext& context, std::size_t ik, std::size_t nband) {
                require_k_point(context, ik, "rayleigh_ritz");
                if (nband != context.nband()) {
                    throw py::value_error(
                        "rayleigh_ritz 的 nband 必须等于 prepare_eigensolve 的值（" +
                        std::to_string(context.nband()) + "）");
                }
                py::array_t<double> evals = zeroed_array<double>(nband);
                py::array_t<double> evals_all = zeroed_array<double>(nband);
                py::array_t<Complex> vcc = zeroed_matrix<Complex>(nband, nband);
                py::array_t<Complex> hcc = zeroed_matrix<Complex>(nband, nband);
                py::array_t<Complex> scc = zeroed_matrix<Complex>(nband, nband);
                py::array_t<Complex> subspace_product = zeroed_matrix<Complex>(nband, nband);
                py::array_t<Complex> evecs_all = zeroed_matrix<Complex>(nband, nband);
                py::array_t<Complex> work = zeroed_array<Complex>(diagonalize_work_size(nband));
                py::array_t<double> real_work =
                    zeroed_array<double>(diagonalize_real_work_size(nband));

                const std::size_t square = nband * nband;
                DenseMatrix vcc_view(nband, nband, nband,
                                     std::span<Complex>(vcc.mutable_data(), square));
                DenseMatrix hcc_view(nband, nband, nband,
                                     std::span<Complex>(hcc.mutable_data(), square));
                DenseMatrix scc_view(nband, nband, nband,
                                     std::span<Complex>(scc.mutable_data(), square));
                DenseMatrix product_view(
                    nband, nband, nband,
                    std::span<Complex>(subspace_product.mutable_data(), square));
                DenseMatrix evecs_view(nband, nband, nband,
                                       std::span<Complex>(evecs_all.mutable_data(), square));
                std::span<double> evals_view(evals.mutable_data(), nband);
                std::span<double> evals_all_view(evals_all.mutable_data(), nband);
                std::span<Complex> work_view(work.mutable_data(),
                                             static_cast<std::size_t>(work.size()));
                std::span<double> real_work_view(real_work.mutable_data(),
                                                 static_cast<std::size_t>(real_work.size()));

                RayleighRitzStatus status = RayleighRitzStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_rayleigh_ritz(context, ik, nband, evals_view, vcc_view,
                                                   hcc_view, scc_view, product_view, evals_all_view,
                                                   evecs_view, work_view, real_work_view);
                }
                return py::make_tuple(status, evals, evals_all, evecs_all);
            },
            py::arg("ik"), py::arg("nband"),
            "一次子空间 Rayleigh-Ritz（psi = wfc(ik) front，hpsi = hpsi_apply(ik) ⇒ 调用前须\n"
            "先 hpsi(ik, wfc(ik), hpsi_apply(ik))）。**不自动 accept**（RR 契约）。\n"
            "返回 (status, evals[nband], evals_all[nband], evecs_all[nband,nband])；\n"
            "vcc/hcc/scc/subspace_product/work/real_work 是绑定层临时 numpy，不驻留。")
        .def(
            "accept_wfc",
            [](CpuCalculationContext& context, std::size_t ik) {
                require_k_point(context, ik, "accept_wfc");
                py::gil_scoped_release release;
                context_accept_wfc(context, ik);
            },
            py::arg("ik"),
            "把 wfc_back(ik) 提升为 front（奇偶换指针，无数值）。**调用后 wfc(ik) 视图须重取**。")
        .def(
            "rho_from_wfc",
            [](CpuCalculationContext& context, std::size_t ik, py::handle wfc_borrowed,
               py::handle occupation) {
                require_ready(context.eigensolve_ready(), "rho_from_wfc");
                if (ik >= context.nk()) {
                    throw py::value_error(
                        "rho_from_wfc 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
                }
                const std::size_t ng_w = wave_count(context, ik);
                py::array occupation_array =
                    checked_array(occupation, py::dtype::of<double>(), "occupation");
                if (occupation_array.ndim() != 1 || occupation_array.size() < 1) {
                    throw py::value_error("occupation 必须是长度 ≥1 的一维 float64 数组");
                }
                const std::size_t nb_occ = static_cast<std::size_t>(occupation_array.size());
                if (nb_occ > context.nband()) {
                    throw py::value_error("occupation 长度（占据带数）不得超过 nband（" +
                                          std::to_string(context.nband()) + "）");
                }
                const std::span<const double> occupation_values(
                    static_cast<const double*>(occupation_array.data()), nb_occ);
                const std::span<const Complex> wfc_values =
                    const_matrix_span<Complex>(wfc_borrowed, "wfc_borrowed", nb_occ, ng_w);
                {
                    py::gil_scoped_release release;
                    context_rho_from_wfc(context, ik, wfc_values, occupation_values);
                }
            },
            py::arg("ik"), py::arg("wfc_borrowed"), py::arg("occupation"),
            "单 k 价密度 → 覆盖写驻留 rho_grid()。wfc_borrowed 是 (nb_occ, ng_w(ik)) complex128\n"
            "C 连续（典型 = wfc(ik)[:nb_occ] 零拷切片），occupation 是 float64 (nb_occ,)。")
        .def(
            "potential_grid",
            [](CpuCalculationContext& context) {
                require_ready(context.potential_ready(), "potential_grid");
                py::gil_scoped_release release;
                context_potential_grid(context);
            },
            "三势 assembly：V(r) ← V_H(G) + V_loc(G) + V_xc(r)（全驻留，无参数）。\n"
            "返回后 vxc_g() 持 V(G)。须先 prepare_potential 并由 Python 填好三个 staging。")
        .def(
            "grid_to_g",
            [](CpuCalculationContext& context, py::handle field_grid, py::handle field_g) {
                if (!context.setup_done()) {
                    throw std::runtime_error("grid_to_g 须先 setup");
                }
                const std::size_t slab = slab_count(context);
                const std::size_t ng_density = context.ng_local_density();
                const std::span<const Complex> grid_values =
                    const_flat_span<Complex>(field_grid, "field_grid", slab);
                const std::span<Complex> g_values =
                    mutable_flat_span<Complex>(field_g, "field_g", ng_density);
                require_disjoint(grid_values.data(), grid_values.size_bytes(), g_values.data(),
                                 g_values.size_bytes(), "field_grid 与 field_g");
                {
                    py::gil_scoped_release release;
                    context_grid_to_g(context, grid_values, g_values);
                }
            },
            py::arg("field_grid"), py::arg("field_g"),
            "density 布局实空间 → 倒空间（= fftn/npt）。典型 rho_complex() → rho_g()。")
        .def(
            "g_to_grid",
            [](CpuCalculationContext& context, py::handle field_g, py::handle field_grid) {
                if (!context.setup_done()) {
                    throw std::runtime_error("g_to_grid 须先 setup");
                }
                const std::size_t slab = slab_count(context);
                const std::size_t ng_density = context.ng_local_density();
                const std::span<const Complex> g_values =
                    const_flat_span<Complex>(field_g, "field_g", ng_density);
                const std::span<Complex> grid_values =
                    mutable_flat_span<Complex>(field_grid, "field_grid", slab);
                require_disjoint(g_values.data(), g_values.size_bytes(), grid_values.data(),
                                 grid_values.size_bytes(), "field_g 与 field_grid");
                {
                    py::gil_scoped_release release;
                    context_g_to_grid(context, g_values, grid_values);
                }
            },
            py::arg("field_g"), py::arg("field_grid"),
            "density 布局倒空间 → 实空间（= npt·ifftn）。典型 rho_g() → rho_complex()。")
        .def(
            "forces",
            [](CpuCalculationContext& context, py::handle species_index,
               py::handle angular_by_species, py::handle presence, py::handle occupations_by_k,
               py::handle kweights, double alpha) {
                if (!context.setup_done()) {
                    throw std::runtime_error("forces 须先 setup");
                }
                require_ready(context.eigensolve_ready(), "forces");
                require_ready(context.kb_ready(), "forces");
                require_ready(context.forces_ready(), "forces");
                const std::size_t nk = context.nk();
                const std::size_t natom = context.forces_natom();
                const std::size_t nspecies = context.forces_nspecies();

                const std::vector<std::span<const int>> angular =
                    const_flat_spans<int>(angular_by_species, "angular_by_species");
                if (angular.size() != nspecies) {
                    throw py::value_error(
                        "angular_by_species 的物种数必须等于 prepare_forces 的（" +
                        std::to_string(nspecies) + "）");
                }
                const std::span<const std::uint8_t> presence_values =
                    const_flat_span<std::uint8_t>(presence, "presence", nspecies);
                py::array species_array =
                    checked_array(species_index, py::dtype::of<std::int32_t>(), "species_index");
                if (species_array.ndim() != 1) {
                    throw py::value_error("species_index 必须是一维 int32 数组");
                }
                if (species_array.size() != 0 &&
                    static_cast<std::size_t>(species_array.size()) != natom) {
                    throw py::value_error("species_index 长度必须为 0（单物种）或 natom（" +
                                          std::to_string(natom) + "）");
                }
                const std::span<const std::int32_t> species_values(
                    static_cast<const std::int32_t*>(species_array.data()),
                    static_cast<std::size_t>(species_array.size()));

                const std::vector<std::span<const double>> occupations =
                    const_flat_spans<double>(occupations_by_k, "occupations_by_k");
                if (occupations.size() != nk) {
                    throw py::value_error("occupations_by_k 的 k 点数必须等于 nk（" +
                                          std::to_string(nk) + "）");
                }
                for (const std::span<const double> occupied : occupations) {
                    if (occupied.size() > context.nband()) {
                        throw py::value_error("occupations_by_k 每个 k 的占据带数不得超过 nband（" +
                                              std::to_string(context.nband()) + "）");
                    }
                }
                const std::span<const double> kweight_values =
                    const_flat_span<double>(kweights, "kweights", nk);
                py::array_t<double> force_result = zeroed_matrix<double>(natom, 3);
                std::span<double> force_values(force_result.mutable_data(), 3 * natom);

                ForcesStatus status = ForcesStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_forces(context, species_values, angular, presence_values,
                                            occupations, kweight_values, alpha, force_values);
                }
                return py::make_tuple(status, force_result);
            },
            py::arg("species_index"), py::arg("angular_by_species"), py::arg("presence"),
            py::arg("occupations_by_k"), py::arg("kweights"), py::arg("alpha"),
            "总 Hellmann-Feynman 力（逐物种 mask-scatter/Ewald/KB 全在核内）。\n"
            "输入均为零拷贝借用：species_index int32（空=单物种）、angular_by_species\n"
            "list[int32]、presence uint8、occupations_by_k list[float64]（外长 nk）、kweights\n"
            "float64 (nk,)。返回 (status, force_result[natom,3] Hartree/Bohr)。\n"
            "**ρ_total 约定**：调用前 Python 把累加价密度写进 rho_grid()。")

        // ---- ADR-0085 D4（W4-2）：自洽盒力（threads 轨主入口 + 分项调试）-------------------
        .def(
            "box_hamiltonian_forces",
            [](CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
               py::object box_layout, py::handle band_weights, double alpha) {
                if (!context.setup_done()) {
                    throw std::runtime_error("box_hamiltonian_forces 须先 setup");
                }
                require_ready(context.eigensolve_ready(), "box_hamiltonian_forces");
                require_ready(context.kb_ready(), "box_hamiltonian_forces");
                require_ready(context.forces_ready(), "box_hamiltonian_forces");
                require_ready(context.potential_ready(), "box_hamiltonian_forces");
                require_ready(context.rho_ready(), "box_hamiltonian_forces");
                require_ready(context.box_cache_ready(), "box_hamiltonian_forces");
                require_ready(context.vloc_lr_ready(), "box_hamiltonian_forces");
                if (ik >= context.nk()) {
                    throw py::value_error("box_hamiltonian_forces 的 ik 越界（nk = " +
                                          std::to_string(context.nk()) + "）");
                }
                py::array weights_array =
                    checked_array(band_weights, py::dtype::of<double>(), "band_weights");
                if (weights_array.ndim() != 1) {
                    throw py::value_error("box_hamiltonian_forces 的 band_weights 须为一维 float64");
                }
                const std::size_t band_count = static_cast<std::size_t>(weights_array.size());
                if (band_count > context.nband()) {
                    throw py::value_error("band_weights 长度不得超过 nband（" +
                                          std::to_string(context.nband()) + "）");
                }
                const std::span<const double> weights(static_cast<const double*>(weights_array.data()),
                                                      band_count);
                const BoxHpsiLayout layout = parse_box_layout(box_layout);
                const std::size_t natom = context.forces_natom();
                py::array_t<double> force_result = zeroed_matrix<double>(natom, 3);
                std::span<double> force_values(force_result.mutable_data(), 3 * natom);
                const BoxForceStatus status = calc_box_hamiltonian_forces(
                    context, ik, kb_spherical, layout, weights, alpha, force_values);
                return py::make_tuple(static_cast<int>(status), force_result);
            },
            py::arg("ik"), py::arg("kb_spherical"), py::arg("box_layout"), py::arg("band_weights"),
            py::arg("alpha"),
            "自洽盒力（ADR-0085 D4）：F_sr + F_kb + F_lr + F_ewald，返回 (status, force[natom,3])。\n"
            "读取驻留 wfc(ik) 前 band_weights.size() 带与驻留盒表/密度谱/KB 耦合块；"
            "F_sr/F_kb 属主域核算本地部分和后单次 (3·natom) allreduce。")
        .def(
            "box_hamiltonian_forces_parts",
            [](CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
               py::object box_layout, py::handle band_weights, double alpha) {
                if (!context.setup_done()) {
                    throw std::runtime_error("box_hamiltonian_forces_parts 须先 setup");
                }
                require_ready(context.eigensolve_ready(), "box_hamiltonian_forces_parts");
                require_ready(context.kb_ready(), "box_hamiltonian_forces_parts");
                require_ready(context.forces_ready(), "box_hamiltonian_forces_parts");
                require_ready(context.potential_ready(), "box_hamiltonian_forces_parts");
                require_ready(context.rho_ready(), "box_hamiltonian_forces_parts");
                require_ready(context.box_cache_ready(), "box_hamiltonian_forces_parts");
                require_ready(context.vloc_lr_ready(), "box_hamiltonian_forces_parts");
                if (ik >= context.nk()) {
                    throw py::value_error("box_hamiltonian_forces_parts 的 ik 越界");
                }
                py::array weights_array =
                    checked_array(band_weights, py::dtype::of<double>(), "band_weights");
                if (weights_array.ndim() != 1) {
                    throw py::value_error("band_weights 须为一维 float64");
                }
                const std::size_t band_count = static_cast<std::size_t>(weights_array.size());
                if (band_count > context.nband()) {
                    throw py::value_error("band_weights 长度不得超过 nband");
                }
                const std::span<const double> weights(
                    static_cast<const double*>(weights_array.data()), band_count);
                const BoxHpsiLayout layout = parse_box_layout(box_layout);
                const std::size_t natom = context.forces_natom();
                py::array_t<double> total = zeroed_matrix<double>(natom, 3);
                py::array_t<double> short_part = zeroed_matrix<double>(natom, 3);
                py::array_t<double> kb_part = zeroed_matrix<double>(natom, 3);
                py::array_t<double> long_part = zeroed_matrix<double>(natom, 3);
                py::array_t<double> ewald_part = zeroed_matrix<double>(natom, 3);
                std::span<double> total_values(total.mutable_data(), 3 * natom);
                std::span<double> short_values(short_part.mutable_data(), 3 * natom);
                std::span<double> kb_values(kb_part.mutable_data(), 3 * natom);
                std::span<double> long_values(long_part.mutable_data(), 3 * natom);
                std::span<double> ewald_values(ewald_part.mutable_data(), 3 * natom);
                const BoxForceStatus status = calc_box_forces_parts(
                    context, ik, kb_spherical, layout, weights, alpha, total_values, short_values,
                    kb_values, long_values, ewald_values);
                return py::make_tuple(static_cast<int>(status), total, short_part, kb_part,
                                      long_part, ewald_part);
            },
            py::arg("ik"), py::arg("kb_spherical"), py::arg("box_layout"), py::arg("band_weights"),
            py::arg("alpha"),
            "自洽盒力分项调试版：返回 (status, total, F_sr, F_kb, F_lr, F_ewald) 六个量"
            "（各 (natom,3) Hartree/Bohr）。")

        // ---- ADR-0085 D5（W5）：自洽盒应力三项（threads 轨主入口 + 分项调试）---------------
        .def(
            "box_hamiltonian_stress",
            [](CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
               py::object box_layout, py::handle band_weights) {
                if (!context.setup_done()) {
                    throw std::runtime_error("box_hamiltonian_stress 须先 setup");
                }
                require_ready(context.eigensolve_ready(), "box_hamiltonian_stress");
                require_ready(context.kb_ready(), "box_hamiltonian_stress");
                require_ready(context.forces_ready(), "box_hamiltonian_stress");
                require_ready(context.potential_ready(), "box_hamiltonian_stress");
                require_ready(context.rho_ready(), "box_hamiltonian_stress");
                require_ready(context.box_cache_ready(), "box_hamiltonian_stress");
                require_ready(context.vloc_lr_ready(), "box_hamiltonian_stress");
                require_ready(context.stress_ready(), "box_hamiltonian_stress");
                require_ready(context.pwproj_ready(), "box_hamiltonian_stress");
                if (ik >= context.nk()) {
                    throw py::value_error("box_hamiltonian_stress 的 ik 越界（nk = " +
                                          std::to_string(context.nk()) + "）");
                }
                py::array weights_array =
                    checked_array(band_weights, py::dtype::of<double>(), "band_weights");
                if (weights_array.ndim() != 1) {
                    throw py::value_error("box_hamiltonian_stress 的 band_weights 须为一维 float64");
                }
                const std::size_t band_count = static_cast<std::size_t>(weights_array.size());
                if (band_count > context.nband()) {
                    throw py::value_error("band_weights 长度不得超过 nband（" +
                                          std::to_string(context.nband()) + "）");
                }
                const std::span<const double> weights(
                    static_cast<const double*>(weights_array.data()), band_count);
                const BoxHpsiLayout layout = parse_box_layout(box_layout);
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values(stress_6.mutable_data(), 6);
                const BoxForceStatus status = calc_box_hamiltonian_stress(
                    context, ik, kb_spherical, layout, weights, values);
                return py::make_tuple(static_cast<int>(status), stress_6);
            },
            py::arg("ik"), py::arg("kb_spherical"), py::arg("box_layout"), py::arg("band_weights"),
            "自洽盒应力三项（ADR-0085 D5）：S_sr_box + S_kb_box + S_lr，返回 (status, Voigt 6)。\n"
            "读取驻留 wfc(ik) 前 band_weights.size() 带与驻留盒表/密度谱/KB 耦合块/应力 staging；"
            "SR/KB 属主域核算本地部分和后单次 12 元 allreduce，S_lr 逐物种 calc_stress_local 同源组装。")
        .def(
            "box_hamiltonian_stress_parts",
            [](CpuCalculationContext& context, std::size_t ik, bool kb_spherical,
               py::object box_layout, py::handle band_weights) {
                if (!context.setup_done()) {
                    throw std::runtime_error("box_hamiltonian_stress_parts 须先 setup");
                }
                require_ready(context.eigensolve_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.kb_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.forces_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.potential_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.rho_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.box_cache_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.vloc_lr_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.stress_ready(), "box_hamiltonian_stress_parts");
                require_ready(context.pwproj_ready(), "box_hamiltonian_stress_parts");
                if (ik >= context.nk()) {
                    throw py::value_error("box_hamiltonian_stress_parts 的 ik 越界");
                }
                py::array weights_array =
                    checked_array(band_weights, py::dtype::of<double>(), "band_weights");
                if (weights_array.ndim() != 1) {
                    throw py::value_error("band_weights 须为一维 float64");
                }
                const std::size_t band_count = static_cast<std::size_t>(weights_array.size());
                if (band_count > context.nband()) {
                    throw py::value_error("band_weights 长度不得超过 nband");
                }
                const std::span<const double> weights(
                    static_cast<const double*>(weights_array.data()), band_count);
                const BoxHpsiLayout layout = parse_box_layout(box_layout);
                py::array_t<double> total = zeroed_array<double>(6);
                py::array_t<double> short_part = zeroed_array<double>(6);
                py::array_t<double> kb_part = zeroed_array<double>(6);
                py::array_t<double> long_part = zeroed_array<double>(6);
                const BoxForceStatus status = calc_box_stress_parts(
                    context, ik, kb_spherical, layout, weights,
                    std::span<double>(total.mutable_data(), 6),
                    std::span<double>(short_part.mutable_data(), 6),
                    std::span<double>(kb_part.mutable_data(), 6),
                    std::span<double>(long_part.mutable_data(), 6));
                return py::make_tuple(static_cast<int>(status), total, short_part, kb_part,
                                      long_part);
            },
            py::arg("ik"), py::arg("kb_spherical"), py::arg("box_layout"), py::arg("band_weights"),
            "自洽盒应力分项调试版：返回 (status, total, S_sr_box, S_kb_box, S_lr) 五个 Voigt 6"
            "（各 Hartree/Bohr³，拉伸正）。")

        // ---- T3c-4b：应力七分项（逐 k 两项 + 全局五项）。数值核零改，k 权重/求和在 Python ----
        .def(
            "stress_kinetic",
            [](CpuCalculationContext& context, std::size_t ik, py::handle occupation) {
                require_stress(context, "stress_kinetic");
                if (ik >= context.nk()) {
                    throw py::value_error("stress_kinetic 的 ik 越界（nk = " +
                                          std::to_string(context.nk()) + "）");
                }
                const std::span<const double> occupied =
                    band_occupation(context, occupation, "occupation");
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_kinetic(context, ik, occupied, values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("ik"), py::arg("occupation"),
            "动能应力项（单 k；本 rank 球内 Σ_G 2(G+k)_i(G+k)_j|∇c|²/…，随核内 6 分量 allreduce）。\n"
            "occupation float64 (nb_occ,) f_nk（零拷贝；f = 0 的带核内跳过，k 权重**不**在此乘）。\n"
            "返回 (status, stress_6[6] Hartree/Bohr³)，Voigt 序 xx,yy,zz,yz,xz,xy。")

        .def(
            "stress_nonlocal",
            [](CpuCalculationContext& context, std::size_t ik, py::handle occupation,
               py::handle angular_by_species, py::handle kb_overlap, std::size_t kappa) {
                require_stress(context, "stress_nonlocal");
                if (ik >= context.nk()) {
                    throw py::value_error("stress_nonlocal 的 ik 越界（nk = " +
                                          std::to_string(context.nk()) + "）");
                }
                if (kappa >= context.stress_nspecies()) {
                    throw py::value_error("stress_nonlocal 的 kappa 越界（nspecies = " +
                                          std::to_string(context.stress_nspecies()) + "）");
                }
                const std::span<const double> occupied =
                    band_occupation(context, occupation, "occupation");
                const std::vector<std::span<const std::int32_t>> angular =
                    const_flat_spans<std::int32_t>(angular_by_species, "angular_by_species");
                if (angular.size() != 1U) {
                    throw py::value_error("angular_by_species 必须是单元素 list（物种 kappa 自己的"
                                          "投影子列表）");
                }
                const std::span<const std::int32_t> angular_values = angular.front();
                require_ready(context.pwproj_ready(),
                              "stress_nonlocal（pwproj F 组径向表；25d-3b threads 消费 F 组）");
                if (kappa >= context.pwproj_nspecies()) {
                    throw py::value_error("stress_nonlocal 的 kappa 超出 pwproj 物种数（" +
                                          std::to_string(context.pwproj_nspecies()) + "）");
                }
                if (angular_values.size() != context.stress_projector_count(kappa)) {
                    throw py::value_error(
                        "angular_by_species[0] 长度必须为物种 kappa 的 nproj（" +
                        std::to_string(context.stress_projector_count(kappa)) + "），实际 " +
                        std::to_string(angular_values.size()));
                }
                // 行序契约（25f-2）：angular_by_species 的行序唯一来源是 mapping 通道序——
                // 即 init_pwproj_tables 从 AtomicRadialFlattenedMapping 显式下行并已驻留的
                // F 组通道表（l 升序 → 每 l 的 nrdl 个 irdl）；不符即 ValueError（禁静默错位）。
                const std::span<const int> channels = context.pwproj_angular_momenta(kappa);
                if (channels.size() != angular_values.size()) {
                    throw py::value_error(
                        "stress_nonlocal 的 F 组通道数 " + std::to_string(channels.size()) +
                        " 与 stress 槽位 nproj " + std::to_string(angular_values.size()) +
                        " 不一致（须先 allocate_pwproj 再 allocate_stress）");
                }
                for (std::size_t row = 0; row < angular_values.size(); ++row) {
                    if (angular_values[row] != static_cast<std::int32_t>(channels[row])) {
                        throw py::value_error(
                            "angular_by_species[0] 行序须等于 mapping 通道序（pwproj F 组通道表，"
                            "由 init_pwproj_tables 显式提供）：第 " +
                            std::to_string(row) + " 项 " + std::to_string(angular_values[row]) +
                            " != " + std::to_string(channels[row]));
                    }
                }
                const std::span<const Complex> overlap = kb_overlap_span(
                    kb_overlap, occupied.size(), context.stress_kb_rank(kappa));
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_nonlocal(
                        context, ik, occupied,
                        std::span<const int>(angular_values.data(), angular_values.size()), overlap,
                        context.kb_c_block(kappa), context.pwproj_radial(kappa),
                        context.pwproj_grid_radius(kappa), context.pwproj_grid_weights(kappa),
                        values, kappa);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("ik"), py::arg("occupation"), py::arg("angular_by_species"),
            py::arg("kb_overlap"), py::arg("kappa") = 0,
            "KB 非局域应力项（单 k；NCPP 口径：positions 取物种 kappa 的 E 组 staging；\n"
            "**径向表取 pwproj F 组**——25d-3b threads 轨统一消费 F 组；**耦合块单核双源**——\n"
            "三轨都取驻留逐物种耦合块 kb_c_block(kappa)（E 组耦合槽 25e-3b 已删）\n"
            "（25f-4，MPI-only 临时态 25e 闭合））。angular_by_species 单元素 = 物种 kappa 的\n"
            "投影子角动量，行序须等于 mapping 通道序（init_pwproj_tables 由 mapping 显式提供\n"
            "并驻留的 F 组通道表；长度或行序不符 ValueError）。kb_overlap = becp_κ (nb_occ,\n"
            "rank_κ) complex（调用方由驻留 wfc 与 kb_p 按物种列块切片得到，核不重算 hpsi_kb）。\n"
            "kappa 缺省 0 = 单物种。返回 (status, stress_6[6])。")

        .def(
            "stress_hartree",
            [](CpuCalculationContext& context, double hartree_energy) {
                require_stress(context, "stress_hartree");
                require_ready(context.rho_ready(), "stress_hartree（ρ(G) 驻留）");
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_hartree(context, hartree_energy, values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("hartree_energy"),
            "Hartree 应力项（全局；ρ(G) 取 rho_g() 驻留，G 球取 stress staging）。\n"
            "hartree_energy = E_H（Hartree）。返回 (status, stress_6[6])。")

        .def(
            "stress_xc",
            [](CpuCalculationContext& context, double exchange_correlation_energy) {
                require_stress(context, "stress_xc");
                require_ready(context.potential_ready(), "stress_xc（V_xc(r) 驻留）");
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_xc(context, exchange_correlation_energy, values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("exchange_correlation_energy"),
            "XC（LDA）应力项（全局；v_xc(r) 取 potential 组 vxc_grid()、ρ_val(r) 取 rho_grid()）。\n"
            "返回 (status, stress_6[6])。")

        .def(
            "stress_local",
            [](CpuCalculationContext& context, double local_energy, std::size_t kappa) {
                require_stress(context, "stress_local");
                require_ready(context.rho_ready(), "stress_local（ρ(G) 驻留）");
                if (kappa >= context.stress_nspecies()) {
                    throw py::value_error("stress_local 的 kappa 越界（nspecies = " +
                                          std::to_string(context.stress_nspecies()) + "）");
                }
                require_ready(context.pwproj_ready(),
                              "stress_local（pwproj F 组径向网格；25d-3b threads 消费 F 组）");
                if (kappa >= context.pwproj_nspecies()) {
                    throw py::value_error("stress_local 的 kappa 超出 pwproj 物种数（" +
                                          std::to_string(context.pwproj_nspecies()) + "）");
                }
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_local(
                        context, local_energy, context.pwproj_grid_radius(kappa),
                        context.pwproj_grid_weights(kappa), values, kappa);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("local_energy"), py::arg("kappa") = 0,
            "局域赝势应力项（全局；S_κ(G)/V_loc,κ(r)/Z_κ 取物种 kappa 的 stress staging，\n"
            "**径向网格取 pwproj F 组**——25d-3b threads 轨统一消费 F 组）。local_energy =\n"
            "E_loc,κ（**逐物种**，喂总 E_loc 会放大 G=0 对角 nspecies 倍）。\n"
            "kappa 缺省 0 = 单物种。返回 (status, stress_6[6])。")

        .def(
            "stress_nlcc",
            [](CpuCalculationContext& context, double nlcc_energy, std::size_t kappa) {
                require_stress(context, "stress_nlcc");
                if (kappa >= context.stress_nspecies()) {
                    throw py::value_error("stress_nlcc 的 kappa 越界（nspecies = " +
                                          std::to_string(context.stress_nspecies()) + "）");
                }
                require_ready(context.pwproj_ready(),
                              "stress_nlcc（pwproj F 组径向网格；25d-3b threads 消费 F 组）");
                if (kappa >= context.pwproj_nspecies()) {
                    throw py::value_error("stress_nlcc 的 kappa 超出 pwproj 物种数（" +
                                          std::to_string(context.pwproj_nspecies()) + "）");
                }
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status =
                        context_stress_nlcc(context, nlcc_energy, context.pwproj_grid_radius(kappa),
                                            context.pwproj_grid_weights(kappa), values, kappa);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("nlcc_energy"), py::arg("kappa") = 0,
            "NLCC 芯密度应力项（实验性；v_xc(G) 取 stress_vxc_g() staging —— 是**纯** V_xc(G)，\n"
            "不是 potential 组组装后的总 V(G)；S_κ(G) 与 ρ_c,κ(r) 取物种 kappa 的 staging，\n"
            "**径向网格取 pwproj F 组**——25d-3b threads 轨统一消费 F 组）。\n"
            "nlcc_energy = E_cc,κ；无芯密度的物种由调用方跳过。返回 (status, stress_6[6])。")

        .def(
            "stress_ewald",
            [](CpuCalculationContext& context, double ewald_reciprocal_energy, double total_charge,
               std::size_t g_count, std::size_t pair_count) {
                require_stress(context, "stress_ewald");
                if (g_count > context.stress_ewald_g_capacity() ||
                    pair_count > context.stress_ewald_pair_capacity()) {
                    throw py::value_error("g_count/pair_count 超出 prepare_stress 分配的 Ewald 容量（" +
                                          std::to_string(context.stress_ewald_g_capacity()) + "/" +
                                          std::to_string(context.stress_ewald_pair_capacity()) + "）");
                }
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_ewald(context, ewald_reciprocal_energy, total_charge,
                                                  g_count, pair_count, values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("ewald_reciprocal_energy"), py::arg("total_charge"), py::arg("g_count"),
            py::arg("pair_count"),
            "Ewald 应力项（全局；S_Z(G)/G 球/pair 表取 stress staging，α 用 prepare_stress 驻留值）。\n"
            "g_count/pair_count 是本 rank 表**实际填充**的条目数（G 球含 G=0 行；pair 已排除 r→0），\n"
            "上界见 stress_ewald_g_capacity/stress_ewald_pair_capacity。返回 (status, stress_6[6])。")

        // ---- 18f：自旋 / GGA 的 XC 应力三项（公式零改；per-channel 场由调用方给）----------
        .def(
            "stress_xc_spin",
            [](CpuCalculationContext& context, double exchange_correlation_energy,
               py::handle vxc_spin, py::handle rho_spin) {
                require_stress(context, "stress_xc_spin");
                const std::size_t slab = slab_count(context);
                const std::span<const double> vxc =
                    stress_flat_field(vxc_spin, 2U * slab, "vxc_spin");
                const std::span<const double> rho =
                    stress_flat_field(rho_spin, 2U * slab, "rho_spin");
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_xc_spin(context, exchange_correlation_energy, vxc, rho,
                                                    values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("exchange_correlation_energy"), py::arg("vxc_spin"), py::arg("rho_spin"),
            "自旋（nspin=2）XC **per-channel 对角**项（全局；消费调用方给的每通道势/密度）。\n"
            "vxc_spin/rho_spin 各长 2·slab，行主序 [up, down]（= (npt, 2) C-order 的转置）。\n"
            "E_xc_total 是**全局标量**（与两块 slab 同一胞）。返回 (status, stress_6[6])。")

        .def(
            "stress_gga_flux",
            [](CpuCalculationContext& context, py::handle flux, py::handle gradient) {
                require_stress(context, "stress_gga_flux");
                const std::size_t slab = slab_count(context);
                const std::span<const double> flux_values =
                    stress_flat_field(flux, 3U * slab, "flux");
                const std::span<const double> gradient_values =
                    stress_flat_field(gradient, 3U * slab, "gradient");
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_gga_flux(context, flux_values, gradient_values,
                                                     values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("flux"), py::arg("gradient"),
            "GGA XC 的 vsigma **通量项**（全局；只做逐格点张量收缩，无 FFT）。\n"
            "flux = A = 2·vsigma·∇ρ 三分量、gradient = ∇ρ 三分量，各长 3·slab、行主序 [x,y,z]。\n"
            "对角项不含在本原语（完整 GGA XC 应力 = stress_xc/spin 对角 + 本项）。\n"
            "返回 (status, stress_6[6])。")

        .def(
            "stress_flux_spin",
            [](CpuCalculationContext& context, py::handle flux, py::handle gradient) {
                require_stress(context, "stress_flux_spin");
                const std::size_t slab = slab_count(context);
                const std::span<const double> flux_values =
                    stress_flat_field(flux, 6U * slab, "flux");
                const std::span<const double> gradient_values =
                    stress_flat_field(gradient, 6U * slab, "gradient");
                py::array_t<double> stress_6 = zeroed_array<double>(6);
                std::span<double> values = stress_output(stress_6);
                StressStatus status = StressStatus::BAD_SHAPE;
                {
                    py::gil_scoped_release release;
                    status = context_stress_flux_spin(context, flux_values, gradient_values,
                                                      values);
                }
                return py::make_tuple(status, stress_6);
            },
            py::arg("flux"), py::arg("gradient"),
            "自旋 GGA XC 的**交叉通道通量项**（全局；消费势管线已算好的 A_up/A_down）。\n"
            "flux/gradient 各长 6·slab，行主序 [up_x, up_y, up_z, down_x, down_y, down_z]。\n"
            "交叉通道 vsigma_ud 无因子 2（系数已由 A 吸收）。返回 (status, stress_6[6])。")

        // ---- wave-14/25c-1：pwproj 投影（⟨G|f⟩ 组装核）驻留原语；无参数、无通信 ----
        .def(
            "pwproj",
            [](CpuCalculationContext& context, std::size_t ik) {
                if (!context.setup_done()) {
                    throw std::runtime_error("pwproj 须先 setup");
                }
                require_ready(context.kb_ready(), "pwproj（g_shifted 驻留）");
                require_ready(context.forces_ready(), "pwproj（positions 驻留）");
                require_ready(context.pwproj_ready(), "pwproj");
                if (ik >= context.nk()) {
                    throw py::value_error(
                        "pwproj 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
                }
                py::gil_scoped_release release;
                context_pwproj(context, ik);
            },
            py::arg("ik"),
            "逐物种 ⟨G+k|f⟩ 投影 → **覆盖写** pwproj_p(ik)（(ng_w(ik), pwproj_column_total())\n"
            "complex128 行主序；列块按物种升序相接，块内 (l,ζ)→m→atom）。消费驻留 g_shifted(ik)\n"
            "（G+k）+ positions() + pwproj staging；scratch 全来自 F 组定尺缓冲，本层零分配、\n"
            "无通信。G+k=0 的 l≥1 列精确 0（内核契约）。须先 prepare_kb/prepare_forces/\n"
            "prepare_pwproj 并由 Python 填好 staging。")

        // ---- wave-14/25d-1：KB 序 P 就地算（pwproj 输出 → 列序置换 → 既有 kb_p(ik)）----
        .def(
            "kb_from_pwproj",
            [](CpuCalculationContext& context, std::size_t ik) {
                if (!context.setup_done()) {
                    throw std::runtime_error("kb_from_pwproj 须先 setup");
                }
                require_ready(context.kb_ready(), "kb_from_pwproj（kb_p 槽）");
                require_ready(context.forces_ready(), "kb_from_pwproj（positions 驻留）");
                require_ready(context.pwproj_ready(), "kb_from_pwproj");
                require_ready(context.kb_from_pwproj_ready(), "kb_from_pwproj（列序置换表）");
                if (ik >= context.nk()) {
                    throw py::value_error(
                        "kb_from_pwproj 的 ik 越界（nk = " + std::to_string(context.nk()) + "）");
                }
                py::gil_scoped_release release;
                context_kb_from_pwproj(context, ik);
            },
            py::arg("ik"),
            "KB 序投影子 P 就地算：先 pwproj(ik)（覆盖写 pwproj_p），再按 prepare_kb_from_pwproj\n"
            "的置换表把列重排进 **既有 kb_p(ik)**（(ng_w(ik), kb_rank) complex128；KB 列序 =\n"
            "物种块升序 → l → m → 该物种原子 → 投影子）。纯索引重排无新数值；C（D_ij）仍由\n"
            "Python 组装 push。零分配、无通信；空球/零秩退化不写。");
}

// wave-14/25b-2：通用 ⟨G|f⟩ 投影核的 free-function 绑定（非 context 方法——本核无驻留状态，
// 入口只做 numpy→span 借用 + 代调用方预分配输出/scratch，数值全在 C++ 核内）。
// 列序与 Python oracle `adm.scf.pwproj.calc_pwproj` 逐列一致，供测试侧对拍。
void expose_pwproj(py::module_& scope) {
    scope.def(
        "calc_pwproj",
        [](py::handle radial_table, py::handle angular_momenta, py::handle radial_indices,
           py::handle atom_positions, py::handle g_shifted, py::handle grid_radius,
           py::handle grid_weights) {
            py::array table = checked_array(radial_table, py::dtype::of<double>(), "radial_table");
            if (table.ndim() != 2) {
                throw py::value_error("radial_table 必须是 (channel_count, grid_size) 二维数组");
            }
            const std::size_t channel_count = static_cast<std::size_t>(table.shape(0));
            const std::size_t grid_size = static_cast<std::size_t>(table.shape(1));

            py::array momenta_array =
                checked_array(angular_momenta, py::dtype::of<int>(), "angular_momenta");
            if (momenta_array.ndim() != 1 ||
                static_cast<std::size_t>(momenta_array.size()) != channel_count) {
                throw py::value_error("angular_momenta 必须是长度 channel_count 的一维 int32 数组");
            }
            py::array indices_array =
                checked_array(radial_indices, py::dtype::of<int>(), "radial_indices");
            if (indices_array.ndim() != 1 ||
                static_cast<std::size_t>(indices_array.size()) != channel_count) {
                throw py::value_error("radial_indices 必须是长度 channel_count 的一维 int32 数组");
            }

            py::array position_array =
                checked_array(atom_positions, py::dtype::of<double>(), "atom_positions");
            if (position_array.ndim() != 2 || position_array.shape(1) != 3) {
                throw py::value_error("atom_positions 必须是 (atom_count, 3) 二维 float64 数组");
            }
            const std::size_t atom_count = static_cast<std::size_t>(position_array.shape(0));

            py::array vector_array = checked_array(g_shifted, py::dtype::of<double>(), "g_shifted");
            if (vector_array.ndim() != 2 || vector_array.shape(1) != 3) {
                throw py::value_error("g_shifted 必须是 (ng, 3) 二维 float64 数组");
            }
            const std::size_t ng = static_cast<std::size_t>(vector_array.shape(0));

            const std::span<const int> momenta(static_cast<const int*>(momenta_array.data()),
                                               channel_count);
            const std::span<const int> indices(static_cast<const int*>(indices_array.data()),
                                               channel_count);
            const std::span<const double> radius =
                const_flat_span<double>(grid_radius, "grid_radius", grid_size);
            const std::span<const double> weights =
                const_flat_span<double>(grid_weights, "grid_weights", grid_size);
            const std::size_t column_count = adm::pwproj_column_count(momenta, atom_count);

            // 绑定层代调用方预分配：输出 + 五条 scratch（核内本身零堆分配，ADR-0019）。
            py::array_t<Complex> projection = zeroed_matrix<Complex>(ng, column_count);
            py::array_t<double> g_norm = zeroed_array<double>(ng);
            py::array_t<double> unit_vectors = zeroed_array<double>(3 * ng);
            py::array_t<double> integrand = zeroed_array<double>(grid_size);
            py::array_t<double> radial_fourier = zeroed_array<double>(ng);
            py::array_t<double> harmonic = zeroed_array<double>(ng);
            {
                py::gil_scoped_release release;
                adm::calc_pwproj(
                    {static_cast<const double*>(table.data()), channel_count * grid_size}, momenta,
                    indices, {static_cast<const double*>(position_array.data()), 3 * atom_count},
                    {static_cast<const double*>(vector_array.data()), 3 * ng}, radius, weights,
                    {g_norm.mutable_data(), ng}, {unit_vectors.mutable_data(), 3 * ng},
                    {integrand.mutable_data(), grid_size}, {radial_fourier.mutable_data(), ng},
                    {harmonic.mutable_data(), ng}, {projection.mutable_data(), ng * column_count});
            }
            return projection;
        },
        py::arg("radial_table"), py::arg("angular_momenta"), py::arg("radial_indices"),
        py::arg("atom_positions"), py::arg("g_shifted"), py::arg("grid_radius"),
        py::arg("grid_weights"),
        "通用 ⟨G|f⟩ 投影系数（ADR-0052 D2；组装层，消费 calc_spherical_harmonic +\n"
        "calc_radial_bessel_transform）。radial_table = (channel_count, grid_size) 的 r·f(r)，\n"
        "angular_momenta/radial_indices = 每通道 (l, ζ)（**须按 (l, ζ) 升序**，乱序 "
        "ValueError），\n"
        "g_shifted = (ng, 3) 的 G+k，grid_radius/grid_weights = UPF 径向网格与 rab。\n"
        "返回 (ng, Σ(2l+1)·atom_count) complex128，列序 (l,ζ) → m → atom；G+k=0 的 l≥1 列精确 0。\n"
        "输出与 scratch 由本层代预分配（核内零分配、无通信）。");
}

} // namespace adm::binding
