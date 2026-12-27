#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "adm/binding/context_kernels.h"
#include "adm/binding/cpu_calculation_context.h"

#include "array_bridge.h"
#include "bindings.h"
#include "span_bridge.h"

// T4（ADR-0039 D1-D5 / :129-143）：把 T2 驻留 scope 的**生命周期/标量/对象/零拷贝视图**
// 暴露成 Python 面。9 个热点核原语在 binding_kernels.cpp（同属本子模块 adm._core.binding）。
// 两条硬约束：①视图一律 owner-as-base（numpy base 链），**不用 keep_alive<0,N>**
// （pybind11 3.1.0 的 SIGSEGV 陷阱，先例 core.cpp:84-86）；②build-py 是 Release/NDEBUG，
// T2/T3 的 assert 守卫全部失效 ⇒ 绑定层对每个入口自做 O(1) 前置校验，把契约翻成 Python
// 异常（先例 core.cpp:61-63 / array_bridge.h:105-106），不崩也不静默拷贝。
namespace py = pybind11;

namespace adm::binding {
namespace {

using Complex = std::complex<double>;

void require_setup(const CpuCalculationContext& context, const char* what) {
    if (!context.setup_done()) {
        throw std::runtime_error(std::string(what) + " 须先 setup");
    }
}

void require_ready(bool ready, const char* what) {
    if (!ready) {
        throw std::runtime_error(std::string(what) + " 所需的 prepare_* 尚未完成");
    }
}

void require_bounds(std::size_t index, std::size_t count, const char* what) {
    if (index >= count) {
        throw py::value_error(std::string(what) + " = " + std::to_string(index) + " 越界（上界 " +
                              std::to_string(count) + "）");
    }
}

// U1：可选一维 float64 数组 → std::vector（None ⇒ 空）；返回拷贝数组给显式读回访问器。
std::vector<double> optional_flat_vector(const py::handle& object, const char* name) {
    if (object.is_none()) {
        return {};
    }
    py::array array = checked_array(object, py::dtype::of<double>(), name);
    if (array.ndim() != 1) {
        throw py::value_error(std::string(name) + " 须为一维 float64 数组");
    }
    const auto* data = static_cast<const double*>(array.data());
    return std::vector<double>(data, data + static_cast<std::size_t>(array.size()));
}

py::array_t<double> copy_double_array(std::span<const double> values) {
    py::array_t<double> result(values.size());
    if (!values.empty()) {
        std::copy(values.begin(), values.end(), result.mutable_data());
    }
    return result;
}

// 本 rank 的 ng_w(ik)。调用前必须已校验 ik 界（map_wave 的 assert 在 Release 下失效）。
std::size_t wave_count(const CpuCalculationContext& context, std::size_t ik) {
    return context.map_wave(ik).ngmax;
}

// 一维零拷贝视图：owner（= scope 的 Python 对象）成为数组 base，故 scope 不会早于视图释放。
py::array flat_view(py::object owner, const py::dtype& element, void* data, std::size_t count,
                    bool read_only) {
    const py::ssize_t itemsize = element.itemsize();
    py::array result(element, std::vector<py::ssize_t>{static_cast<py::ssize_t>(count)},
                     std::vector<py::ssize_t>{itemsize}, data, owner);
    if (count == 0) {
        // 空 buffer 的 data() 可能是 nullptr，pybind11 此时不复用外部内存也不设 base；
        // 与 array_bridge.h:40-44 同口径先恢复 numpy 默认可写语义；下方 read_only 再收口。
        result.attr("setflags")(true);
    }
    if (read_only) {
        result.attr("setflags")(false);
    }
    return result;
}

// 紧凑行主序二维视图（行步长 = cols·itemsize：断言口径 strides == (ng·16, 16)）；
// 行主序 (nband,ng) 的 .T 即免费的 F 连续 (ng,nband) 视图（ADR-0013/0029 存储序不变）。
py::array matrix_view(py::object owner, const py::dtype& element, void* data, std::size_t rows,
                      std::size_t cols, bool read_only) {
    const py::ssize_t itemsize = element.itemsize();
    py::array result(
        element,
        std::vector<py::ssize_t>{static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)},
        std::vector<py::ssize_t>{static_cast<py::ssize_t>(cols) * itemsize, itemsize}, data, owner);
    if (rows == 0 || cols == 0) {
        result.attr("setflags")(true);
    }
    if (read_only) {
        result.attr("setflags")(false);
    }
    return result;
}

py::array double_flat(py::object owner, std::span<double> values, bool read_only = true) {
    return flat_view(std::move(owner), py::dtype::of<double>(), values.data(), values.size(),
                     read_only);
}

py::array double_flat(py::object owner, std::span<const double> values, bool read_only = true) {
    return flat_view(std::move(owner), py::dtype::of<double>(), const_cast<double*>(values.data()),
                     values.size(), read_only);
}

py::array complex_flat(py::object owner, std::span<Complex> values, bool read_only = true) {
    return flat_view(std::move(owner), py::dtype::of<Complex>(), values.data(), values.size(),
                     read_only);
}

py::array int32_flat(py::object owner, std::span<const std::int32_t> values) {
    return flat_view(std::move(owner), py::dtype::of<std::int32_t>(),
                     const_cast<std::int32_t*>(values.data()), values.size(), true);
}

py::array complex_matrix(py::object owner, std::span<Complex> values, std::size_t rows,
                         std::size_t cols, bool read_only = true) {
    return matrix_view(std::move(owner), py::dtype::of<Complex>(), values.data(), rows, cols,
                       read_only);
}

} // namespace

void expose_binding(py::module_& scope) {
    py::enum_<DavidsonStatus>(scope, "DavidsonStatus",
                              "block Davidson 的返回状态（内核返回状态、不 abort）。")
        .value("OK", DavidsonStatus::OK, "收敛（Ritz 矢量已写回 back 缓冲）。")
        .value("BAD_SHAPE", DavidsonStatus::BAD_SHAPE, "形状/布局守卫失败。")
        .value("BAD_PARAM", DavidsonStatus::BAD_PARAM, "参数非法。")
        .value("RANK_DEFICIENT", DavidsonStatus::RANK_DEFICIENT, "扩增方向秩亏护栏。")
        .value("NOT_IMPLEMENTED", DavidsonStatus::NOT_IMPLEMENTED, "需要 ScaLAPACK。")
        .value("NOT_POSITIVE_DEFINITE", DavidsonStatus::NOT_POSITIVE_DEFINITE, "子空间重叠非正定。")
        .value("SOLVER_FAILED", DavidsonStatus::SOLVER_FAILED, "LAPACK 失败。")
        .value("NOT_CONVERGED", DavidsonStatus::NOT_CONVERGED,
               "达 max_iterations 仍有带未收敛（如实暴露，输出是末轮最佳估计）。");
    py::enum_<RayleighRitzStatus>(scope, "RayleighRitzStatus", "子空间 Rayleigh-Ritz 的返回状态。")
        .value("OK", RayleighRitzStatus::OK, "成功。")
        .value("BAD_SHAPE", RayleighRitzStatus::BAD_SHAPE, "形状/布局守卫失败。")
        .value("NOT_IMPLEMENTED", RayleighRitzStatus::NOT_IMPLEMENTED, "需要 ScaLAPACK。")
        .value("NOT_POSITIVE_DEFINITE", RayleighRitzStatus::NOT_POSITIVE_DEFINITE,
               "子空间重叠非正定。")
        .value("SOLVER_FAILED", RayleighRitzStatus::SOLVER_FAILED, "LAPACK 失败。");
    py::enum_<ForcesStatus>(scope, "ForcesStatus", "总 Hellmann-Feynman 力装配的返回状态。")
        .value("OK", ForcesStatus::OK, "成功。")
        .value("BAD_SHAPE", ForcesStatus::BAD_SHAPE, "span 长度/容量不满足契约。")
        .value("BAD_VALUE", ForcesStatus::BAD_VALUE, "数值入参非法。")
        .value("MISSING_SPECIES_INDEX", ForcesStatus::MISSING_SPECIES_INDEX,
               "多物种但缺 species_index。")
        .value("MISSING_VXC", ForcesStatus::MISSING_VXC, "有芯物种但 vxc_slab 为空。")
        .value("KERNEL_FAILED", ForcesStatus::KERNEL_FAILED, "某个子内核失败。");
    py::enum_<StressStatus>(scope, "StressStatus", "应力分项核的返回状态。")
        .value("OK", StressStatus::OK, "成功。")
        .value("BAD_SHAPE", StressStatus::BAD_SHAPE, "span 长度不满足契约（含 stress_6 非 6）。")
        .value("BAD_VALUE", StressStatus::BAD_VALUE,
               "数值入参非法：体积 ≤ 0/非有限、能量非有限、npt == 0。");

    py::class_<CpuCalculationContext> wrapper(
        scope, "CpuCalculationContext",
        "T010/ADR-0039 D2：CPU 热点核的驻留资源 ownership scope（threads 轨，无通信）。\n"
        "只承所有权/生命周期与机械参数提取，不承领域算法：核仍是 free function 取彼此独立的\n"
        "comm/partition/map/span。零拷贝 numpy 视图以本对象为 base（owner-as-base），但\n"
        "clean()/setup()/prepare_* 会重建驻留缓冲 ⇒ 已导出视图自那时起悬垂（文档化借用契约）。");

    wrapper.def(py::init<>(), "构造（通讯域为 serial 单 rank，ADR-0014）。")
        .def(
            "init",
            [](CpuCalculationContext& context, int n_threads) {
                if (n_threads < 1) {
                    throw py::value_error("n_threads 至少为 1");
                }
                py::gil_scoped_release release;
                context.init(n_threads);
            },
            py::arg("n_threads") = 1,
            "配置 FFTW 全局 planner 的线程数（进程一次，须在 setup 之前；T1 多 session 共享）。")
        .def(
            "setup",
            [](CpuCalculationContext& context, py::handle lattice, double cutoff,
               py::handle k_cart) {
                const std::span<const double> lattice_values =
                    const_flat_span<double>(lattice, "lattice", 9);
                py::array k_array = checked_array(k_cart, py::dtype::of<double>(), "k_cart");
                if (k_array.ndim() != 2 || k_array.shape(1) != 3) {
                    throw py::value_error("k_cart 必须是 (nk, 3) 的 float64 数组（Bohr^-1）");
                }
                if (k_array.shape(0) < 1) {
                    throw py::value_error("k_cart 的 nk 至少为 1");
                }
                if (!(cutoff > 0.0)) {
                    throw py::value_error("cutoff 必须为正（Hartree）");
                }
                const std::span<const double> k_values(static_cast<const double*>(k_array.data()),
                                                       static_cast<std::size_t>(k_array.size()));
                py::gil_scoped_release release;
                context.setup(lattice_values, cutoff, k_values);
            },
            py::arg("lattice"), py::arg("cutoff"), py::arg("k_cart"),
            "备料一次：几何 → 两布局划分/映射/棒表 → FFT 工作区/plans ×2 → 场存储。\n"
            "lattice 9 项行主序（Bohr，list 或 float64 数组）；cutoff Hartree；\n"
            "k_cart (nk,3) float64（Bohr^-1）。任何 setup 都令已 prepare 的组失效。")
        .def(
            "clean", [](CpuCalculationContext& context) { context.clean(); },
            "释放驻留资源（plans 先于工作缓冲）。之后原语抛 RuntimeError（须重 setup+prepare）。")
        .def(
            "prepare_eigensolve",
            [](CpuCalculationContext& context, std::size_t nband, std::size_t expansion_factor) {
                require_setup(context, "prepare_eigensolve");
                if (nband < 1) {
                    throw py::value_error("nband 至少为 1");
                }
                if (expansion_factor < 2) {
                    throw py::value_error("expansion_factor 至少为 2（Davidson 子空间契约）");
                }
                context.prepare_eigensolve(nband, expansion_factor);
            },
            py::arg("nband"), py::arg("expansion_factor"),
            "备料本征求解 A 组工作区（纯尺寸计算 + Buffer 构造，不调数值核）。须 setup 之后。")
        .def(
            "prepare_kb",
            [](CpuCalculationContext& context, py::handle angular_momenta, std::size_t natom) {
                require_setup(context, "prepare_kb");
                if (natom < 1) {
                    throw py::value_error("natom 至少为 1");
                }
                py::array array = checked_array(angular_momenta, py::dtype::of<std::int32_t>(),
                                                "angular_momenta");
                if (array.ndim() != 1 || array.size() < 1) {
                    throw py::value_error(
                        "angular_momenta 必须是长度 ≥1 的一维 int32 数组（逐投影子平铺）");
                }
                const std::span<const int> values(static_cast<const int*>(array.data()),
                                                  static_cast<std::size_t>(array.size()));
                context.prepare_kb(values, natom);
            },
            py::arg("angular_momenta"), py::arg("natom"),
            "备料 B 组（per-k cache 存储 + applier scratch）。rank 由 kb_column_rank 计数。\n"
            "只 own 存储：kinetic/g_shifted/kb_p/耦合块的内容由非热点原语填；KB 耦合以逐物种"
            "块存储（25f-4），prepare_forces 后按物种重划。重入仍清零重划（旧语义：新 KB 分配"
            "须重推耦合；25f-4a）。")
        .def(
            "prepare_rho",
            [](CpuCalculationContext& context) {
                require_setup(context, "prepare_rho");
                context.prepare_rho();
            },
            "备料 ρ staging（ρ_total 实→复 staging，numpy 加宽）。可重入。")
        .def(
            "prepare_potential",
            [](CpuCalculationContext& context) {
                require_setup(context, "prepare_potential");
                context.prepare_potential();
            },
            "备料三势 staging + 组装 scratch。可重入。")
        .def(
            "prepare_forces",
            [](CpuCalculationContext& context, std::size_t natom, py::handle angular_by_species,
               const std::vector<std::size_t>& radial_sizes, py::handle presence,
               py::handle species_index, double cutoff_rho_hartree) {
                require_setup(context, "prepare_forces");
                if (natom < 1) {
                    throw py::value_error("natom 至少为 1");
                }
                if (!(cutoff_rho_hartree > 0.0)) {
                    throw py::value_error("cutoff_rho_hartree 必须为正（Hartree）");
                }
                const std::vector<std::span<const int>> angular =
                    const_flat_spans<int>(angular_by_species, "angular_by_species");
                if (angular.empty()) {
                    throw py::value_error("angular_by_species 至少一项");
                }
                if (radial_sizes.size() != angular.size()) {
                    throw py::value_error("radial_sizes 长度必须等于 angular_by_species 的物种数");
                }
                for (const std::size_t size : radial_sizes) {
                    if (size < 1) {
                        throw py::value_error("radial_sizes 的每一项至少为 1");
                    }
                }
                const std::span<const std::uint8_t> flags =
                    const_flat_span<std::uint8_t>(presence, "presence", angular.size());
                py::array index_array =
                    checked_array(species_index, py::dtype::of<std::int32_t>(), "species_index");
                if (index_array.ndim() != 1 ||
                    (index_array.size() != 0 &&
                     static_cast<std::size_t>(index_array.size()) != natom)) {
                    throw py::value_error("species_index 必须是一维且长度为空或 natom");
                }
                const std::span<const std::int32_t> labels(
                    static_cast<const std::int32_t*>(index_array.data()),
                    static_cast<std::size_t>(index_array.size()));
                context.prepare_forces(natom, angular, radial_sizes, flags, labels,
                                       cutoff_rho_hartree);
            },
            py::arg("natom"), py::arg("angular_by_species"), py::arg("radial_sizes"),
            py::arg("presence"), py::arg("species_index"), py::arg("cutoff_rho_hartree"),
            "备料 D 组：forces scratch + UPF/positions/charges staging + 驻留 span 表。\n"
            "angular_by_species = list[int32]（逐物种角量子数，ragged）；radial_sizes 逐物种\n"
            "径向网格点数；presence uint8（0=无 NLCC）；species_index int32（空=单袋）；\n"
            "cutoff_rho_hartree 为正。须 setup + prepare_eigensolve + prepare_kb 之后。\n"
            "KB 耦合块生命周期（25f-4a）：重入时物种列偏移逐值相同 ⇒ 保留块内容；偏移变更 ⇒\n"
            "清零重划（须重 push）。")

        // ---- 标量访问器（只读状态；未 prepare 时为 0）----
        .def_property_readonly("ngrid_x", &CpuCalculationContext::ngrid_x, "FFT 网格 x 点数。")
        .def_property_readonly("ngrid_y", &CpuCalculationContext::ngrid_y, "FFT 网格 y 点数。")
        .def_property_readonly("ngrid_z", &CpuCalculationContext::ngrid_z, "FFT 网格 z 点数。")
        .def_property_readonly("volume", &CpuCalculationContext::volume, "晶胞体积（Bohr^3）。")
        .def_property_readonly("nk", &CpuCalculationContext::nk, "k 点数。")
        .def_property_readonly("nband", &CpuCalculationContext::nband, "prepare 时的能带数。")
        .def_property_readonly("expansion_factor", &CpuCalculationContext::expansion_factor,
                               "prepare 时的 Davidson 扩增因子。")
        .def_property_readonly("kb_rank", &CpuCalculationContext::kb_rank, "KB 列秩。")
        .def_property_readonly("nplane_local", &CpuCalculationContext::nplane_local,
                               "本 rank 的 z 层数。")
        .def_property_readonly("ng_local_density", &CpuCalculationContext::ng_local_density,
                               "本 rank 的 density 布局 G 行数。")
        .def_property_readonly("setup_done", &CpuCalculationContext::setup_done,
                               "setup 是否已完成。")
        .def_property_readonly("eigensolve_ready", &CpuCalculationContext::eigensolve_ready,
                               "prepare_eigensolve 是否已完成。")
        .def_property_readonly("kb_ready", &CpuCalculationContext::kb_ready,
                               "prepare_kb 是否已完成。")
        .def_property_readonly("rho_ready", &CpuCalculationContext::rho_ready,
                               "prepare_rho 是否已完成。")
        .def_property_readonly("potential_ready", &CpuCalculationContext::potential_ready,
                               "prepare_potential 是否已完成。")
        .def_property_readonly("forces_ready", &CpuCalculationContext::forces_ready,
                               "prepare_forces 是否已完成。")
        .def_property_readonly("forces_natom", &CpuCalculationContext::forces_natom,
                               "prepare_forces 时的原子数。")
        .def_property_readonly("forces_nspecies", &CpuCalculationContext::forces_nspecies,
                               "prepare_forces 时的物种数。")
        .def_property_readonly("forces_cutoff_rho_hartree",
                               &CpuCalculationContext::forces_cutoff_rho_hartree,
                               "prepare_forces 时的电荷密度截断（Hartree）。")

        // ---- 对象访问器（复用已绑类型；reference_internal 绑 lifetime 到本对象）----
        .def_property_readonly("comm", &CpuCalculationContext::comm,
                               py::return_value_policy::reference_internal,
                               "T004 通讯域（serial 单 rank）。")
        .def_property_readonly("partition_wave", &CpuCalculationContext::partition_wave,
                               py::return_value_policy::reference_internal, "T005 波函数布局划分。")
        .def_property_readonly("partition_density", &CpuCalculationContext::partition_density,
                               py::return_value_policy::reference_internal, "T005 密度布局划分。");

    wrapper
        .def(
            "map_wave",
            [](py::object self, std::size_t ik) -> const PlanewaveParallelMapping& {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_setup(context, "map_wave");
                require_bounds(ik, context.nk(), "ik");
                return context.map_wave(ik);
            },
            py::arg("ik"), py::return_value_policy::reference_internal,
            "T003 第 ik 个 k 的本地平面波索引映射（Python 填 kinetic/g_shifted 的来源）。")
        .def(
            "map_density",
            [](py::object self) -> const PlanewaveParallelMapping& {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_setup(context, "map_density");
                return context.map_density();
            },
            py::return_value_policy::reference_internal,
            "T003 density fullmesh 布局的本地索引映射。")

        // ---- 几何只读视图 ----
        .def(
            "reciprocal",
            [](py::object self) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_setup(context, "reciprocal");
                return double_flat(std::move(self), context.reciprocal(), true);
            },
            "倒格基矢 9 项（行主序，Bohr^-1）只读视图。")
        .def(
            "lattice",
            [](py::object self) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_setup(context, "lattice");
                return double_flat(std::move(self), context.lattice(), true);
            },
            "晶格矢量 9 项（行主序，Bohr）只读视图。")
        .def(
            "stick_columns_wave",
            [](py::object self) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_setup(context, "stick_columns_wave");
                return int32_flat(std::move(self), context.stick_columns_wave());
            },
            "波函数布局的 (ix,iy) 棒列表（int32 只读，长 2*ns）。")
        .def(
            "stick_columns_density",
            [](py::object self) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_setup(context, "stick_columns_density");
                return int32_flat(std::move(self), context.stick_columns_density());
            },
            "密度布局的 (ix,iy) 棒列表（int32 只读，长 2*ns）。")

        // ---- 驻留 staging/cache 视图（对外恒只读零拷贝视图，ADR-0072 D5；Python 内部
        //      push 接线经 writeable=True 内部写句柄填；T5 消费）----
        .def(
            "kinetic",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "kinetic");
                require_bounds(ik, context.nk(), "ik");
                return double_flat(std::move(self), context.kinetic(ik), !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的动能对角 |G+k|^2/2（Hartree，长 ng_w(ik)），只读。")
        .def(
            "g_shifted",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "g_shifted");
                require_bounds(ik, context.nk(), "ik");
                const std::span<double> values = context.g_shifted(ik);
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的 G+k 笛卡尔分量 (ng_w(ik), 3)（Bohr^-1），只读。")
        .def(
            "kb_p",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "kb_p");
                require_bounds(ik, context.nk(), "ik");
                const std::size_t rank = context.kb_rank();
                return complex_matrix(std::move(self), context.kb_p(ik), wave_count(context, ik),
                                      rank, !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的 KB 投影子 P (ng_w(ik), kb_rank) complex128，只读。")
        .def(
            "kb_c_block",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "kb_c_block");
                require_bounds(kappa, context.kb_c_block_count(), "kappa");
                const std::size_t rank = context.kb_c_block_rank(kappa);
                return matrix_view(std::move(self), py::dtype::of<double>(),
                                   context.kb_c_block(kappa).data(), rank, rank, true);
            },
            py::arg("kappa"),
            "物种 kappa 的 KB 耦合块 D_κ (rank_κ, rank_κ) float64 零拷贝视图（**单一权威存储**；"
            "跨物种块外恒 0 不物化）。生命周期（25f-4a）：prepare_forces 同偏移重入保内容、异偏移"
            "清零；prepare_kb 重入清零。kappa 缺省场景见 kb_c_block_count()。")
        .def(
            "push_kb_c_block",
            [](CpuCalculationContext& context, std::size_t kappa, py::handle values) {
                require_ready(context.kb_ready(), "push_kb_c_block");
                require_bounds(kappa, context.kb_c_block_count(), "kappa");
                const std::size_t width = context.kb_c_block_rank(kappa);
                py::array array = checked_array(values, py::dtype::of<double>(), "kb_c_block");
                if (static_cast<std::size_t>(array.size()) != width * width) {
                    throw py::value_error("kb_c_block 元素数必须为 rank_κ²（" +
                                          std::to_string(width * width) + "），实际 " +
                                          std::to_string(static_cast<std::size_t>(array.size())));
                }
                context.push_kb_c_block(
                    kappa, std::span<const double>(static_cast<const double*>(array.data()),
                                                   width * width));
            },
            py::arg("kappa"), py::arg("values"),
            "新 push 面（25f-4）：把物种 kappa 的耦合块 D_κ（row-major rank_κ² float64）写进块"
            "存储（小表下行，ADR-0053 D1）。elements 形状任意，C 连续 float64 numpy 数组。")
        .def_property_readonly("kb_c_block_count", &CpuCalculationContext::kb_c_block_count,
                               "KB 耦合块数（prepare_kb 后单块；prepare_forces 后 = 物种数）。")
        .def(
            "rho_complex",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.rho_ready(), "rho_complex");
                return complex_flat(std::move(self), context.rho_complex(), !writeable);
            },
            py::arg("writeable") = false,
            "ρ staging 的复数视图（长本 rank slab = nplane_local*nx*ny），Python 填。")
        .def(
            "vh_g",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vh_g");
                return complex_flat(std::move(self), context.vh_g(), !writeable);
            },
            py::arg("writeable") = false,
            "Hartree 势 V_H(G)（长 ng_local_density），Python 填。")
        .def(
            "vloc_g",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vloc_g");
                return complex_flat(std::move(self), context.vloc_g(), !writeable);
            },
            py::arg("writeable") = false,
            "局域势 V_loc(G)（长 ng_local_density），Python 填。")
        .def(
            "vxc_grid",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vxc_grid");
                return double_flat(std::move(self), context.vxc_grid(), !writeable);
            },
            py::arg("writeable") = false,
            "V_xc(r) 实空间视图（长 slab），Python 填。")
        .def(
            "vxc_complex",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vxc_complex");
                return complex_flat(std::move(self), context.vxc_complex(), !writeable);
            },
            py::arg("writeable") = false,
            "V_xc(r) 的复数 scratch（长 slab，核写）。")
        .def(
            "vxc_g",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vxc_g");
                return complex_flat(std::move(self), context.vxc_g(), !writeable);
            },
            py::arg("writeable") = false,
            "V_xc(G)（长 ng_local_density；context_potential_grid 后持组装结果）。")

        // ---- 场输出 / wfc 视图（Python 填初值、核写后 Python 读）----
        .def(
            "wfc",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "wfc");
                require_bounds(ik, context.nk(), "ik");
                return complex_matrix(std::move(self), context.wfc(ik), context.nband(),
                                      wave_count(context, ik), !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的 front 波函数 (nband, ng_w(ik)) complex128 只读；.T 即 F 连续视图。\n"
            "accept_wfc/eigensolve-OK 会奇偶换指针 ⇒ 之后须重取本视图。")
        .def(
            "wfc_back",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "wfc_back");
                require_bounds(ik, context.nk(), "ik");
                return complex_matrix(std::move(self), context.wfc_back(ik), context.nband(),
                                      wave_count(context, ik), !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的 back 波函数 (nband, ng_w(ik)) complex128 只读。")
        .def(
            "evals",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "evals");
                require_bounds(ik, context.nk(), "ik");
                return double_flat(std::move(self), context.evals(ik), !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的本征值 (nband,)（Hartree，升序）只读。")
        .def(
            "hpsi_apply",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "hpsi_apply");
                require_bounds(ik, context.nk(), "ik");
                return matrix_view(std::move(self), py::dtype::of<Complex>(),
                                   context.hpsi_apply().data(), context.nband(),
                                   wave_count(context, ik), !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "Hψ 驻留缓冲的前缀视图 (nband, ng_w(ik))（暖启动 RR 的 result 目标），只读。")
        .def(
            "rho_grid",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "rho_grid");
                return double_flat(std::move(self), context.rho_grid(), !writeable);
            },
            py::arg("writeable") = false,
            "实空间价密度 ρ(r)（长 slab，Bohr^-3）只读；forces 消费前 Python 写累加价密度。")
        .def(
            "potential_grid_field",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "potential_grid_field");
                return complex_flat(std::move(self), context.potential_grid(), !writeable);
            },
            py::arg("writeable") = false,
            "实空间总势 V(r)（长 slab，Hartree）只读视图（核写走 C++ 内部 span）。\n"
            "命名说明：`potential_grid()` 是 T3b assembly 原语（类方法名 ≡ C++ 名去前缀），\n"
            "故该驻留场访问器加 `_field` 后缀避免同名遮蔽。")
        .def(
            "rho_g",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "rho_g");
                return complex_flat(std::move(self), context.rho_g(), !writeable);
            },
            py::arg("writeable") = false,
            "倒空间密度 ρ(G)（长 ng_local_density）只读。")

        // ---- D-staging（forces 备料；ragged 逐物种表返回 flat 一维视图）----
        .def(
            "positions",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "positions");
                return matrix_view(std::move(self), py::dtype::of<double>(),
                                   context.positions().data(), context.forces_natom(), 3,
                                   !writeable);
            },
            py::arg("writeable") = false,
            "原子位置 (natom, 3)（Bohr）只读。")
        .def(
            "charges",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "charges");
                return double_flat(std::move(self), context.charges(), !writeable);
            },
            py::arg("writeable") = false,
            "逐原子价电荷 (natom,) 只读。")
        .def(
            "vloc_form_factor",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "vloc_form_factor");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return complex_flat(std::move(self), context.vloc_form_factor(kappa), !writeable);
            },
            py::arg("kappa"),
            py::arg("writeable") = false,
            "物种 kappa 的局域形状因子 V_loc(G)（长 ng_local_density，Hartree）只读。")
        .def(
            "core_form_factor",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "core_form_factor");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return complex_flat(std::move(self), context.core_form_factor(kappa), !writeable);
            },
            py::arg("kappa"),
            py::arg("writeable") = false,
            "物种 kappa 的芯形状因子（长 ng_local_density；presence=0 的物种恒为空）只读。")

        // ---- T3c-4b：stress 备料 + staging 视图（只 own 存储，内容由 Python 填）----
        .def(
            "prepare_stress",
            [](CpuCalculationContext& context, double alpha, std::size_t nspecies) {
                require_setup(context, "prepare_stress");
                require_ready(context.eigensolve_ready(), "prepare_stress");
                require_ready(context.kb_ready(), "prepare_stress");
                require_ready(context.forces_ready(), "prepare_stress");
                // 25e-3b：D 径向四槽删除后逐物种槽位定尺只剩 pwproj F 组来源（反推兜底退役）⇒
                // 前置守卫（C++ prepare_stress 断言兜底，此处转译成可捕获的 RuntimeError）。
                require_ready(context.pwproj_ready(), "prepare_stress（pwproj F 组径向表定尺）");
                if (!(alpha > 0.0)) {
                    throw py::value_error("alpha 必须为正（Bohr^-2；Ewald pair 列表容量上界）");
                }
                if (nspecies == 0U) {
                    throw py::value_error("nspecies 至少为 1（逐物种 staging 槽数）");
                }
                if (nspecies != context.forces_nspecies()) {
                    throw py::value_error(
                        "nspecies 必须等于 prepare_forces 的物种数（当前 " +
                        std::to_string(context.forces_nspecies()) + "，收到 " +
                        std::to_string(nspecies) + "）：逐物种槽位与力 staging 同域");
                }
                context.prepare_stress(alpha, nspecies);
            },
            py::arg("alpha"), py::arg("nspecies") = 1,
            "备料 E 组：七个应力分项的逐物种 staging + 导数/通量 scratch + Ewald 表。\n"
            "alpha（Bohr^-2）只用于 pair 列表容量上界并驻留供 Ewald 项复用。\n"
            "nspecies = 逐物种槽数（须等于 prepare_forces 的物种数；缺省 1 = 单物种）。\n"
            "须 setup + prepare_eigensolve + prepare_kb + prepare_forces + prepare_pwproj 之后\n"
            "（应力与力共享同一份 UPF 表/positions/charges，只在最后一层微分分叉；逐物种槽位\n"
            "定尺取自 pwproj F 组——25e-3b D 径向四槽删除后无第二来源）。")
        .def_property_readonly("stress_ready", &CpuCalculationContext::stress_ready,
                               "prepare_stress 是否已完成。")
        .def_property_readonly("stress_alpha", &CpuCalculationContext::stress_alpha,
                               "prepare_stress 时驻留的 Ewald 分裂参数 α（Bohr^-2）。")
        .def_property_readonly("stress_ewald_g_capacity",
                               &CpuCalculationContext::stress_ewald_g_capacity,
                               "Ewald G 球容量上界（含 G=0 行；staging 表长度）。")
        .def_property_readonly("stress_ewald_pair_capacity",
                               &CpuCalculationContext::stress_ewald_pair_capacity,
                               "Ewald pair 列表容量上界（staging 表长度）。")
        .def_property_readonly("stress_nspecies", &CpuCalculationContext::stress_nspecies,
                               "prepare_stress 的逐物种槽数（= prepare_forces 的物种数）。")
        .def("stress_projector_count", &CpuCalculationContext::stress_projector_count,
             py::arg("kappa") = 0, "物种 kappa 的投影子数 nproj_κ（pwproj 通道数）。")
        .def("stress_radial_size", &CpuCalculationContext::stress_radial_size, py::arg("kappa") = 0,
             "物种 kappa 的径向网格点数 nmesh_κ。")
        .def("stress_kb_rank", &CpuCalculationContext::stress_kb_rank, py::arg("kappa") = 0,
             "物种 kappa 的 KB 列秩（becp 列块长；Σ_κ 等于全系统 kb_rank）。")
        .def(
            "stress_g_cart",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_g_cart");
                const std::span<double> values = context.stress_g_cart();
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, !writeable);
            },
            py::arg("writeable") = false,
            "本 rank 密度球内 G (ng_local_density, 3)（Bohr^-1），Python 填。")
        .def(
            "stress_g_squared",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_g_squared");
                return double_flat(std::move(self), context.stress_g_squared(), !writeable);
            },
            py::arg("writeable") = false,
            "对应 |G|^2（长 ng_local_density，Bohr^-2），Python 填。")
        .def(
            "stress_structure_factor",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_structure_factor");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return complex_flat(std::move(self), context.stress_structure_factor(kappa),
                                    !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的单位权重结构因子 S_κ(G)（长 ng_local_density），Python 填"
            "（local/NLCC 项）。")
        .def(
            "stress_vxc_g",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_vxc_g");
                return complex_flat(std::move(self), context.stress_vxc_g(), !writeable);
            },
            py::arg("writeable") = false,
            "纯 V_xc(G)（长 ng_local_density），Python 用一次 FFT 填（NLCC 项自变量）。")
        .def(
            "stress_ewald_g_cart",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_ewald_g_cart");
                const std::span<double> values = context.stress_ewald_g_cart();
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, !writeable);
            },
            py::arg("writeable") = false,
            "Ewald G 球 (capacity, 3)（Bohr^-1，前 g_count 行有效），Python 填。")
        .def(
            "stress_ewald_g_squared",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_ewald_g_squared");
                return double_flat(std::move(self), context.stress_ewald_g_squared(), !writeable);
            },
            py::arg("writeable") = false,
            "Ewald G 球的 |G|^2（长 capacity），Python 填。")
        .def(
            "stress_ewald_structure_factor",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_ewald_structure_factor");
                return complex_flat(std::move(self), context.stress_ewald_structure_factor(),
                                    !writeable);
            },
            py::arg("writeable") = false,
            "电荷权重结构因子 S_Z(G)（长 capacity），Python 填。")
        .def(
            "stress_pair_vectors",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_pair_vectors");
                const std::span<double> values = context.stress_pair_vectors();
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, !writeable);
            },
            py::arg("writeable") = false,
            "Ewald pair 矢量 R+τ_a−τ_b (pair_capacity, 3)（Bohr），Python 填。")
        .def(
            "stress_pair_distances",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_pair_distances");
                return double_flat(std::move(self), context.stress_pair_distances(), !writeable);
            },
            py::arg("writeable") = false,
            "pair 距离 r（长 pair_capacity，Bohr；r → 0 自能项须排除），Python 填。")
        .def(
            "stress_pair_charge_products",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_pair_charge_products");
                return double_flat(std::move(self), context.stress_pair_charge_products(),
                                   !writeable);
            },
            py::arg("writeable") = false,
            "pair 电荷积 Z_a·Z_b（长 pair_capacity），Python 填。")
        .def(
            "stress_local_radial",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                // wave-22/B2a：该槽随 prepare_pwproj 按 pwproj 网格定尺（与应力门解耦；
                // S1 v_sr 构建在应力未备时也读它；禁第二张 V_loc r 表）。
                require_ready(context.pwproj_ready(), "stress_local_radial");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_local_radial(kappa), !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的局域赝势 V_loc,κ(r)（长 nmesh_κ，Hartree；UPF 已换算），Python 填。\n"
            "wave-22/B2a：槽随 prepare_pwproj 按 pwproj 网格定尺（与应力门解耦：S1 v_sr 构建"
            "在应力未备时也可读写该槽）。")
        .def(
            "stress_core_radial",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_core_radial");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_core_radial(kappa), !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的 NLCC 芯**体**密度 ρ_c,κ(r)（长 nmesh_κ，Bohr^-3，read_upf 原样），"
            "Python 填（无芯物种整表留 0，由驱动层跳过）")
        .def(
            "stress_positions",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_positions");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                const std::span<double> values = context.stress_positions(kappa);
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的原子子集 (natom_κ, 3)（Bohr；KB 相位的物种局部原子编号），Python 填。")
        .def(
            "stress_valence_charge",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_valence_charge");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_valence_charge(kappa),
                                   !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的 Z_κ 标量槽（长 1，无量纲），Python 填（局域项的长程尾巴系数）。");

    // ---- wave-14/25c-1：pwproj F 组（⟨G|f⟩ 投影驻留；staging 内容由 Python 非热点原语填）----
    wrapper
        .def(
            "prepare_pwproj",
            [](CpuCalculationContext& context, std::size_t natom, py::handle angular_by_species,
               py::handle indices_by_species, const std::vector<std::size_t>& radial_sizes) {
                require_setup(context, "prepare_pwproj");
                require_ready(context.kb_ready(), "prepare_pwproj");
                require_ready(context.forces_ready(), "prepare_pwproj");
                if (natom < 1) {
                    throw py::value_error("natom 至少为 1");
                }
                if (natom != context.forces_natom()) {
                    throw py::value_error(
                        "natom 必须等于 prepare_forces 的原子数（positions 槽共用；当前 " +
                        std::to_string(context.forces_natom()) + "，收到 " + std::to_string(natom) +
                        "）");
                }
                const std::vector<std::span<const int>> angular =
                    const_flat_spans<int>(angular_by_species, "angular_by_species");
                const std::vector<std::span<const int>> indices =
                    const_flat_spans<int>(indices_by_species, "radial_indices_by_species");
                if (angular.empty()) {
                    throw py::value_error("angular_by_species 至少一项（每物种一条通道族）");
                }
                if (indices.size() != angular.size()) {
                    throw py::value_error(
                        "radial_indices_by_species 的物种数必须等于 angular_by_species");
                }
                if (radial_sizes.size() != angular.size()) {
                    throw py::value_error("radial_sizes 的物种数必须等于 angular_by_species");
                }
                for (const std::size_t size : radial_sizes) {
                    if (size < 1) {
                        throw py::value_error("radial_sizes 的每一项至少为 1");
                    }
                }
                context.prepare_pwproj(natom, angular, indices, radial_sizes);
            },
            py::arg("natom"), py::arg("angular_by_species"), py::arg("radial_indices_by_species"),
            py::arg("radial_sizes"),
            "备料 F 组（pwproj）：逐物种径向 staging + per-k 投影系数槽 + scratch。纯尺寸计算，\n"
            "不调数值核。angular_by_species = list[int32]（逐物种 l，ragged，**须按 (l,ζ) "
            "升序**，\n"
            "乱序 ValueError）；radial_indices_by_species = list[int32]（逐物种 ζ，同规则）；\n"
            "radial_sizes 逐物种径向网格点数（≥1）。须 setup + prepare_kb + prepare_forces 之后。\n"
            "per-k 输出列块按物种升序首尾相接（块长见 pwproj_columns(kappa)）。")
        .def_property_readonly("pwproj_ready", &CpuCalculationContext::pwproj_ready,
                               "prepare_pwproj 是否已完成。")
        .def_property_readonly("pwproj_natom", &CpuCalculationContext::pwproj_natom,
                               "prepare_pwproj 的原子数（= prepare_forces 的原子数）。")
        .def_property_readonly("pwproj_nspecies", &CpuCalculationContext::pwproj_nspecies,
                               "prepare_pwproj 的逐物种通道族数。")
        .def_property_readonly("pwproj_column_total", &CpuCalculationContext::pwproj_column_total,
                               "pwproj_p 的列数（Σ_κ ncol_κ）。")
        .def("pwproj_channel_count", &CpuCalculationContext::pwproj_channel_count,
             py::arg("kappa") = 0, "物种 kappa 的通道数 nchan_κ（pwproj_radial 的行数）。")
        .def("pwproj_radial_size", &CpuCalculationContext::pwproj_radial_size, py::arg("kappa") = 0,
             "物种 kappa 的径向网格点数 nmesh_κ（pwproj_radial 的行宽）。")
        .def("pwproj_columns", &CpuCalculationContext::pwproj_columns, py::arg("kappa") = 0,
             "物种 kappa 的投影列块长 ncol_κ。")
        .def(
            "pwproj_radial",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_radial");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.pwproj_radial(kappa), !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的 r·f(r) 通道表（长 nchan_κ·nmesh_κ，每通道一张串联）只读；Python 自行\n"
            "reshape 为 (nchan_κ, nmesh_κ)。")
        .def(
            "pwproj_angular_momenta",
            [](py::object self, std::size_t kappa) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_angular_momenta");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return int32_flat(std::move(self), context.pwproj_angular_momenta(kappa));
            },
            py::arg("kappa") = 0, "物种 kappa 的逐通道角量子数 l（int32 只读，长 nchan_κ）。")
        .def(
            "pwproj_radial_indices",
            [](py::object self, std::size_t kappa) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_radial_indices");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return int32_flat(std::move(self), context.pwproj_radial_indices(kappa));
            },
            py::arg("kappa") = 0, "物种 kappa 的逐通道 ζ（同 l 内径向函数编号，int32 只读）。")
        .def(
            "pwproj_grid_radius",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_grid_radius");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.pwproj_grid_radius(kappa), !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的径向网格 r（长 nmesh_κ，Bohr）只读（UPF 原样或 25a-i 重采样三元组）。")
        .def(
            "pwproj_grid_weights",
            [](py::object self, std::size_t kappa, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_grid_weights");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.pwproj_grid_weights(kappa), !writeable);
            },
            py::arg("kappa") = 0,
            py::arg("writeable") = false,
            "物种 kappa 的径向积分权重（长 nmesh_κ；rab 对应 A 路线，重采样路径给节点权重×函数值）"
            "只读。")
        .def(
            "pwproj_p",
            [](py::object self, std::size_t ik, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_p");
                require_bounds(ik, context.nk(), "ik");
                return complex_matrix(std::move(self), context.pwproj_p(ik),
                                      wave_count(context, ik), context.pwproj_column_total(),
                                      !writeable);
            },
            py::arg("ik"),
            py::arg("writeable") = false,
            "第 ik 个 k 的投影系数 P (ng_w(ik), pwproj_column_total()) complex128，只读；\n"
            "由 pwproj(ik) 覆盖写（列块按物种升序相接）。驻留视图，不搬运 G 规模数据。")

        // ---- wave-14/25f-2：KB 序 P 就地算的列序置换备料（消费 mapping 供表，无建表 walk）----
        .def(
            "prepare_kb_from_pwproj",
            [](CpuCalculationContext& context, py::handle columns) {
                require_setup(context, "prepare_kb_from_pwproj");
                require_ready(context.kb_ready(), "prepare_kb_from_pwproj");
                require_ready(context.pwproj_ready(), "prepare_kb_from_pwproj");
                py::array column_array =
                    checked_array(columns, py::dtype::of<std::int64_t>(), "columns");
                if (column_array.ndim() != 1) {
                    throw py::value_error("columns 必须是一维 int64 数组（mapping 的列序投影表）");
                }
                const auto* values = static_cast<const std::int64_t*>(column_array.data());
                std::vector<std::size_t> conversion;
                conversion.reserve(static_cast<std::size_t>(column_array.size()));
                for (std::size_t index = 0; index < static_cast<std::size_t>(column_array.size());
                     ++index) {
                    if (values[index] < 0) {
                        throw py::value_error("columns[" + std::to_string(index) + "] 不得为负（" +
                                              std::to_string(values[index]) + "）");
                    }
                    conversion.push_back(static_cast<std::size_t>(values[index]));
                }
                context.prepare_kb_from_pwproj(conversion);
            },
            py::arg("columns"),
            "备料 G 组：消费现成的 KB 列 → pwproj 列置换表（纯索引，不调数值核、不做建表 walk）。\n"
            "columns int64 一维（= AtomicRadialFlattenedMapping.pwproj_column_indices()）：\n"
            "长度须等于 kb_rank、值域 [0, pwproj_column_total)、全表单射（不符 ValueError）。\n"
            "须 setup + prepare_kb + prepare_pwproj 之后；重跑上游备料后须重跑本项。")
        .def_property_readonly("kb_from_pwproj_ready", &CpuCalculationContext::kb_from_pwproj_ready,
                               "prepare_kb_from_pwproj 是否已完成（置换表就绪）。");

    // ---- wave-21/E3（ADR-0062 K3）：小盒几何驻留槽（Buffer 槽 + release_prepared 作废语义）----
    // wave-22/B5-del（ADR-0064 D6.5）：旧全局子集几何四张 + 旧盒格点前缀和 + nimage 入参退役。
    wrapper
        .def(
            "prepare_boxes",
            [](CpuCalculationContext& context, py::handle grid_offsets, py::handle grid_origin,
               py::handle grid_spacing, py::handle grid_shape, py::handle grid_weights,
               py::handle grid_mask) {
                require_setup(context, "prepare_boxes");
                // wave-22/B1（ADR-0064 D2）：盒自有格点 offsets（prod(n_a) 前缀和）+ 五张表。
                py::array local_offsets_array = checked_array(
                    grid_offsets, py::dtype::of<std::int64_t>(), "box_grid_offsets");
                if (local_offsets_array.ndim() != 1 || local_offsets_array.size() < 2) {
                    throw py::value_error(
                        "box_grid_offsets 须为一维 int64 且至少 2 项（nbox >= 1）");
                }
                const auto* local_offsets_values =
                    static_cast<const std::int64_t*>(local_offsets_array.data());
                const std::size_t box_count =
                    static_cast<std::size_t>(local_offsets_array.size() - 1);
                std::vector<std::size_t> local_offsets;
                local_offsets.reserve(static_cast<std::size_t>(local_offsets_array.size()));
                for (std::size_t index = 0;
                     index < static_cast<std::size_t>(local_offsets_array.size()); ++index) {
                    if (local_offsets_values[index] < 0) {
                        throw py::value_error("box_grid_offsets 不得含负值（前缀和）");
                    }
                    local_offsets.push_back(static_cast<std::size_t>(local_offsets_values[index]));
                }
                if (local_offsets[0] != 0U) {
                    throw py::value_error("box_grid_offsets[0] 须为 0（前缀和）");
                }
                for (std::size_t box = 1U; box <= box_count; ++box) {
                    if (local_offsets[box] < local_offsets[box - 1U]) {
                        throw py::value_error("box_grid_offsets 须非递减（前缀和）");
                    }
                }
                const std::size_t grid_points = local_offsets.back();
                py::array origin_array = checked_array(
                    grid_origin, py::dtype::of<double>(), "box_grid_origin");
                py::array spacing_array = checked_array(
                    grid_spacing, py::dtype::of<double>(), "box_grid_spacing");
                py::array shape_array = checked_array(
                    grid_shape, py::dtype::of<double>(), "box_grid_shape");
                py::array local_weights_array = checked_array(
                    grid_weights, py::dtype::of<double>(), "box_grid_weights");
                py::array local_mask_array = checked_array(
                    grid_mask, py::dtype::of<double>(), "box_grid_mask");
                for (py::array* table : {&origin_array, &spacing_array, &shape_array}) {
                    if (table->ndim() != 1 ||
                        static_cast<std::size_t>(table->size()) != box_count * 3U) {
                        throw py::value_error(
                            "box_grid_origin/spacing/shape 须为一维 (nbox·3) 展平");
                    }
                }
                for (py::array* table : {&local_weights_array, &local_mask_array}) {
                    if (table->ndim() != 1 ||
                        static_cast<std::size_t>(table->size()) != grid_points) {
                        throw py::value_error("box_grid_weights/mask 须为一维且长度等于自有格点总数");
                    }
                }
                const auto* local_origin = static_cast<const double*>(origin_array.data());
                const auto* local_spacing = static_cast<const double*>(spacing_array.data());
                const auto* local_shape = static_cast<const double*>(shape_array.data());
                const auto* local_weights =
                    static_cast<const double*>(local_weights_array.data());
                const auto* local_mask = static_cast<const double*>(local_mask_array.data());
                context.prepare_boxes(local_offsets);
                if (box_count > 0U) {
                    std::copy(local_origin, local_origin + box_count * 3U,
                              context.box_grid_origin().data());
                    std::copy(local_spacing, local_spacing + box_count * 3U,
                              context.box_grid_spacing().data());
                    std::copy(local_shape, local_shape + box_count * 3U,
                              context.box_grid_shape().data());
                }
                if (grid_points > 0U) {
                    std::copy(local_weights, local_weights + grid_points,
                              context.box_grid_weights().data());
                    std::copy(local_mask, local_mask + grid_points,
                              context.box_grid_mask().data());
                }
            },
            py::arg("box_grid_offsets"), py::arg("box_grid_origin"), py::arg("box_grid_spacing"),
            py::arg("box_grid_shape"), py::arg("box_grid_weights"), py::arg("box_grid_mask"),
            "备料盒几何驻留槽（wave-21/E3 + wave-22/B1）：按 box_grid_offsets 定尺盒自有格点五张\n"
            "f64 大数组并一次性拷入。纯拷贝不走数值核；须 setup 之后；可重入（校验通过后换槽位，\n"
            "失败保留旧内容）。setup/clean 随 release_prepared 作废；此前取出的视图立即失效。")
        .def_property_readonly("boxes_ready", &CpuCalculationContext::boxes_ready,
                               "prepare_boxes 是否已完成（盒几何槽就绪位）。")
        .def_property_readonly("boxes_count", &CpuCalculationContext::boxes_count,
                               "prepare_boxes 的盒子数（box_grid_offsets 长度 − 1）。")
        // ---- wave-22/B1（ADR-0064 D2）：盒自有格点五张驻留表（与 legacy 同槽生命周期）----
        .def(
            "box_grid_origin",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.boxes_ready(), "box_grid_origin");
                return double_flat(std::move(self), context.box_grid_origin(), !writeable);
            },
            py::arg("writeable") = false,
            "盒自有格点原点 (nbox, 3) 展平（Bohr），驻留只读视图。")
        .def(
            "box_grid_spacing",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.boxes_ready(), "box_grid_spacing");
                return double_flat(std::move(self), context.box_grid_spacing(), !writeable);
            },
            py::arg("writeable") = false,
            "盒自有格点格距 (nbox, 3) 展平（Bohr），驻留只读视图。")
        .def(
            "box_grid_shape",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.boxes_ready(), "box_grid_shape");
                return double_flat(std::move(self), context.box_grid_shape(), !writeable);
            },
            py::arg("writeable") = false,
            "盒自有格点尺寸 (nbox, 3) 展平（f64 精确整数语义），驻留只读视图。")
        .def(
            "box_grid_weights",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.boxes_ready(), "box_grid_weights");
                return double_flat(std::move(self), context.box_grid_weights(), !writeable);
            },
            py::arg("writeable") = false,
            "盒自有格点逐点求积权重（ΔV = hx·hy·hz；盒升序串联），驻留只读视图。")
        .def(
            "box_grid_mask",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.boxes_ready(), "box_grid_mask");
                return double_flat(std::move(self), context.box_grid_mask(), !writeable);
            },
            py::arg("writeable") = false,
            "盒自有格点上的 Wang mask 采样（盒升序串联），驻留只读视图。")
        // ---- wave-22/B6a-1a（ADR-0064 D6.5）：盒→rank 划分计划驻留槽（Python 构建 + 一次下推）----
        .def(
            "prepare_box_rank_plan",
            [](CpuCalculationContext& context, std::size_t nrank, py::handle owned_ranges,
               py::handle route, std::uint64_t positions_key,
               std::uint64_t declaration_key) -> std::uint64_t {
                require_setup(context, "prepare_box_rank_plan");
                require_ready(context.boxes_ready(), "prepare_box_rank_plan");
                py::array ranges_array = checked_array(
                    owned_ranges, py::dtype::of<std::int64_t>(), "owned_ranges");
                py::array route_array =
                    checked_array(route, py::dtype::of<std::int64_t>(), "route");
                if (ranges_array.ndim() != 1 ||
                    static_cast<std::size_t>(ranges_array.size()) != nrank * 2U) {
                    throw py::value_error("owned_ranges 须为一维 int64 且长 2·nrank");
                }
                if (route_array.ndim() != 1) {
                    throw py::value_error("route 须为一维 int64（长 nbox）");
                }
                const auto* range_values =
                    static_cast<const std::int64_t*>(ranges_array.data());
                const auto* route_values =
                    static_cast<const std::int64_t*>(route_array.data());
                std::vector<std::size_t> local_ranges;
                local_ranges.reserve(static_cast<std::size_t>(ranges_array.size()));
                for (std::size_t index = 0U;
                     index < static_cast<std::size_t>(ranges_array.size()); ++index) {
                    if (range_values[index] < 0) {
                        throw py::value_error("owned_ranges 不得含负值");
                    }
                    local_ranges.push_back(static_cast<std::size_t>(range_values[index]));
                }
                std::vector<std::size_t> local_route;
                local_route.reserve(static_cast<std::size_t>(route_array.size()));
                for (std::size_t index = 0U;
                     index < static_cast<std::size_t>(route_array.size()); ++index) {
                    if (route_values[index] < 0) {
                        throw py::value_error("route 不得含负值");
                    }
                    local_route.push_back(static_cast<std::size_t>(route_values[index]));
                }
                return context.prepare_box_rank_plan(nrank, local_ranges, local_route,
                                                     positions_key, declaration_key);
            },
            py::arg("nrank"), py::arg("owned_ranges"), py::arg("route"),
            py::arg("positions_key"), py::arg("declaration_key"),
            "备料盒→rank 划分计划槽（wave-22/B6a-1a）：Python 构建 owned_range 划分 (nrank,2) 与盒→\n"
            "rank 路由表 (nbox,)，setup 一次下推；C++ 只消费（禁第二套推导）。同值不重建（返回累计\n"
            "build_count 不变）；须 setup + prepare_boxes 之后。")
        .def_property_readonly("box_rank_ready", &CpuCalculationContext::box_rank_ready,
                               "盒→rank 划分计划槽是否就绪（prepare_box_rank_plan 之后且未失效）。")
        .def_property_readonly("box_rank_build_count",
                               &CpuCalculationContext::box_rank_build_count,
                               "盒→rank 划分计划累计构建计数（单调；同值不重建计量）。")
        .def(
            "box_rank_ranges",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_rank_ready(), "box_rank_ranges");
                return double_flat(std::move(self), context.box_rank_ranges());
            },
            "盒→rank 划分 owned 区间 (nrank, 2) 展平（f64 精确整数语义），驻留只读视图。")
        .def(
            "box_rank_route",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_rank_ready(), "box_rank_route");
                return double_flat(std::move(self), context.box_rank_route());
            },
            "盒→rank 路由表 (nbox,) 每盒 owner rank（f64 精确整数语义），驻留只读视图。")
        // ---- wave-22/B2a（ADR-0056 §11 / ADR-0064 D6.5）：S1/S2 盒缓存表（setup 期一次）----
        .def(
            "prepare_box_cache",
            [](CpuCalculationContext& context, py::handle cutoff_by_species, py::handle box_species,
               py::handle spherical_offsets, py::handle mask_nodes, py::handle mask_values,
               std::uint64_t species_key, std::uint64_t box_key, double mask_parameter,
               py::handle beta_support_radii, py::handle box_points, std::uint64_t box_refine,
               py::handle box_anchor_centers) -> py::tuple {
                require_setup(context, "prepare_box_cache");
                require_ready(context.forces_ready(), "prepare_box_cache");
                require_ready(context.pwproj_ready(), "prepare_box_cache");
                require_ready(context.boxes_ready(), "prepare_box_cache");
                py::array cutoff_array = checked_array(cutoff_by_species, py::dtype::of<double>(),
                                                   "cutoff_by_species");
                if (cutoff_array.ndim() != 1) {
                    throw py::value_error("cutoff_by_species 须为一维 float64 数组（Bohr）");
                }
                const std::span<const double> cutoff_values(
                    static_cast<const double*>(cutoff_array.data()),
                    static_cast<std::size_t>(cutoff_array.size()));
                py::array species_array =
                    checked_array(box_species, py::dtype::of<std::int32_t>(), "box_species");
                if (species_array.ndim() != 1) {
                    throw py::value_error("box_species 须为一维 int32 数组（逐盒物种号）");
                }
                const auto* species_values =
                    static_cast<const std::int32_t*>(species_array.data());
                std::vector<std::uint32_t> labels(
                    static_cast<std::size_t>(species_array.size()), 0U);
                for (std::size_t index = 0; index < labels.size(); ++index) {
                    if (species_values[index] < 0) {
                        throw py::value_error("box_species 的物种号不得为负");
                    }
                    labels[index] = static_cast<std::uint32_t>(species_values[index]);
                }
                py::array offset_array = checked_array(
                    spherical_offsets, py::dtype::of<std::int64_t>(), "spherical_offsets");
                if (offset_array.ndim() != 1) {
                    throw py::value_error("spherical_offsets 须为一维 int64 数组（物种数 + 1）");
                }
                const auto* offset_values = static_cast<const std::int64_t*>(offset_array.data());
                std::vector<std::size_t> offsets;
                offsets.reserve(static_cast<std::size_t>(offset_array.size()));
                for (std::size_t index = 0; index < static_cast<std::size_t>(offset_array.size());
                     ++index) {
                    if (offset_values[index] < 0) {
                        throw py::value_error("spherical_offsets 不得含负值（前缀和）");
                    }
                    offsets.push_back(static_cast<std::size_t>(offset_values[index]));
                }
                const std::vector<std::span<const double>> nodes =
                    const_flat_spans<double>(mask_nodes, "mask_nodes");
                const std::vector<std::span<const double>> values =
                    const_flat_spans<double>(mask_values, "mask_values");
                py::array support_array = checked_array(
                    beta_support_radii, py::dtype::of<double>(), "beta_support_radii");
                if (support_array.ndim() != 1) {
                    throw py::value_error(
                        "beta_support_radii 须为一维 float64 数组（逐通道支撑半径 r_0，Bohr）");
                }
                const std::span<const double> support_values(
                    static_cast<const double*>(support_array.data()),
                    static_cast<std::size_t>(support_array.size()));
                py::array points_array = checked_array(
                    box_points, py::dtype::of<double>(), "box_points");
                if (points_array.ndim() != 1) {
                    throw py::value_error("box_points 须为一维 float64 数组（(Σnb,3) 展平）");
                }
                const std::span<const double> point_values(
                    static_cast<const double*>(points_array.data()),
                    static_cast<std::size_t>(points_array.size()));
                py::array anchor_array = checked_array(
                    box_anchor_centers, py::dtype::of<double>(), "box_anchor_centers");
                if (anchor_array.ndim() != 1) {
                    throw py::value_error(
                        "box_anchor_centers 须为一维 float64 数组（(nbox,3) 展平）");
                }
                const std::span<const double> anchor_values(
                    static_cast<const double*>(anchor_array.data()),
                    static_cast<std::size_t>(anchor_array.size()));
                std::pair<std::uint64_t, std::uint64_t> counts;
                {
                    py::gil_scoped_release release;
                    counts = context.prepare_box_cache(
                        cutoff_values, labels, offsets, nodes, values, species_key, box_key,
                        mask_parameter, support_values, point_values, box_refine, anchor_values);
                }
                return py::make_tuple(counts.first, counts.second);
            },
            py::arg("cutoff_by_species"), py::arg("box_species"), py::arg("spherical_offsets"),
            py::arg("mask_nodes"), py::arg("mask_values"), py::arg("species_key"), py::arg("box_key"),
            py::arg("eta"), py::arg("beta_support_radii"), py::arg("box_points"),
            py::arg("box_refine"), py::arg("box_anchor_centers"),
            "备料 S1/S2 盒缓存表（wave-22/B2a；纯 C++ 构建、无 host 往返）：S1 物种级径向样条\n"
            "（投影子族 w_m'·m（wave-38/RS-C1；Wang 带限构造，消费 η、mask 表与逐通道支撑半径\n"
            "r_0 = UPF PP_BETA 原生 cutoff_radius）+ v_sr = V_loc·m）\n"
            "+ S2 盒几何派生表（kb 投影子 uniform/spherical、v_sr 盒表、上盒 stencil 64 权/偏移）。\n"
            "species_key / box_key 相同（且对应就绪）⇒ 跳过对应重建（计量见 box_spline_build_count /\n"
            "box_table_build_count）。须 setup + prepare_forces + prepare_boxes + prepare_pwproj 之后；\n"
            "失败路径保留旧缓存。返回 (S1 计数, S2 计数)。")
        .def_property_readonly("box_cache_ready", &CpuCalculationContext::box_cache_ready,
                               "S1 与 S2 盒缓存表是否都就绪（prepare_box_cache 之后）。")
        .def_property_readonly("box_spline_ready", &CpuCalculationContext::box_spline_ready,
                               "S1 物种径向样条是否就绪（不随 positions 移动作废）。")
        .def_property_readonly("box_spline_build_count",
                               &CpuCalculationContext::box_spline_build_count,
                               "S1 样条构造器计数（每次实际重建 +2·nspecies：β + v_sr 两张/物种）。")
        .def_property_readonly("box_table_build_count",
                               &CpuCalculationContext::box_table_build_count,
                               "S2 表重建计数（每次实际重建 +1）。")
        // wave-23/H23（H2）：β·Y 球格点表独立槽（位置无关；本地只读诊断属性，非 wire 面）。
        .def_property_readonly("spherical_table_ready",
                               &CpuCalculationContext::spherical_table_ready,
                               "β·Y 球格点表独立槽是否就绪（setup/clean 与 pwproj 重建作废；"
                               "prepare_boxes 不再连坐作废）。")
        .def_property_readonly("spherical_table_build_count",
                               &CpuCalculationContext::spherical_table_build_count,
                               "β·Y 球格点表实际重建计数（单调；同内容键跳过不增）。")
        // ---- wave-22/B6a-3（ADR-0064 D6.3/D6.5）：加密网格（s≥2）分布式 FFT 槽只读描述 ----
        .def_property_readonly("refined_fft_ready", &CpuCalculationContext::refined_fft_ready,
                               "加密网格 FFT 槽是否就绪（仅 box_grid_refine>1 时在 init_box_cache 建）。")
        .def_property_readonly("refined_fft_refine", &CpuCalculationContext::refined_fft_refine,
                               "加密网格 FFT 槽的公度倍数 s（未建 ⇒ 1）。")
        .def_property_readonly("refined_fft_build_count",
                               &CpuCalculationContext::refined_fft_build_count,
                               "加密网格 FFT 槽累计构建计数（单调；同值重入不增）。")
        .def_property_readonly("refined_fft_bytes", &CpuCalculationContext::refined_fft_bytes,
                               "加密网格 FFT 槽本 rank 驻留工作缓冲 + plan 句柄槽字节数（未建 ⇒ 0）。")
        .def(
            "box_beta_y_uniform",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_beta_y_uniform");
                return double_flat(std::move(self), context.box_beta_y_uniform(), !writeable);
            },
            py::arg("writeable") = false,
            "kb β·Y 盒表（uniform，逐盒 (nrow_κ, npoint_b) 行主序相接；不折权重 w），只读视图。")
        .def(
            "box_beta_y_uniform_gradient",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_beta_y_uniform_gradient");
                return double_flat(std::move(self), context.beta_y_uniform_gradient(),
                                   !writeable);
            },
            py::arg("writeable") = false,
            "kb β·Y 盒表 Cartesian 梯度表（uniform 档；逐盒 (3·nrow_κ, npoint_b) 行主序相接，"
            "行序 = 3·table_row + component；与 box_beta_y_uniform 同批构建），只读视图。")
        .def(
            "box_beta_y_spherical",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_beta_y_spherical");
                return double_flat(std::move(self), context.box_beta_y_spherical(), !writeable);
            },
            py::arg("writeable") = false,
            "kb β·Y 球格点表（逐物种 (nrow_κ, npoint_sph_κ) 行主序相接；未 setup 球格点 ⇒ 空），只读视图。")
        .def(
            "box_beta_y_gradient",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_beta_y_gradient");
                return double_flat(std::move(self), context.box_beta_y_gradient(),
                                   !writeable);
            },
            py::arg("writeable") = false,
            "kb β·Y 球格点 Cartesian 梯度表（C20；逐物种 (3·nrow_κ, npoint_sph_κ) 行主序相接，"
            "行序 = 3·table_row + component；未 setup 球格点 ⇒ 空），只读视图。")
        .def(
            "box_short_values",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_short_values");
                return double_flat(std::move(self), context.box_short_values(), !writeable);
            },
            py::arg("writeable") = false,
            "v_sr 盒表（(Σnb,)，v_sr 样条在盒点半径求值；r > rc 严格 0），只读视图。")
        .def(
            "box_short_gradient",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_short_gradient");
                return double_flat(std::move(self), context.box_short_gradient(), !writeable);
            },
            py::arg("writeable") = false,
            "v_sr 盒点空间梯度表（(Σnb, 3) 点主序展平：flat[3·p + component]；"
            "径向取 S1 v_sr 样条解析导数 × unit；r > rc 或零半径点严格 0），只读视图。")
        .def(
            "box_points",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_points");
                return double_flat(std::move(self), context.box_points(), true);
            },
            "固定盒点绝对坐标（(Σnb, 3) 展平；Python 唯一生成并驻留；只读视图）。")
        .def(
            "box_upload_weights",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_upload_weights");
                return double_flat(std::move(self), context.box_upload_weights(), !writeable);
            },
            py::arg("writeable") = false,
            "上盒 stencil 权（(Σnb·64,)，每点 64 项；列序见 build_interpolation_stencil），只读视图。")
        .def(
            "box_upload_offsets",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_upload_offsets");
                return double_flat(std::move(self), context.box_upload_offsets(), !writeable);
            },
            py::arg("writeable") = false,
            "上盒 stencil 节点偏移（(Σnb·64,) f64 精确整数语义 = W2 pad+wrap 表 C-order 偏移），只读视图。")
        // ---- wave-22/B5a-sph（ADR-0064 D6.5）：球格点 stencil S2 表（kb box_spherical 上盒）----
        .def(
            "spherical_upload_weights",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "spherical_upload_weights");
                return double_flat(std::move(self), context.spherical_upload_weights(), !writeable);
            },
            py::arg("writeable") = false,
            "球格点 stencil 权（(S·64,)，S = Σ_b npoint_sph_{κ(b)}；每点 64 项；列序同 "
            "build_interpolation_stencil），只读视图（数据面写回走 push_*；内部写句柄经 writeable=True）。")
        .def(
            "spherical_upload_offsets",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "spherical_upload_offsets");
                return double_flat(std::move(self), context.spherical_upload_offsets(), !writeable);
            },
            py::arg("writeable") = false,
            "球格点 stencil 节点偏移（(S·64,) f64 精确整数语义 = W2 pad+wrap 表 C-order 偏移），"
            "只读视图（数据面写回走 push_*；内部写句柄经 writeable=True）。")
        .def_property_readonly("spherical_stencil_points",
                               &CpuCalculationContext::spherical_stencil_points,
                               "球格点 stencil 点数 S（= Σ_b npoint_sph_{κ(b)}；未 setup 球格点 ⇒ 0）。")
        .def(
            "upload_grid_to_spherical",
            [](CpuCalculationContext& context, py::handle grid_values,
               std::size_t nbands) -> py::array_t<Complex> {
                require_ready(context.box_cache_ready(), "upload_grid_to_spherical");
                require_ready(context.box_spherical_ready(), "upload_grid_to_spherical");
                const std::size_t total = context.spherical_stencil_points();
                const std::size_t grid_points =
                    (context.box_grid_refine() * context.ngrid_x()) *
                    (context.box_grid_refine() * context.ngrid_y()) *
                    (context.box_grid_refine() * context.ngrid_z());
                py::array grid_array =
                    checked_array(grid_values, py::dtype::of<Complex>(), "grid_values");
                if (static_cast<std::size_t>(grid_array.size()) != nbands * grid_points) {
                    throw py::value_error("grid_values 元素数须为 nbands·prod(grid_shape)");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total);
                {
                    py::gil_scoped_release release;
                    context.upload_grid_to_spherical(
                        std::span<const Complex>(static_cast<const Complex*>(grid_array.data()),
                                                 nbands * grid_points),
                        nbands,
                        std::span<Complex>(results.mutable_data(), nbands * total));
                }
                return results;
            },
            py::arg("grid_values"), py::arg("nbands"),
            "threads 轨球格点 U3 上盒稀疏乘：网格场 (nbands, prod(stencil_grid)) complex128 → 新分配"
            "球格点值 (nbands, Σ_b npoint_sph_{κ(b)}) complex128（消费驻留球格点 stencil S2 表；"
            "重复 act 零重建）。")
        // ---- wave-21/E4（ADR-0062 K2）：球格点求积表驻留槽（points + weights 两张 f64 表）----
        .def(
            "prepare_box_spherical",
            [](CpuCalculationContext& context, py::handle points, py::handle weights) {
                require_setup(context, "prepare_box_spherical");
                py::array point_array =
                    checked_array(points, py::dtype::of<double>(), "box_spherical_points");
                py::array weight_array =
                    checked_array(weights, py::dtype::of<double>(), "box_spherical_weights");
                if (point_array.ndim() != 1 || static_cast<std::size_t>(point_array.size()) % 3U != 0U) {
                    throw py::value_error(
                        "box_spherical_points 须为一维展平 (npoint, 3)（元素数为 3 的倍数）");
                }
                const std::size_t npoint = static_cast<std::size_t>(point_array.size()) / 3U;
                if (weight_array.ndim() != 1 ||
                    static_cast<std::size_t>(weight_array.size()) != npoint) {
                    throw py::value_error("box_spherical_weights 须为一维且长度等于球格点数");
                }
                const auto* point_values = static_cast<const double*>(point_array.data());
                const auto* weight_values = static_cast<const double*>(weight_array.data());
                context.prepare_box_spherical(
                    std::span<const double>(point_values, static_cast<std::size_t>(point_array.size())),
                    std::span<const double>(weight_values,
                                            static_cast<std::size_t>(weight_array.size())));
            },
            py::arg("box_spherical_points"), py::arg("box_spherical_weights"),
            "备料球格点求积表驻留槽（wave-21/E4）：一次性拷入 points (npoint, 3) 展平与 weights "
            "(npoint,)；须 setup 之后；可重入（校验通过后换槽位，失败保留旧内容）。setup/clean 随 "
            "release_prepared 作废；此前取出的视图立即失效。")
        .def_property_readonly("box_spherical_ready", &CpuCalculationContext::box_spherical_ready,
                               "prepare_box_spherical 是否已完成（球格点求积表槽就绪位）。")
        .def(
            "box_spherical_points",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_spherical_ready(), "box_spherical_points");
                return double_flat(std::move(self), context.box_spherical_points(), !writeable);
            },
            py::arg("writeable") = false,
            "球格点相对偏移表 (npoint_sph, 3) 展平（物种升序串联），驻留只读视图。")
        .def(
            "box_spherical_weights",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.box_spherical_ready(), "box_spherical_weights");
                return double_flat(std::move(self), context.box_spherical_weights(), !writeable);
            },
            py::arg("writeable") = false,
            "球格点求积权重（含 r^2 体积元与 Jacobian；物种升序串联），驻留只读视图。")
        // ---- wave-22/B2b（ADR-0064 D6.4/D6.5）：psinkr 惰性驻留块 + vloc_lr_g setup 驻留槽 ----
        .def(
            "ensure_psinkr",
            [](CpuCalculationContext& context, std::uint64_t ik, std::uint64_t iband,
               std::uint64_t wfc_version) -> std::uint64_t {
                require_setup(context, "ensure_psinkr");
                require_ready(context.eigensolve_ready(), "ensure_psinkr");
                if (ik >= context.nk()) {
                    throw py::value_error("ensure_psinkr: ik " + std::to_string(ik) + " 越界（nk = " +
                                          std::to_string(context.nk()) + "）");
                }
                if (iband >= context.nband()) {
                    throw py::value_error("ensure_psinkr: iband " + std::to_string(iband) +
                                          " 越界（nband = " +
                                          std::to_string(context.nband()) + "）");
                }
                std::uint64_t count = 0U;
                {
                    py::gil_scoped_release release;
                    count = context.ensure_psinkr(static_cast<std::size_t>(ik),
                                                  static_cast<std::size_t>(iband), wfc_version);
                }
                return count;
            },
            py::arg("ik"), py::arg("iband"), py::arg("wfc_version"),
            "惰性触发当前 (ik, iband) 的实空间 ψ iFFT（标签 (ik, iband, wfc_version) 相同且就绪 ⇒\n"
            "零 iFFT；否则消费既有 fft_g_to_grid + wave 划分重算）。返回累计 iFFT 计数。")
        .def(
            "commit_psinkr",
            [](CpuCalculationContext& context, std::uint64_t ik, std::uint64_t iband,
               std::uint64_t wfc_version, py::handle values) -> std::uint64_t {
                require_setup(context, "commit_psinkr");
                require_ready(context.eigensolve_ready(), "commit_psinkr");
                if (ik >= context.nk()) {
                    throw py::value_error("commit_psinkr: ik 越界（nk = " +
                                          std::to_string(context.nk()) + "）");
                }
                if (iband >= context.nband()) {
                    throw py::value_error("commit_psinkr: iband 越界（nband = " +
                                          std::to_string(context.nband()) + "）");
                }
                py::array array = checked_array(values, py::dtype::of<Complex>(), "psinkr");
                if (array.ndim() != 1) {
                    throw py::value_error("psinkr 须为一维 complex128 数组（density slab 布局）");
                }
                const std::span<const Complex> span(
                    static_cast<const Complex*>(array.data()),
                    static_cast<std::size_t>(array.size()));
                std::uint64_t count = 0U;
                {
                    py::gil_scoped_release release;
                    count = context.commit_psinkr(static_cast<std::size_t>(ik),
                                                  static_cast<std::size_t>(iband), wfc_version,
                                                  span);
                }
                return count;
            },
            py::arg("ik"), py::arg("iband"), py::arg("wfc_version"), py::arg("values"),
            "threads 参考路径：把 Python numpy fft_g_to_grid 结果（density slab 布局一维 complex128）\n"
            "写回驻留 psinkr 槽，设标签并计一次 iFFT。返回累计 iFFT 计数。")
        .def("invalidate_psinkr", &CpuCalculationContext::invalidate_psinkr,
             "显式作废 psinkr 块（标签 + 就绪位清零；下次 ensure 重 iFFT）。")
        .def_property_readonly("psinkr_ready", &CpuCalculationContext::psinkr_ready,
                               "psinkr 块是否就绪（已 ensure/commit 且标签未失效）。")
        .def_property_readonly("psinkr_refresh_count", &CpuCalculationContext::psinkr_refresh_count,
                               "psinkr iFFT 累计计数（单调；惰性计量硬门）。")
        .def_property_readonly("box_fft_count", &CpuCalculationContext::box_fft_count,
                               "盒路径自行 iFFT 累计计数（单调；wave-22/B6b-2 共享计量硬门）。")
        .def(
            "psinkr",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.psinkr_ready(), "psinkr");
                return complex_flat(std::move(self), context.psinkr(), !writeable);
            },
            py::arg("writeable") = false,
            "psinkr 实空间 ψ 视图（density slab 布局，一维 complex128，零拷贝驻留视图）。")
        .def(
            "prepare_vloc_lr",
            [](CpuCalculationContext& context, std::uint64_t key, const std::string& method,
               double beta_er, double rmax_sr, double tol_sr_boundary, double tol_mask_boundary,
               double sr_dr, bool reuse_box_short, py::handle z_valence_by_species,
               py::handle mask_rc_by_species, py::handle mask_nodes,
               py::handle mask_values, py::handle local_nodes,
               py::handle local_values) -> std::uint64_t {
                require_setup(context, "prepare_vloc_lr");
                require_ready(context.potential_ready(), "prepare_vloc_lr");
                require_ready(context.forces_ready(), "prepare_vloc_lr");
                const std::vector<double> z_values =
                    optional_flat_vector(z_valence_by_species, "z_valence_by_species");
                const std::vector<double> rc_values =
                    optional_flat_vector(mask_rc_by_species, "mask_rc_by_species");
                const std::vector<std::span<const double>> node_spans =
                    mask_nodes.is_none() ? std::vector<std::span<const double>>()
                                         : const_flat_spans<double>(mask_nodes, "mask_nodes");
                const std::vector<std::span<const double>> value_spans =
                    mask_values.is_none() ? std::vector<std::span<const double>>()
                                          : const_flat_spans<double>(mask_values, "mask_values");
                const std::vector<std::span<const double>> local_node_spans =
                    local_nodes.is_none() ? std::vector<std::span<const double>>()
                                          : const_flat_spans<double>(local_nodes, "local_nodes");
                const std::vector<std::span<const double>> local_value_spans =
                    local_values.is_none() ? std::vector<std::span<const double>>()
                                           : const_flat_spans<double>(local_values, "local_values");
                CpuCalculationContext::VlocLrSpec spec;
                spec.method = method;
                spec.beta_er = beta_er;
                spec.rmax_sr = rmax_sr;
                spec.tol_sr_boundary = tol_sr_boundary;
                spec.tol_mask_boundary = tol_mask_boundary;
                spec.sr_dr = sr_dr;
                spec.reuse_box_short = reuse_box_short;
                std::uint64_t count = 0U;
                {
                    py::gil_scoped_release release;
                    count = context.prepare_vloc_lr(key, spec, z_values, rc_values, node_spans,
                                                    value_spans, local_node_spans,
                                                    local_value_spans);
                }
                return count;
            },
            py::arg("key"), py::arg("method") = "mask", py::arg("beta_er") = 0.5,
            py::arg("rmax_sr") = 20.0, py::arg("tol_sr_boundary") = 1e-7,
            py::arg("tol_mask_boundary") = 1e-3, py::arg("sr_dr") = 0.02,
            py::arg("reuse_box_short") = false, py::arg("z_valence_by_species") = py::none(),
            py::arg("mask_rc_by_species") = py::none(), py::arg("mask_nodes") = py::none(),
            py::arg("mask_values") = py::none(), py::arg("local_nodes") = py::none(),
            py::arg("local_values") = py::none(),
            "setup 链一次构建并驻留长程局域势 G 表 vloc_lr_g（U1：`v_sr` 方法显式分派）：\n"
            "V_lr(G) = vloc_g(G) − (1/Ω)·Σ_κ S_κ(G)·v̂_sr,κ(|G|)（驻留侧就地构建；S_κ 消费既有结构\n"
            "因子核，v̂_sr 消费 v_sr 样条求积）。\n"
            "method=\"mask\"：v_sr(r) = V_loc(r) − (m*V_loc)(r)（mask 表由调用方给，逐物种\n"
            "mask_rc_by_species/mask_nodes/mask_values）；method=\"erf\"（\"erfc\" 由入口归一）：\n"
            "v_sr(r) = V_loc(r) + Z_κ·erf(β_er·r)/r（逐物种 z_valence_by_species）。\n"
            "reuse_box_short=True（仅 mask 且参数与盒 S1 一致）⇒ 直接复用盒 S1 v_sr 样条（同一对象）。\n"
            "无盒缓存时逐原子物种号取 prepare_forces 驻留输入，V_loc 径向表取 local_nodes/local_values\n"
            "（或已备 pwproj_grid_radius + stress_local_radial）。\n"
            "边界残余超 tol_mask_boundary / tol_sr_boundary ⇒ ValueError（可恢复参数错误）。\n"
            "key 相同且就绪 ⇒ 跳过重算（同值不重算）。返回累计构建计数。")
        .def(
            "vloc_sr_radial_nodes",
            [](CpuCalculationContext& context, std::size_t kappa) {
                return copy_double_array(context.vloc_sr_radial_nodes(kappa));
            },
            py::arg("kappa"),
            "本次 vloc_lr_g 构建所用物种 κ 的 v_sr 样条节点（均匀 sr 网格，Bohr；显式读回）。")
        .def(
            "vloc_sr_radial_values",
            [](CpuCalculationContext& context, std::size_t kappa) {
                return copy_double_array(context.vloc_sr_radial_values(kappa));
            },
            py::arg("kappa"),
            "本次 vloc_lr_g 构建所用物种 κ 的 v_sr 节点值（Ha；均匀 sr 网格；显式读回）。")
        .def(
            "vloc_sr_cutoffs",
            [](CpuCalculationContext& context) {
                return copy_double_array(context.vloc_sr_cutoffs());
            },
            "本次 vloc_lr_g 构建所用逐物种 v_sr 截断半径（Bohr；mask: rc / erf: rmax_sr）。")
        .def_property_readonly("vloc_lr_ready", &CpuCalculationContext::vloc_lr_ready,
                               "vloc_lr_g 槽是否就绪（prepare_vloc_lr 之后且未失效）。")
        .def_property_readonly("vloc_lr_build_count",
                               &CpuCalculationContext::vloc_lr_build_count,
                               "vloc_lr_g 累计构建计数（单调；同值不重算计量）。")
        .def(
            "vloc_lr_g",
            [](py::object self, bool writeable) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.vloc_lr_ready(), "vloc_lr_g");
                return complex_flat(std::move(self), context.vloc_lr_g(), !writeable);
            },
            py::arg("writeable") = false,
            "长程局域势 G 表（density 倒空间行序，一维 complex128，零拷贝驻留只读视图）。");

    // ---- wave-22/B3（ADR-0064 D6.3/D6.5）：盒局域 FFT / NUFFT 驻留句柄 + act 原语 ----
    wrapper
        .def(
            "prepare_box_fft",
            [](CpuCalculationContext& context, std::uint64_t key) -> py::tuple {
                require_setup(context, "prepare_box_fft");
                require_ready(context.boxes_ready(), "prepare_box_fft");
                std::pair<std::uint64_t, std::uint64_t> result{0U, 0U};
                {
                    py::gil_scoped_release release;
                    result = context.prepare_box_fft(key);
                }
                return py::make_tuple(result.first, result.second);
            },
            py::arg("key"),
            "setup 链一次构建并驻留盒局域 FFT plan 缓存（按驻留盒自有格点四表）。key 相同且就绪 ⇒\n"
            "跳过重建（同值不重建）；返回 (累计 plan 构建计数, plan_bytes)。前置：setup + prepare_boxes。")
        .def_property_readonly("box_fft_ready", &CpuCalculationContext::box_fft_ready,
                               "盒局域 FFT plan 缓存是否就绪（prepare_box_fft 之后且未失效）。")
        .def_property_readonly("box_fft_build_count",
                               &CpuCalculationContext::box_fft_build_count,
                               "盒局域 FFT plan 累计构建计数（每次实际重建 +box_count）。")
        .def_property_readonly("box_fft_plan_bytes", &CpuCalculationContext::box_fft_plan_bytes,
                               "盒局域 FFT plan 缓存字节数。")
        .def_property_readonly("box_fft_worker_count", &CpuCalculationContext::box_fft_worker_count,
                               "盒局域 FFT plan 缓存 worker 副本数。")
        .def(
            "prepare_box_spectral",
            [](py::object self, std::size_t kernel_width, std::uint64_t key) -> py::tuple {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "prepare_box_spectral");
                require_ready(context.boxes_ready(), "prepare_box_spectral");
                std::pair<std::uint64_t, std::uint64_t> result{0U, 0U};
                {
                    py::gil_scoped_release release;
                    result = context.prepare_box_spectral(kernel_width, key);
                }
                const std::span<const std::size_t> shapes = context.box_spectral_padded_shapes();
                const std::size_t box_count = context.boxes_count();
                py::array_t<std::int64_t> padded(
                    std::vector<py::ssize_t>{static_cast<py::ssize_t>(box_count), 3});
                std::int64_t* values = padded.mutable_data();
                for (std::size_t index = 0; index < shapes.size(); ++index) {
                    values[index] = static_cast<std::int64_t>(shapes[index]);
                }
                return py::make_tuple(result.first, result.second,
                                      context.box_spectral_plan_bytes(), padded);
            },
            py::arg("kernel_width"), py::arg("key"),
            "setup 链一次构建并驻留盒局域 NUFFT 句柄（KB 窗值表 + 每盒去卷积表 + padded 盒 FFT\n"
            "计划；每轴 padded = max(2·n_a, 2·w) ≥ 2w）。key+width 相同且就绪 ⇒ 跳过重建。返回\n"
            "(累计窗表构建计数, window_bytes, plan_bytes, padded_shapes (box_count,3) int64)。")
        .def_property_readonly("box_spectral_ready", &CpuCalculationContext::box_spectral_ready,
                               "盒局域 NUFFT 句柄是否就绪（prepare_box_spectral 之后且未失效）。")
        .def_property_readonly("box_spectral_build_count",
                               &CpuCalculationContext::box_spectral_build_count,
                               "NUFFT 窗表累计构建计数（每次实际重建 +1）。")
        .def_property_readonly("box_spectral_window_bytes",
                               &CpuCalculationContext::box_spectral_window_bytes,
                               "NUFFT 窗表 + 去卷积/索引表 + 暂存字节数。")
        .def_property_readonly("box_spectral_plan_bytes",
                               &CpuCalculationContext::box_spectral_plan_bytes,
                               "NUFFT 内部 padded 盒 FFT plan 缓存字节数。")
        .def_property_readonly("box_spectral_kernel_width",
                               &CpuCalculationContext::box_spectral_kernel_width,
                               "NUFFT 声明的 kernel_width。")
        .def_property_readonly(
            "box_spectral_padded_shapes",
            [](py::object self) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_ready(context.box_spectral_ready(), "box_spectral_padded_shapes");
                const std::span<const std::size_t> shapes = context.box_spectral_padded_shapes();
                const std::size_t box_count = context.boxes_count();
                py::array_t<std::int64_t> padded(
                    std::vector<py::ssize_t>{static_cast<py::ssize_t>(box_count), 3});
                std::int64_t* values = padded.mutable_data();
                for (std::size_t index = 0; index < shapes.size(); ++index) {
                    values[index] = static_cast<std::int64_t>(shapes[index]);
                }
                return padded;
            },
            "NUFFT 每盒 padded 形状 (box_count, 3) int64（>0 时须先 prepare_box_spectral）。")
        .def(
            "box_fft_to_g",
            [](CpuCalculationContext& context, py::handle values, std::size_t nbands) -> py::array_t<Complex> {
                require_ready(context.box_fft_ready(), "box_fft_to_g");
                const std::size_t total = context.box_grid_offsets().back();
                if (!py::isinstance<py::array>(values)) {
                    throw py::type_error("values 必须是 numpy 数组");
                }
                const py::array input_array = py::reinterpret_borrow<py::array>(values);
                const bool complex_input = input_array.dtype().is(py::dtype::of<Complex>());
                if (!complex_input && !input_array.dtype().is(py::dtype::of<double>())) {
                    throw py::type_error("values 的 dtype 必须是 float64 或 complex128");
                }
                py::array array = complex_input
                                      ? checked_array(values, py::dtype::of<Complex>(), "values")
                                      : checked_array(values, py::dtype::of<double>(), "values");
                if (static_cast<std::size_t>(array.size()) != nbands * total) {
                    throw py::value_error("values 元素数须为 nbands·Σnb");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total);
                {
                    py::gil_scoped_release release;
                    if (complex_input) {
                        context.box_fft_to_g(
                            std::span<const Complex>(static_cast<const Complex*>(array.data()),
                                                     nbands * total),
                            nbands,
                            std::span<Complex>(results.mutable_data(), nbands * total));
                    } else {
                        context.box_fft_to_g(
                            std::span<const double>(static_cast<const double*>(array.data()),
                                                    nbands * total),
                            nbands,
                            std::span<Complex>(results.mutable_data(), nbands * total));
                    }
                }
                return results;
            },
            py::arg("values"), py::arg("nbands"),
            "threads 轨盒 FFT（正）：驻留几何四表 + 驻留 plan 句柄；values (nbands, Σnb) float64/"
            "complex128 → 新分配 complex128 (nbands, Σnb)；重复 act 零 plan 重建。")
        .def(
            "box_fft_to_boxes",
            [](CpuCalculationContext& context, py::handle coeff, std::size_t nbands) -> py::array_t<Complex> {
                require_ready(context.box_fft_ready(), "box_fft_to_boxes");
                const std::size_t total = context.box_grid_offsets().back();
                py::array array = checked_array(coeff, py::dtype::of<Complex>(), "coeff");
                if (static_cast<std::size_t>(array.size()) != nbands * total) {
                    throw py::value_error("coeff 元素数须为 nbands·Σnb");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total);
                {
                    py::gil_scoped_release release;
                    context.box_fft_to_boxes(
                        std::span<const Complex>(static_cast<const Complex*>(array.data()),
                                                 nbands * total),
                        nbands,
                        std::span<Complex>(results.mutable_data(), nbands * total));
                }
                return results;
            },
            py::arg("coeff"), py::arg("nbands"),
            "threads 轨盒 FFT（逆）：coeff (nbands, Σnb) complex128 → 新分配 complex128 (nbands, Σnb)。")
        .def(
            "box_spectral_spread",
            [](CpuCalculationContext& context, py::handle coefficients, std::size_t nbands,
               std::size_t ng, py::handle g_vectors) -> py::array_t<Complex> {
                require_ready(context.box_spectral_ready(), "box_spectral_spread");
                const std::size_t total = context.box_grid_offsets().back();
                py::array coeff_array =
                    checked_array(coefficients, py::dtype::of<Complex>(), "coefficients");
                if (static_cast<std::size_t>(coeff_array.size()) != nbands * ng) {
                    throw py::value_error("coefficients 元素数须为 nbands·ng");
                }
                py::array g_array = checked_array(g_vectors, py::dtype::of<double>(), "g_vectors");
                if (g_array.ndim() != 2 || g_array.shape(1) != 3 ||
                    static_cast<std::size_t>(g_array.shape(0)) != ng) {
                    throw py::value_error("g_vectors 必须是 (ng, 3) 的 float64 数组");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total);
                {
                    py::gil_scoped_release release;
                    context.box_spectral_spread(
                        std::span<const Complex>(static_cast<const Complex*>(coeff_array.data()),
                                                 nbands * ng),
                        nbands, ng,
                        std::span<const double>(static_cast<const double*>(g_array.data()),
                                                3U * ng),
                        std::span<Complex>(results.mutable_data(), nbands * total));
                }
                return results;
            },
            py::arg("coefficients"), py::arg("nbands"), py::arg("ng"), py::arg("g_vectors"),
            "threads 轨 type-2 NUFFT：G 系数 (nbands, ng) → 盒点值 (nbands, Σnb)（驻留窗表/plan，"
            "重复 act 零窗表重建）。")
        .def(
            "box_spectral_gather",
            [](CpuCalculationContext& context, py::handle values, std::size_t nbands,
               std::size_t ng, py::handle g_vectors) -> py::array_t<Complex> {
                require_ready(context.box_spectral_ready(), "box_spectral_gather");
                const std::size_t total = context.box_grid_offsets().back();
                py::array values_array = checked_array(values, py::dtype::of<Complex>(), "values");
                if (static_cast<std::size_t>(values_array.size()) != nbands * total) {
                    throw py::value_error("values 元素数须为 nbands·Σnb");
                }
                py::array g_array = checked_array(g_vectors, py::dtype::of<double>(), "g_vectors");
                if (g_array.ndim() != 2 || g_array.shape(1) != 3 ||
                    static_cast<std::size_t>(g_array.shape(0)) != ng) {
                    throw py::value_error("g_vectors 必须是 (ng, 3) 的 float64 数组");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, ng);
                {
                    py::gil_scoped_release release;
                    context.box_spectral_gather(
                        std::span<const Complex>(static_cast<const Complex*>(values_array.data()),
                                                 nbands * total),
                        nbands, ng,
                        std::span<const double>(static_cast<const double*>(g_array.data()),
                                                3U * ng),
                        std::span<Complex>(results.mutable_data(), nbands * ng));
                }
                return results;
            },
            py::arg("values"), py::arg("nbands"), py::arg("ng"), py::arg("g_vectors"),
            "threads 轨 type-1 NUFFT（spread 离散伴随）：盒值 (nbands, Σnb) → G 系数 (nbands, ng)。")
        .def(
            "box_spectral_gather_moment",
            [](CpuCalculationContext& context, py::handle values, std::size_t nbands,
               std::size_t ng, py::handle g_vectors) -> py::tuple {
                require_ready(context.box_spectral_ready(), "box_spectral_gather_moment");
                const std::span<const std::size_t> offsets = context.box_grid_offsets();
                const std::size_t box_count = offsets.size() - 1U;
                const std::size_t total = offsets.back();
                py::array values_array = checked_array(values, py::dtype::of<Complex>(), "values");
                if (static_cast<std::size_t>(values_array.size()) != nbands * total) {
                    throw py::value_error("values 元素数须为 nbands·Σnb");
                }
                py::array g_array = checked_array(g_vectors, py::dtype::of<double>(), "g_vectors");
                if (g_array.ndim() != 2 || g_array.shape(1) != 3 ||
                    static_cast<std::size_t>(g_array.shape(0)) != ng) {
                    throw py::value_error("g_vectors 必须是 (ng, 3) 的 float64 数组");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, ng);
                py::array_t<Complex> moments(std::vector<py::ssize_t>{
                    static_cast<py::ssize_t>(box_count), static_cast<py::ssize_t>(nbands),
                    static_cast<py::ssize_t>(ng), 3});
                std::fill_n(moments.mutable_data(), static_cast<std::size_t>(moments.size()),
                            Complex(0.0, 0.0));
                {
                    py::gil_scoped_release release;
                    context.box_spectral_gather_moment(
                        std::span<const Complex>(static_cast<const Complex*>(values_array.data()),
                                                 nbands * total),
                        nbands, ng,
                        std::span<const double>(static_cast<const double*>(g_array.data()),
                                                3U * ng),
                        std::span<Complex>(results.mutable_data(), nbands * ng),
                        std::span<Complex>(moments.mutable_data(),
                                           static_cast<std::size_t>(moments.size())));
                }
                return py::make_tuple(results, moments);
            },
            py::arg("values"), py::arg("nbands"), py::arg("ng"), py::arg("g_vectors"),
            "threads 轨 G 加权逐盒矩 gather（与 box_spectral_gather 同一内部实现，ADR-0077 "
            "D3-a）：返回 (coefficients (nbands, ng), box_moments (nbox, nbands, ng, 3))，"
            "M[b,k,g,d] = i·g_d·contrib_b（逐盒分辨）。")
        // ---- wave-22/B4（ADR-0064 D6.2/D6.5）：耦合原语（S2 索引映射 + 上盒/累加 act）----
        .def_property_readonly("box_grid_refine", &CpuCalculationContext::box_grid_refine,
                               "全部盒同一公度整数加密倍数 s（prepare_box_cache 派生；stencil 网格 = s·全局网格）。")
        .def_property_readonly("box_grid_node_aligned",
                               &CpuCalculationContext::box_grid_node_aligned,
                               "盒点是否落在 stencil 网格节点上（B1 origin snap；false ⇒ gather 显式拒绝）。")
        .def(
            "box_grid_index",
            [](py::object self) {
                const CpuCalculationContext& context = self.cast<const CpuCalculationContext&>();
                require_ready(context.box_cache_ready(), "box_grid_index");
                const std::span<const std::int64_t> index = context.box_grid_index();
                py::array_t<std::int64_t> result(static_cast<py::ssize_t>(index.size()));
                std::copy(index.begin(), index.end(), result.mutable_data());
                return result;
            },
            "盒点 → stencil 网格 C-order 节点下标（int64 快照；(Σnb,)，setup 派生 S2 驻留表）。")
        // wave-23/H47（H7）：选择阵判定表只读诊断（本地属性，非 wire 面；0 = 空/无快路径）。
        .def_property_readonly(
            "box_upload_selection_bytes", &CpuCalculationContext::box_upload_selection_bytes,
            "上盒选择阵判定表字节数（wave-23/H47 H7；(Σnb,) uint8，与 box_grid_index 同批驻留/"
            "同批作废；0 = 空/无快路径）。")
        .def(
            "gather_boxes_from_grid",
            [](CpuCalculationContext& context, py::handle grid_values,
               std::size_t nbands) -> py::array_t<Complex> {
                require_ready(context.box_cache_ready(), "gather_boxes_from_grid");
                const std::size_t total = context.box_grid_offsets().back();
                const std::size_t grid_points =
                    (context.box_grid_refine() * context.ngrid_x()) *
                    (context.box_grid_refine() * context.ngrid_y()) *
                    (context.box_grid_refine() * context.ngrid_z());
                py::array grid_array =
                    checked_array(grid_values, py::dtype::of<Complex>(), "grid_values");
                if (static_cast<std::size_t>(grid_array.size()) != nbands * grid_points) {
                    throw py::value_error("grid_values 元素数须为 nbands·prod(grid_shape)");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total);
                {
                    py::gil_scoped_release release;
                    context.gather_boxes_from_grid(
                        std::span<const Complex>(static_cast<const Complex*>(grid_array.data()),
                                                 nbands * grid_points),
                        nbands,
                        std::span<Complex>(results.mutable_data(), nbands * total));
                }
                return results;
            },
            py::arg("grid_values"), py::arg("nbands"),
            "threads 轨 U1/U2 节点取值：网格场 (nbands, prod(stencil_grid)) complex128 → 新分配盒值 "
            "(nbands, Σnb) complex128（消费驻留 S2 索引映射；需 node_aligned）。")
        .def(
            "upload_boxes_from_grid",
            [](CpuCalculationContext& context, py::handle grid_values,
               std::size_t nbands) -> py::array_t<Complex> {
                require_ready(context.box_cache_ready(), "upload_boxes_from_grid");
                const std::size_t total = context.box_grid_offsets().back();
                const std::size_t grid_points =
                    (context.box_grid_refine() * context.ngrid_x()) *
                    (context.box_grid_refine() * context.ngrid_y()) *
                    (context.box_grid_refine() * context.ngrid_z());
                py::array grid_array =
                    checked_array(grid_values, py::dtype::of<Complex>(), "grid_values");
                if (static_cast<std::size_t>(grid_array.size()) != nbands * grid_points) {
                    throw py::value_error("grid_values 元素数须为 nbands·prod(grid_shape)");
                }
                py::array_t<Complex> results = zeroed_matrix<Complex>(nbands, total);
                {
                    py::gil_scoped_release release;
                    context.upload_boxes_from_grid(
                        std::span<const Complex>(static_cast<const Complex*>(grid_array.data()),
                                                 nbands * grid_points),
                        nbands,
                        std::span<Complex>(results.mutable_data(), nbands * total));
                }
                return results;
            },
            py::arg("grid_values"), py::arg("nbands"),
            "threads 轨 U3 上盒稀疏乘：网格场 (nbands, prod(stencil_grid)) complex128 → 新分配盒值 "
            "(nbands, Σnb) complex128（消费驻留 stencil/S2 表；重复 act 零重建）。")
        .def(
            "box_domain_stats",
            [](const CpuCalculationContext& context) {
                const std::array<std::uint64_t, 10> stats = context.box_domain_stats();
                py::list result;
                for (const std::uint64_t value : stats) {
                    result.append(value);
                }
                return result;
            },
            "ADR-0085 D6：H_box 属主空间分治 10 槽通信结构统计（全池汇总；下标定义见 "
            "cpu_calculation_context.h）。")
        .def(
            "reset_box_domain_stats",
            [](CpuCalculationContext& context) { context.reset_box_domain_stats(); },
            "清零本 rank 的 10 槽 H_box 域统计计数（不失效属主计划缓存）。")
        .def(
            "accumulate_boxes_to_grid",
            [](CpuCalculationContext& context, py::handle box_values, std::size_t nbands,
               py::handle grid_values) -> py::object {
                require_ready(context.box_cache_ready(), "accumulate_boxes_to_grid");
                const std::size_t total = context.box_grid_offsets().back();
                const std::size_t grid_points =
                    (context.box_grid_refine() * context.ngrid_x()) *
                    (context.box_grid_refine() * context.ngrid_y()) *
                    (context.box_grid_refine() * context.ngrid_z());
                py::array box_array =
                    checked_array(box_values, py::dtype::of<Complex>(), "box_values");
                if (static_cast<std::size_t>(box_array.size()) != nbands * total) {
                    throw py::value_error("box_values 元素数须为 nbands·Σnb");
                }
                py::array grid_array =
                    checked_array(grid_values, py::dtype::of<Complex>(), "grid_values");
                if (!grid_array.writeable()) {
                    throw py::value_error("grid_values 必须可写（累加 += 语义）");
                }
                if (static_cast<std::size_t>(grid_array.size()) != nbands * grid_points) {
                    throw py::value_error("grid_values 元素数须为 nbands·prod(grid_shape)");
                }
                py::object result_object = py::reinterpret_borrow<py::object>(grid_values);
                {
                    py::gil_scoped_release release;
                    context.accumulate_boxes_to_grid(
                        std::span<const Complex>(static_cast<const Complex*>(box_array.data()),
                                                 nbands * total),
                        nbands,
                        std::span<Complex>(static_cast<Complex*>(grid_array.mutable_data()),
                                           nbands * grid_points));
                }
                return result_object;
            },
            py::arg("box_values"), py::arg("nbands"), py::arg("grid_values"),
            "threads 轨 C3 返回耦合（伴随累加）：盒值 (nbands, Σnb) → 网格场 "
            "(nbands, prod(stencil_grid)) **原地 += **（消费驻留 stencil/S2 表；s=1 逐位 scatter-add）。")
        .def(
            "accumulate_spherical_to_grid",
            [](CpuCalculationContext& context, py::handle point_values, std::size_t nbands,
               py::handle grid_values) -> py::object {
                require_ready(context.box_cache_ready(), "accumulate_spherical_to_grid");
                const std::size_t total = context.spherical_stencil_points();
                const std::size_t grid_points =
                    (context.box_grid_refine() * context.ngrid_x()) *
                    (context.box_grid_refine() * context.ngrid_y()) *
                    (context.box_grid_refine() * context.ngrid_z());
                py::array point_array =
                    checked_array(point_values, py::dtype::of<Complex>(), "point_values");
                if (static_cast<std::size_t>(point_array.size()) != nbands * total) {
                    throw py::value_error("point_values 元素数须为 nbands·spherical_stencil_points");
                }
                py::array grid_array =
                    checked_array(grid_values, py::dtype::of<Complex>(), "grid_values");
                if (!grid_array.writeable()) {
                    throw py::value_error("grid_values 必须可写（累加 += 语义）");
                }
                if (static_cast<std::size_t>(grid_array.size()) != nbands * grid_points) {
                    throw py::value_error("grid_values 元素数须为 nbands·prod(grid_shape)");
                }
                py::object result_object = py::reinterpret_borrow<py::object>(grid_values);
                {
                    py::gil_scoped_release release;
                    context.accumulate_spherical_to_grid(
                        std::span<const Complex>(static_cast<const Complex*>(point_array.data()),
                                                 nbands * total),
                        nbands,
                        std::span<Complex>(static_cast<Complex*>(grid_array.mutable_data()),
                                           nbands * grid_points));
                }
                return result_object;
            },
            py::arg("point_values"), py::arg("nbands"), py::arg("grid_values"),
            "球格点伴随累加 Wᵀ：球点值 (nbands, spherical_stencil_points) → 网格场 "
            "(nbands, prod(stencil_grid)) **原地 += **（与 threads/server 共用同一 C++ 核）。");

    expose_binding_kernels(wrapper);
    expose_pwproj(scope);
}

} // namespace adm::binding
