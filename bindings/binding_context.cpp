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
        // 与 array_bridge.h:40-44 同口径恢复 numpy 默认可写语义。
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

py::array double_flat(py::object owner, std::span<double> values, bool read_only = false) {
    return flat_view(std::move(owner), py::dtype::of<double>(), values.data(), values.size(),
                     read_only);
}

py::array double_flat(py::object owner, std::span<const double> values, bool read_only = false) {
    return flat_view(std::move(owner), py::dtype::of<double>(), const_cast<double*>(values.data()),
                     values.size(), read_only);
}

py::array complex_flat(py::object owner, std::span<Complex> values, bool read_only = false) {
    return flat_view(std::move(owner), py::dtype::of<Complex>(), values.data(), values.size(),
                     read_only);
}

py::array int32_flat(py::object owner, std::span<const std::int32_t> values) {
    return flat_view(std::move(owner), py::dtype::of<std::int32_t>(),
                     const_cast<std::int32_t*>(values.data()), values.size(), true);
}

py::array complex_matrix(py::object owner, std::span<Complex> values, std::size_t rows,
                         std::size_t cols) {
    return matrix_view(std::move(owner), py::dtype::of<Complex>(), values.data(), rows, cols,
                       false);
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
        .value("SOLVER_FAILED", DavidsonStatus::SOLVER_FAILED, "LAPACK 失败。");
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

        // ---- 可写 staging/cache 视图（Python 非热点原语填；T5 消费）----
        .def(
            "kinetic",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "kinetic");
                require_bounds(ik, context.nk(), "ik");
                return double_flat(std::move(self), context.kinetic(ik));
            },
            py::arg("ik"), "第 ik 个 k 的动能对角 |G+k|^2/2（Hartree，长 ng_w(ik)），可写。")
        .def(
            "g_shifted",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "g_shifted");
                require_bounds(ik, context.nk(), "ik");
                const std::span<double> values = context.g_shifted(ik);
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, false);
            },
            py::arg("ik"), "第 ik 个 k 的 G+k 笛卡尔分量 (ng_w(ik), 3)（Bohr^-1），可写。")
        .def(
            "kb_p",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "kb_p");
                require_bounds(ik, context.nk(), "ik");
                const std::size_t rank = context.kb_rank();
                return complex_matrix(std::move(self), context.kb_p(ik), wave_count(context, ik),
                                      rank);
            },
            py::arg("ik"), "第 ik 个 k 的 KB 投影子 P (ng_w(ik), kb_rank) complex128，可写。")
        .def(
            "kb_c",
            [](CpuCalculationContext& context) {
                require_ready(context.kb_ready(), "kb_c");
                const std::size_t rank = context.kb_rank();
                // 25f-4（ADR-0055 D2）：驻留是逐物种耦合块（无全 C 矩阵）⇒ 本访问器是**观测
                // 重建**（从块重建全矩阵到自有 numpy 数组；只读观测，写入不落块存储）。
                py::array_t<double> observed = zeroed_matrix<double>(rank, rank);
                context.write_kb_c(std::span<double>(observed.mutable_data(), rank * rank));
                observed.attr("setflags")(false);
                return observed;
            },
            "KB 耦合矩阵 C (kb_rank, kb_rank) float64 的**观测重建**（从逐物种耦合块重建，只读"
            "观测副本；热路径禁调。写全矩阵请用 push_kb_c 适配器 / push_kb_c_block 新 push 面）。")
        .def(
            "kb_c_block",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.kb_ready(), "kb_c_block");
                require_bounds(kappa, context.kb_c_block_count(), "kappa");
                const std::size_t rank = context.kb_c_block_rank(kappa);
                return matrix_view(std::move(self), py::dtype::of<double>(),
                                   context.kb_c_block(kappa).data(), rank, rank, false);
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
        .def(
            "push_kb_c_full",
            [](CpuCalculationContext& context, py::handle values) {
                require_ready(context.kb_ready(), "push_kb_c_full");
                const std::size_t rank = context.kb_rank();
                py::array array = checked_array(values, py::dtype::of<double>(), "kb_c");
                if (static_cast<std::size_t>(array.size()) != rank * rank) {
                    throw py::value_error("kb_c 元素数必须为 kb_rank²（" +
                                          std::to_string(rank * rank) + "），实际 " +
                                          std::to_string(static_cast<std::size_t>(array.size())));
                }
                context.push_kb_c_full(
                    std::span<const double>(static_cast<const double*>(array.data()), rank * rank));
                py::array_t<double> observed = zeroed_matrix<double>(rank, rank);
                context.write_kb_c(std::span<double>(observed.mutable_data(), rank * rank));
                observed.attr("setflags")(false);
                return observed;
            },
            py::arg("values"),
            "**全矩阵适配器**（25f-4 卡绑定临时态，25e-3 通道删除时一并删）：收 (kb_rank,"
            "kb_rank) 全 C → 按物种列偏移切块存入块存储（跨物种块外元素丢弃），返回观测重建。")
        .def_property_readonly("kb_c_block_count", &CpuCalculationContext::kb_c_block_count,
                               "KB 耦合块数（prepare_kb 后单块；prepare_forces 后 = 物种数）。")
        .def(
            "rho_complex",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.rho_ready(), "rho_complex");
                return complex_flat(std::move(self), context.rho_complex());
            },
            "ρ staging 的复数视图（长本 rank slab = nplane_local*nx*ny），Python 填。")
        .def(
            "vh_g",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vh_g");
                return complex_flat(std::move(self), context.vh_g());
            },
            "Hartree 势 V_H(G)（长 ng_local_density），Python 填。")
        .def(
            "vloc_g",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vloc_g");
                return complex_flat(std::move(self), context.vloc_g());
            },
            "局域势 V_loc(G)（长 ng_local_density），Python 填。")
        .def(
            "vxc_grid",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vxc_grid");
                return double_flat(std::move(self), context.vxc_grid());
            },
            "V_xc(r) 实空间视图（长 slab），Python 填。")
        .def(
            "vxc_complex",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vxc_complex");
                return complex_flat(std::move(self), context.vxc_complex());
            },
            "V_xc(r) 的复数 scratch（长 slab，核写）。")
        .def(
            "vxc_g",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.potential_ready(), "vxc_g");
                return complex_flat(std::move(self), context.vxc_g());
            },
            "V_xc(G)（长 ng_local_density；context_potential_grid 后持组装结果）。")

        // ---- 场输出 / wfc 视图（Python 填初值、核写后 Python 读）----
        .def(
            "wfc",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "wfc");
                require_bounds(ik, context.nk(), "ik");
                return complex_matrix(std::move(self), context.wfc(ik), context.nband(),
                                      wave_count(context, ik));
            },
            py::arg("ik"),
            "第 ik 个 k 的 front 波函数 (nband, ng_w(ik)) complex128 可写；.T 即 F 连续视图。\n"
            "accept_wfc/eigensolve-OK 会奇偶换指针 ⇒ 之后须重取本视图。")
        .def(
            "wfc_back",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "wfc_back");
                require_bounds(ik, context.nk(), "ik");
                return complex_matrix(std::move(self), context.wfc_back(ik), context.nband(),
                                      wave_count(context, ik));
            },
            py::arg("ik"), "第 ik 个 k 的 back 波函数 (nband, ng_w(ik)) complex128 可写。")
        .def(
            "evals",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "evals");
                require_bounds(ik, context.nk(), "ik");
                return double_flat(std::move(self), context.evals(ik));
            },
            py::arg("ik"), "第 ik 个 k 的本征值 (nband,)（Hartree，升序）可写。")
        .def(
            "hpsi_apply",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.eigensolve_ready(), "hpsi_apply");
                require_bounds(ik, context.nk(), "ik");
                return matrix_view(std::move(self), py::dtype::of<Complex>(),
                                   context.hpsi_apply().data(), context.nband(),
                                   wave_count(context, ik), false);
            },
            py::arg("ik"),
            "Hψ 驻留缓冲的前缀视图 (nband, ng_w(ik))（暖启动 RR 的 result 目标），可写。")
        .def(
            "rho_grid",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "rho_grid");
                return double_flat(std::move(self), context.rho_grid());
            },
            "实空间价密度 ρ(r)（长 slab，Bohr^-3）可写；forces 消费前 Python 写累加价密度。")
        .def(
            "potential_grid_field",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "potential_grid_field");
                return complex_flat(std::move(self), context.potential_grid());
            },
            "实空间总势 V(r)（长 slab，Hartree）可写/核写。\n"
            "命名说明：`potential_grid()` 是 T3b assembly 原语（类方法名 ≡ C++ 名去前缀），\n"
            "故该驻留场访问器加 `_field` 后缀避免同名遮蔽。")
        .def(
            "rho_g",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_setup(context, "rho_g");
                return complex_flat(std::move(self), context.rho_g());
            },
            "倒空间密度 ρ(G)（长 ng_local_density）可写。")

        // ---- D-staging（forces 备料；ragged 逐物种表返回 flat 一维视图）----
        .def(
            "positions",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "positions");
                return matrix_view(std::move(self), py::dtype::of<double>(),
                                   context.positions().data(), context.forces_natom(), 3, false);
            },
            "原子位置 (natom, 3)（Bohr）可写。")
        .def(
            "charges",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "charges");
                return double_flat(std::move(self), context.charges());
            },
            "逐原子价电荷 (natom,) 可写。")
        .def(
            "beta_radial",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "beta_radial");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return double_flat(std::move(self), context.beta_radial(kappa));
            },
            py::arg("kappa"),
            "物种 kappa 的 r·β(r) 平铺视图（长 nproj*nmesh）；Python 按 (nproj, nmesh) 自行\n"
            "reshape（nproj = 该物种角动量表长度，nmesh = radial_sizes[kappa]）。")
        .def(
            "projector_coupling",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "projector_coupling");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return double_flat(std::move(self), context.projector_coupling(kappa));
            },
            py::arg("kappa"),
            "物种 kappa 的 D_ij 平铺视图（长 nproj^2，Hartree）；Python reshape 为 (nproj, "
            "nproj)。")
        .def(
            "grid_radius",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "grid_radius");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return double_flat(std::move(self), context.grid_radius(kappa));
            },
            py::arg("kappa"), "物种 kappa 的径向网格 r（长 nmesh，Bohr）可写。")
        .def(
            "grid_weights",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "grid_weights");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return double_flat(std::move(self), context.grid_weights(kappa));
            },
            py::arg("kappa"), "物种 kappa 的径向积分权重 rab（长 nmesh）可写。")
        .def(
            "vloc_form_factor",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "vloc_form_factor");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return complex_flat(std::move(self), context.vloc_form_factor(kappa));
            },
            py::arg("kappa"),
            "物种 kappa 的局域形状因子 V_loc(G)（长 ng_local_density，Hartree）可写。")
        .def(
            "core_form_factor",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.forces_ready(), "core_form_factor");
                require_bounds(kappa, context.forces_nspecies(), "kappa");
                return complex_flat(std::move(self), context.core_form_factor(kappa));
            },
            py::arg("kappa"),
            "物种 kappa 的芯形状因子（长 ng_local_density；presence=0 的物种恒为空）可写。")

        // ---- T3c-4b：stress 备料 + staging 视图（只 own 存储，内容由 Python 填）----
        .def(
            "prepare_stress",
            [](CpuCalculationContext& context, double alpha, std::size_t nspecies) {
                require_setup(context, "prepare_stress");
                require_ready(context.eigensolve_ready(), "prepare_stress");
                require_ready(context.kb_ready(), "prepare_stress");
                require_ready(context.forces_ready(), "prepare_stress");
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
            "须 setup + prepare_eigensolve + prepare_kb + prepare_forces 之后（应力与力共享\n"
            "同一份 UPF 表/positions/charges，只在最后一层微分分叉）。")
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
             py::arg("kappa") = 0, "物种 kappa 的投影子数 nproj_κ（beta_radial 的表行数）。")
        .def("stress_radial_size", &CpuCalculationContext::stress_radial_size, py::arg("kappa") = 0,
             "物种 kappa 的径向网格点数 nmesh_κ。")
        .def("stress_kb_rank", &CpuCalculationContext::stress_kb_rank, py::arg("kappa") = 0,
             "物种 kappa 的 KB 列秩（becp 列块长；Σ_κ 等于全系统 kb_rank）。")
        .def(
            "stress_g_cart",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_g_cart");
                const std::span<double> values = context.stress_g_cart();
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, false);
            },
            "本 rank 密度球内 G (ng_local_density, 3)（Bohr^-1），Python 填。")
        .def(
            "stress_g_squared",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_g_squared");
                return double_flat(std::move(self), context.stress_g_squared());
            },
            "对应 |G|^2（长 ng_local_density，Bohr^-2），Python 填。")
        .def(
            "stress_structure_factor",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_structure_factor");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return complex_flat(std::move(self), context.stress_structure_factor(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的单位权重结构因子 S_κ(G)（长 ng_local_density），Python 填"
            "（local/NLCC 项）。")
        .def(
            "stress_vxc_g",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_vxc_g");
                return complex_flat(std::move(self), context.stress_vxc_g());
            },
            "纯 V_xc(G)（长 ng_local_density），Python 用一次 FFT 填（NLCC 项自变量）。")
        .def(
            "stress_ewald_g_cart",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_ewald_g_cart");
                const std::span<double> values = context.stress_ewald_g_cart();
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, false);
            },
            "Ewald G 球 (capacity, 3)（Bohr^-1，前 g_count 行有效），Python 填。")
        .def(
            "stress_ewald_g_squared",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_ewald_g_squared");
                return double_flat(std::move(self), context.stress_ewald_g_squared());
            },
            "Ewald G 球的 |G|^2（长 capacity），Python 填。")
        .def(
            "stress_ewald_structure_factor",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_ewald_structure_factor");
                return complex_flat(std::move(self), context.stress_ewald_structure_factor());
            },
            "电荷权重结构因子 S_Z(G)（长 capacity），Python 填。")
        .def(
            "stress_pair_vectors",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_pair_vectors");
                const std::span<double> values = context.stress_pair_vectors();
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, false);
            },
            "Ewald pair 矢量 R+τ_a−τ_b (pair_capacity, 3)（Bohr），Python 填。")
        .def(
            "stress_pair_distances",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_pair_distances");
                return double_flat(std::move(self), context.stress_pair_distances());
            },
            "pair 距离 r（长 pair_capacity，Bohr；r → 0 自能项须排除），Python 填。")
        .def(
            "stress_pair_charge_products",
            [](py::object self) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_pair_charge_products");
                return double_flat(std::move(self), context.stress_pair_charge_products());
            },
            "pair 电荷积 Z_a·Z_b（长 pair_capacity），Python 填。")
        .def(
            "stress_local_radial",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_local_radial");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_local_radial(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的局域赝势 V_loc,κ(r)（长 nmesh_κ，Hartree；UPF 已换算），Python 填。")
        .def(
            "stress_core_radial",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_core_radial");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_core_radial(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的 NLCC 芯**体**密度 ρ_c,κ(r)（长 nmesh_κ，Bohr^-3，read_upf 原样），"
            "Python 填（无芯物种整表留 0，由驱动层跳过）")
        .def(
            "stress_positions",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_positions");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                const std::span<double> values = context.stress_positions(kappa);
                return matrix_view(std::move(self), py::dtype::of<double>(), values.data(),
                                   values.size() / 3, 3, false);
            },
            py::arg("kappa") = 0,
            "物种 kappa 的原子子集 (natom_κ, 3)（Bohr；KB 相位的物种局部原子编号），Python 填。")
        .def(
            "stress_valence_charge",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_valence_charge");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_valence_charge(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的 Z_κ 标量槽（长 1，无量纲），Python 填（局域项的长程尾巴系数）。")
        .def(
            "stress_kb_coupling",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.stress_ready(), "stress_kb_coupling");
                require_bounds(kappa, context.stress_nspecies(), "kappa");
                return double_flat(std::move(self), context.stress_kb_coupling(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的 KB 耦合块 D_κ（长 rank_κ²，Hartree 行主序），Python 填"
            "（取自 kb_c() 的物种对角块，跨物种块恒 0）。");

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
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_radial");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.pwproj_radial(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的 r·f(r) 通道表（长 nchan_κ·nmesh_κ，每通道一张串联）可写；Python 自行\n"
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
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_grid_radius");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.pwproj_grid_radius(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的径向网格 r（长 nmesh_κ，Bohr）可写（UPF 原样或 25a-i 重采样三元组）。")
        .def(
            "pwproj_grid_weights",
            [](py::object self, std::size_t kappa) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_grid_weights");
                require_bounds(kappa, context.pwproj_nspecies(), "kappa");
                return double_flat(std::move(self), context.pwproj_grid_weights(kappa));
            },
            py::arg("kappa") = 0,
            "物种 kappa 的径向积分权重（长 nmesh_κ；rab 对应 A 路线，重采样路径给节点权重×函数值）"
            "可写。")
        .def(
            "pwproj_p",
            [](py::object self, std::size_t ik) {
                CpuCalculationContext& context = self.cast<CpuCalculationContext&>();
                require_ready(context.pwproj_ready(), "pwproj_p");
                require_bounds(ik, context.nk(), "ik");
                return complex_matrix(std::move(self), context.pwproj_p(ik),
                                      wave_count(context, ik), context.pwproj_column_total());
            },
            py::arg("ik"),
            "第 ik 个 k 的投影系数 P (ng_w(ik), pwproj_column_total()) complex128，可写；\n"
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

    expose_binding_kernels(wrapper);
    expose_pwproj(scope);
}

} // namespace adm::binding
