#include "adm/scf/box_hamiltonian.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "adm/parallel/comm_ops.h"
#include "adm/pw/hpsi.h"
#include "adm/scf/dense_matrix.h"
#include "adm/scf/potential.h"

namespace adm {
namespace {

using Complex = std::complex<double>;

// C-order 全局网格 (x,y,z) → 本 rank FFTW slab ([iz][index_y][index_x]，x 最快)。
std::vector<Complex> local_slab_from_grid(const FftGridRankPartition& part, std::size_t ngrid_x,
                                          std::size_t ngrid_y, std::size_t ngrid_z,
                                          const std::vector<Complex>& grid) {
    const std::size_t plane_base = part.plane_start[part.irank];
    std::vector<Complex> slab(part.nplane_local * ngrid_x * ngrid_y, Complex{});
    for (std::size_t local_z = 0; local_z < part.nplane_local; ++local_z) {
        const std::size_t global_z = plane_base + local_z;
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
                slab[(local_z * ngrid_y + index_y) * ngrid_x + index_x] =
                    grid[(index_x * ngrid_y + index_y) * ngrid_z + global_z];
            }
        }
    }
    return slab;
}

// 本 rank slab → C-order 全局网格局部贡献（其余格点置 0；多 rank 由 allreduce 合成）。
void scatter_slab_to_grid(const FftGridRankPartition& part, std::size_t ngrid_x, std::size_t ngrid_y,
                          std::size_t ngrid_z, const std::vector<Complex>& slab,
                          std::vector<Complex>& grid) {
    const std::size_t plane_base = part.plane_start[part.irank];
    for (std::size_t local_z = 0; local_z < part.nplane_local; ++local_z) {
        const std::size_t global_z = plane_base + local_z;
        for (std::size_t index_y = 0; index_y < ngrid_y; ++index_y) {
            for (std::size_t index_x = 0; index_x < ngrid_x; ++index_x) {
                grid[(index_x * ngrid_y + index_y) * ngrid_z + global_z] =
                    slab[(local_z * ngrid_y + index_y) * ngrid_x + index_x];
            }
        }
    }
}

struct FftRoute {
    const CommunicationDomain& cd;
    const FftGridRankPartition& part;
    const PlanewaveParallelMapping& map;
    std::span<const std::int32_t> sticks;
    std::size_t ngrid_x;
    std::size_t ngrid_y;
    std::size_t ngrid_z;
    std::size_t stencil_npt;
    Buffer<Complex>& slab_work;
    Buffer<Complex>& stick_work;
    Buffer<Complex>& send_buf;
    Buffer<Complex>& recv_buf;
    const Buffer<fftw_plan>& plans;
    std::span<char> taken_scratch;
    std::span<std::size_t> locals_scratch;
    std::span<std::size_t> counts_scratch;

    // 波函数 (batch, ng) → C-order 全局 stencil 网格 (batch, stencil_npt)。
    std::vector<Complex> g_to_grid(const DenseMatrix& vectors) const {
        const std::size_t batch = vectors.rows();
        const std::size_t ng = vectors.cols();
        std::vector<Complex> grid(batch * stencil_npt, Complex{});
        std::vector<Complex> slab(part.nplane_local * ngrid_x * ngrid_y, Complex{});
        std::vector<Complex> local(stencil_npt, Complex{});
        for (std::size_t ib = 0; ib < batch; ++ib) {
            fft_g_to_grid(cd, part, map, ngrid_x, ngrid_y, ngrid_z, sticks,
                          std::span<const Complex>(vectors.data() + ib * ng, ng),
                          std::span<Complex>(slab.data(), slab.size()), slab_work, stick_work,
                          send_buf, recv_buf, plans, taken_scratch, locals_scratch, counts_scratch);
            std::fill(local.begin(), local.end(), Complex{});
            scatter_slab_to_grid(part, ngrid_x, ngrid_y, ngrid_z, slab, local);
            Complex* output = grid.data() + ib * stencil_npt;
            if (cd.size() == 1) {
                std::copy(local.begin(), local.end(), output);
            } else {
                allreduce(cd, local.data(), output, stencil_npt);
            }
        }
        return grid;
    }

    // C-order 全局 stencil 网格 (batch, stencil_npt) → 前向 FFT → applied += scale·球内行。
    void grid_to_g(const std::vector<Complex>& grid, DenseMatrix& applied, double scale) const {
        const std::size_t batch = applied.rows();
        const std::size_t ng = applied.cols();
        std::vector<Complex> full(stencil_npt, Complex{});
        std::vector<Complex> band(ng, Complex{});
        for (std::size_t ib = 0; ib < batch; ++ib) {
            const Complex* local = grid.data() + ib * stencil_npt;
            std::copy_n(local, stencil_npt, full.begin());
            const std::vector<Complex> slab = local_slab_from_grid(part, ngrid_x, ngrid_y, ngrid_z, full);
            fft_grid_to_g(cd, part, map, ngrid_x, ngrid_y, ngrid_z, sticks,
                          std::span<const Complex>(slab.data(), slab.size()),
                          std::span<Complex>(band.data(), band.size()), slab_work, stick_work,
                          send_buf, recv_buf, plans, taken_scratch, locals_scratch, counts_scratch);
            Complex* output = applied.data() + ib * ng;
            for (std::size_t ig = 0; ig < ng; ++ig) {
                output[ig] += band[ig] * scale;
            }
        }
    }
};

} // namespace

DavidsonApplier make_box_hpsi_applier(CpuCalculationContext& context, std::size_t ik,
                                      bool kb_spherical, BoxHpsiLayout layout) {
    const std::size_t refine = context.box_grid_refine();
    const std::size_t ngrid_x = refine * context.ngrid_x();
    const std::size_t ngrid_y = refine * context.ngrid_y();
    const std::size_t ngrid_z = refine * context.ngrid_z();
    const std::size_t stencil_npt = ngrid_x * ngrid_y * ngrid_z;
    const bool use_refined = refine > 1U;
    const FftRoute fft{
        context.comm(),
        use_refined ? context.partition_refined() : context.partition_wave(),
        use_refined ? context.map_refined(ik) : context.map_wave(ik),
        use_refined ? context.stick_columns_refined() : context.stick_columns_wave(),
        ngrid_x,
        ngrid_y,
        ngrid_z,
        stencil_npt,
        use_refined ? context.slab_work_refined() : context.slab_work(),
        use_refined ? context.stick_work_refined() : context.stick_work_wave(),
        use_refined ? context.send_buf_refined() : context.send_buf(),
        use_refined ? context.recv_buf_refined() : context.recv_buf(),
        use_refined ? context.plans_refined() : context.plans_wave(),
        use_refined ? context.validate_taken_refined() : context.validate_taken_wave(),
        use_refined ? context.validate_locals_refined() : context.validate_locals_wave(),
        use_refined ? context.validate_counts_refined() : context.validate_counts_wave(),
    };

    // 势格只在 applier 构造时组装一次；Davidson 内环固定势，零建势 FFT。
    const std::size_t npt_loc = context.partition_density().nplane_local * context.ngrid_x() *
                                context.ngrid_y();
    std::vector<Complex> potential_grid_box(npt_loc, Complex{});
    std::vector<Complex> vxc_complex(npt_loc, Complex{});
    std::vector<Complex> vxc_g(context.ng_local_density(), Complex{});
    calc_potential_grid(context.comm(), context.partition_density(), context.map_density(),
                        context.ngrid_x(), context.ngrid_y(), context.ngrid_z(),
                        context.stick_columns_density(), context.vh_g(), context.vxc_grid(),
                        context.vloc_lr_g(), potential_grid_box, vxc_complex, vxc_g,
                        context.slab_work(), context.stick_work_density(), context.send_buf(),
                        context.recv_buf(), context.plans_density(), context.validate_taken_density(),
                        context.validate_locals_density(), context.validate_counts_density());

    const std::size_t box_count = context.boxes_count();
    const std::vector<std::int64_t>& row_offsets = layout.row_offsets;
    const std::vector<std::int64_t>& row_counts = layout.row_counts;
    const std::vector<std::int64_t>& flat_index = layout.flat_index;
    const std::span<const double> beta_y =
        kb_spherical ? context.box_beta_y_spherical() : context.box_beta_y_uniform();
    const std::span<const std::size_t> box_grid_offsets = context.box_grid_offsets();
    const std::span<const double> box_grid_weights = context.box_grid_weights();
    const std::span<const double> box_short_values = context.box_short_values();
    const std::span<const std::uint32_t> box_species = context.box_species();
    const std::span<const std::size_t> sph_offsets = context.box_spherical_offsets();
    const std::span<const double> sph_weights = context.box_spherical_weights();
    const std::size_t total_uniform_points = box_grid_offsets.empty() ? 0U : box_grid_offsets.back();
    const std::size_t total_spherical_points = static_cast<std::size_t>(context.spherical_stencil_points());

    if (row_offsets.size() != box_count + 1U || row_counts.size() != box_count ||
        flat_index.size() != context.kb_rank() || row_offsets.front() != 0 ||
        row_offsets.back() != static_cast<std::int64_t>(beta_y.size())) {
        throw std::invalid_argument("box Hpsi 的 S2 行表布局与驻留盒表不符（须重跑 init_box_cache）");
    }
    std::vector<std::size_t> point_offsets(box_count, 0U);
    std::vector<std::size_t> point_counts(box_count, 0U);
    std::vector<double> point_weights;
    std::size_t total_kb_points = 0U;
    if (kb_spherical) {
        if (sph_offsets.empty() || box_species.size() != box_count) {
            throw std::invalid_argument("box Hpsi 的球格点偏移表未就绪（须先 setup 球格点）");
        }
        point_weights.reserve(total_spherical_points);
        for (std::size_t box = 0; box < box_count; ++box) {
            const std::size_t kappa = static_cast<std::size_t>(box_species[box]);
            const std::size_t count = sph_offsets[kappa + 1U] - sph_offsets[kappa];
            point_offsets[box] = total_kb_points;
            point_counts[box] = count;
            for (std::size_t point = 0; point < count; ++point) {
                point_weights.push_back(sph_weights[sph_offsets[kappa] + point]);
            }
            total_kb_points += count;
        }
    } else {
        if (box_grid_offsets.size() != box_count + 1U ||
            box_grid_weights.size() != total_uniform_points ||
            box_short_values.size() != total_uniform_points) {
            throw std::invalid_argument("box Hpsi 的均匀盒点表与盒数不符（须重跑 init_box_cache）");
        }
        point_weights.assign(box_grid_weights.begin(), box_grid_weights.end());
        total_kb_points = total_uniform_points;
        for (std::size_t box = 0; box < box_count; ++box) {
            point_offsets[box] = box_grid_offsets[box];
            point_counts[box] = box_grid_offsets[box + 1U] - box_grid_offsets[box];
        }
    }
    const std::size_t total_flat_rows = static_cast<std::size_t>(row_offsets.back());
    for (std::size_t box = 0; box < box_count; ++box) {
        const std::size_t row_count = static_cast<std::size_t>(row_counts[box]);
        if (row_count * point_counts[box] !=
            static_cast<std::size_t>(row_offsets[box + 1U] - row_offsets[box])) {
            throw std::invalid_argument("box Hpsi 的 S2 行数与盒点数不符（须重跑 init_box_cache）");
        }
    }
    std::vector<std::size_t> inv_perm;
    if (flat_index.size() == total_flat_rows) {
        std::vector<bool> visited(total_flat_rows, false);
        bool is_permutation = true;
        for (const std::int64_t value : flat_index) {
            if (value < 0 || static_cast<std::size_t>(value) >= total_flat_rows ||
                visited[static_cast<std::size_t>(value)]) {
                is_permutation = false;
                break;
            }
            visited[static_cast<std::size_t>(value)] = true;
        }
        if (is_permutation) {
            inv_perm.resize(total_flat_rows);
            for (std::size_t column = 0; column < flat_index.size(); ++column) {
                inv_perm[static_cast<std::size_t>(flat_index[column])] = column;
            }
        }
    }

    const std::span<const std::span<const double>> blocks = context.kb_c_block_views();
    const std::span<const std::size_t> block_offsets = context.kb_c_block_offsets();
    const double c_kb = static_cast<double>(stencil_npt) / context.volume();
    const std::span<const double> kinetic = context.kinetic(ik);
    const std::size_t ng = context.map_wave(ik).ngmax;

    return [&context, fft, ik, kb_spherical, potential_grid_box, row_offsets, row_counts,
            flat_index, beta_y, box_short_values, point_offsets, point_counts, point_weights,
            total_uniform_points, total_kb_points, total_flat_rows, inv_perm, blocks, block_offsets,
            c_kb, kinetic, ng](const DenseMatrix& vectors, DenseMatrix& applied) {
        const std::size_t batch = vectors.rows();
        if (batch == 0) {
            return;
        }
        assert(vectors.cols() == ng && applied.rows() == batch && applied.cols() == ng &&
               "box Hpsi 的波函数/输出须紧凑 (nband, ng_w(ik))");
        std::fill(applied.data(), applied.data() + batch * ng, Complex{});

        adm::hpsi_kinetic({vectors.data(), batch * ng}, kinetic, batch,
                          {applied.data(), batch * ng});
        adm::hpsi_potential(
            context.comm(), context.partition_wave(), context.map_wave(ik), context.ngrid_x(),
            context.ngrid_y(), context.ngrid_z(), context.stick_columns_wave(),
            {vectors.data(), batch * ng}, batch, potential_grid_box,
            {applied.data(), batch * ng}, {context.band_potential().data(), ng},
            context.slab_work(), context.stick_work_wave(), context.send_buf(), context.recv_buf(),
            context.plans_wave(), context.validate_taken_wave(), context.validate_locals_wave(),
            context.validate_counts_wave());

        // H_sr_box = Wᵀ diag(v_sr_box) W（系数 1.0，与 W1 vloc_sr_box 叶同构）。
        const std::vector<Complex> stencil_grid = fft.g_to_grid(vectors);
        std::vector<Complex> psi_u;
        if (!kb_spherical || total_uniform_points > 0U) {
            psi_u.resize(batch * total_uniform_points, Complex{});
            if (context.box_grid_node_aligned()) {
                context.gather_boxes_from_grid(stencil_grid, batch, psi_u);
            } else {
                context.upload_boxes_from_grid(stencil_grid, batch, psi_u);
            }
        }
        if (total_uniform_points > 0U && !box_short_values.empty()) {
            std::vector<Complex> sr_box(batch * total_uniform_points, Complex{});
            for (std::size_t ib = 0; ib < batch; ++ib) {
                for (std::size_t point = 0; point < total_uniform_points; ++point) {
                    sr_box[ib * total_uniform_points + point] =
                        psi_u[ib * total_uniform_points + point] * box_short_values[point];
                }
            }
            std::vector<Complex> grid_c(batch * fft.stencil_npt, Complex{});
            context.accumulate_boxes_to_grid(sr_box, batch, grid_c);
            fft.grid_to_g(grid_c, applied, 1.0);
        }

        // H_kb_box = C_kb · Wᵀ Bᵀ D B Q ψ（严格 Q†DQ，禁调 kb_p / hpsi_kb）。
        if (flat_index.empty() || total_flat_rows == 0U || total_kb_points == 0U) {
            return;
        }
        std::vector<Complex> psi_kb;
        if (kb_spherical) {
            psi_kb.resize(batch * total_kb_points, Complex{});
            context.upload_grid_to_spherical(stencil_grid, batch, psi_kb);
        } else {
            psi_kb = psi_u;
        }
        const std::size_t kb_rank = flat_index.size();
        std::vector<Complex> flat(batch * total_flat_rows, Complex{});
        std::vector<Complex> a(batch * kb_rank, Complex{});
        std::vector<Complex> d_a(batch * kb_rank, Complex{});
        std::vector<Complex> flat_sum(batch * total_flat_rows, Complex{});
        std::vector<Complex> box_field(batch * total_kb_points, Complex{});
        std::vector<Complex> psi_w;
        for (std::size_t ib = 0; ib < batch; ++ib) {
            const Complex* psi_band = psi_kb.data() + ib * total_kb_points;
            Complex* flat_band = flat.data() + ib * total_flat_rows;
            Complex* a_band = a.data() + ib * kb_rank;
            Complex* d_a_band = d_a.data() + ib * kb_rank;
            Complex* sum_band = flat_sum.data() + ib * total_flat_rows;
            Complex* field_band = box_field.data() + ib * total_kb_points;
            for (std::size_t box = 0; box < point_offsets.size(); ++box) {
                const std::size_t row_count = static_cast<std::size_t>(row_counts[box]);
                const std::size_t npt = point_counts[box];
                const std::size_t point_start = point_offsets[box];
                const std::size_t element_start = static_cast<std::size_t>(row_offsets[box]);
                const std::size_t row_base = element_start;
                psi_w.resize(npt);
                for (std::size_t point = 0; point < npt; ++point) {
                    psi_w[point] = psi_band[point_start + point] * point_weights[point_start + point];
                }
                for (std::size_t row = 0; row < row_count; ++row) {
                    const double* b_row = beta_y.data() + element_start + row * npt;
                    Complex total{};
                    for (std::size_t point = 0; point < npt; ++point) {
                        total += b_row[point] * psi_w[point];
                    }
                    flat_band[row_base + row] = total;
                }
            }
            for (std::size_t column = 0; column < kb_rank; ++column) {
                a_band[column] = flat_band[flat_index[column]];
            }
            for (std::size_t kappa = 0; kappa < blocks.size(); ++kappa) {
                const std::size_t begin = block_offsets[kappa];
                const std::size_t width = block_offsets[kappa + 1U] - begin;
                const double* block = blocks[kappa].data();
                for (std::size_t target = 0; target < width; ++target) {
                    const double* coupling_row = block + target * width;
                    Complex total{};
                    for (std::size_t source = 0; source < width; ++source) {
                        total += coupling_row[source] * a_band[begin + source];
                    }
                    d_a_band[begin + target] = total;
                }
            }
            if (!inv_perm.empty()) {
                for (std::size_t row = 0; row < total_flat_rows; ++row) {
                    sum_band[row] = d_a_band[inv_perm[row]];
                }
            } else {
                std::fill(sum_band, sum_band + total_flat_rows, Complex{});
                for (std::size_t column = 0; column < kb_rank; ++column) {
                    sum_band[flat_index[column]] += d_a_band[column];
                }
            }
            for (std::size_t box = 0; box < point_offsets.size(); ++box) {
                const std::size_t row_count = static_cast<std::size_t>(row_counts[box]);
                const std::size_t npt = point_counts[box];
                const std::size_t point_start = point_offsets[box];
                const std::size_t element_start = static_cast<std::size_t>(row_offsets[box]);
                const std::size_t row_base = element_start;
                for (std::size_t point = 0; point < npt; ++point) {
                    Complex total{};
                    for (std::size_t row = 0; row < row_count; ++row) {
                        total +=
                            sum_band[row_base + row] * beta_y.data()[element_start + row * npt + point];
                    }
                    field_band[point_start + point] = total * point_weights[point_start + point];
                }
            }
        }
        std::vector<Complex> grid_c(batch * fft.stencil_npt, Complex{});
        if (kb_spherical) {
            context.accumulate_spherical_to_grid(box_field, batch, grid_c);
        } else {
            context.accumulate_boxes_to_grid(box_field, batch, grid_c);
        }
        fft.grid_to_g(grid_c, applied, c_kb);
    };
}

} // namespace adm
