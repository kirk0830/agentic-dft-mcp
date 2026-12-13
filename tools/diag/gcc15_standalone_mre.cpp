// TEMPORARY diagnostic MRE — GCC15/resolute SLP miscompile (wave-12/23k-n round 3; NEVER merge).
// Zero adm/gtest headers: only declarations actually used are inlined from comm_ops.h,
// communication_domain.h, hpsi.h, forces.h, kb.h, tolerance_mode.h (round-2 TU no longer
// includes allocation_probe.h).  Links libadm_kernel.a only for the correct u oracle.
// CI expectation: -O3/-O2 rc=1 with an O(1) x/y u gap; -O0/-O1/-fno-tree-slp-vectorize rc=0.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>
using Complex = std::complex<double>;

namespace adm {
// Exact serial CommunicationDomain ABI: libadm reads rank_/size_ by offset.
class CommunicationDomain {
public:
    CommunicationDomain() noexcept = default;
    CommunicationDomain(const CommunicationDomain&) = delete;
    CommunicationDomain& operator=(const CommunicationDomain&) = delete;
    int rank() const noexcept { return rank_; }
    int size() const noexcept { return size_; }
private:
    int rank_ = 0;
    int size_ = 1;
    bool owned_ = false;
};
enum class NonlocalForceStatus { OK = 0, BAD_SHAPE = 1, BAD_VALUE = 2 };
void calc_kb_factorization(
    std::span<const double> beta_radial, std::span<const int> angular_momenta,
    std::span<const double> projector_coupling, std::span<const double> atom_positions,
    std::span<const double> g_shifted, std::span<const double> grid_radius,
    std::span<const double> grid_weights, std::span<double> g_norm, std::span<double> unit_vectors,
    std::span<double> integrand, std::span<double> radial_fourier,
    std::span<double> channel_fourier, std::span<Complex> atom_phase,
    std::span<Complex> projectors, std::span<double> channel_coupling);
NonlocalForceStatus calc_force_nonlocal(
    const CommunicationDomain& cd, std::span<const double> beta_radial,
    std::span<const int> angular_momenta, std::span<const double> projector_coupling,
    std::span<const double> atom_positions, std::span<const double> grid_radius,
    std::span<const double> grid_weights, double volume,
    std::span<const std::span<const Complex>> wfc_bands,
    std::span<const std::span<const double>> occupations,
    std::span<const std::span<const double>> g_shifted, std::span<const double> kweights,
    std::span<double> g_norm, std::span<double> unit_vectors, std::span<double> integrand,
    std::span<double> radial_fourier, std::span<double> channel_fourier,
    std::span<Complex> atom_phase, std::span<Complex> projectors,
    std::span<double> channel_coupling, std::span<Complex> projection_local,
    std::span<Complex> projection, std::span<Complex> gradient_local,
    std::span<Complex> gradient, std::span<double> force_result);
} // namespace adm
namespace adm_test {
inline double select_tol(double serial, double /*mpi*/) { return serial; } // ADM_HAS_MPI=OFF
} // namespace adm_test

struct Golden {
    std::size_t nproj = 0, nmesh = 0, natom = 0, rank = 0, ng = 0, nband = 0;
    double volume = 0.0;
    std::vector<int> angular_momenta;
    std::vector<double> grid_radius, grid_weights, beta_radial, projector_coupling, atom_positions;
    std::vector<double> kweights, k_cart, g_shifted, occupations;
    std::vector<Complex> wfc_bands;
};
struct Tokens {
    std::vector<std::string> d;
    std::size_t i = 0;
    explicit Tokens(const std::string& path) {
        std::ifstream f(path);
        d.assign(std::istream_iterator<std::string>(f), std::istream_iterator<std::string>());
    }
    bool done() const { return i >= d.size(); }
    std::string next() { return d.at(i++); }
    std::size_t num() { return static_cast<std::size_t>(std::stoull(next())); }
    double val() { return std::strtod(next().c_str(), nullptr); }
    void vec(std::vector<double>& v) { v.resize(num()); for (double& x : v) x = val(); }
    void ivec(std::vector<int>& v) { v.resize(num()); for (int& x : v) x = static_cast<int>(num()); }
    void cvec(std::vector<Complex>& v) { v.resize(num() / 2); for (Complex& x : v) x = Complex(val(), val()); }
};
bool load_golden(Golden& g) {
    Tokens in(std::string(ADM_TEST_DATA_DIR) + "/kb_force/triclinic_multi_atom.txt");
    while (!in.done()) {
        const std::string k = in.next();
        if (k == "nproj") g.nproj = in.num();
        else if (k == "nmesh") g.nmesh = in.num();
        else if (k == "natom") g.natom = in.num();
        else if (k == "rank") g.rank = in.num();
        else if (k == "volume") g.volume = in.val();
        else if (k == "angular_momenta") in.ivec(g.angular_momenta);
        else if (k == "grid_radius") in.vec(g.grid_radius);
        else if (k == "grid_weights") in.vec(g.grid_weights);
        else if (k == "beta_radial") in.vec(g.beta_radial);
        else if (k == "projector_coupling") in.vec(g.projector_coupling);
        else if (k == "atom_positions") in.vec(g.atom_positions);
        else if (k == "kweights") in.vec(g.kweights);
        else if (k == "k_cart") in.vec(g.k_cart);
        else if (k == "ng") g.ng = in.num();
        else if (k == "nband") g.nband = in.num();
        else if (k == "occupations") in.vec(g.occupations);
        else if (k == "g_shifted") in.vec(g.g_shifted);
        else if (k == "wfc_bands") in.cvec(g.wfc_bands);
        else if (k == "force_nonlocal" || k == "force_nonlocal_finite_difference") {
            std::size_t n = in.num();
            while (n-- > 0) (void)in.val();
        } else if (k == "version" || k == "nk") (void)in.num();
        else if (k == "wavevector" || k == "case" || k == "reference") (void)in.next();
        else return false;
    }
    return g.ng != 0 && g.nband != 0 && g.g_shifted.size() == 3 * g.ng &&
           g.wfc_bands.size() == g.nband * g.ng;
}
struct Scratch {
    std::vector<double> g_norm, unit, integ, radial, chan, coupling, force;
    std::vector<Complex> phase, projectors, plocal, projection, glocal, gradient;
    void resize(const Golden& g) {
        const std::size_t ng = g.ng, rank = g.rank, nb = g.nband;
        g_norm.resize(ng); unit.resize(3 * ng); integ.resize(g.nmesh);
        radial.resize(g.nproj * ng); chan.resize(g.nproj * ng);
        phase.resize(ng); projectors.resize(ng * rank); coupling.resize(rank * rank);
        plocal.resize(rank * nb); projection.resize(rank * nb);
        glocal.resize(3 * rank * nb); gradient.resize(3 * rank * nb);
        force.resize(g.natom * 3);
    }
};

int main() {
    Golden g;
    if (!load_golden(g)) { std::printf("cannot load golden\n"); return 2; }
    const adm::CommunicationDomain cd;
    Scratch s;
    s.resize(g);
    const std::vector<std::span<const Complex>> wfc{std::span<const Complex>(g.wfc_bands)};
    const std::vector<std::span<const double>> occ{std::span<const double>(g.occupations)};
    const std::vector<std::span<const double>> shifted{std::span<const double>(g.g_shifted)};
    if (adm::calc_force_nonlocal(cd, g.beta_radial, g.angular_momenta, g.projector_coupling,
            g.atom_positions, g.grid_radius, g.grid_weights, g.volume, wfc, occ, shifted,
            g.kweights, s.g_norm, s.unit, s.integ, s.radial, s.chan, s.phase, s.projectors,
            s.coupling, s.plocal, s.projection, s.glocal, s.gradient, s.force) !=
        adm::NonlocalForceStatus::OK) {
        std::printf("kernel status error\n");
        return 2;
    }
    // Full-G P from the same factorization kernel (verbatim from the reduced TU).
    const std::size_t ng = g.ng, nb = g.nband, rank = g.rank;
    std::vector<Complex> full_p(ng * rank, Complex(0.0, 0.0));
    std::vector<double> full_c(rank * rank, 0.0);
    {
        std::vector<double> a(ng, 0.0), b(3 * ng, 0.0), c(g.nmesh, 0.0);
        std::vector<double> d(g.nproj * ng, 0.0), e(g.nproj * ng, 0.0);
        std::vector<Complex> ph(ng, Complex(0.0, 0.0));
        adm::calc_kb_factorization(g.beta_radial, g.angular_momenta, g.projector_coupling,
            g.atom_positions, g.g_shifted, g.grid_radius, g.grid_weights, a, b, c, d, e, ph,
            full_p, full_c);
    }
    // SLP-suspect u reconstruction (verbatim from the reduced TU: 3-wide component inner loop).
    std::vector<Complex> u(3 * rank * nb, Complex(0.0, 0.0));
    std::vector<Complex> u_g(3 * rank * nb, Complex(0.0, 0.0));
    for (std::size_t ig = 0; ig < ng; ++ig) {
        const double* shifted = g.g_shifted.data() + ig * 3;
        for (std::size_t column = 0; column < rank; ++column) {
            const Complex conjugate = std::conj(full_p[ig * rank + column]);
            for (std::size_t band = 0; band < nb; ++band) {
                const Complex coefficient = conjugate * g.wfc_bands[band * ng + ig];
                for (std::size_t component = 0; component < 3; ++component) {
                    u[(column * nb + band) * 3 + component] += coefficient * shifted[component];
                    u_g[(column * nb + band) * 3 + component] +=
                        coefficient * (shifted[component] - g.k_cart[component]);
                }
            }
        }
    }
    const Complex i(0.0, 1.0);
    for (std::size_t index = 0; index < 3 * rank * nb; ++index) { u[index] *= i; u_g[index] *= i; }
    const double tol = adm_test::select_tol(1e-13, 1e-11);
    int failures = 0, xy = 0, z = 0;
    double u_gap = 0.0, u_scale = 0.0;
    for (std::size_t index = 0; index < 3 * rank * nb; ++index) {
        const double gap = std::abs(u[index] - s.gradient[index]);
        const double limit = tol * std::max(1.0, std::abs(u[index]));
        u_gap = std::max(u_gap, std::abs(u_g[index] - s.gradient[index]));
        u_scale = std::max(u_scale, std::abs(u[index]));
        if (!(gap < limit)) {
            ++failures;
            if (index % 3 == 2) ++z; else ++xy;
            std::printf("u 与 i·Σ(G+k)conj(P)ψ 不一致 index=%zu component=%zu gap=%g limit=%g\n",
                        index, index % 3, gap, limit);
        }
    }
    if (u_gap <= 1e-3 * std::max(u_scale, 1e-12)) { std::printf("u_gap too small\n"); return 2; }
    if (failures != 0) {
        std::printf("U_RECONSTRUCTION_O1_XY: xy=%d z=%d total=%d\n", xy, z, failures);
        std::printf("FAIL failures=%d\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
