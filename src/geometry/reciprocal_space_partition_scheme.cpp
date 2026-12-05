#include "abk/geometry/reciprocal_space_partition_scheme.h"

namespace abk {

bool is_inside_cutoff(const ReciprocalSpacePartitionScheme& scheme,
                      const double g_cart[3]) noexcept {
    // |G+k|²/2：g_cart 传入的是 (G+k) 的笛卡尔分量，单位 Hartree（ħ²/2m = 1）。
    const double kinetic =
        0.5 * (g_cart[0] * g_cart[0] + g_cart[1] * g_cart[1] + g_cart[2] * g_cart[2]);
    return kinetic <= scheme.cutoff;
}

} // namespace abk
