#include "abk/geometry/real_space_partition_scheme.h"

namespace abk {

std::size_t npt(const RealSpacePartitionScheme& scheme) noexcept {
    return scheme.ngrid[0] * scheme.ngrid[1] * scheme.ngrid[2];
}

} // namespace abk
