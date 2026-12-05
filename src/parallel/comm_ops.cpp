#include "abk/parallel/comm_ops.h"

namespace abk {

void barrier(const CommunicationDomain& cd) noexcept {
#ifdef ABK_HAS_MPI
    if (cd.size() == 1) {
        return;
    }
    MPI_Barrier(cd.handle());
#else
    (void)cd;
#endif
}

} // namespace abk
