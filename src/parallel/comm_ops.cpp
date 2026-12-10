#include "adm/parallel/comm_ops.h"

namespace adm {

void barrier(const CommunicationDomain& cd) noexcept {
#ifdef ADM_HAS_MPI
    if (cd.size() == 1) {
        return;
    }
    MPI_Barrier(cd.handle());
#else
    (void)cd;
#endif
}

} // namespace adm
