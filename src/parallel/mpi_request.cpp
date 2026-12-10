#include "adm/parallel/mpi_request.h"

namespace adm {

MpiRequest::MpiRequest() noexcept = default;

MpiRequest::~MpiRequest() {
    wait();
}

#ifdef ADM_HAS_MPI
MpiRequest::MpiRequest(MPI_Request request) noexcept : request_(request), active_(true) {}
#endif

void MpiRequest::wait() noexcept {
#ifdef ADM_HAS_MPI
    if (!active_) {
        return;
    }
    MPI_Wait(&request_, MPI_STATUS_IGNORE);
    request_ = MPI_REQUEST_NULL;
#endif
    active_ = false;
}

MpiRequest::MpiRequest(MpiRequest&& other) noexcept : active_(other.active_) {
#ifdef ADM_HAS_MPI
    request_ = other.request_;
    other.request_ = MPI_REQUEST_NULL;
#endif
    other.active_ = false;
}

MpiRequest& MpiRequest::operator=(MpiRequest&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    wait();
#ifdef ADM_HAS_MPI
    request_ = other.request_;
    other.request_ = MPI_REQUEST_NULL;
#endif
    active_ = other.active_;
    other.active_ = false;
    return *this;
}

} // namespace adm
