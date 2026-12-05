#include "abk/parallel/communication_domain.h"

namespace abk {

CommunicationDomain::CommunicationDomain() noexcept {
#ifdef ABK_HAS_MPI
    handle_ = MPI_COMM_WORLD;
    MPI_Comm_rank(handle_, &rank_);
    MPI_Comm_size(handle_, &size_);
#endif
}

CommunicationDomain::~CommunicationDomain() {
#ifdef ABK_HAS_MPI
    if (owned_ && handle_ != MPI_COMM_NULL) {
        MPI_Comm_free(&handle_);
    }
#endif
}

CommunicationDomain::CommunicationDomain(CommunicationDomain&& other) noexcept
    : rank_(other.rank_), size_(other.size_), owned_(other.owned_) {
#ifdef ABK_HAS_MPI
    handle_ = other.handle_;
    other.handle_ = MPI_COMM_NULL;
#endif
    other.owned_ = false;
}

CommunicationDomain& CommunicationDomain::operator=(CommunicationDomain&& other) noexcept {
    if (this == &other) {
        return *this;
    }
#ifdef ABK_HAS_MPI
    if (owned_ && handle_ != MPI_COMM_NULL) {
        MPI_Comm_free(&handle_);
    }
    handle_ = other.handle_;
    other.handle_ = MPI_COMM_NULL;
#endif
    rank_ = other.rank_;
    size_ = other.size_;
    owned_ = other.owned_;
    other.owned_ = false;
    return *this;
}

#ifdef ABK_HAS_MPI
CommunicationDomain::CommunicationDomain(MPI_Comm handle, bool owned) noexcept
    : handle_(handle), owned_(owned) {
    MPI_Comm_rank(handle_, &rank_);
    MPI_Comm_size(handle_, &size_);
}
#else
CommunicationDomain::CommunicationDomain(bool owned) noexcept : owned_(owned) {}
#endif

CommunicationDomain split_comm(const CommunicationDomain& parent, int color, int key) noexcept {
#ifdef ABK_HAS_MPI
    MPI_Comm child = MPI_COMM_NULL;
    MPI_Comm_split(parent.handle(), color, key, &child);
    return CommunicationDomain(child, true);
#else
    (void)parent;
    (void)color;
    (void)key;
    return CommunicationDomain(true);
#endif
}

CommunicationDomain duplicate_comm(const CommunicationDomain& parent) noexcept {
#ifdef ABK_HAS_MPI
    MPI_Comm child = MPI_COMM_NULL;
    MPI_Comm_dup(parent.handle(), &child);
    return CommunicationDomain(child, true);
#else
    (void)parent;
    return CommunicationDomain(true);
#endif
}

} // namespace abk
