#include "abk/fft/fft_threads.h"

#include <cassert>
#include <fftw3.h>

namespace abk {

void init_fft_threads(int nthreads) {
    assert(nthreads >= 1 && "FFTW 线程数至少为 1");
    // fftw_init_threads 是进程级的（全局线程支持）；plan_with_nthreads 只写全局 planner 的线程数，
    // 故每次 setup 都可重配，而 init 靠静态初始化恰好一次（FFTW 规划本身仍要求调用方串行）。
    static const bool THREADS_STARTED = [] {
        const bool started = fftw_init_threads() != 0;
        assert(started && "fftw_init_threads 失败：FFTW 线程支持不可用");
        return started;
    }();
    (void)THREADS_STARTED;
    fftw_plan_with_nthreads(nthreads);
}

void cleanup_fft_threads() noexcept {
    fftw_cleanup_threads();
}

} // namespace abk
