#pragma once

// FFTW 自带线程支持的 setup 期开关（wave-3/16a-7-T1）：只配置 FFTW 的**全局 planner**，
// 不创建/销毁任何 plan。既有 3-pass FFT 核（make_fft_plans / fft_grid_to_g / fft_g_to_grid）
// 走同一个全局 planner，故先配置后规划即生效，核本身零改动（ADR-0019：只使能，不在此处提速）。

namespace abk {

// 配置 FFTW 线程 planner：进程级 fftw_init_threads 只做一次（static 守卫），
// fftw_plan_with_nthreads(nthreads) 全局生效于其后创建的所有 plan。调用时机：**setup 期、
// make_fft_plans 之前、串行调用**（FFTW 规划与 init_threads 都不是线程安全的）。
//
// nthreads >= 1（< 1 由 assert 拒绝）；nthreads == 1 与默认串行规划的数值逐位相同。
// 多 session 共享全局 planner：v1 每进程单一 nthreads 配置，重配只影响之后新建的 plan。
void init_fft_threads(int nthreads);

// 进程 teardown 释放 FFTW 线程支持（fftw_cleanup_threads）：只在进程退出前、且所有
// destroy_fft_plans 之后调一次。禁止每 session 调用（cleanup 之后再 init 的行为未定义，
// 本库不依赖）。
void cleanup_fft_threads() noexcept;

} // namespace abk
