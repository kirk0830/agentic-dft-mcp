include(GoogleTest)

# 测试入口共享 main：MPI 构建下负责 MPI_Init/MPI_Finalize（CommunicationDomain 的前置条件）。
# allocation_probe.cpp 是全局 operator new/delete 计数探针的独立 TU：替换定义与测试调用必须分属
# 不同翻译单元，否则 GCC -O3 会报同 TU 的 mismatched-new-delete 误报（禁 -Wno-*，ADR-0049 D7）。
add_library(adm_test_main STATIC test_main.cpp allocation_probe.cpp)
target_link_libraries(adm_test_main PUBLIC GTest::gtest adm_kernel::adm_kernel)
target_compile_options(adm_test_main PRIVATE -Wall -Wextra -Wpedantic -Werror)

# 统一注册：单进程（gtest_discover_tests）+ MPI 构建下 2 rank 重跑同一二进制。
# 用例自身按 CommunicationDomain::size() 自适应，故同一份代码在 1/2 rank 下都成立。
function(adm_add_unit_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE adm_test_main)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
  gtest_discover_tests(${name})
  if(ADM_HAS_MPI)
    add_test(NAME ${name}_mpi2
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:${name}> ${MPIEXEC_POSTFLAGS})
    # 用户前缀里的 OpenMPI 会尝试加载未安装的 fabric 组件并打印告警（仅提示，不影响运行）。
    # ADM_TEST_MPI_MODE=1 打开 serial/MPI 容差分档（ADR-0050 A1.1②）：多 rank 变体下 allreduce
    # 的归约树改变了部分和与相加顺序，故该变体只保留按量级归一的判据（tests/tolerance_mode.h）。
    # serial 变体（上面的 gtest_discover_tests）不带该变量 ⇒ 仍走严格档。
    set_tests_properties(${name}_mpi2 PROPERTIES
      ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
  endif()
endfunction()

adm_add_unit_test(kernel_info_test)
adm_add_unit_test(buffer_test)
adm_add_unit_test(partition_scheme_test)
target_compile_definitions(partition_scheme_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
adm_add_unit_test(planewave_mapping_test)
# 全局逐 k 球枚举与并集棒表：离散集合对 Python 参考基准，含空球/触边/容量拒绝。
adm_add_unit_test(planewave_union_test)
target_compile_definitions(planewave_union_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
adm_add_unit_test(fft_grid_rank_partition_test)
adm_add_unit_test(communication_domain_test)
# serial/MPI 容差分档机制的机制自证（ADR-0050 A1.1②）：档位必须与本次 ctest 变体的 rank 数一致
# （serial 变体 1 rank → 严格档；_mpi2 变体 2 rank → 放松档）。实现见 tests/tolerance_mode.h。
adm_add_unit_test(tolerance_mode_test)
adm_add_unit_test(comm_ops_test)
# 小盒 ↔ slab 交换：ADR-0079 D2 的 setup 期 alltoallv int 计数/位移表（派生表不变量 + 正/反向
# 逐位 + 重叠盒 += 累加）。换向/累加语义原本只有 Python/binding 面消费，C++ 侧无覆盖。
adm_add_unit_test(box_exchange_test)
adm_add_unit_test(fft_transpose_test)
# 转置测试含 Python wave-2/22 转置的基准对照（tests/data/fft_transpose，见其 README）。
target_compile_definitions(fft_transpose_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖多段 z 切分与“零棒 rank”退化路径。
  add_test(NAME fft_transpose_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:fft_transpose_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(fft_transpose_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 3-pass FFT 内核（单带）：含对 Python 参考的基准对照（tests/data/fft_kernel，
# 见其 README；并行参考 = wave-2/22 mpi FFT，单轴用例 = 串行 numpy）。
adm_add_unit_test(fft_kernel_test)
target_compile_definitions(fft_kernel_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖多段 z 切分、零棒 rank 与多 rank 归一化路径。
  add_test(NAME fft_kernel_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:fft_kernel_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(fft_kernel_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 实空间密度内核（calc_rho_from_wfc，单 k 逐带）：含对 Python calc_rho_from_wfc 的基准对照
# （tests/data/rho，见其 README；参考 = 串行 density.py，换序/按 rank 切 slab）。
adm_add_unit_test(rho_test)
target_compile_definitions(rho_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖多段 z 切分、零棒 rank 与跨 rank 归一化路径。
  add_test(NAME rho_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:rho_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(rho_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# G 空间对角场 + Hartree 势（calc_g_squared_kinetic / calc_vhartree）：含对 Python 参考
# （enumerate_planewaves 的 g_cart/g2/kinetic 与 potential.calc_vhartree）的基准对照
# （tests/data/vh，见其 README；逐 G 量按 rank 取本地子集）。
adm_add_unit_test(potential_test)
target_compile_definitions(potential_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖零本地系数 rank 与多 rank 本地子集一致。
  add_test(NAME potential_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:potential_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(potential_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 实空间 XC LDA PZ（calc_exc_vxc_pz）：含对 Python calc_exc_vxc_lda_pz 的基准对照
# （tests/data/xc，见其 README；逐格点 elementwise，按 rank 切实空间 slab）。
adm_add_unit_test(xc_test)
target_compile_definitions(xc_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 z 切段不均与各 rank 本地独立（无通信）。
  add_test(NAME xc_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:xc_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(xc_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 自旋极化 XC LDA（calc_exc_vxc_spin，nspin=2 共线）：同源对拍 Python calc_exc_vxc_lda_spin
# （tests/data/xc_spin，见其 README；rho 交错 2np、zk np、vrho 2np）+ ζ=0 退化 + ζ=±1 全极化
# 闭式 + 总密度真空掩模 + nspin/尺寸校验不 abort。
adm_add_unit_test(xc_spin_test)
target_compile_definitions(xc_spin_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：z 切段不均下各 rank 独立（无通信）且真空/占据计数跨 rank 归约一致。
  add_test(NAME xc_spin_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:xc_spin_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(xc_spin_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# GGA PBE 交换关联（BL-gga-02）：谱梯度/散度解析锚点 + elementwise 同源（同一 libxc）+
# 端到端 golden（tests/data/xc_gga，见其 README）+ FD 硬门 v_xc = δE_xc/δρ（离散自洽）。
adm_add_unit_test(gga_test)
target_compile_definitions(gga_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：z-slab 不均（5 层 / 4 rank）下的逐 rank 梯度与跨 rank 集合散度。
  add_test(NAME gga_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:gga_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(gga_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# GGA PBE 共线自旋极化（BL-spin-02）：σ[3]=(uu,ud,dd)/交叉通量/vxc 的 elementwise 锚点 +
# 同源 elementwise（calc_exc_vxc_gga nspin=2 ↔ 同一 libxc）+ 端到端 golden（tests/data/
# xc_gga_spin，见其 README）+ 2-channel FD 硬门 δE/δρ_up 与 δE/δρ_down 各自独立。
adm_add_unit_test(gga_spin_test)
target_compile_definitions(gga_spin_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：每自旋梯度/散度是集合调用，z-slab 不均下两通道的谱算子各钉一遍。
  add_test(NAME gga_spin_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:gga_spin_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(gga_spin_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 球 Bessel j_l（calc_spherical_bessel，通用 l）+ 径向变换（calc_radial_bessel_transform）：
# 含对 Python 参考的基准对照（tests/data/bessel，见其 README；变换无通信，文件内容与 rank 数无关）。
adm_add_unit_test(bessel_test)
target_compile_definitions(bessel_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖各 rank 本地独立（无通信）与 P=4 的基准文件。
  add_test(NAME bessel_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:bessel_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(bessel_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 结构因子 S(G)（calc_structure_factor，单位权重）：含对 Python calc_structure_factor 的基准对照
# （tests/data/structure_factor，见其 README；逐 G 量按 rank 取本地子集，原子位置与 rank 无关）。
adm_add_unit_test(structure_factor_test)
target_compile_definitions(structure_factor_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖零本地系数 rank 与各 rank 本地独立（无通信）。
  add_test(NAME structure_factor_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:structure_factor_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(structure_factor_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 局域赝势 V_loc(G)（calc_vloc，erf 尾解析扣除 + 结构因子 + 有限 G=0）：含对 Python calc_vloc 的
# 基准对照（tests/data/vloc，见其 README；真实 Si UPF 的 PP_LOCAL + 三斜一般位置，逐 G 量按 rank
# 取本地子集）。
adm_add_unit_test(vloc_test)
target_compile_definitions(vloc_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖零本地系数 rank 与各 rank 本地独立（无通信）。
  add_test(NAME vloc_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:vloc_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(vloc_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# KB 列序秩 + 测试侧生产投影路径：含对 Python KB 投影基准的对照与
# 「(1/Ω)·P·C·P† == 稠密 calc_kb_operator」的交叉（tests/data/kb，见其 README；基准文件内容与
# rank 数无关 = 各 rank 独立建自己 k 球的证据）。
adm_add_unit_test(kb_test)
target_compile_definitions(kb_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖各 rank 本地独立（无通信）与 P=4 的基准文件。
  add_test(NAME kb_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:kb_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(kb_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 一般 l 实球谐（calc_spherical_harmonic，ADR-0052 D2 convention；pwproj 家族新模块，kb.h/kb.cpp 一字不动）：
# 含对 25a Python oracle 的 golden 交叉（tests/data/spherical_harmonic，见 gen 脚本）、
# l≤2 笛卡尔锚点 / l≤4 正交归一 / l≤1 对 kb 逐值 / 三类 convention 抗变异 / 零向量 / 零分配。
adm_add_unit_test(spherical_harmonic_test)
target_compile_definitions(spherical_harmonic_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")

# 通用 ⟨G|f⟩ 投影核（calc_pwproj，ADR-0052 D1-D5 组装层；消费 spherical_harmonic +
# radial_bessel_transform，不重实现）：对 25a Python oracle 的 golden 交叉（tests/data/pwproj，
# Si/H 真实 β natom≥2 + 合成 l=2,3 + G+k=0 用例）、列序 (l,ζ)/m/atom 三分钉死、逐原子相位、
# 四类抗变异（相位符号/漏 r/atom 列序/m 列序）、scratch 契约/尾哨兵/毒化/零分配、非法输入拒绝。
adm_add_unit_test(pwproj_test)
target_compile_definitions(pwproj_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")

# 矩阵自由 Hψ（动能 + 局域势（3-pass FFT）+ KB 三项算符和；ADR-0023 禁 ng×ng）：含对 Python
# `adm.scf.hamiltonian`（wave-4/01）的总/分项基准对照、稠密 H@ψ 交叉（仅小 ng）、常势解析钉、
# 三势线性、热路径零分配/禁 ng×ng 探针、分布 vs 串行一致（tests/data/hpsi，见其 README）。
adm_add_unit_test(hpsi_test)
target_compile_definitions(hpsi_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖多段 z 切分、零棒 rank 与分布 FFT 的逐带集合路径。
  add_test(NAME hpsi_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:hpsi_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(hpsi_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# Hψ / KB 在波函数并集布局下的消费验证（测试-only，wave-3/16a-6a7）：a3 逐 k 本地 map + a4 setup +
# a5 G+k/kinetic + 生产 calc_pwproj 测试夹具产真实多投影子 P/C，钉三项/顶层对既有 hpsi golden、KB 同行序
# 与行序敏感度、G+k=0 精确零列、零行/零棒 rank 集合参与、poison scratch/尾哨兵/nband==0 与短 scratch 拒绝。
adm_add_unit_test(hpsi_dual_layout_test)
target_compile_definitions(hpsi_dual_layout_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖零行/零棒 rank 的逐带集合与 becp 全归约；集合调用须有限超时。
  add_test(NAME hpsi_dual_layout_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:hpsi_dual_layout_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(hpsi_dual_layout_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(hpsi_dual_layout_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 广义厄米本征原语（diagonalize，LAPACK zhegv/zheev 薄封装；ADR-0023 禁 ng×ng、ADR-0019
# 工作区调用方预分配）：含对 Python `adm.scf.linear_algebra.diagonalize` 的基准对照（evals 逐元素
# + 相位/简并无关判据：逐列残差、evecs† S evecs = I、简并子空间投影器）、正定护栏、形状守卫、
# 「只读上三角」、热路径零分配探针与工作区复用哨兵（tests/data/diagonalize，见其 README）。
adm_add_unit_test(linear_algebra_test)
target_compile_definitions(linear_algebra_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")

# 稠密矩阵资源 handle（DenseMatrix，T009）+ gemm free function（ADR-0029：资源 handle + linalg
# free function，serial 行主序 host BLAS，BLACS/ScaLAPACK 分派预留）：含对 numpy 参考的基准对照
# （transa/transb 全组合、alpha/beta、行主序 ld padding）、资源语义（拥有 RAII/引用零拷贝）、
# 分派结构（serial 实测 / 分布式 NOT_IMPLEMENTED 非零桩）、形状守卫、热路径零分配探针
# （tests/data/dense_matrix，见其 README）。
adm_add_unit_test(dense_matrix_test)
target_compile_definitions(dense_matrix_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")

# Rayleigh-Ritz 子空间对角化（三步：hcc/scc 收缩 + 跨 rank allreduce + 广义本征 + 旋转；
# ADR-0023 决策 1/4：禁 ng×ng、不正交广义保留 scc、相位一致）：含对 Python
# `adm.scf.rayleigh_ritz`（wave-4/02）的基准对照（evals 逐元素 + 相位鲁棒矢量）、Rayleigh 商、
# 正交归一、朴素收缩复核 + 「本地部分和 ≠ 全局值」（缺 allreduce 的可观测性）、稠密全谱交叉、
# 守卫/非正定护栏、热路径零分配/禁 ng×ng 探针（tests/data/rayleigh_ritz，见其 README）。
adm_add_unit_test(rayleigh_ritz_test)
target_compile_definitions(rayleigh_ritz_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖「零本地列的 rank」（ng < 4）与 hcc/scc 的跨 rank 归约。
  add_test(NAME rayleigh_ritz_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:rayleigh_ritz_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(rayleigh_ritz_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# block Davidson 迭代本征求解（matrix-free：算符/重叠都经回调，禁 ng×ng；Teter 预条件；
# 残差范数用**全局** ng 范数；Euclidean 归一并保留非正交扩增；增量 notconv 扩增 + 缓存
# Ritz 旋转的重启；ADR-0023 决策 1/4/6/7）：含对 Python `adm.scf.davidson`（wave-4/03）的基准
# 对照（evals 逐元素 + 相位鲁棒矢量 + niter/converged/扩增轨迹**精确**）、稠密广义全谱交叉、
# Teter Hartree 解析钉、守卫/秩亏/非正定传播、热路径零分配/禁 ng×ng 探针、P>1 的「本地范数
# ≈ 1/P」残差归约指纹（tests/data/davidson，见其 README）。
adm_add_unit_test(davidson_test)
target_compile_definitions(davidson_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖「零本地列的 rank」（ng < 4）与残差范数/算符作用的跨 rank 归约。
  add_test(NAME davidson_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:davidson_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(davidson_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力（C++ 基础设施 + 动能/Hartree/XC 三项）：逐分项对照 Python 有限差分基准
# （numpy FD，同一组固定 f_nk/ρ(G)/系数、只变形 G 与 Ω）、解析锚点、归约指纹、零热路径分配
# （tests/data/stress，见其 README）。
adm_add_unit_test(stress_test)
target_compile_definitions(stress_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 G 行（ng=365/49）与实空间 slab（npt=512）在非整除下的余数分布。
  add_test(NAME stress_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力 GGA 扩展：XC vsigma 通量项（σ = ∇ρ·∇ρ 的各向异性贡献）。通量核逐分量对照
# Python 独立前向 FD（固定 G 集合、只仿射变形、h = 1e-5；对角喂完整 GGA v_xc，通量复用
# 已 FD 验证的 A = 2·vsigma·∇ρ），符号/因子由 FD 仲裁；∇ρ = 0 退化逐位 == LDA、对称性、
# 掩码域、迹等式、归约指纹、零热路径分配（tests/data/stress_gga，见其 README）。
adm_add_unit_test(stress_gga_test)
target_compile_definitions(stress_gga_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖实空间 slab（npt = 216）非整除余数与池内 6 分量 allreduce。
  add_test(NAME stress_gga_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_gga_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_gga_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力 GGA 扩展（自旋）：nspin = 2 共线 XC 应力（per-channel 对角 + 交叉通道通量）。
# 逐分量对照 Python 独立前向 FD（固定 G 集合、每通道仿射变形、h = 1e-5）；ζ=0 退化到**未改动的**
# nspin=1 核（机器精度）、交叉通道 vsigma_ud 漏交叉/错因子由 FD 拒绝、各向异性非对角、对称性、
# 迹等式、总密度掩码（真空洞）、均匀 ∇ρ=0 逐位 0、U8 完整 v_xc^σ、归约指纹、零热路径分配
# （tests/data/stress_gga_spin，见其 README）。
adm_add_unit_test(stress_gga_spin_test)
target_compile_definitions(stress_gga_spin_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖实空间 slab（npt = 216）非整除余数与两通道池内 6 分量 allreduce。
  add_test(NAME stress_gga_spin_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_gga_spin_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_gga_spin_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力第二子卡：局域赝势项（dṽ/dG² 导数核 + coupling_6 组装）。逐分量对照 Python
# 独立前向 FD（固定 G 集合只仿射变形）、type3/库仑相对符号退化 FD 钉死、导数核闭式锚点、
# 立方对称/G=0 跳过、归约指纹、零热路径分配（tests/data/stress_local，见其 README）。
adm_add_unit_test(stress_local_test)
target_compile_definitions(stress_local_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 G 行（ng=365/49）非整除、G=0 只落在 rank 0 的分布。
  add_test(NAME stress_local_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_local_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_local_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力第三子卡：NLCC 芯密度项（type1 ρ_c(G) / type0 dρ_c/dG + coupling_6 组装）。
# 逐分量对照 Python 独立前向 FD（固定 G 集合只仿射变形）、通量符号由 FD vs 翻转解析值钉死、
# 径向核闭式锚点与 type1→type0 中心差分、E_cc 输入口径、立方对称/G=0 遮蔽、归约指纹、
# 零热路径分配（tests/data/stress_nlcc，见其 README）。
adm_add_unit_test(stress_nlcc_test)
target_compile_definitions(stress_nlcc_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 G 行（ng=1021/365/49）非整除、G=0 只落在 rank 0 的分布。
  add_test(NAME stress_nlcc_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_nlcc_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_nlcc_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力第四子卡：Ewald 离子-离子项（倒空间通量 (4π/Ω²) + 实空间 pair 通量 +
# G=0/本底对角 −E_rec/Ω + πQ²/(2αΩ²)）。硬门：逐分量对照 Python 独立前向 FD（固定 G 集合/
# pair 列表只仿射变形）与 numpy 解析值、四项能量口径可重建、rec/real 通量符号与背景项 Ω 幂由
# FD 钉死（翻转/错幂变体）、退化算例（单原子 Q=Z / 两点电荷 Q=0）测试侧独立 FD、立方对称、
# 归约域分层、G=0 掩码、零热路径分配（tests/data/stress_ewald，见其 README）。
adm_add_unit_test(stress_ewald_test)
target_compile_definitions(stress_ewald_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 G 行（ng=515/201/33/147）与 pair 行（6/202/128/28）双重非整除，
  # 以及 G=0 只落在 rank 0、空 pair 分片（P > npairs）等分布路径。
  add_test(NAME stress_ewald_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_ewald_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_ewald_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# C++ Ewald 离子-离子能（calc_ewald_energy：α 搜索 + G 球电荷结构因子 + 周期镜像 pair 枚举 +
# 四项和，全局耦合 decision 9）。硬门：总能/四分项/自枚举输入（g_cart/g_squared/S_Z/pair）对
# golden（复用 tests/data/stress_ewald，见其 README）、自动+显式 α 双路径、α 搜索钉死与失败
# 状态码、抗变异（漏 self/background、4π/Ω 误乘 self、G=0/r=0 误入、逐物种 loop、漏 allreduce）、
# 中性 Q=0 背景精确 0、空本地块、守卫、零热路径分配与 scratch 复用。
adm_add_unit_test(ewald_energy_test)
target_compile_definitions(ewald_energy_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：G 球（ng=515/201/33/147）与 pair 列表（6/202/128/28）双重非整除，
  # 以及「只有 G=0 且落在非 0 rank」的空本地块退化。
  add_test(NAME ewald_energy_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:ewald_energy_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(ewald_energy_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# C++ Ewald 离子-离子力（calc_force_ewald：实空间 f'(r) 两项 + 倒空间 ∂|S_Z|² 相位导数，复用
# 16a-1 枚举，全局耦合 decision 9）。硬门：力对 golden、力 vs 能量中心差分（纯 h² ratio ≈ 4，
# 钉相位/符号）、ΣF=0、分项分解 + 抗变异（f' 漏项/因子 2/相位/漏项/G=0/逐物种/漏 allreduce）、
# 中性 Q=0、守卫/退化、零热路径分配与 scratch 复用（tests/data/ewald_force，见其 README）。
adm_add_unit_test(ewald_force_test)
target_compile_definitions(ewald_force_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：G 球（ng=515/201/33/147）非整除、G=0 只落在 rank 0、translation 块切分
  # 双段合并、以及本地部分力 vs 全局力（漏 allreduce）指纹。
  add_test(NAME ewald_force_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:ewald_force_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(ewald_force_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# C++ form-factor 力（calc_force_local / calc_force_nlcc，共用 −Ω Re Σ_G field*·f·(−iG)e^{−iG·R_a}
# 代数，物种无关）。硬门：力对 golden（自带冻结场输入，含 G=0 / 复 form factor / 真实 Si UPF）、
# 冻结场能量中心差分（纯 h² ratio ≈ 4，钉相位/conj/符号）、G=0 贡献精确 0、local/nlcc 同构、
# 抗变异（漏 −iG/实虚部/相位/conj/Ω/负号/漏 allreduce）、守卫/退化、零热路径分配与 scratch 复用
# （tests/data/form_factor_force，见其 README）。
adm_add_unit_test(form_factor_force_test)
target_compile_definitions(form_factor_force_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：G 块（npt 27/8/12/8/18）非整除、显式空 G 块退化，以及本地部分力 vs
  # 全局力（漏 allreduce）指纹。
  add_test(NAME form_factor_force_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:form_factor_force_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(form_factor_force_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力第五子卡：KB 非局域赝势项（∂β̃/∂ε 角向+径向导数核 + 投影子重叠 q_ab = P†P +
# (D)·Re[conj(dbecp)·becp] 组装与全 G/全 k 归约）。硬门：径向核闭式锚点与中心差分、∂P/∂ε 对
# ∂P/∂ε 的独立 FD、逐分量对照 Python 独立前向 FD 与 numpy 解析值（固定 G 集合只
# 仿射变形）、通量符号/错系数/report ⑤ 的 −ε_nk·q_ab 项由 FD 永久钉死、q_ab 闭式与厄米、
# 退化算例测试侧独立 FD、立方对称、同口径归约指纹、守卫、零热路径分配与流式
# （tests/data/stress_nonlocal，见其 README）。
adm_add_unit_test(stress_nonlocal_test)
target_compile_definitions(stress_nonlocal_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 G 行（ng=147/47/70）非整除、G+k=0 只落在 rank 0、以及
  # dbecp 全 G allreduce 与 6 分量通量归约的分布路径。
  add_test(NAME stress_nonlocal_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_nonlocal_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_nonlocal_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# 解析应力第六子卡（收官）：七项总装 `calc_stress_total`（thin accumulator）。硬门：C++ 用七个
# 分项内核逐 k / 全局算齐七项后按 k 权重总装，对 numpy 解析总应力（1e-12）与**总能量**的独立
# 前向 FD（1e-6）双基准；总 FD 永久钉死约定一致性（动能无显式 1/Ω vs 非局域有 1/Ω）与
# 漏项/错 k 权重/重复计数/翻符号（错变体与 FD 差 > 1e-4）；解析锚点（立方对称、单原子大胞、
# Tr σ = (3/Ω)∂E/∂lnΩ 体变 FD 交叉、各项单独退化）；同口径归约（P=1/2/4 同一 golden）；
# 守卫与零热路径分配（tests/data/stress_total，见其 README）。
adm_add_unit_test(stress_total_test)
target_compile_definitions(stress_total_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：三份 golden 的 G 行（145/515/1045）、逐 k 球（142/140/515/1045）、
  # xc slab（512）与 Ewald G（145/515/1045）/ pair 行（202/28/0）都非整除（或空分片），
  # 且本层**不得**再 allreduce（多一次会让总应力在 P≥2 放大 P 倍，从而不等于同一份 golden）。
  add_test(NAME stress_total_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:stress_total_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(stress_total_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# C++ KB 非局域力 `calc_force_nonlocal`（A = P†ψ、u = i·Σ_G q·conj(P)ψ，力 = −(1/Ω)Σ_k w_k
# Σ_n f_nk Σ C·Re[conj(u)A + conj(A)u]，只含解析相位导数）。硬门：力对 golden（Python 参考值，
# 生成时已用冻结场中心差分交叉校验）、冻结场 FD 纯 h² ratio ≈ 4、投影子/A 与
# A/u 与 hpsi_kb 逐位一致且禁秩 1 坍缩、抗变异（漏 i/用 G/错 conj/f_nk²/漏
# 1/Ω/漏第二项/漏 w_k/跨原子 D/秩 1 坍缩/漏 allreduce）、G+k=0 的 l ≥ 1 列精确 0、守卫/退化、
# 零热路径分配与 scratch 复用（tests/data/kb_force，见其 README）。
adm_add_unit_test(kb_force_test)
target_compile_definitions(kb_force_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：G 行（ng=113/104/195/70/151/81）非整除、G+k=0 只落在单个 rank、A/u
  # 两次全归约的分布路径，以及本地部分力 vs 全局力（漏 allreduce）指纹。
  add_test(NAME kb_force_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:kb_force_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(kb_force_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()

# C++ 总力装配 `calc_forces`（wave-3/16a-5）：Heavy（内部两次正向 FFT），固定求和序
# local → KB → Ewald（一次）→ NLCC；硬门 = 未修改 Python 全网格参考、分项分解、FD h²、
# 抗变异、KB 行分片、NLCC presence、守卫、零热路径分配（tests/data/forces_assembly）。
adm_add_unit_test(forces_assembly_test)
target_compile_definitions(forces_assembly_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：FFT 行数与 KB 球行数对 rank 数非整除，覆盖 padding/转置/逐物种 scatter；
  # KB overlap/gradient 各 ×P 归约 ⇒ 重复持行使二次型力 ×P²。错序会挂死，故设超时。
  add_test(NAME forces_assembly_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:forces_assembly_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(forces_assembly_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 600)
  set_tests_properties(forces_assembly_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 600)
endif()

# MPI 集成测试设有限超时，避免某 rank 跳过集合调用时永久挂起。
adm_add_unit_test(empty_k_mapping_test)
if(ADM_HAS_MPI)
  add_test(NAME empty_k_mapping_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:empty_k_mapping_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(empty_k_mapping_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(empty_k_mapping_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 双布局装配（parent_stick / 逐 k 本地四表 / fullmesh 四表）：离散索引对 numpy golden。
adm_add_unit_test(planewave_layout_test)
target_compile_definitions(planewave_layout_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖零棒 rank、零行 rank 与 nrank>nz 的装配/内核门分层。
  add_test(NAME planewave_layout_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:planewave_layout_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(planewave_layout_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(planewave_layout_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 两布局 FFT plans/工作区生命周期契约（caller-owned setup，无 FFT 数值消费）：只读 6a3 golden
# 构造 wave/density 两划分，钉共享 slab + 两 stick + 两套 plans + 一对 scratch、槽位互异/零棒槽位、
# 重入与幂等 destroy、跨 k 换 map 不重建、尺寸断言拒绝（单进程 death test）与预算公式。
adm_add_unit_test(fft_setup_lifecycle_test)
target_compile_definitions(fft_setup_lifecycle_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖 tiny_gamma 的零棒 rank 与跨 rank 空行 k；集合调用须有限超时。
  add_test(NAME fft_setup_lifecycle_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:fft_setup_lifecycle_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(fft_setup_lifecycle_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(fft_setup_lifecycle_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 两布局 FFT 数值消费（测试-only 验证卡）：wave 并集 + density fullmesh 往返（poison scratch/哨兵）、
# 解析 DFT oracle、旧 fft_kernel nk=1 golden 交叉、跨布局同网格下标一致、P1↔P2/P4、
# 密度 balanced↔inherit 等价、零棒/零行 rank 非零本地场、plans/ns_local 不匹配断言拒绝。
adm_add_unit_test(fft_dual_layout_test)
target_compile_definitions(fft_dual_layout_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME fft_dual_layout_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:fft_dual_layout_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(fft_dual_layout_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(fft_dual_layout_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# FFTW threads 使能（wave-3/16a-7-T1）：init_fft_threads / cleanup_fft_threads 只配置全局 planner。
# 钉 nthreads=1 与串行规划逐位相同（零 golden churn 的代数依据）、nthreads>1 在既有 GOLDEN_TOL 内、
# 配置只对其后创建的 plan 生效（fftw_planner_nthreads + work-loop 回调双观测）、非法 nthreads 拒绝、
# destroy 后 cleanup 不崩、既有 FFT golden 与生成器逐字节不变（摘要门）。
adm_add_unit_test(fft_threads_test)
target_compile_definitions(fft_threads_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data"
  ADM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：MPI 进程隔离下各 rank 独立配置 planner（nrank ≤ nz 的 1 层 z 切分）。
  add_test(NAME fft_threads_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:fft_threads_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(fft_threads_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(fft_threads_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# ρ(r) 在 a3 生产 wave 并集布局下的消费验证（测试-only 验证卡）：density.py 串行参考（按 rank
# 切 slab）与解析 oracle、跨分布电荷守恒全局归约、零行/零棒 rank 非零 ρ、ρ(G) 密度布局正变换桥、
# poison scratch/尾哨兵/空带集、非法输入断言拒。
adm_add_unit_test(rho_dual_layout_test)
target_compile_definitions(rho_dual_layout_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME rho_dual_layout_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:rho_dual_layout_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(rho_dual_layout_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(rho_dual_layout_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 原子价密度播种核（calc_rho_from_atomic，(1/Ω)·Σ rhoatom·rab·j₀·S）：含对 Python
# calc_rho_from_atomic 的基准对照（tests/data/rho_atomic，真实 Si/H UPF 的 PP_RHOATOM + 金刚石/
# 简立方）、G=0 电荷归一化、独立解析径向 oracle、/Ω 恰一次与负相位、scratch poison/尾哨兵、
# 自旋加权 S 复用、空输入与尺寸断言拒。基准内容与 rank 数无关（内核无 comm，各 rank 复制独立）。
adm_add_unit_test(rho_atomic_test)
target_compile_definitions(rho_atomic_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME rho_atomic_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:rho_atomic_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(rho_atomic_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(rho_atomic_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 原子芯密度装配核（calc_rho_from_core，4πr²·ρ_c 预乘后委托 calc_rho_from_atomic）：对 Python
# calc_rho_from_core 的基准对照（tests/data/rho_core，真实有芯 Si UPF 的 PP_NLCC 体密度 + 金刚石）、
# G=0 芯电荷=原始 N_eff·natom（**不归一化**硬门）、4πr² 预乘逐点 + 独立解析径向 oracle、同构委托
# 6b、/Ω 恰一次与负相位、scratch poison/尾哨兵/零分配、无芯退化全零、空输入与尺寸断言拒。基准内容
# 与 rank 数无关（内核无 comm，各 rank 复制独立）。
adm_add_unit_test(rho_core_test)
target_compile_definitions(rho_core_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME rho_core_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:rho_core_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(rho_core_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(rho_core_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# hpsi→DavidsonApplier 适配桥（wave-3/16a-6f）：a3 映射 + a5 kinetic + 生产投影路径 P/C
# 真实多投影子 P/C + 真实 FFT plans 建 PW 上下文；钉适配器与直接顶层 hpsi 逐位相等、桥+既有
# davidson 端到端对 numpy 稠密 golden（h_cubic H l=[0,0,1] / si_diamond / tri_sparse）、零行/
# 零棒 rank 集合语义、批行数变化紧凑、毒化 scratch 尾哨兵与空带/空球守卫。
adm_add_unit_test(matrixfree_test)
target_compile_definitions(matrixfree_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME matrixfree_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:matrixfree_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(matrixfree_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(matrixfree_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 势组装 FFT-sum 核（wave-3/16a-6e）：密度 fullmesh 布局 + 既有 FFT plans，三势独立输入
# （vh_g/vxc_grid/vloc_g 与 golden 同值）→ V(G) → V(r)；钉对 Python `_assemble_potential` +
# `fft_g_to_grid` 的 golden（si_diamond / h_cubic / sparse_grid，P1/2/4）、零棒/零行 rank 集合
# 语义、G=0 与真空锚点、毒化 scratch 尾哨兵、空球退化输入。
adm_add_unit_test(potential_grid_test)
target_compile_definitions(potential_grid_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME potential_grid_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:potential_grid_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(potential_grid_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(potential_grid_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 绑定层驻留资源 ownership scope（wave-3/16a-7-T2，ADR-0039 D2/D3，T010）：纯 C++ 无 pybind。
# 钉 setup 装配对独立 free-function 链逐项一致、经访问器提取独立参数喂既有 FFT 核（density
# fullmesh + wave 并集逐 k）与 free-chain 同输入一致（1e-12）、访问器零分配且 scope 不在核调用
# 上引入额外分配、F7 重建判据（cell 变重建 plans / 仅 k 变保留 plans 槽位与缓冲地址）、
# move-only 与多 session 独立、init(nthreads) 先于 make_fft_plans 且不每 session cleanup、
# 非法输入 assert 拒绝（单进程 death test）。
adm_add_unit_test(cpu_calculation_context_test)
if(ADM_HAS_MPI)
  # 4 rank 额外重跑：覆盖零棒/零行 rank 的集合 FFT 路径与两 scope 的池内独立。
  add_test(NAME cpu_calculation_context_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:cpu_calculation_context_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(cpu_calculation_context_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(cpu_calculation_context_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 本征求解热点栈驻留绑定（wave-3/16a-7-T3a，ADR-0039 T3 边界）：context_* 包装 vs 手工
# free-chain 逐位一致、端到端对 Python numpy golden（暖启动 RR 旁路 + 冷启动 davidson）、
# 热路径分配不超 free-chain 基线、wfc ping-pong 不别名/未 OK 不交换/accept 纯奇偶交换、
# prepare 守卫（单进程 death test）、per-k cache 行选择。
adm_add_unit_test(context_kernels_test)
target_compile_definitions(context_kernels_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME context_kernels_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:context_kernels_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(context_kernels_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(context_kernels_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# rho/potential/fft 热点栈驻留绑定（wave-3/16a-7-T3b，ADR-0039 T3 边界/F-RHO）：4 包装 vs
# 手工 free-chain 逐位一致、端到端对 Python 串行参考 + P=1 potential_grid golden、热路径零额外
# 分配、staging 真被消费（取错势/错 k/置零 + ρ 覆盖写）、prepare/setup 守卫、全驻留 SCF 一步闭环。
adm_add_unit_test(context_fields_test)
target_compile_definitions(context_fields_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME context_fields_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:context_fields_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(context_fields_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(context_fields_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# forces 热点装配驻留绑定（wave-3/16a-7-T3c，ADR-0039 T3 边界/B2）：58 参 calc_forces 包装 vs
# 手工 free-chain 逐位一致（19 scratch 全 POISON）、端到端对未修改 Python golden + 冻结场 FD
# 硬门、热路径零堆分配（无 applier 豁免）、staging 真被消费（错物种/错 UPF 量/错 k + ρ 扰动 +
# 覆盖写 + presence=0 空 core）、prepare/setup 守卫、退化集合（空 occupations/单袋/零行 rank）。
adm_add_unit_test(context_forces_test)
target_compile_definitions(context_forces_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME context_forces_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:context_forces_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(context_forces_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(context_forces_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# pwproj 投影核的驻留绑定（wave-14/25c-1，ADR-0052 D5/D7 + ADR-0053）：prepare_pwproj 纯尺寸
# 备料 + context_pwproj wrapper 对 25b-2 golden（Si/H 真实 β natom=2 + 合成 l=2,3 + G+k=0）逐列
# ≤1e-12、wrapper vs 手工 free-chain 逐位一致、scratch 毒化/输出覆盖写/staging 真消费、多物种
# 列块 = 单物种结果首尾相接（逐位）、零通道与空球退化、备料期乱序 l/ζ 与形状不符拒绝、
# prepare/调用守卫（death test）。
adm_add_unit_test(context_pwproj_test)
adm_add_unit_test(context_boxes_test)
target_compile_definitions(context_pwproj_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME context_pwproj_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:context_pwproj_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(context_pwproj_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(context_pwproj_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# KB 序投影子 P 的驻留侧就地算（wave-14/25d-1）：prepare_kb_from_pwproj 纯索引置换备料 +
# context_kb_from_pwproj wrapper（pwproj → 列序置换 → 既有 kb_p）。含对 tests/data/kb 既有
# Python oracle golden 的 P 逐列 ≤1e-12（Si/H/G+k=0）、多物种袋（真实 Si+H）逐物种块对
# 列块、置换表契约手工钉死、零秩/空球退化、备料校验门与调用守卫
# （death test）、零分配/覆盖写/scratch 毒化/kb_c 不被触碰。
adm_add_unit_test(context_kb_from_pwproj_test)
target_compile_definitions(context_kb_from_pwproj_test PRIVATE
  ADM_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
if(ADM_HAS_MPI)
  add_test(NAME context_kb_from_pwproj_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:context_kb_from_pwproj_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(context_kb_from_pwproj_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 变长散播原语（wave-3/16a-7-M2a，ADR-0041 D4/F5/D7）：gatherv 的镜像，PUSH_FIELD 数据平面用。
# 钉不均匀段长、零计数 rank、全 dtype（f64/c128/i32/i64/u8/bool）、非零 root 与非 root 不写
# 本地尾哨兵，以及 scatterv∘gatherv 往返逐位恒等。
adm_add_unit_test(comm_ops_scatterv_test)
if(ADM_HAS_MPI)
  add_test(NAME comm_ops_scatterv_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:comm_ops_scatterv_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(comm_ops_scatterv_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(comm_ops_scatterv_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# RPC 线格式编解码（wave-3/16a-7-M1，ADR-0041 D1/D2/D3）：共享 golden 语料逐帧
# decode→结构化值比对 + re-encode→逐字节比对、帧头/长度/上限/HELLO 语义错误路径、随机
# 数组与 None 操作数往返。fixture 与 manifest 由 tools/gen_rpc_frames_golden.py 生成。
adm_add_unit_test(rpc_codec_test)
target_compile_definitions(rpc_codec_test PRIVATE
  ADM_RPC_FRAME_DIR="${PROJECT_SOURCE_DIR}/tests/data/rpc_frames")

# 跨语言 echo 小工具（M1 G2③）：供 tests/python/test_rpc_codec.py 经 subprocess 调用，
# 验证 C++ 侧对 Python 编码帧的 decode→re-encode 逐字节闭环；不进 bindings（M1 禁改）。
add_executable(rpc_frame_echo rpc_frame_echo.cpp)
target_link_libraries(rpc_frame_echo PRIVATE adm_kernel::adm_kernel)
target_compile_options(rpc_frame_echo PRIVATE -Wall -Wextra -Wpedantic -Werror)

# 三次样条基础设施（wave-18/A1，ADR-0058 D2）：1D 标量/向量值 + 3D 张量积。
# 纯标量、无通信（MPI 构建下 2 rank 重跑同一逻辑，文件/结果与 rank 数无关）。
adm_add_unit_test(cubic_spline_test)

# 盒求积核（wave-21/W1，ADR-0060 D2/D3/D10/D11）：格点无关批量加权内积 ⟨f|g⟩=Σ conj(f)·g·w。
# 合成点+权重精确整数锚点（常数/线性/二次/共轭约定/分配律）+ 多盒批 vs 单盒逐位 + 负例形状拒绝
# + 集体守卫（rank 间盒数不一致/对端局部非法均全 rank 一致抛）+ MPI 结果全 rank 可见且与串行
# 逐位一致（mpirun -n 2/4 变体；探针行供 tests/python/test_box_quadrature_mpi.py 对拍 numpy）。
adm_add_unit_test(box_quadrature_test)
if(ADM_HAS_MPI)
  add_test(NAME box_quadrature_test_mpi4
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:box_quadrature_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(box_quadrature_test_mpi4 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
  set_tests_properties(box_quadrature_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1"
    TIMEOUT 300)
endif()

# 周期均匀网格批量插值核（wave-21/W2，ADR-0060 D2/D3/D10/D11）：消费既有 CubicSpline3D
# （Hermite 8 表，禁第二套样条）+ pad+wrap 值周期 + 分数坐标（行向量 cell）；解析参照独立
# （分数坐标采样 + 测试侧独立高斯消元）、跨缝/三斜胞/4 阶收敛、复场手算小例与实虚分别插值
# 逐位、缝处值连续/导数不连续、负例拒绝（每轴 < 3 / 形状 / cell 奇异 / 标量档不匹配）、
# 空批/非有限坐标、预建复用逐位确定性 + 建表 vs 求值耗时实测。本地核（无通信）：MPI 构建下
# 2 rank 重跑同一逻辑（结果与 rank 数无关）。
adm_add_unit_test(grid_interpolate_test)

# 短程径向势 v_sr 的径向傅里叶变换核（wave-22/B2b，ADR-0064 D6.5 / 设计问 5.1）：v̂_sr(q) =
# 4π∫₀^{rc} v_sr(r)·sinc(qr)·r²dr（S1 v_sr 样条消费 + 分段 8 点 Gauss–Legendre 求积）。
# 解析高斯 FT 参照（独立已知闭式，禁只靠同实现互证）+ rc 截断 + 空批 + 负例拒绝。本地核
# （无通信）：MPI 构建下 2 rank 重跑同一逻辑（结果与 rank 数无关）。
adm_add_unit_test(short_radial_fourier_test)

# 任意点集波函数取值核（wave-21/W4，ADR-0063 D3、ADR-0060 D2/D10/D11）：
# ψ(r_p)=Σ_G c_G·e^{iG·r}（exp(+iG·r)，无 1/√Ω）——单 G 解析锚点（相位符号 +i 锚定）、
# 多 G 手算小例与布局 result[b·n+p]、测试侧手写复数乘法独立参照、分块边界跨块（ng=20000,
# n=120）、空批/ng=0 显式写零、形状/溢出拒绝、NaN/∞ 传播、重复调用逐位一致 + 摘要行
# （线程数逐位不变性：外部 OMP_NUM_THREADS=1/2/4 跑本二进制对照摘要，核内无线程数形参）。
# 本地核（无通信）：MPI 构建下 2 rank 重跑同一逻辑（结果与 rank 数无关）。
adm_add_unit_test(spectral_sum_test)

# 盒局域 3D FFT 核（wave-22/B3，ADR-0064 D2/D6.3/D6.5）：BoxFft RAII plan 缓存 + 批量
# fft_boxes_to_g/fft_g_to_boxes（复用 fft_kernel.h 唯一 FFT 机器，禁第二套）。测试侧手写
# 朴素 3D DFT oracle（正/逆/roundtrip）、double/complex128 双档、空批/负例、同值重 prepare
# 不重建 + act 零重建计量、重复调用逐位一致 + 摘要行（外部 OMP_NUM_THREADS=1/2/4 子进程
# 对照）、MPI 构建 2 rank / 真 mpirun 1/2/4 各 rank 本地调用逐位一致（摘要行）。
adm_add_unit_test(box_fft_test)

# 盒局域 KB 窗 NUFFT 核（wave-22/B3，设计问 2.2 U5 / 问 2.3）：BoxSpectral RAII 窗/去卷积表
# + spread_g_to_boxes（type-2）/ gather_boxes_to_g（type-1 离散伴随）。oracle = W4
# spectral_sum（公度 + 非公度 G）；w=8 ≤1e-8、w=12 ≤1e-12 实测硬门；伴随内积恒等式；
# ng=0/空批/NaN 传播/负例；同值重 prepare 不重建；重复调用逐位一致 + 摘要行。
adm_add_unit_test(box_spectral_test)
adm_add_unit_test(box_coupling_test)
# C20（ADR-0077 D3-b/D5 步骤 1）：∇βY 表与 calc_force_nonlocal_box。
adm_add_unit_test(box_force_test)
# wave-38/RS-C1：Wang 带限投影子构造（w_m'·m）C++ 单测（r_c > r_0 拒绝 / r > rc 截断 / q=0 投影恒等式）。
adm_add_unit_test(box_cache_mask_test)
# wave-39/W6-3a（ADR-0085 A3.3 G-C/G-D）：通用二次型收缩与 G 空间形式因子力/能独立参考对拍。
adm_add_unit_test(quadratic_contract_test)


# 小盒策略 act 的 server 侧协议骨架（wave-22/B6a-1b）：四 op 未就绪状态码/结构不符 fail-fast/
# 盒→rank 计划集体守卫/reply 信封 schema；仅协议骨架（无 act 数值）。直接编译 server 源文件
# `box_kernels.cpp` 到测试目标（server 侧无独立库；依赖仅 adm_kernel + comm_ops）。
add_executable(box_kernels_skeleton_test box_kernels_skeleton_test.cpp
               ${PROJECT_SOURCE_DIR}/server/box_kernels.cpp)
target_link_libraries(box_kernels_skeleton_test PRIVATE adm_test_main)
target_include_directories(box_kernels_skeleton_test PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_options(box_kernels_skeleton_test PRIVATE -Wall -Wextra -Wpedantic -Werror)
gtest_discover_tests(box_kernels_skeleton_test)
if(ADM_HAS_MPI)
  add_test(NAME box_kernels_skeleton_test_mpi2
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:box_kernels_skeleton_test> ${MPIEXEC_POSTFLAGS})
  set_tests_properties(box_kernels_skeleton_test_mpi2 PROPERTIES
    ENVIRONMENT "OMPI_MCA_mca_base_component_show_load_errors=0;ADM_TEST_MPI_MODE=1")
endif()
