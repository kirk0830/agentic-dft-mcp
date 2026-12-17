-- Lmod modulefile: adm（agentic-dft-mcp）的 C++ 依赖栈。
-- ADR-0051 D1/D7：依赖 = 专用 conda env `adm-deps`（conda-forge TUNA 预编译 + libxc 5.2.3
-- 源码构建进同一前缀），与系统/apt 及 Python env（abk-py/abk-gpu）隔离。建立脚本：
-- tools/setup_deps_env.sh。布局是 conda 扁平前缀：<env>/{bin,include,lib,lib/pkgconfig}。
-- 少量构建工具（cmake/ninja/clang-format/clang-tidy）不在依赖 env 内，仍由用户空间的
-- 工具前缀提供（tool-only，与依赖获取路线无关）。

local env_root = "/home/huangyike/data/micromamba/envs/adm-deps"
-- tool_prefix 是独立构建工具前缀（cmake/ninja/clang-format/clang-tidy），非运行时依赖；
-- 运行时依赖由上面的 conda env adm-deps 提供。
local tool_prefix = "/home/huangyike/soft/abk-deps/usr"

whatis("adm（agentic-dft-mcp）C++ 依赖栈：conda env adm-deps（FFTW/OpenBLAS+LAPACK/OpenMPI/Eigen/GTest/msgpack-cxx + 源码构建 libxc 5.2.3）")
whatis("前缀: " .. env_root)

help([[
adm（agentic-dft-mcp）的 C++ 依赖栈（ADR-0051 hybrid 依赖获取 / ADR-0006 国内镜像）。

  module load adm        -- 激活 adm-deps（FFTW 3.3.10 / OpenBLAS 0.3.26 / OpenMPI 4.1.6 /
                             Eigen 3.4.0 / GTest 1.14.0 / msgpack-cxx 6.1.0 / libxc 5.2.3）
  module unload adm      -- 撤销全部环境改动

激活后 cmake configure 会设 ADM_DEPS_ROOT 与 CMAKE_PREFIX_PATH（ADR-0049 D2 排他搜索闸门），
可直接 build + ctest（ADM_HAS_MPI 开/关皆可）。cmake / ninja / clang-format / clang-tidy
来自用户空间工具前缀。
]])

-- 构建工具（cmake/ninja/clang-format/clang-tidy）+ 依赖 env 的可执行（mpirun 等）
prepend_path("PATH", pathJoin(tool_prefix, "bin"))
prepend_path("PATH", pathJoin(env_root, "bin"))

-- 运行期共享库：conda 扁平布局只有 lib/（没有多架构 lib/x86_64-linux-gnu）
prepend_path("LD_LIBRARY_PATH", pathJoin(env_root, "lib"))
-- 工具前缀的 cmake 链接 libarchive.so.13（实体 libarchive.so.13.7.2 只在其多架构子目录，
-- 系统未装 libarchive13），不加这一行 module load adm 后 cmake 直接报 cannot open shared object。
-- 必须 append 不能 prepend：该目录另含第二套 OpenMPI 4.1.x、FFTW 与 pthread 版 OpenBLAS，
-- 排到 conda lib 之前会顶替锁文件版本 ⇒ libopen-pal 与 conda OpenMPI 的 MCA 组件混用致
-- MPI_Init abort（opal_shmem_base_select failed），且 FFTW/OpenBLAS 被换构建会让数值测量
-- 静默偏离锁文件依赖。conda 优先、此目录只作兜底。
append_path("LD_LIBRARY_PATH", pathJoin(tool_prefix, "lib/x86_64-linux-gnu"))

-- CMake 探测：Eigen3Config 在 <env>/share/eigen3/cmake，GTest/fftw3/openblas/msgpack 在 <env>/lib/cmake
prepend_path("CMAKE_PREFIX_PATH", env_root)

-- pkg-config 探测：libxc（源码构建）与 fftw3 的 .pc 都在 <env>/lib/pkgconfig
prepend_path("PKG_CONFIG_PATH", pathJoin(env_root, "lib/pkgconfig"))

-- 依赖根的显式契约变量（cmake/AdmDeps.cmake 的 D2 闸门读 ADM_DEPS_ROOT；仓库内 Find 模块
-- 不依赖 *_ROOT，但下游脚本与人工排查需要，且 RULES 要求依赖位置可追溯）
setenv("ADM_DEPS_ROOT", env_root)
setenv("FFTW_ROOT", env_root)
setenv("OPENBLAS_ROOT", env_root)
setenv("LAPACK_ROOT", env_root)
setenv("LIBXC_ROOT", env_root)
setenv("EIGEN3_ROOT", env_root)
setenv("GTEST_ROOT", env_root)
setenv("MPI_HOME", env_root)

-- conda 的 mpicxx wrapper 默认指向 conda 交叉编译器；指向系统 gcc/g++（本机 13.3）。
-- conda OpenMPI 已按前缀重定位，不再需要 OPAL_PREFIX / PMIx 告警静音。
setenv("OMPI_CC", "gcc")
setenv("OMPI_CXX", "g++")
