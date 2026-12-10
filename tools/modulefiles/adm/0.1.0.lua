-- Lmod modulefile: adm（agentic-dft-mcp）的 CPU 依赖栈（无 root 安装，deb 解包到用户前缀）。
-- 安装记录见 docs/env/04-modulefile.md；安装脚本见 tools/install_prefix_env.sh。
-- 前缀为"伪根"布局：<root>/usr/{bin,include,lib,share}，与 apt 包内路径一致，
-- 因此 .pc 文件与 CMake 配置文件只需把 /usr 前缀改写为 <root>/usr 即可工作。

local root = "/home/huangyike/soft/abk-deps"
local prefix = pathJoin(root, "usr")

whatis("adm（agentic-dft-mcp）CPU 依赖栈（cmake/ninja/FFTW/OpenBLAS/LAPACK/OpenMPI/libxc/GTest/Eigen/clang 工具），用户前缀无 root")
whatis("前缀: " .. root)

help([[
adm（agentic-dft-mcp）里程碑 1 的 CPU 依赖栈（ADR-0006 国内镜像 / ADR-0012 CPU 优先）。

  module load adm        -- 激活 cmake 3.28.3 / ninja 1.11.1 / OpenMPI 4.1.6 等
  module unload adm      -- 撤销全部环境改动

激活后可直接 cmake configure + build + ctest（ADM_HAS_MPI 开/关皆可），
mpirun / mpicxx / clang-format / clang-tidy 亦在 PATH 上。
]])

-- 可执行工具：cmake / ninja / mpirun / mpicxx / clang-format / clang-tidy
prepend_path("PATH", pathJoin(prefix, "bin"))

-- 运行期共享库。openblas-pthread 子目录需单列：OpenBLAS 的 .so 实体在该目录，
-- 前缀根目录下的 libblas.so.3 / liblapack.so.3 / libopenblas.so 是指向它的兼容符号链接。
prepend_path("LD_LIBRARY_PATH", pathJoin(prefix, "lib/x86_64-linux-gnu"))
prepend_path("LD_LIBRARY_PATH", pathJoin(prefix, "lib/x86_64-linux-gnu/openblas-pthread"))

-- CMake 探测（GTest / Eigen3 的 config 包靠它定位；find_path/find_library 亦回落到此）
prepend_path("CMAKE_PREFIX_PATH", prefix)

-- pkg-config 探测（FFTW / libxc / OpenMPI 只有 .pc）；.pc 内的 prefix 已改写为实际前缀，
-- 故不需要 PKG_CONFIG_SYSROOT_DIR（避免污染系统 pkg-config 行为）。
prepend_path("PKG_CONFIG_PATH", pathJoin(prefix, "lib/x86_64-linux-gnu/pkgconfig"))
prepend_path("PKG_CONFIG_PATH", pathJoin(prefix, "share/pkgconfig"))

-- 依赖根的显式契约变量：仓库内 Find 模块不依赖它们（走 pkg-config + CMAKE_PREFIX_PATH），
-- 但下游脚本与人工排查需要，且 RULES 要求依赖位置可追溯。
setenv("ADM_DEPS_ROOT", root)
setenv("FFTW_ROOT", prefix)
setenv("OPENBLAS_ROOT", prefix)
setenv("LAPACK_ROOT", prefix)
setenv("LIBXC_ROOT", prefix)
setenv("EIGEN3_ROOT", prefix)
setenv("GTEST_ROOT", prefix)
setenv("MPI_HOME", prefix)

-- Open MPI 重定位：二进制内硬编码 /usr，OPAL_PREFIX 告诉它运行时资源在用户前缀。
setenv("OPAL_PREFIX", prefix)
-- PMIx 的帮助文件目录同样硬编码 /usr/.../pmix2/share/pmix（本前缀不可写 /usr），
-- 缺失时 mpirun 会在 stderr 打印一段 help 缺失告警，故静音该告警（仅提示，不影响运行）。
setenv("PMIX_MCA_pcompress_base_silence_warning", "1")
