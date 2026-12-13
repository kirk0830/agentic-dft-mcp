-- Lmod modulefile: apt 安装的 GCC 14.2.0（Ubuntu noble `gcc-14`/`g++-14`）。
-- ADR-0050 A1.7②：本机多编译器矩阵的 14.x 档（另见 12.4.0.lua、13.3 系统默认）。
-- 编译器二进制在 /usr/bin（不需要改 PATH），本档只做「选编译器」的变量裁决。
-- 仓库源 = tools/modulefiles/gcc/14.2.0.lua；生效位置 = ~/soft/modulefiles/gcc/14.2.0.lua
-- （安装模式仿 tools/setup_deps_env.sh 的 adm modulefile cp 步）。

local cc = "gcc-14"
local cxx = "g++-14"

whatis("gcc 14.2.0（apt: gcc-14/g++-14，USTC noble）+ CC/CXX/OMPI_CC/OMPI_CXX 覆盖")
whatis("二进制: /usr/bin/gcc-14, /usr/bin/g++-14")

help([[
gcc 14.2.0 —— 本机多编译器矩阵的 14.x 档（ADR-0050 A1.1/A1.4/A1.7②）。

前置（系统变更，一次性；binary 不在仓位里，由 apt 提供）：
  sudo apt install gcc-14 g++-14        # -> /usr/bin/gcc-14, /usr/bin/g++-14

安装本 modulefile（仓库源 -> 生效位置）：
  mkdir -p ~/soft/modulefiles/gcc && cp tools/modulefiles/gcc/*.lua ~/soft/modulefiles/gcc/

用法与加载顺序（重要）：
  module load adm                 # 先：conda 依赖栈 adm-deps（FFTW/OpenBLAS/OpenMPI/libxc/GTest...）
  module load gcc/14.2.0          # 后：覆盖编译器选择（同 family("compiler") 会自动卸载 12.4.0）
  ... cmake -S . -B build-gcc14 -G Ninja -DADM_HAS_MPI=OFF && cmake --build build-gcc14 --parallel 4
  module unload gcc/14.2.0         # 撤销本档改动

unload 行为（本机 Lmod 8.7.60 实测，非"恢复到加载前的值"）：
  unload 后 CC/CXX/OMPI_CC/OMPI_CXX 一律被**取消设置**（Lmod 的 setenv 反解不做值回滚，
  即使加载前这四个变量有值也一样；实测见 23k-c1 回传）。要拿回 adm 的默认钉值
  （OMPI_CC=gcc / OMPI_CXX=g++）请重进会话或 `module unload adm && module load adm`。
  本档不会把 14.2.0 残留在环境里——切回系统 13.3 靠 unload 即可。

为什么要覆盖 OMPI_CC/OMPI_CXX：
  adm/0.1.0.lua 把 OMPI_CC/OMPI_CXX 钉成 gcc/g++（= 系统默认 13.3），conda 的 mpicxx/mpicc
  wrapper 靠这两个变量决定底层编译器；不覆盖则 MPI 构建仍走 GCC 13，跨编译器测量失真。

本档只设 CC/CXX/OMPI_CC/OMPI_CXX，不动 PATH/LD_LIBRARY_PATH/CMAKE_PREFIX_PATH：
  - 编译器在 /usr/bin，无需 PATH；
  - 依赖与编译标记口径不变（Release -O3 且不定义 NDEBUG，禁 -Wno-*，ADR-0049 D7/A1）。
  - 若 G++14 与 conda 提供的 libstdc++ 相撞（GLIBCXX 版本不足）会在此处暴露：记录报错全文，
    不上 -static-libstdc++ 之类绕过手法。
]])

-- 14.2.0 与 12.4.0 互斥：Lmod 自动卸载同 family 的旧档，避免两个编译器变量并存。
family("compiler")

setenv("CC", cc)
setenv("CXX", cxx)

-- 覆盖 adm/0.1.0.lua:52-53 的 gcc/g++ 钉值（conda OpenMPI wrapper 的底层编译器）。
setenv("OMPI_CC", cc)
setenv("OMPI_CXX", cxx)
