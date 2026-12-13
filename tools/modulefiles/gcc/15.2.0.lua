-- Lmod modulefile: conda-forge GCC 15.2.0（micromamba env `gcc15`）。
-- 修 GCC 15 -O3 错编调查用的工具链档（wave-12/23k-m）；与 apt 档 12.4.0/14.2.0 互斥。
-- 仓库源 = tools/modulefiles/gcc/15.2.0.lua；生效位置 = ~/soft/modulefiles/gcc/15.2.0.lua
-- （安装模式仿 tools/setup_deps_env.sh 的 adm modulefile cp 步）。

local env_root = "/home/huangyike/data/micromamba/envs/gcc15"
local cc = "x86_64-conda-linux-gnu-gcc"
local cxx = "x86_64-conda-linux-gnu-g++"

whatis("gcc 15.2.0（conda-forge: gxx_linux-64=15.2，TUNA）+ CC/CXX/OMPI_CC/OMPI_CXX 覆盖")
whatis("二进制: " .. env_root .. "/bin/" .. cc .. ", " .. env_root .. "/bin/" .. cxx)

help([[
gcc 15.2.0 —— conda-forge 工具链档（wave-12/23k-m GCC15 错编诊断用）。

前置（一次性；二进制由 micromamba 安装，不在仓库里）：
  MAMBA_ROOT_PREFIX=~/data/micromamba micromamba create -n gcc15 \
    --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
    gxx_linux-64=15.2 -y

安装本 modulefile（仓库源 -> 生效位置）：
  mkdir -p ~/soft/modulefiles/gcc
  cp tools/modulefiles/gcc/15.2.0.lua ~/soft/modulefiles/gcc/

用法与加载顺序（重要）：
  module load adm                 # 先：conda 依赖栈 adm-deps（FFTW/OpenBLAS/OpenMPI/libxc/GTest...）
  module load gcc/15.2.0          # 后：覆盖编译器选择（同 family("compiler") 自动卸载 12.4.0/14.2.0）
  ... cmake -S . -B build-gcc15 -DADM_HAS_MPI=OFF && cmake --build build-gcc15 --parallel 4
  module unload gcc/15.2.0        # 撤销本档改动

与 apt 档（12.4.0/14.2.0）的差异：本档的编译器二进制在 conda env/bin 且带
x86_64-conda-linux-gnu- 前缀（env/bin 里没有裸 gcc/g++ 名字），故必须 prepend-path PATH；
运行期 libstdc++/libgcc_s 来自 conda env/lib（比系统 libstdc++ 14 新），故必须
prepend-path LD_LIBRARY_PATH 才能在 -O3 下运行生成的二进制。gcc15 env 只含编译工具链，
不含第二套 MPI/FFTW/OpenBLAS，所以该 prepend 不会顶替 adm-deps 的锁版本；
切勿把 adm-deps/lib 也 prepend 到本档（见 23k-c1 的 append 毒处方勘误）。

unload 行为（本机 Lmod 8.7.60 实测，非"恢复到加载前的值"）：
  unload 后 CC/CXX/OMPI_CC/OMPI_CXX/PATH/LD_LIBRARY_PATH 一律由 Lmod 反解；
  setenv 反解不做值回滚（加载前这四个变量若有值，unload 后仍被取消设置）。
  要拿回 adm 的默认钉值（OMPI_CC=gcc / OMPI_CXX=g++）请重进会话或
  `module unload adm && module load adm`。本档不会把 15.2.0 残留在环境里。

为什么要覆盖 OMPI_CC/OMPI_CXX：
  adm/0.1.0.lua 把 OMPI_CC/OMPI_CXX 钉成 gcc/g++（= 系统默认 13.3），conda 的
  mpicxx/mpicc wrapper 靠这两个变量决定底层编译器；不覆盖则 MPI 构建仍走 GCC 13，
  跨编译器测量失真。

编译标记口径不变（Release -O3 且不定义 NDEBUG，禁 -Wno-*，ADR-0049 D7/A1）。
]])

-- 15.2.0 与 12.4.0/14.2.0 互斥：Lmod 自动卸载同 family 的旧档。
family("compiler")

setenv("CC", cc)
setenv("CXX", cxx)

-- 覆盖 adm/0.1.0.lua:52-53 的 gcc/g++ 钉值（conda OpenMPI wrapper 的底层编译器）。
setenv("OMPI_CC", cc)
setenv("OMPI_CXX", cxx)

-- conda 编译器只有带前缀的名字在 env/bin；libstdc++/libgcc_s 在 env/lib。
prepend_path("PATH", env_root .. "/bin")
prepend_path("LD_LIBRARY_PATH", env_root .. "/lib")
