# Findlibxc：libxc 7.2.1（CPU/AOT host 构建，ADR-0082 D8）由 tools/setup_deps_env.sh
# **源码构建**进专用 conda env 前缀（ADR-0051 A1.1；7.x tarball 无国内镜像、用户一次性授权
# gitlab 国际源），仍只提供 pkg-config 元数据（<prefix>/lib/pkgconfig/libxc.pc），无（可用的）
# CMake config——上游 CMake 安装的 LibxcConfig 是 config 模式目标，本仓库按 D5 纪律不走它。
#
# ADR-0049 D2（统一搜索闸门）：只在单一权威根（ADM_DEPS_ROOT / CMAKE_PREFIX_PATH → conda env
#   前缀 <env>/{include,lib}，兼容旧 deb 伪根 <root>/usr/...）里搜 xc.h / libxc.so，
#   NO_DEFAULT_PATH；根缺失由 cmake/AdmDeps.cmake 直接 FATAL_ERROR（不再静默降级系统版本）。
# ADR-0049 D3（configure 版本断言）：libxc.pc 的 Version 必须等于 tools/deps-lock.json 的 pin，
#   不符 FATAL_ERROR 并打印实际命中绝对路径——libxc 版本漂移会让 Python 桥（Python/C++ 同源
#   对拍契约，ADR-0031 决策 1）落在另一套泛函数值上，且 7.x/5.x 头-库混搭是 ABI 踩踏
#   （7.1.0 明言 breaks ABI），不是干净报错。
# ADR-0049 D5（反传染纪律）：不读上游的任何 CMake config；imported target 只暴露
#   location + include，禁 INTERFACE_LINK_LIBRARIES 传递耦合。
include(AdmDeps)
adm_deps_require_root()

find_path(libxc_INCLUDE_DIR NAMES xc.h
          PATHS ${ADM_DEPS_INCLUDE_DIRS} NO_DEFAULT_PATH)
find_library(libxc_LIBRARY NAMES xc
             PATHS ${ADM_DEPS_LIBRARY_DIRS} NO_DEFAULT_PATH)

# 版本只从权威根里的 libxc.pc 读（不走 pkg-config 可执行：未设 PKG_CONFIG_PATH 时它会回落 /usr）。
adm_deps_read_pc_version(libxc libxc_VERSION libxc_PC_FILE)

if((libxc_LIBRARY OR libxc_INCLUDE_DIR) AND NOT libxc_PC_FILE)
  message(FATAL_ERROR
    "libxc 在权威根里命中了 ${libxc_LIBRARY} / ${libxc_INCLUDE_DIR}，但没有 libxc.pc，\n"
    "无法执行 ADR-0049 D3 的 configure 版本断言。请用 tools/setup_deps_env.sh 重建 deps env\n"
    "（libxc 源码构建安装 <prefix>/lib/pkgconfig/libxc.pc，ADR-0051 A1.1）。")
endif()

include(FindPackageHandleStandardArgs)
# VERSION_VAR 让 find_package(libxc 5.2 REQUIRED) 成为 API 兼容下界的唯一表达（ADR-0049 D3）。
find_package_handle_standard_args(libxc
  REQUIRED_VARS libxc_LIBRARY libxc_INCLUDE_DIR
  VERSION_VAR libxc_VERSION)

if(libxc_FOUND)
  adm_deps_assert_pin(libxc "libxc" "${libxc_VERSION}"
                      "${libxc_LIBRARY}（版本来源 ${libxc_PC_FILE}）")
endif()

if(libxc_FOUND AND NOT TARGET libxc::libxc)
  add_library(libxc::libxc UNKNOWN IMPORTED)
  set_target_properties(libxc::libxc PROPERTIES
    IMPORTED_LOCATION "${libxc_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${libxc_INCLUDE_DIR}")
endif()

mark_as_advanced(libxc_INCLUDE_DIR libxc_LIBRARY libxc_PC_FILE)
