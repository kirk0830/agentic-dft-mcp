# Findlibxc：Ubuntu 的 libxc-dev 只提供 pkg-config 元数据（libxc.pc），无 CMake config。
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_LIBXC QUIET libxc)
endif()

find_path(libxc_INCLUDE_DIR NAMES xc.h HINTS ${PC_LIBXC_INCLUDE_DIRS})
find_library(libxc_LIBRARY NAMES xc HINTS ${PC_LIBXC_LIBRARY_DIRS})

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(libxc DEFAULT_MSG libxc_LIBRARY libxc_INCLUDE_DIR)

if(libxc_FOUND AND NOT TARGET libxc::libxc)
  add_library(libxc::libxc UNKNOWN IMPORTED)
  set_target_properties(libxc::libxc PROPERTIES
    IMPORTED_LOCATION "${libxc_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${libxc_INCLUDE_DIR}")
endif()

mark_as_advanced(libxc_INCLUDE_DIR libxc_LIBRARY)
