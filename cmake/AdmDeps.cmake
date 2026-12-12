# AdmDeps.cmake：adm 依赖闸门的单点实现（ADR-0049 D2 搜索排他 / D3 configure 版本断言 /
# D5 反传染纪律）。由 cmake/Find{libxc,msgpack,FFTW3,OpenBLAS,LAPACK}.cmake 与根 CMakeLists.txt include。
#
# 权威来源（禁在本文件二次编写版本号）：
#   · 依赖根：ADM_DEPS_ROOT 或其 CMAKE_PREFIX_PATH。ADR-0051 D1/D7 起根 = **专用 conda env 前缀**
#     （<env>/{include,lib,lib/pkgconfig}，扁平布局）；<root>/usr/... 的旧 deb 伪根布局仍兼容
#     （ADR-0049 D1 的伪根由 ADR-0051 D1/D4 supersede，仅为过渡期共存保留候选，不再由任何脚本生成）。
#   · 版本 pin：repo-tracked tools/deps-lock.json 的 pins 表（ADR-0051 D2 锁文件即 pin 表）。
include_guard(GLOBAL)

# ---------------------------------------------------------------------------
# 锁文件位置：ADM_DEPS_LOCK（与 tools/setup_deps_env.sh 同名变量一致）可覆盖，
# 默认仓库内 tools/deps-lock.json。
# ---------------------------------------------------------------------------
if(NOT ADM_DEPS_LOCK_FILE)
  if(DEFINED ENV{ADM_DEPS_LOCK} AND NOT "$ENV{ADM_DEPS_LOCK}" STREQUAL "")
    set(ADM_DEPS_LOCK_FILE "$ENV{ADM_DEPS_LOCK}")
  else()
    set(ADM_DEPS_LOCK_FILE "${CMAKE_CURRENT_LIST_DIR}/../tools/deps-lock.json")
  endif()
endif()
get_filename_component(ADM_DEPS_LOCK_FILE "${ADM_DEPS_LOCK_FILE}" ABSOLUTE)

# ---------------------------------------------------------------------------
# D2 统一搜索闸门：把「单一权威根」落到 find_path/find_library 的搜索边界。
#
# 根存在时（ADM_DEPS_ROOT 或 CMAKE_PREFIX_PATH）：只在这些前缀下搜索（调用方加 NO_DEFAULT_PATH），
# 系统/conda 版本无从泄漏；根缺失时 FATAL_ERROR——忘 module load 从「静默降级到系统版本」
# 变成 configure 显式失败。
#
# 布局（ADR-0051 A1.3）：conda env 是扁平前缀 <env>/{include,lib,lib/pkgconfig}；旧 deb 伪根是
# <root>/usr/{include,lib,lib/x86_64-linux-gnu}。两种都试，<root>/usr 存在时优先（过渡期共存）。
#
# 输出（PARENT_SCOPE）：
#   ADM_DEPS_PREFIXES      权威前缀列表（conda env 前缀 / 旧伪根的 <root>/usr）
#   ADM_DEPS_INCLUDE_DIRS  排他 include 候选（<prefix>/include）
#   ADM_DEPS_LIBRARY_DIRS  排他库候选（<prefix>/lib、<prefix>/lib/x86_64-linux-gnu）
# ---------------------------------------------------------------------------
function(adm_deps_require_root)
  set(roots "")
  if(DEFINED ENV{ADM_DEPS_ROOT} AND NOT "$ENV{ADM_DEPS_ROOT}" STREQUAL "")
    list(APPEND roots "$ENV{ADM_DEPS_ROOT}")
  elseif(ADM_DEPS_ROOT)
    list(APPEND roots "${ADM_DEPS_ROOT}")
  elseif(CMAKE_PREFIX_PATH)
    list(APPEND roots ${CMAKE_PREFIX_PATH})
  endif()

  if(NOT roots)
    message(FATAL_ERROR
      "未设置依赖根：ADM_DEPS_ROOT 与 CMAKE_PREFIX_PATH 都为空。\n"
      "adm 的依赖搜索是排他的（ADR-0049 D2：单一权威根）：本机请先 `module load adm`\n"
      "（设 ADM_DEPS_ROOT 与 CMAKE_PREFIX_PATH=<deps env 前缀>，默认\n"
      "$HOME/data/micromamba/envs/adm-deps；本机用 tools/setup_deps_env.sh 建立），\n"
      "或在 configure 时显式传 -DADM_DEPS_ROOT=<依赖根>。禁回落到系统/conda 版本。")
  endif()

  set(prefixes "")
  foreach(root IN LISTS roots)
    get_filename_component(_adm_root_abs "${root}" ABSOLUTE)
    # 布局探测：deb 伪根的 <root>/usr 优先；conda env 扁平前缀直接就是 root。
    if(EXISTS "${_adm_root_abs}/usr/include" OR EXISTS "${_adm_root_abs}/usr/lib")
      list(APPEND prefixes "${_adm_root_abs}/usr")
    endif()
    list(APPEND prefixes "${_adm_root_abs}")
  endforeach()
  if(prefixes)
    list(REMOVE_DUPLICATES prefixes)
  endif()

  set(include_dirs "")
  set(library_dirs "")
  foreach(prefix IN LISTS prefixes)
    list(APPEND include_dirs "${prefix}/include")
    list(APPEND library_dirs "${prefix}/lib" "${prefix}/lib/x86_64-linux-gnu")
  endforeach()

  set(ADM_DEPS_PREFIXES "${prefixes}" PARENT_SCOPE)
  set(ADM_DEPS_INCLUDE_DIRS "${include_dirs}" PARENT_SCOPE)
  set(ADM_DEPS_LIBRARY_DIRS "${library_dirs}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# 锁文件 pin 表读取（D3）：python3 一次性解析 tools/deps-lock.json，存入 GLOBAL 属性
# ADM_DEPS_PIN_<依赖>_<字段>。不在 CMake 里复制版本号——锁文件是唯一权威（D9）。
# ---------------------------------------------------------------------------
function(_adm_deps_load_pins)
  get_property(loaded GLOBAL PROPERTY ADM_DEPS_PINS_LOADED)
  if(loaded)
    return()
  endif()

  if(NOT EXISTS "${ADM_DEPS_LOCK_FILE}")
    message(FATAL_ERROR
      "依赖锁文件缺失：${ADM_DEPS_LOCK_FILE}\n"
      "它是单一权威根的版本来源（ADR-0051 D2，repo-tracked），禁绕过。")
  endif()

  find_program(ADM_PYTHON3_EXECUTABLE NAMES python3)
  if(NOT ADM_PYTHON3_EXECUTABLE)
    message(FATAL_ERROR "需要 python3 解析依赖锁文件 ${ADM_DEPS_LOCK_FILE}（ADR-0049 D3）")
  endif()

  execute_process(
    COMMAND "${ADM_PYTHON3_EXECUTABLE}" -c
      [=[
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    lock = json.load(fh)
if lock.get("schema") != "adm-deps-lock/2":
    sys.exit("不认识的锁文件 schema: %r" % (lock.get("schema"),))
for key, pin in lock["pins"].items():
    for field in ("tier", "package", "version", "abi_version"):
        print("%s|%s|%s" % (key, field, pin.get(field, "")))
]=]
      "${ADM_DEPS_LOCK_FILE}"
    OUTPUT_VARIABLE _adm_pin_lines
    ERROR_VARIABLE _adm_pin_error
    RESULT_VARIABLE _adm_pin_result)

  if(NOT _adm_pin_result EQUAL 0)
    message(FATAL_ERROR "依赖锁文件解析失败：${ADM_DEPS_LOCK_FILE}\n${_adm_pin_error}")
  endif()

  string(REPLACE "\n" ";" _adm_pin_lines "${_adm_pin_lines}")
  foreach(_adm_line IN LISTS _adm_pin_lines)
    if(_adm_line STREQUAL "")
      continue()
    endif()
    if(NOT _adm_line MATCHES "^([^|]+)\\|([^|]+)\\|(.*)$")
      message(FATAL_ERROR "依赖锁文件解析出无法识别的行：${_adm_line}")
    endif()
    set_property(GLOBAL PROPERTY "ADM_DEPS_PIN_${CMAKE_MATCH_1}_${CMAKE_MATCH_2}"
                                 "${CMAKE_MATCH_3}")
  endforeach()

  set_property(GLOBAL PROPERTY ADM_DEPS_PINS_LOADED TRUE)
endfunction()

# adm_deps_pin(<依赖键> <字段> <输出变量>)：字段取 tier / package / version / abi_version。
function(adm_deps_pin key field out_var)
  _adm_deps_load_pins()
  get_property(_adm_value GLOBAL PROPERTY "ADM_DEPS_PIN_${key}_${field}")
  set(${out_var} "${_adm_value}" PARENT_SCOPE)
endfunction()

# 锁文件的 pin 版本 → 上游版本（conda 版本本就等于上游；保留裁掉 "-"/"+" 后缀的归一化，
# 便于将来 pin 带 build 后缀时断言仍取上游三段版本）。
function(adm_deps_pin_upstream_version key out_var)
  adm_deps_pin(${key} version _adm_lock_version)
  if(_adm_lock_version STREQUAL "")
    message(FATAL_ERROR "锁文件 pins 缺 ${key}.version（ADR-0051 D2）")
  endif()
  string(REGEX REPLACE "[-+].*$" "" _adm_upstream "${_adm_lock_version}")
  set(${out_var} "${_adm_upstream}" PARENT_SCOPE)
endfunction()

# ---------------------------------------------------------------------------
# D3 configure 期版本断言：命中版本必须等于锁文件 pin，否则 FATAL_ERROR 并打印实际命中绝对路径
# （版本不符不再是「构建期望之外的另一套库」的静默漂移）。
# ---------------------------------------------------------------------------
function(adm_deps_assert_pin key display_name actual hit_path)
  adm_deps_pin_upstream_version(${key} expected)
  adm_deps_pin(${key} package expected_package)

  if("${actual}" STREQUAL "")
    message(FATAL_ERROR
      "${display_name}：无法确定命中版本，configure 版本断言无法执行（ADR-0049 D3）。\n"
      "  期望锁文件 pin：${expected}（${expected_package}，${ADM_DEPS_LOCK_FILE}）\n"
      "  命中位置：${hit_path}\n"
      "请确认权威根完整（tools/setup_deps_env.sh）且未混入系统/conda 的另一套安装。")
  endif()

  if(NOT "${actual}" STREQUAL "${expected}")
    message(FATAL_ERROR
      "${display_name} 版本与锁文件 pin 不符（ADR-0049 D3 configure 断言）。\n"
      "  期望：${expected}（${expected_package}，${ADM_DEPS_LOCK_FILE}）\n"
      "  实际命中：${actual}\n"
      "  命中绝对路径：${hit_path}\n"
      "版本漂移在本项目里不是「换个库继续跑」：请修依赖根/锁文件并经评审，禁静默接受。")
  endif()

  message(STATUS
    "依赖版本断言通过（ADR-0049 D3）：${display_name} ${actual} = 锁文件 pin ${expected}（${hit_path}）")
endfunction()

# ---------------------------------------------------------------------------
# abi 档记录（D3/D4）：FFTW3/OpenBLAS/LAPACK/OpenMPI 版本可放宽，但漂移必须在 configure 日志可见。
# ---------------------------------------------------------------------------
function(adm_deps_report_abi key display_name actual hit_path)
  adm_deps_pin(${key} version lock_version)
  if("${actual}" STREQUAL "")
    message(STATUS "依赖版本记录（abi 档，ADR-0049 D4）：${display_name} 命中版本未记录；锁文件 ${lock_version}（${hit_path}）")
    return()
  endif()
  # 漂移判定：锁文件版本以上游版本开头且紧跟分隔符（'-'/+ 或串尾）⇒ 未漂移。
  # （只比前缀会把 "3.3.10-1ubuntu3" 与 "3.3.10-1ubuntu3.1" 判成未漂移。）
  string(FIND "${lock_version}" "${actual}" _adm_drift_pos)
  set(_adm_no_drift FALSE)
  if(_adm_drift_pos EQUAL 0)
    string(LENGTH "${actual}" _adm_actual_len)
    string(SUBSTRING "${lock_version}" ${_adm_actual_len} 1 _adm_next_char)
    if("${_adm_next_char}" STREQUAL "" OR "${_adm_next_char}" STREQUAL "-" OR "${_adm_next_char}" STREQUAL "+")
      set(_adm_no_drift TRUE)
    endif()
  endif()
  if(_adm_no_drift)
    message(STATUS "依赖版本记录（abi 档，ADR-0049 D4）：${display_name} ${actual}；锁文件 ${lock_version}（${hit_path}）")
  else()
    message(STATUS
      "依赖版本记录（abi 档，ADR-0049 D4）：${display_name} ${actual} 与锁文件 ${lock_version} 不同"
      "——abi 档允许漂移，但请确认这是有意的（逐位 golden 对 FFTW plan/舍入与 OpenMPI 归约序敏感）；命中 ${hit_path}")
  endif()
endfunction()

# ---------------------------------------------------------------------------
# 在权威根里读 pkg-config 元数据的 Version 字段（D3）。
# 刻意不走 pkg-config 可执行：PKG_CONFIG_PATH 未设时它会回落到 /usr，让系统 .pc 混进版本断言
# （ADR-0049 D2 缺口 1）。这里只在 ADM_DEPS_LIBRARY_DIRS 的 pkgconfig 子目录里找。
# ---------------------------------------------------------------------------
function(adm_deps_read_pc_version pc_name out_version out_path)
  set(_adm_pc_var "ADM_DEPS_PC_${pc_name}")
  find_file(${_adm_pc_var} NAMES "${pc_name}.pc"
            PATHS ${ADM_DEPS_LIBRARY_DIRS} PATH_SUFFIXES pkgconfig NO_DEFAULT_PATH)
  mark_as_advanced(${_adm_pc_var})
  # find_file 失败留下的值是 "<var>-NOTFOUND"（非空串），直接喂给 file(STRINGS) 会在
  # "…-NOTFOUND" 路径上崩掉。空串与 NOTFOUND 都早返回空版本，让 find_package 给干净诊断。
  # 注意：CMake 的 if(<带引号字符串>) 只认 true-常量，故空值判定一律用 STREQUAL ""。
  set(_adm_pc_file "${${_adm_pc_var}}")
  if("${_adm_pc_file}" STREQUAL "" OR "${_adm_pc_file}" MATCHES "-NOTFOUND$")
    set(${out_version} "" PARENT_SCOPE)
    set(${out_path} "" PARENT_SCOPE)
    return()
  endif()
  file(STRINGS "${_adm_pc_file}" _adm_version_line REGEX "^Version:")
  string(REGEX REPLACE "^Version:[ \t]*" "" _adm_version "${_adm_version_line}")
  string(STRIP "${_adm_version}" _adm_version)
  set(${out_version} "${_adm_version}" PARENT_SCOPE)
  set(${out_path} "${_adm_pc_file}" PARENT_SCOPE)
endfunction()

# 从 msgpack/version_master.hpp 的宏取 X.Y.Z（header-only 库没有运行时版本查询，D3 价格 ~0）。
function(adm_deps_read_msgpack_version include_dir out_version)
  set(_adm_header "${include_dir}/msgpack/version_master.hpp")
  set(${out_version} "" PARENT_SCOPE)
  if("${include_dir}" STREQUAL "" OR NOT EXISTS "${_adm_header}")
    return()
  endif()
  foreach(_adm_part MAJOR MINOR REVISION)
    file(STRINGS "${_adm_header}" _adm_line REGEX "^#define MSGPACK_VERSION_${_adm_part}")
    if(NOT _adm_line MATCHES "MSGPACK_VERSION_${_adm_part}[ \t]+([0-9]+)")
      return()
    endif()
    set(_adm_${_adm_part} "${CMAKE_MATCH_1}")
  endforeach()
  set(${out_version} "${_adm_MAJOR}.${_adm_MINOR}.${_adm_REVISION}" PARENT_SCOPE)
endfunction()
