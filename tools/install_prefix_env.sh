#!/usr/bin/env bash
# 〔已退休〕deb 解包到用户伪根（<root>/usr/...）的依赖获取路线被 ADR-0051 D1/D4 取代：
# 依赖改为 **conda-forge（TUNA）预编译 + libxc 源码纯 C 构建**（现 7.2.1），装进专用 env 前缀
# （<env>/{include,lib}），由 tools/setup_deps_env.sh 建立。
#
# 本脚本保留为墓碑（机制 B）：禁止再向伪根新增/升级 deb；伪根布局仅作过渡期兼容识别。
# 替代：tools/setup_deps_env.sh（conda-lock.yml 认锁 + libxc 源码构建 + modulefile 安装）。
#
# 仍在调用旧入口的自动化（如 .github/workflows/ci.yml）会在本行显式失败——CI 迁移属
# ADR-0051 D5 后续卡，不在依赖获取卡内改动 CI。
set -euo pipefail

cat >&2 <<'MSG'
错误：tools/install_prefix_env.sh 已退休（ADR-0051 D1/D4）。
  依赖获取改为 conda-forge（TUNA）+ libxc 源码构建（现 7.2.1），请改用：
      tools/setup_deps_env.sh
  产物前缀：${MAMBA_ROOT_PREFIX:-$HOME/data/micromamba}/envs/adm-deps
  旧 deb 伪根（<root>/usr）不再由任何脚本生成；CI 迁移见 ADR-0051 D5。
MSG
exit 1
