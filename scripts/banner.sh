# shellcheck shell=bash
# Copyright 2026 Morrowmake
# Copyright 2026 GPTware
# SPDX-License-Identifier: Apache-2.0
#
# Terminal banner for TensorFold FITQ serving recipes.

banner() {
  local c1 c2 r
  c1=$'\033[1;36m'; c2=$'\033[1;33m'; r=$'\033[0m'
  [[ -t 1 ]] || { c1=; c2=; r=; }
  printf '%s  ███████╗██╗████████╗ ██████╗ %s\n' "$c2" "$r"
  printf '%s  ██╔════╝██║╚══██╔══╝██╔═══██╗%s  %sTensorFold 1.3.7 · FITQ%s\n' "$c2" "$r" "$c1" "$r"
  printf '%s  █████╗  ██║   ██║   ██║   ██║%s  %sby GPTware · FITQ & TensorFold by Morrowmake%s\n' "$c2" "$r" "$c1" "$r"
  printf '%s  ██╔══╝  ██║   ██║   ██║▄▄ ██║%s\n' "$c2" "$r"
  printf '%s  ██║     ██║   ██║   ╚██████╔╝%s\n' "$c2" "$r"
  printf '%s  ╚═╝     ╚═╝   ╚═╝    ╚══▀▀═╝ %s\n' "$c2" "$r"
}
