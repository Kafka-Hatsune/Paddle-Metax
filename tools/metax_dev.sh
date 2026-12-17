#!/usr/bin/env bash

# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Sync/rebase Paddle + Paddle-Metax build workflow helper.
#
# Architecture (single Paddle repo, two clean layers):
#   - origin/develop (upstream PaddlePaddle/Paddle, clean)
#   - develop        (local mirror of origin/develop, NEVER carry metax patches)
#   - opt/<feature>  (clean PR branches based directly on origin/develop -> push to myfork)
#   - metax/develop  (local-only build branch = origin/develop + 1 commit: [Metax][local-build])
#
# Subcommands:
#   sync-base               Fetch origin/develop, fast-forward develop, rebase metax/develop on top
#   new-pr <branch>         Create a clean PR branch from origin/develop (no metax patch!)
#   build-pr <branch>       Checkout metax/build-test = metax/develop + cherry-pick/rebase of <branch>
#                           so you can compile & test <branch> on MetaX without polluting <branch>
#   sync-pr <branch>        Rebase clean PR branch <branch> onto latest origin/develop
#   rebuild [--reconfigure] [--jobs N] [--target T]
#                           Incrementally rebuild Paddle + MetaX (+ pack & install wheel if full)
#   export-patch            Export the single [Metax][local-build] commit to patches/paddle.local.patch
#   status                  Show branch topology & dirty status

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PADDLE_DIR="${ROOT_DIR}/Paddle"
BUILD_DIR="${PADDLE_DIR}/build"

METAX_BASE_BRANCH="metax/develop"
UPSTREAM_REMOTE="origin"
UPSTREAM_BRANCH="develop"
UPSTREAM_REF="${UPSTREAM_REMOTE}/${UPSTREAM_BRANCH}"

usage() {
  sed -n '/^# Sync\/rebase/,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

require_clean_paddle() {
  if [[ -n "$(git -C "${PADDLE_DIR}" status --porcelain)" ]]; then
    echo "[ERROR] ${PADDLE_DIR} working tree is not clean. Commit or stash your edits first:" >&2
    git -C "${PADDLE_DIR}" status --short >&2
    exit 1
  fi
}

cmd_status() {
  echo "=== Paddle (${PADDLE_DIR}) ==="
  git -C "${PADDLE_DIR}" branch -vv
  echo
  echo "=== Ahead/Behind vs ${UPSTREAM_REF} ==="
  git -C "${PADDLE_DIR}" log --oneline --decorate -n 6
  echo
  git -C "${PADDLE_DIR}" status --short
}

cmd_sync_base() {
  require_clean_paddle
  echo ">>> Fetching ${UPSTREAM_REF} ..."
  git -C "${PADDLE_DIR}" fetch "${UPSTREAM_REMOTE}" "${UPSTREAM_BRANCH}"

  echo ">>> Fast-forwarding local ${UPSTREAM_BRANCH} -> ${UPSTREAM_REF} ..."
  git -C "${PADDLE_DIR}" branch -f "${UPSTREAM_BRANCH}" "${UPSTREAM_REF}"

  echo ">>> Rebasing ${METAX_BASE_BRANCH} onto ${UPSTREAM_REF} ..."
  git -C "${PADDLE_DIR}" checkout "${METAX_BASE_BRANCH}"
  git -C "${PADDLE_DIR}" rebase "${UPSTREAM_REF}"

  local patch_count
  patch_count="$(git -C "${PADDLE_DIR}" rev-list --count "${UPSTREAM_REF}..${METAX_BASE_BRANCH}")"
  echo ">>> Done. ${METAX_BASE_BRANCH} is now ${patch_count} commit(s) ahead of ${UPSTREAM_REF}:"
  git -C "${PADDLE_DIR}" log --oneline "${UPSTREAM_REF}..${METAX_BASE_BRANCH}"
}

cmd_new_pr() {
  local branch="${1:-}"
  if [[ -z "${branch}" ]]; then
    echo "Usage: $0 new-pr <branch-name>" >&2
    exit 1
  fi
  require_clean_paddle
  git -C "${PADDLE_DIR}" fetch "${UPSTREAM_REMOTE}" "${UPSTREAM_BRANCH}"
  git -C "${PADDLE_DIR}" checkout -b "${branch}" "${UPSTREAM_REF}"
  echo ">>> Created clean PR branch '${branch}' directly from ${UPSTREAM_REF} (zero metax patch)."
  echo ">>> Tip: when ready to compile & benchmark on MetaX, run: $0 build-pr ${branch}"
}

cmd_sync_pr() {
  local branch="${1:-}"
  if [[ -z "${branch}" ]]; then
    echo "Usage: $0 sync-pr <branch-name>" >&2
    exit 1
  fi
  require_clean_paddle
  git -C "${PADDLE_DIR}" fetch "${UPSTREAM_REMOTE}" "${UPSTREAM_BRANCH}"
  git -C "${PADDLE_DIR}" checkout "${branch}"
  git -C "${PADDLE_DIR}" rebase "${UPSTREAM_REF}"
  echo ">>> Clean PR branch '${branch}' rebased onto ${UPSTREAM_REF}."
}

cmd_build_pr() {
  local branch="${1:-}"
  if [[ -z "${branch}" ]]; then
    echo "Usage: $0 build-pr <branch-name>" >&2
    exit 1
  fi
  require_clean_paddle

  local base_commit
  base_commit="$(git -C "${PADDLE_DIR}" merge-base "${UPSTREAM_REF}" "${branch}")"
  local test_branch="metax/test-${branch#opt/}"

  echo ">>> Creating/updating ephemeral build branch '${test_branch}' = ${METAX_BASE_BRANCH} + (${base_commit}..${branch}) ..."
  git -C "${PADDLE_DIR}" checkout -B "${test_branch}" "${METAX_BASE_BRANCH}"
  if [[ "$(git -C "${PADDLE_DIR}" rev-list --count "${base_commit}..${branch}")" -gt 0 ]]; then
    git -C "${PADDLE_DIR}" cherry-pick "${base_commit}..${branch}"
  fi
  echo ">>> Ready to build on '${test_branch}'. '${branch}' itself remains 100% clean for upstream PR."
}

cmd_export_patch() {
  local out="${ROOT_DIR}/patches/paddle.local.patch"
  # Export only the local build commit, even after origin/develop advances.
  git -C "${PADDLE_DIR}" diff "${METAX_BASE_BRANCH}^" "${METAX_BASE_BRANCH}" > "${out}"
  echo ">>> Exported ${METAX_BASE_BRANCH}^..${METAX_BASE_BRANCH} -> ${out} ($(wc -l < "${out}") lines)"
}

cmd_rebuild() {
  local reconfigure=0
  local jobs="${BUILD_JOBS:-10}"
  local target=""
  local build_type="${CMAKE_BUILD_TYPE:-Release}"
  local with_cinn="${WITH_CINN:-ON}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --reconfigure) reconfigure=1; shift ;;
      --jobs|-j) jobs="$2"; shift 2 ;;
      --target|-t) target="$2"; shift 2 ;;
      --debug) build_type="Debug"; shift ;;
      *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
  done

  # Load shared workspace env (conda metax + MACA + CCACHE_DISABLE=1 + CMAKE_POLICY_VERSION_MINIMUM)
  # shellcheck disable=SC1091
  source /data/env.sh
  export MACA_AI_VERSION
  MACA_AI_VERSION="$(cut -d':' -f2 /opt/maca/Version.txt)"
  local py_ver
  py_ver="$(python3 -V 2>&1 | awk '{print $2}')"

  mkdir -p "${BUILD_DIR}/custom_device_build"
  cd "${BUILD_DIR}"

  if [[ "${reconfigure}" -eq 1 || ! -f "${BUILD_DIR}/Makefile" ]]; then
    echo ">>> Running cmake_maca (${build_type}, WITH_CINN=${with_cinn}) ..."
    local custom_args=(
      "-DPADDLE_SOURCE_DIR=${PADDLE_DIR}"
      "-DWITH_CINN=${with_cinn}"
      "-DPY_VERSION=${py_ver}"
      "-DCUDA_ARCH_NAME=Manual"
      "-DCUDA_ARCH_BIN=80"
      "-DCMAKE_BUILD_TYPE=Release"
      "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
      "-DPython3_EXECUTABLE=$(which python3)"
      "-DWITH_NCCL=ON"
      "-DNCCL_VERSION=0"
      "-DWITH_ARM=OFF"
    )
    local custom_args_str
    custom_args_str="$(IFS=';'; echo "${custom_args[*]}")"

    # WITH_SETUP_INSTALL=ON skips Paddle's cmake/third_party.cmake `git submodule status`,
    # which fails because Metax's .gitmodules patch comments out third_party/eigen3.
    cmake_maca \
      -DPY_VERSION="${py_ver}" \
      -DWITH_GPU=OFF \
      -DWITH_CINN="${with_cinn}" \
      -DWITH_DISTRIBUTE=ON \
      -DWITH_SETUP_INSTALL=ON \
      -DWITH_CUSTOM_DEVICE_SUB_BUILD=ON \
      -DCUSTOM_DEVICE_SOURCE_DIR="${ROOT_DIR}" \
      -DCUSTOM_DEVICE_CMAKE_ARGS="${custom_args_str}" \
      -DCMAKE_BUILD_TYPE="${build_type}" \
      "${PADDLE_DIR}" 2>&1 | tee cmake_config.log
  fi

  if [[ -n "${target}" ]]; then
    echo ">>> Building target '${target}' with -j${jobs} ..."
    make_maca -j"${jobs}" "${target}" 2>&1 | tee build_target.log
    if [[ "${target}" == "paddle" || "${target}" == "copy_libpaddle" ]]; then
      echo ">>> Tip: hot-sync libpaddle.so to active conda env:"
      echo "    cp -f ${BUILD_DIR}/paddle/fluid/pybind/libpaddle.so \$(python -c 'import paddle, os; print(os.path.join(os.path.dirname(paddle.__file__), \"base\", \"libpaddle.so\"))')"
    fi
    return 0
  fi

  echo ">>> Building full Paddle + MetaX with -j${jobs} ..."
  make_maca -j"${jobs}" 2>&1 | tee build.log

  echo ">>> Packing wheel ..."
  cd "${BUILD_DIR}/python"
  rm -rf dist/*.whl build/
  # Point CUSTOM_DEVICE_ROOT at the freshly built plugin so setup.py stubgen loads matching ABI
  CUSTOM_DEVICE_ROOT="${BUILD_DIR}/python/paddle/paddle_custom_device" \
    python3 setup.py bdist_wheel

  echo ">>> Installing wheel ..."
  if [[ "${with_cinn}" == ON ]]; then
    python "${SCRIPT_DIR}/check_cinn_wheel.py" dist/paddlepaddle_metax-*.whl
  fi
  python -m pip install dist/paddlepaddle_metax-*.whl --no-deps --force-reinstall

  echo ">>> Verifying installation ..."
  python -c "import paddle; print('version:', paddle.__version__, 'commit:', paddle.version.commit, 'cinn:', paddle.is_compiled_with_cinn(), 'devices:', paddle.device.get_all_custom_device_type())"
}

cmd="${1:-help}"
shift || true
case "${cmd}" in
  status)       cmd_status "$@" ;;
  sync-base)    cmd_sync_base "$@" ;;
  new-pr)       cmd_new_pr "$@" ;;
  sync-pr)      cmd_sync_pr "$@" ;;
  build-pr)     cmd_build_pr "$@" ;;
  export-patch) cmd_export_patch "$@" ;;
  rebuild)      cmd_rebuild "$@" ;;
  help|-h|--help) usage ;;
  *) echo "Unknown command: ${cmd}" >&2; usage; exit 1 ;;
esac
