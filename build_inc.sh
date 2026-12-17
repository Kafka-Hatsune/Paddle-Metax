#!/bin/bash

# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

set -e
set -o pipefail

# ccache is incompatible with the cu-bridge `nvcc`->mxcc wrapper: it computes the
# same cache key for different .cu/.cc sources, so files get each other's cached
# object (verified: two different sources -> byte-identical .o). That silently
# corrupts the build (kernels register the wrong op / not at all, duplicate
# symbols, dropped functions). Disable it so every TU is compiled for real.
export CCACHE_DISABLE=1

# bash clean_paddle.sh || { echo "Error: Failed to clean paddle!"; exit 1; }


PYTHON_VERSION=${PYTHON_VERSION:-$(python3 -V 2>&1|awk '{print $2}')}


export MACA_AI_VERSION=$(cat /opt/maca/Version.txt | cut -d':' -f2)
WITH_CINN=${WITH_CINN:-ON}

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PLATFORM_ID=$(uname -i)
PADDLE_SOURCE_DIR="${SCRIPT_DIR}/Paddle"
PADDLE_BUILD_DIR="${PADDLE_SOURCE_DIR}/build"
METAX_SOURCE_DIR="${SCRIPT_DIR}"
METAX_BUILD_DIR="${PADDLE_BUILD_DIR}/custom_device_build"






if [[ ! -d "${PADDLE_BUILD_DIR}" ]]; then
  echo "Creating Paddle build directory at ${PADDLE_BUILD_DIR}"
  mkdir -p "${PADDLE_BUILD_DIR}"
fi
if [[ ! -d "${METAX_BUILD_DIR}" ]]; then
  echo "Creating MetaX build directory at ${METAX_BUILD_DIR}"
  mkdir -p "${METAX_BUILD_DIR}"
fi


export CUCC_CMAKE_ENTRY=2
export MACA_PATH=/opt/maca
if [ ! -d ${HOME}/cu-bridge ]; then
    ${MACA_PATH}/tools/cu-bridge/tools/pre_make
fi
export CUDA_PATH=/root/cu-bridge/CUDA_DIR/
export PATH=${CUDA_PATH}/bin:${PATH}
export CUCC_PATH=${MACA_PATH}/tools/cu-bridge
export PATH=${PATH}:${CUCC_PATH}/tools:${CUCC_PATH}/bin
export PATH=${MACA_PATH}/bin:${PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH}



echo "MetaX source dir: ${METAX_SOURCE_DIR}"
echo "Paddle source dir: ${PADDLE_SOURCE_DIR}"
echo "MACA AI version: ${MACA_AI_VERSION}"
echo "Platform: ${PLATFORM_ID}"


PADDLE_CMAKE_ARGS=(
  "-DPY_VERSION=${PYTHON_VERSION}"
  "-DWITH_GPU=OFF"
  "-DWITH_CINN=${WITH_CINN}"
  "-DWITH_DISTRIBUTE=ON"
  # Dependencies were prepared before the overlay replaced Eigen.
  "-DWITH_SETUP_INSTALL=ON"
  "-DWITH_CUSTOM_DEVICE_SUB_BUILD=ON"
  "-DCUSTOM_DEVICE_SOURCE_DIR=${METAX_SOURCE_DIR}"
)

CUSTOM_DEVICE_CMAKE_ARGS=(
  "-DPADDLE_SOURCE_DIR=${PADDLE_SOURCE_DIR}"
  "-DWITH_CINN=${WITH_CINN}"
  "-DPY_VERSION=${PYTHON_VERSION:-3}"             # 如果环境变量未设置，默认为 3，对应 $(which python3) 的版本
  "-DCUDA_ARCH_NAME=Manual"
  "-DCUDA_ARCH_BIN=80"
  "-DCMAKE_BUILD_TYPE=Release"
  "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
  "-DPython3_EXECUTABLE=$(which python3)"
  "-DWITH_NCCL=ON"
  "-DNCCL_VERSION=0"
)



if [[ "${PLATFORM_ID}" == "aarch64" ]]; then
  CUSTOM_DEVICE_CMAKE_ARGS+=("-DWITH_ARM=ON")
  echo " Building for ARM architecture, enabling ARM-specific optimizations."
else
  CUSTOM_DEVICE_CMAKE_ARGS+=("-DWITH_ARM=OFF")
  echo " Building for non-ARM architecture, skipping ARM-specific optimizations."
fi

CUSTOM_DEVICE_CMAKE_ARGS_STR=$(IFS=';'; echo "${CUSTOM_DEVICE_CMAKE_ARGS[*]}")
PADDLE_CMAKE_ARGS+=("-DCUSTOM_DEVICE_CMAKE_ARGS=${CUSTOM_DEVICE_CMAKE_ARGS_STR}")

cd Paddle/build || { echo "Error: Failed to enter Paddle/build directory!"; exit 1; }


cmake_maca "${PADDLE_CMAKE_ARGS[@]}" -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" "${PADDLE_SOURCE_DIR}" 2>&1 | tee cmake_config.log \
  || { echo "Error: CMake configuration failed! Check cmake_config.log for details."; exit 1; }

# 推荐传入的BUILD_JOBS不要太大, 128核 48G内存 j6
if [[ "${PLATFORM_ID}" == "aarch64" ]]; then
  env TARGET=ARMV8 make_maca -j"${BUILD_JOBS:-$(nproc)}" || { echo "Error: Paddle build failed!"; exit 1; }
else
  echo " Building for non-ARM architecture, using default target settings."
  make_maca -j"${BUILD_JOBS:-$(nproc)}" 2>&1 | tee build.log
fi

echo "-------------------------------------------------------------------"

if [[ "${WITH_CINN}" == ON ]]; then
  python "${SCRIPT_DIR}/tools/check_cinn_wheel.py" python/dist/paddlepaddle_metax-*.whl
fi
python -m pip install python/dist/paddlepaddle_metax-*.whl --no-deps --force-reinstall

echo "-------------------------------------------------------------------"
