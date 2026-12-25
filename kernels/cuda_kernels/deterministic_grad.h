// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include "paddle/common/flags.h"
#include "paddle/phi/backends/custom/custom_context.h"
#include "paddle/phi/kernels/interpolate_grad_kernel.h"
#include "paddle/phi/kernels/pool_grad_kernel.h"

COMMON_DECLARE_bool(cudnn_deterministic);

namespace phi {
namespace metax_grad {

inline int Grid(int64_t size) {
  return static_cast<int>(std::min<int64_t>(4096, (size + 255) / 256));
}

// For integral powers of two and align_corners=false the inverse mapping
// of the nearest-neighbour forward kernel is an exact rectangle. Every
// thread owns one input derivative and visits its contributions in order.
template <typename T>
__global__ void Nearest2dBackward(const T* dy, T* dx, int64_t n, int w,
                                  int sy, int sx) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    const int64_t row = i / w;
    const int64_t first = row * sy * (w * sx) + (i % w) * sx;
    T sum = 0;
    for (int y = 0; y < sy; ++y) {
      for (int x = 0; x < sx; ++x) {
        sum += dy[first + static_cast<int64_t>(y) * (w * sx) + x];
      }
    }
    dx[i] = sum;
  }
}

inline bool ExactScale(int64_t src, int64_t dst) {
  if (src <= 0 || dst < src || dst > (1 << 24) || dst % src != 0) return false;
  int64_t factor = dst / src;
  return (factor & (factor - 1)) == 0;
}

template <typename T, typename Context>
void NearestGrad(const Context& ctx,
                 const DenseTensor& x,
                 const optional<DenseTensor>& size,
                 const optional<std::vector<const DenseTensor*>>& sizes,
                 const optional<DenseTensor>& scale_tensor,
                 const DenseTensor& dy,
                 const std::string& layout,
                 int out_d, int out_h, int out_w,
                 const std::vector<double>& scale,
                 const std::string& method,
                 bool align_corners, int align_mode, DenseTensor* dx) {
  if constexpr (std::is_same_v<T, float>) {
    if (FLAGS_cudnn_deterministic && dx && layout == "NCHW" &&
        method == "nearest" && !align_corners && !scale_tensor &&
        x.dims().size() == 4 && dy.dims().size() == 4 && x.numel() > 0 &&
        x.dims()[0] == dy.dims()[0] && x.dims()[1] == dy.dims()[1] &&
        ExactScale(x.dims()[2], dy.dims()[2]) &&
        ExactScale(x.dims()[3], dy.dims()[3])) {
      const int sy = dy.dims()[2] / x.dims()[2];
      const int sx = dy.dims()[3] / x.dims()[3];
      if ((sy != 1 || sx != 1) && (scale.empty() ||
           (scale.size() == 2 && scale[0] == sy && scale[1] == sx))) {
        dx->Resize(x.dims());
        T* data = ctx.template Alloc<T>(dx);
        Nearest2dBackward<T><<<Grid(x.numel()), 256, 0, ctx.stream()>>>(
            dy.data<T>(), data, x.numel(), x.dims()[3], sy, sx);
        return;
      }
    }
  }
  NearestInterpGradKernel<T, Context>(ctx, x, size, sizes, scale_tensor,
      dy, layout, out_d, out_h, out_w, scale, method, align_corners, align_mode, dx);
}

// Match the native max-pool kernel's first row-major match, including ties.
// The temporary index array is private to this invocation and this stream.
template <typename T>
__global__ void PoolWinners(const T* x, const T* out, int* winner,
                            int n, int h, int w, int oh, int ow, int kh, int kw,
                            int sh, int sw, int ph, int pw) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    const int row = i / ow;
    const int start_h = (row % oh) * sh - ph;
    const int start_w = (i % ow) * sw - pw;
    const int offset = (row / oh) * h * w;
    int first = -1;
    for (int y = max(start_h, 0); y < min(start_h + kh, h) && first == -1; ++y) {
      for (int col = max(start_w, 0); col < min(start_w + kw, w); ++col) {
        const int index = offset + y * w + col;
        if (x[index] == out[i]) {
          first = index;
          break;
        }
      }
    }
    winner[i] = first;
  }
}

template <typename T>
__global__ void PoolGather(const T* dy, const int* winner, T* dx,
                           int n, int h, int w, int oh, int ow, int kh, int kw,
                           int sh, int sw, int ph, int pw) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    const int row = i / w;
    const int y = (row % h) + ph;
    const int x = (i % w) + pw;
    const int first_h = (y < kh) ? 0 : (y - kh) / sh + 1;
    const int first_w = (x < kw) ? 0 : (x - kw) / sw + 1;
    const int last_h = min(y / sh, oh - 1);
    const int last_w = min(x / sw, ow - 1);
    const int offset = (row / h) * oh * ow;
    T sum = 0;
    for (int r = first_h; r <= last_h; ++r) {
      for (int c = first_w; c <= last_w; ++c) {
        const int j = offset + r * ow + c;
        if (winner[j] == i) sum += dy[j];
      }
    }
    dx[i] = sum;
  }
}

template <typename T, typename Context>
void PoolGrad(const Context& ctx, const DenseTensor& x, const DenseTensor& out,
              const DenseTensor& dy, const IntArray& kernel,
              const std::vector<int64_t>& stride, const std::vector<int64_t>& pad,
              bool ceil_mode, bool exclusive, const std::string& format,
              const std::string& type, bool global, bool adaptive,
              const std::string& algorithm, DenseTensor* dx) {
  if constexpr (std::is_same_v<T, float>) {
    constexpr int64_t limit = std::numeric_limits<int>::max();
    if (FLAGS_cudnn_deterministic && dx && type == "max" && !global &&
        !adaptive && format == "NCHW" && algorithm == "EXPLICIT" &&
        x.dims().size() == 4 && out.dims().size() == 4 && dy.dims() == out.dims() &&
        out.dims()[0] == x.dims()[0] && out.dims()[1] == x.dims()[1] &&
        x.numel() > 0 && x.numel() <= limit && out.numel() > 0 &&
        out.numel() <= limit && stride.size() == 2 && pad.size() == 2) {
      const auto& k = kernel.GetData();
      auto valid = [&](int i) {
        return k[i] > 0 && k[i] <= limit && stride[i] > 0 && stride[i] <= limit &&
               pad[i] >= 0 && pad[i] <= limit - x.dims()[2+i] &&
               (out.dims()[2+i] - 1) * stride[i] + k[i] <= limit;
      };
      if (k.size() == 2 && valid(0) && valid(1) &&
          (k[0] > stride[0] || k[1] > stride[1])) {
        DenseTensor winners;
        winners.Resize(out.dims());
        int* mask = ctx.template Alloc<int>(&winners);
        T* data = ctx.template Alloc<T>(dx);
        const int h = x.dims()[2], w = x.dims()[3];
        const int oh = out.dims()[2], ow = out.dims()[3];
        PoolWinners<T><<<Grid(out.numel()), 256, 0, ctx.stream()>>>(
            x.data<T>(), out.data<T>(), mask, out.numel(), h, w, oh, ow,
            k[0], k[1], stride[0], stride[1], pad[0], pad[1]);
        PoolGather<T><<<Grid(x.numel()), 256, 0, ctx.stream()>>>(
            dy.data<T>(), mask, data, x.numel(), h, w, oh, ow,
            k[0], k[1], stride[0], stride[1], pad[0], pad[1]);
        return;
      }
    }
  }
  Pool2dGradKernel<T, Context>(ctx, x, out, dy, kernel, stride, pad,
      ceil_mode, exclusive, format, type, global, adaptive, algorithm, dx);
}
}  // namespace metax_grad
}  // namespace phi
