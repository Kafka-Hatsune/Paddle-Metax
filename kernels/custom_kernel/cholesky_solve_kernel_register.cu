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

#include "paddle/phi/backends/gpu/gpu_context.h"
#include "paddle/phi/core/kernel_registry.h"
#include "paddle/phi/kernels/cholesky_solve_kernel.h"
#include "paddle/phi/kernels/triangular_solve_kernel.h"

namespace phi {

template <typename T, typename Context>
void CholeskySolveKernel(const Context& dev_ctx,
                         const DenseTensor& x,
                         const DenseTensor& y,
                         bool upper,
                         DenseTensor* out) {
  if (out->numel() == 0) {
    dev_ctx.template Alloc<T>(out);
    return;
  }

  // Solve (L L^T) z = x or (U^T U) z = x using the registered device TRSM.
  DenseTensor tmp;
  TriangularSolveKernel<T, Context>(dev_ctx, y, x, upper, upper, false, &tmp);
  TriangularSolveKernel<T, Context>(dev_ctx, y, tmp, upper, !upper, false, out);
}

}  // namespace phi

PD_REGISTER_PLUGIN_KERNEL(cholesky_solve,
                          metax_gpu,
                          ALL_LAYOUT,
                          phi::CholeskySolveKernel,
                          float,
                          double) {}
