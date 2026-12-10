#!/usr/bin/env python3
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check grid reductions and their fused broadcast consumers.

Aligned columns exercise cooperative grid reduction on C500. The 67-column
tail must select block reduction, because its lanes skip the collective call.
Centering crosses the dynamic reduction threshold at H=21; before the fix,
its broadcast consumer reads incomplete partial sums even when plain sums pass.
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="metax_gpu:0")
    parser.add_argument(
        "--rows", type=int, nargs="+", default=[10, 70000, 70001, 70000]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(
        {
            "FLAGS_use_cinn": "1",
            "FLAGS_prim_all": "true",
            "FLAGS_cinn_enable_grid_reduce": "1",
            "FLAGS_cinn_compile_thread_num": "1",
            "FLAGS_cinn_parallel_compile_thread": "1",
        }
    )
    import numpy as np
    import paddle

    paddle.set_device(args.device)

    class Sum(paddle.nn.Layer):
        def forward(self, x):
            return x.sum(axis=0)

    class Center(paddle.nn.Layer):
        def forward(self, x):
            return x - x.mean(axis=(0, 2, 3), keepdim=True)

    rng = np.random.default_rng(20261210)
    results = []
    for columns, dynamic in [(128, True), (67, True), (128, False), (67, False)]:
        row_counts = args.rows if dynamic else [args.rows[-1]] * 2
        spec = [-1 if dynamic else row_counts[0], columns]
        compiled = paddle.jit.to_static(
            Sum(),
            full_graph=True,
            backend="CINN",
            input_spec=[paddle.static.InputSpec(spec, "float32")],
        )
        for rows in row_counts:
            values = rng.normal(size=(rows, columns)).astype("float32")
            x = paddle.to_tensor(values, stop_gradient=False)
            y = compiled(x)
            expected = values.astype("float64").sum(axis=0)
            actual = y.numpy().astype("float64")
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-3)
            relative_l2 = float(
                np.linalg.norm(actual - expected) / np.linalg.norm(expected)
            )
            assert relative_l2 < 1e-5, relative_l2
            y.sum().backward()
            np.testing.assert_array_equal(x.grad.numpy(), np.ones_like(values))
            row = {
                "operation": "sum",
                "shape": list(values.shape),
                "dynamic": dynamic,
                "relative_l2": relative_l2,
                "max_abs": float(np.abs(actual - expected).max()),
            }
            results.append(row)
            print("COOPERATIVE_REDUCE_PASS", json.dumps(row), flush=True)

    # Positive means make missing partial sums observable after broadcasting.
    rng = np.random.default_rng(20261210)
    for dynamic in [True, False]:
        heights = [20, 21, 24, 24] if dynamic else [24, 24]
        spec = [-1, 128, -1, 160] if dynamic else [5, 128, 24, 160]
        compiled = paddle.jit.to_static(
            Center(),
            full_graph=True,
            backend="CINN",
            input_spec=[paddle.static.InputSpec(spec, "float32")],
        )
        for height in heights:
            shape = (5, 128, height, 160)
            values = rng.normal(loc=1.0, size=shape).astype("float32")
            upstream = rng.normal(size=shape).astype("float32")
            x = paddle.to_tensor(values, stop_gradient=False)
            y = compiled(x)
            reference = values.astype("float64")
            expected = reference - reference.mean(axis=(0, 2, 3), keepdims=True)

            def compare(actual, expected, name):
                actual = actual.numpy().astype("float64")
                delta = actual - expected
                relative = float(np.linalg.norm(delta) / np.linalg.norm(expected))
                context = f"center {name}, shape={shape}, dynamic={dynamic}"
                assert relative < 1e-5, f"{context}: relative_l2={relative}"
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-4, atol=1e-4, err_msg=context
                )
                return relative, float(np.abs(delta).max())

            relative_l2, max_abs = compare(y, expected, "forward")
            (y * paddle.to_tensor(upstream)).sum().backward()
            gradient = upstream.astype("float64")
            expected_grad = gradient - gradient.mean(axis=(0, 2, 3), keepdims=True)
            grad_relative_l2, grad_max_abs = compare(x.grad, expected_grad, "gradient")
            row = {
                "operation": "center",
                "shape": list(shape),
                "dynamic": dynamic,
                "relative_l2": relative_l2,
                "max_abs": max_abs,
                "grad_relative_l2": grad_relative_l2,
                "grad_max_abs": grad_max_abs,
            }
            results.append(row)
            print("COOPERATIVE_REDUCE_PASS", json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"passed": True, "cases": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
