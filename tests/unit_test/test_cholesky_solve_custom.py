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

import unittest

import numpy as np

import paddle


class TestCholeskySolve(unittest.TestCase):
    def test_solve_and_backward(self):
        paddle.set_device("metax_gpu:0")
        # The factor gradient multiplies two matrices. Compare with NumPy at
        # the requested precision without rounding inputs to TF32.
        flag = "FLAGS_cublas_allow_tf32"
        self.addCleanup(paddle.set_flags, paddle.get_flags([flag]))
        paddle.set_flags({flag: False})
        # The triangular factors have exactly representable binary inverses.
        lower = np.array([[2, 0, 0], [1, 2, 0], [0, 1, 4]], dtype="float64")
        rhs = np.arange(12).reshape(2, 3, 2)
        a = lower @ lower.T
        solution = np.linalg.solve(a, rhs)
        dx = np.linalg.solve(a, np.ones_like(rhs))
        z = dx @ solution.swapaxes(-1, -2)
        dl = -np.tril((z + z.swapaxes(-1, -2)) @ lower).sum(axis=0)

        for dtype in ("float32", "float64"):
            for upper in (False, True):
                with self.subTest(dtype=dtype, upper=upper):
                    x = paddle.to_tensor(rhs, dtype=dtype, stop_gradient=False)
                    y = paddle.to_tensor(
                        lower.T.copy() if upper else lower,
                        dtype=dtype,
                        stop_gradient=False,
                    )
                    out = paddle.linalg.cholesky_solve(x, y, upper=upper)
                    np.testing.assert_allclose(out.numpy(), solution)
                    out.sum().backward()
                    np.testing.assert_allclose(x.grad.numpy(), dx)
                    np.testing.assert_allclose(y.grad.numpy(), dl.T if upper else dl)


if __name__ == "__main__":
    unittest.main()
