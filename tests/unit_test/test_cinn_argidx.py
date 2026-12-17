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


class ArgIndices(paddle.nn.Layer):
    def __init__(self, dtype, axis, keepdim):
        super().__init__()
        self.dtype = dtype
        self.axis = axis
        self.keepdim = keepdim

    def forward(self, x):
        return (
            paddle.argmax(x, axis=self.axis, keepdim=self.keepdim, dtype=self.dtype),
            paddle.argmin(x, axis=self.axis, keepdim=self.keepdim, dtype=self.dtype),
        )


class TestCinnArgIndices(unittest.TestCase):
    def test_index_widths(self):
        paddle.set_device("metax_gpu:0")
        rows = np.random.default_rng(33).normal(size=(2, 3, 4, 4))
        for values, axis, keepdim in (
            ([0, 1, 2], -1, True),
            (rows, -1, False),
            (rows, None, False),
            ([[4, 4, -1], [1, -2, -2]], 1, True),
        ):
            array = np.asarray(values, dtype="float32")
            x = paddle.to_tensor(array)
            for dtype in ("int32", "int64"):
                with self.subTest(shape=array.shape, axis=axis, dtype=dtype):
                    layer = ArgIndices(dtype, axis, keepdim)
                    layer.eval()
                    compiled = paddle.jit.to_static(
                        layer, backend="CINN", full_graph=True
                    )
                    for actual, eager, op in zip(
                        compiled(x), layer(x), (np.argmax, np.argmin)
                    ):
                        expected = op(array, axis=axis, keepdims=keepdim)
                        index = actual.numpy()
                        self.assertEqual(index.dtype, np.dtype(dtype))
                        np.testing.assert_array_equal(index, eager.numpy())
                        np.testing.assert_array_equal(index, expected)


if __name__ == "__main__":
    unittest.main()
