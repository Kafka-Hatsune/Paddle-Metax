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


class TestMetaXEventQuery(unittest.TestCase):
    def setUp(self):
        devices = paddle.device.get_available_custom_device() or []
        if not any(d.split(":")[0] == "metax_gpu" for d in devices):
            self.skipTest("Requires a MetaX device")
        if not paddle.in_dynamic_mode():
            paddle.disable_static()
            self.addCleanup(paddle.enable_static)
        self.addCleanup(paddle.set_device, paddle.get_device())
        paddle.set_device("metax_gpu:0")

    def test_completed_event(self):
        event = paddle.device.Event()
        self.assertTrue(event.query())
        for i in range(3):
            out = paddle.arange(16) + i
            event.record()
            event.synchronize()
            self.assertTrue(event.query())
            self.assertTrue(event.query())
            np.testing.assert_array_equal(out.numpy(), np.arange(16) + i)

    def test_pending_event(self):
        # Queue several GEMMs to leave work on the stream. An implementation
        # that synchronizes on query always reports completion. Avoid
        # machine-specific wall-time thresholds.
        n = 2048
        a = paddle.ones([n, n], dtype="float32")
        b = paddle.ones_like(a)
        event = paddle.device.Event()
        result = paddle.matmul(a, b)
        paddle.device.synchronize()
        observed_pending = False
        for count in (4, 8, 16):
            for _ in range(count):
                result = paddle.matmul(a, b)
            event.record()
            if not event.query():
                observed_pending = True
            event.synchronize()
            self.assertTrue(event.query())
            np.testing.assert_array_equal(result.numpy(), np.full((n, n), n))
        self.assertTrue(observed_pending, "query waited for every GEMM batch")


if __name__ == "__main__":
    unittest.main()
