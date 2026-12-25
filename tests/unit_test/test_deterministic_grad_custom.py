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

"""FP32 deterministic interpolation and max-pool gradients on MetaX."""

import hashlib
import unittest

import numpy as np
import paddle
import paddle.nn.functional as F


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def nearest(rng, shape, sy, sx):
    x = rng.standard_normal(shape).astype("float32")
    y = x.repeat(sy, 2).repeat(sx, 3)
    dy = rng.standard_normal(y.shape).astype("float32")
    ref = np.zeros_like(x)
    wide = np.zeros_like(x, dtype="float64")
    bound = wide.copy()
    for i in range(sy):
        for j in range(sx):
            t = dy[:, :, i::sy, j::sx]
            ref += t
            wide += t
            bound += abs(t)
    return (
        x,
        y,
        dy,
        ref,
        wide,
        bound,
        sy * sx,
        lambda a: F.interpolate(a, scale_factor=[sy, sx], mode="nearest"),
    )


def pool(rng, shape, k, s, p, ties):
    n, c, h, w = shape
    x = rng.standard_normal(shape).astype("float32")
    if ties:
        x = np.round(x).astype("float32")
    a = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(a, (k, k), axis=(-2, -1))[
        :, :, ::s, ::s
    ]
    win = win.reshape(*win.shape[:-2], -1)
    idx = win.argmax(axis=-1)
    y = np.max(win, axis=-1)
    dy = rng.standard_normal(y.shape).astype("float32")
    r, c2, oy, ox = np.indices(y.shape)
    index = (
        ((r * c + c2) * h + oy * s + idx // k - p) * w + ox * s + idx % k - p
    ).ravel()
    ref = np.zeros_like(x)
    np.add.at(ref.ravel(), index, dy.ravel())
    wide = np.bincount(index, dy.ravel(), minlength=x.size).reshape(x.shape)
    bound = np.bincount(index, abs(dy.ravel()), minlength=x.size).reshape(x.shape)
    terms = int(np.bincount(index).max())
    return x, y, dy, ref, wide, bound, terms, lambda a: F.max_pool2d(a, k, s, p)


def cases():
    rng = np.random.default_rng(20261223)
    for i, (shape, sy, sx) in enumerate(
        [
            ((4, 64, 42, 42), 2, 2),
            ((4, 128, 21, 21), 2, 2),
            ((2, 16, 40, 56), 4, 4),
            ((2, 16, 20, 28), 8, 8),
            ((1, 3, 5, 7), 2, 4),
            ((2, 7, 13, 8), 1, 2),
        ]
    ):
        yield "nearest-" + str(i), nearest(rng, shape, sy, sx)
    for k in (5, 9, 13):
        yield "SPP-" + str(k), pool(rng, (2, 12, 21, 21), k, 1, k // 2, False)
        yield "ties-" + str(k), pool(rng, (2, 5, 15, 15), k, 1, k // 2, True)
    yield "stem", pool(rng, (2, 16, 129, 157), 3, 2, 1, False)
    yield "stem-ties", pool(rng, (2, 9, 48, 47), 3, 2, 1, True)
    yield "nonoverlap", pool(rng, (3, 4, 13, 16), 2, 2, 0, True)


def assess(entry, detail):
    x, y, dy, ref, wide, total, terms, fn = detail
    hashes = []
    mismatch = []
    peak = 0.0
    errors = 0
    ratio = 0.0
    unit = 2.0 ** (-24)
    gamma = (terms - 1) * unit / (1.0 - (terms - 1) * unit)
    limit = gamma * total + (terms + 1) * np.finfo("float32").tiny
    for _ in range(8):
        a = paddle.to_tensor(x, stop_gradient=False)
        result = fn(a)
        assert np.array_equal(result.numpy(), y), entry
        (grad,) = paddle.grad([result], [a], [paddle.to_tensor(dy)])
        out = grad.numpy()
        assert np.isfinite(out).all() and out.shape == ref.shape
        hashes.append(digest(out))
        mismatch.append(int(np.count_nonzero(out != ref)))
        gap = abs(out - wide)
        peak = max(peak, float(gap.max()))
        ratio = max(
            ratio, float(np.sqrt(np.sum(gap**2) / max(np.sum(wide**2), 1.0e-30)))
        )
        errors += int(np.count_nonzero(gap > limit))
    return dict(
        case=entry,
        shape=list(x.shape),
        output=list(y.shape),
        dx=x.size,
        x=digest(x),
        y=digest(y),
        dy=digest(dy),
        cpu=digest(ref),
        hashes=hashes,
        distinct=len(set(hashes)),
        mismatches=mismatch,
        max_abs=peak,
        rel_l2=ratio,
        exceeds_bound=errors,
        terms=terms,
    )


@unittest.skipUnless(
    "metax_gpu" in paddle.device.get_all_custom_device_type(), "Requires MetaX"
)
class TestDeterministicGrad(unittest.TestCase):
    def test_ordered_gradients(self):
        previous = paddle.get_device()
        was_static = not paddle.in_dynamic_mode()
        flags = paddle.get_flags(["FLAGS_cudnn_deterministic"])
        if was_static:
            paddle.disable_static()
        try:
            paddle.set_device("metax_gpu:0")
            paddle.set_flags({"FLAGS_cudnn_deterministic": True})
            for label, inputs in cases():
                with self.subTest(case=label):
                    result = assess(label, inputs)
                    self.assertEqual(result["distinct"], 1)
                    self.assertEqual(result["mismatches"], [0] * 8)
                    self.assertEqual(result["exceeds_bound"], 0)
        finally:
            paddle.set_flags(flags)
            paddle.set_device(previous)
            if was_static:
                paddle.enable_static()


if __name__ == "__main__":
    unittest.main()
