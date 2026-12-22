#!/usr/bin/env python3
"""MetaX C500 Paddle-MetaX + CINN clean environment self-check and smoke test."""

import os
import sys

os.environ.setdefault("MIN_GRAPH_SIZE", "0")
os.environ.setdefault("FLAGS_cinn_debug", "1")

import paddle


def sub_fn(x, y, b):
    return paddle.nn.functional.relu(paddle.matmul(x, y) + b)


def main():
    custom_devices = paddle.device.get_all_custom_device_type()
    assert "metax_gpu" in custom_devices, f"metax_gpu not found in {custom_devices}"
    paddle.set_device("metax_gpu:0")
    paddle.seed(123)

    x = paddle.randn([512, 512], dtype="float32")
    y = paddle.randn([512, 512], dtype="float32")
    b = paddle.randn([512], dtype="float32")

    dy_out = sub_fn(x, y, b)
    cinn_fn = paddle.jit.to_static(sub_fn, backend="CINN")
    cinn_out = cinn_fn(x, y, b)
    paddle.device.synchronize()

    max_diff = float(paddle.max(paddle.abs(dy_out - cinn_out)))
    passed = max_diff < 1e-4

    print("=" * 60)
    print("  MetaX C500 Clean Environment Self-Check")
    print("=" * 60)
    print(f"Python Version      : {sys.version.split()[0]}")
    print(f"Paddle Version      : {paddle.__version__}")
    print(f"Paddle Git Commit   : {getattr(paddle.version, 'commit', 'unknown')}")
    print(f"Compiled with CINN  : {paddle.is_compiled_with_cinn()}")
    print(f"Custom Device Types : {custom_devices}")
    print(f"Active Device       : {paddle.get_device()}")
    print("CINN Smoke Test     : Matmul+Add+ReLU [512,512] FP32")
    print(f"Output Shape        : {list(cinn_out.shape)}   Max Abs Diff : {max_diff:.3e}")
    print(f"Result              : {'PASS' if passed else 'FAIL'}")
    print("=" * 60)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
