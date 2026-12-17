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

"""Reject a wheel if the MetaX JIT compiler still embeds an older runtime."""

import argparse
from pathlib import Path
from zipfile import ZipFile


def check_wheel(path):
    src = Path(__file__).resolve().parents[1] / "cinn/compiler/compiler.cc"
    _, start, rest = src.read_bytes().partition(b'R"MACA_SOURCE(')
    runtime, end, _ = rest.partition(b')MACA_SOURCE"')
    if not (start and runtime and end):
        raise ValueError(f"Cannot identify the embedded CINN runtime in {src}")

    plugin = "paddle/paddle_custom_device/libpaddle-metax-gpu.so"
    with ZipFile(path) as wheel, wheel.open(plugin) as stream:
        tail = b""
        while chunk := stream.read(1024 * 1024):
            data = tail + chunk
            if runtime + b"\0" in data:
                return
            tail = data[-len(runtime) :]
    raise ValueError(
        f"{path} contains a different CINN runtime. Rebuild the MetaX plugin."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    check_wheel(parser.parse_args().wheel)
