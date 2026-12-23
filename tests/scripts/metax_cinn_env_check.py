#!/usr/bin/env python3
"""MetaX C500 Paddle-MetaX + CINN full environment self-check & smoke test.

Checks container/OS, PaddlePaddle-MetaX build, CINN backend & mxcc toolchain,
MetaX C500 hardware/driver/MACA runtime, and executes a live dygraph vs. CINN
compiled subgraph smoke test on metax_gpu:0.
"""

import argparse
import datetime
import glob
import importlib.metadata
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import unicodedata

os.environ.setdefault("FLAGS_use_cinn", "1")
os.environ.setdefault("FLAGS_prim_all", "true")
os.environ.setdefault("MIN_GRAPH_SIZE", "0")
os.environ.setdefault("FLAGS_cinn_debug", "1")

import numpy as np
import paddle


def _run_cmd(cmd, timeout=15):
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return res.returncode, res.stdout.strip()
    except Exception as exc:
        return -1, str(exc)


def _read_os_release():
    try:
        with open("/etc/os-release", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}"


def _in_container():
    if os.path.exists("/.dockerenv"):
        return True
    try:
        with open("/proc/1/cgroup", "r", encoding="utf-8") as f:
            txt = f.read()
        return any(k in txt for k in ("docker", "containerd", "kubepods", "lxc"))
    except OSError:
        return False


def _python_env_kind():
    if sys.prefix != sys.base_prefix:
        return "venv"
    if os.environ.get("CONDA_PREFIX") or "conda" in sys.executable:
        return "conda"
    return "system"


def _parse_mx_smi():
    info = {
        "model_name": "N/A",
        "chip_name": "N/A",
        "manufacturer": "N/A",
        "memory_type": "N/A",
        "memory_capacity": "N/A",
        "kmd_version": "N/A",
        "maca_version": "N/A",
        "bios_version": "N/A",
        "memory_total_mib": "N/A",
        "attached_gpus": "N/A",
    }
    rc, out_hw = _run_cmd(["mx-smi", "--show-hwinfo"])
    if rc == 0:
        for key, pattern in [
            ("attached_gpus", r"Attached GPUs\s*:\s*(\S+)"),
            ("model_name", r"Model Name\s*:\s*(.+)"),
            ("chip_name", r"Chip Name\s*:\s*(.+)"),
            ("manufacturer", r"Manufacturer\s*:\s*(.+)"),
            ("memory_type", r"Memory Type\s*:\s*(.+)"),
            ("memory_capacity", r"Memory Capacity\s*:\s*(.+)"),
        ]:
            m = re.search(pattern, out_hw)
            if m:
                info[key] = m.group(1).strip()

    rc2, out_smi = _run_cmd(["mx-smi"])
    if rc2 == 0:
        for key, pattern in [
            ("kmd_version", r"Kernel Mode Driver Version:\s*(\S+)"),
            ("maca_version", r"MACA Version:\s*(\S+)"),
            ("bios_version", r"BIOS Version:\s*(\S+)"),
            ("memory_total_mib", r"\d+/(\d+)\s*MiB"),
        ]:
            m = re.search(pattern, out_smi)
            if m:
                info[key] = m.group(1).strip()
    return info


def _get_mxcc_info():
    mxcc_path = shutil.which("mxcc")
    if not mxcc_path:
        return "NOT FOUND"
    rc, out = _run_cmd([mxcc_path, "--version"])
    ver_line = out.splitlines()[0].strip() if (rc == 0 and out) else "unknown version"
    return f"{mxcc_path} ({ver_line})"


def _get_paddle_packages():
    core_pkg = "N/A"
    others = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name", "")
        if not name:
            continue
        low = name.lower()
        if low in ("paddlepaddle-metax", "paddlepaddle"):
            core_pkg = f"{name} {dist.version} (pip)"
        elif "paddle" in low:
            others.append(f"{name}=={dist.version}")
    return core_pkg, sorted(set(others))


def _safe_flag(name, default="unset"):
    if name in os.environ:
        return os.environ[name]
    try:
        return str(paddle.get_flags([name]).get(name, default))
    except Exception:
        return default


def _display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _kv(label, value, width=25, colored_value=None):
    pad = max(1, width - _display_width(label))
    prefix = f"  {label}{' ' * pad}: "
    plain = f"{prefix}{value}"
    colored = f"{prefix}{value if colored_value is None else colored_value}"
    return plain, colored


def _sub_fn(x, y, b):
    return paddle.nn.functional.relu(paddle.matmul(x, y) + b)


def main():
    parser = argparse.ArgumentParser(
        description="MetaX C500 Paddle-MetaX + CINN environment verification"
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="Colorize terminal output (default: auto)",
    )
    parser.add_argument(
        "--save",
        default="",
        help="Optional file path to save plain-text environment summary",
    )
    args = parser.parse_args()

    use_color = (
        args.color == "always"
        or (args.color == "auto" and sys.stdout.isatty())
    )

    def paint(txt, code):
        return f"\033[{code}m{txt}\033[0m" if use_color else str(txt)

    def fmt_bool(val):
        return paint(str(val), "32") if val else paint(str(val), "31")

    # Gather timestamps & host info
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    now_cst = now_utc.astimezone(datetime.timezone(datetime.timedelta(hours=8)))
    ts_str = (
        f"{now_cst.strftime('%Y-%m-%d %H:%M:%S')} CST+0800 "
        f"(UTC {now_utc.strftime('%H:%M:%S')})"
    )
    in_docker = _in_container()
    host_str = f"{socket.gethostname()} ({'Docker container' if in_docker else 'host'})"

    # [1] OS & Python
    os_name = _read_os_release() + (" (container)" if in_docker else "")
    kernel_str = f"{platform.release()} ({platform.machine()})"
    py_exe = f"{sys.executable} ({_python_env_kind()})"
    py_ver = f"{platform.python_version()} {platform.python_implementation()}"

    # [2] PaddlePaddle
    core_pkg, other_pkgs = _get_paddle_packages()
    paddle_ver = paddle.__version__
    paddle_commit = getattr(paddle.version, "commit", "unknown")
    cinn_ver = paddle.version.cinn() if hasattr(paddle.version, "cinn") else "N/A"
    cuda_ver = paddle.version.cuda() if hasattr(paddle.version, "cuda") else False
    cudnn_ver = paddle.version.cudnn() if hasattr(paddle.version, "cudnn") else False
    compiled_cinn = bool(paddle.is_compiled_with_cinn())
    compiled_cuda = bool(paddle.is_compiled_with_cuda())
    compiled_metax = bool(paddle.is_compiled_with_custom_device("metax_gpu"))

    paddle_dir = os.path.dirname(paddle.__file__)
    metax_libs = glob.glob(os.path.join(paddle_dir, "paddle_custom_device", "*metax*.so"))
    cinn_libs = glob.glob(os.path.join(paddle_dir, "libs", "libcinnapi.so*"))
    metax_lib_str = f"{metax_libs[0]} (present)" if metax_libs else "NOT FOUND"
    cinn_lib_str = f"{cinn_libs[0]} (present)" if cinn_libs else "NOT FOUND"

    # [3] CINN build & toolchain
    mxcc_str = _get_mxcc_info()
    flag_use_cinn = _safe_flag("FLAGS_use_cinn", "default")
    flag_prim_all = _safe_flag("FLAGS_prim_all", "default")
    flag_min_graph = _safe_flag("MIN_GRAPH_SIZE", "unset")

    # [4] MetaX C500 Runtime
    custom_devices = paddle.device.get_all_custom_device_type()
    assert "metax_gpu" in custom_devices, f"metax_gpu not found in {custom_devices}"
    paddle.set_device("metax_gpu:0")
    dev_count = paddle.device.device_count()
    active_dev = paddle.get_device()
    avail_devs = [f"metax_gpu:{i}" for i in range(dev_count)]
    smi = _parse_mx_smi()
    mem_str = (
        f"{smi['memory_total_mib']} MiB ({smi['memory_capacity']} {smi['memory_type']})"
        if smi["memory_total_mib"] != "N/A"
        else f"{smi['memory_capacity']} {smi['memory_type']}"
    )
    card_str = f"{smi['model_name']} ({smi['chip_name']})"
    if smi["manufacturer"] != "N/A":
        card_str += f", {smi['manufacturer']}"
    driver_str = (
        f"KMD {smi['kmd_version']} / MACA {smi['maca_version']} / BIOS {smi['bios_version']}"
    )

    # [5] CINN Compile Smoke Test (Matmul + Add + ReLU [512, 512] FP32)
    paddle.seed(123)
    x = paddle.randn([512, 512], dtype="float32")
    y = paddle.randn([512, 512], dtype="float32") * np.float32(1.0 / np.sqrt(512.0))
    b = paddle.randn([512], dtype="float32") + np.float32(1.0)

    dy_out = _sub_fn(x, y, b)
    cinn_fn = paddle.jit.to_static(_sub_fn, backend="CINN")
    cinn_out = cinn_fn(x, y, b)
    paddle.device.synchronize()

    dy_np = dy_out.numpy()
    cinn_np = cinn_out.numpy()
    max_diff = float(np.max(np.abs(dy_np - cinn_np)))
    checksum = float(np.sum(cinn_np, dtype=np.float64))
    is_finite = bool(np.isfinite(cinn_np).all())
    passed = is_finite and max_diff < 1e-4

    dy_sample = "[" + " ".join(f"{v: .7f}" for v in dy_np[0, :3]) + "]"
    cinn_sample = "[" + " ".join(f"{v: .7f}" for v in cinn_np[0, :3]) + "]"
    smoke_status = (
        "OK (bit-aligned)"
        if (passed and max_diff == 0.0)
        else ("OK (within 1e-4)" if passed else "FAIL")
    )

    sep = "=" * 74
    plain_lines = []
    color_lines = []

    def add(plain, colored=None):
        plain_lines.append(plain)
        color_lines.append(plain if colored is None else colored)

    def add_kv(label, value, colored_value=None):
        p_line, c_line = _kv(label, value, width=25, colored_value=colored_value)
        add(p_line, c_line)

    add(sep)
    add("  MetaX C500 软硬件与 CINN 编译环境自检 (Environment Verification)",
        paint("  MetaX C500 软硬件与 CINN 编译环境自检 (Environment Verification)", "1;37"))
    add(f"  执行时间 / Timestamp : {ts_str}")
    add(f"  主机环境 / Host      : {host_str}")
    add(sep)
    add("")

    add("[1] 容器与系统环境 / Container & OS", paint("[1] 容器与系统环境 / Container & OS", "36"))
    add_kv("operating system", os_name)
    add_kv("kernel", kernel_str)
    add_kv("python executable", py_exe)
    add_kv("python version", py_ver)
    add("")

    add("[2] 飞桨框架版本 / PaddlePaddle Version", paint("[2] 飞桨框架版本 / PaddlePaddle Version", "36"))
    add_kv("package", core_pkg)
    add_kv("paddle.__version__", paddle_ver)
    add_kv("commit", paddle_commit)
    add_kv("custom_device", "metax_gpu")
    add_kv("compiled_custom_device", f"{compiled_metax} (metax_gpu)", f"{fmt_bool(compiled_metax)} (metax_gpu)")
    add_kv("cinn_version", cinn_ver)
    add_kv("cuda (built with)", cuda_ver, fmt_bool(cuda_ver))
    add_kv("cudnn (built with)", cudnn_ver, fmt_bool(cudnn_ver))
    add_kv("paddle custom lib", metax_lib_str)
    add_kv("other paddle pkgs", ", ".join(other_pkgs) if other_pkgs else "none (clean venv)")
    add("")

    add("[3] CINN 编译环境 / CINN Build", paint("[3] CINN 编译环境 / CINN Build", "36"))
    add_kv("is_compiled_with_cinn()", compiled_cinn, fmt_bool(compiled_cinn))
    add_kv("is_compiled_with_cuda()", compiled_cuda, fmt_bool(compiled_cuda))
    add_kv("is_compiled_custom_dev", f"{compiled_metax} ('metax_gpu')", f"{fmt_bool(compiled_metax)} ('metax_gpu')")
    add_kv("libcinnapi.so", cinn_lib_str)
    add_kv("mxcc compiler", mxcc_str)
    add_kv("FLAGS_use_cinn", flag_use_cinn)
    add_kv("FLAGS_prim_all", flag_prim_all)
    add_kv("MIN_GRAPH_SIZE", flag_min_graph)
    add("")

    add("[4] GPU 运行环境 / MetaX C500 GPU Runtime", paint("[4] GPU 运行环境 / MetaX C500 GPU Runtime", "36"))
    add_kv("device_type", "metax_gpu")
    add_kv("device_count", dev_count)
    add_kv("device_name(0)", card_str)
    add_kv("device memory", mem_str)
    add_kv("driver / MACA / BIOS", driver_str)
    add_kv("get_device()", active_dev)
    add_kv("available_devices", avail_devs)
    add("")

    add("[5] CINN 编译链路实跑验证 / CINN Compile Smoke Test",
        paint("[5] CINN 编译链路实跑验证 / CINN Compile Smoke Test", "36"))
    add_kv("subgraph", "Matmul + Add + ReLU ([512, 512] FP32, metax_gpu:0)")
    add_kv("dygraph out[0][:3]", dy_sample)
    add_kv("CINN    out[0][:3]", cinn_sample)
    add_kv("result shape", list(cinn_out.shape))
    add_kv("checksum (sum)", f"{checksum:.6f} ({'finite' if is_finite else 'NON-FINITE'})")
    add_kv("max |diff|", f"{max_diff:.3e}")
    add_kv("CINN 编译与执行", smoke_status, paint(smoke_status, "32" if passed else "31"))
    add("")

    add(sep)
    concl = (
        "结论: 飞桨框架 正常 / CINN 编译环境 正常 / MetaX C500 运行环境 正常 / CINN 实跑 正常 (PASS)"
        if passed
        else "结论: 自检未通过 (FAIL)"
    )
    add(concl, paint(concl, "1;32" if passed else "1;31"))
    add(sep)

    print("\n".join(color_lines))

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            f.write("\n".join(plain_lines) + "\n")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
