#!/usr/bin/env python3
"""
Groth16 ZK Prover Benchmark -- CUDA-Hercules Class 4

Compiles candidate `solution.cu` into `libgroth16_solution.so` (implementing
`groth16_api.h`), checks static/symbol anti-cheat rules, and verifies exact
BN254 quotient polynomial H(x) + blinded Groth16 proof (pi_A, pi_B, pi_C)
bit-for-bit against the Icicle cryptographic reference across authentic PSE
Ethereum Foundation Semaphore v4 `.zkey` R1CS/SRS circuits (`2^13`, `2^14`)
and expanded `2^19..2^21` (2.10M-constraint) circuits.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(TASK_DIR, "src")
SOLUTION_CU = os.path.join(TASK_DIR, "solution.cu")

REPO_ROOT = os.environ.get("CUDA_HERCULES_ROOT") or os.path.abspath(
    os.path.join(TASK_DIR, "..", "..", "..")
)
ICICLE_SRC = os.path.join(REPO_ROOT, "reference_sources", "icicle")
ICICLE_LIB = os.path.join(ICICLE_SRC, "build")
CUDA_BACKEND = os.path.join(REPO_ROOT, "tasks", "class3", "icicle_zk", "cuda_backend")
CUDA_DEVICE = os.environ.get("CUDA_VISIBLE_DEVICES", "")

FORBIDDEN_PATTERNS = [
    (r"#include\s*[<\"].*icicle/(?:ntt|msm|vec_ops|runtime)", "including Icicle NTT/MSM/runtime headers is forbidden"),
    (r"\bicicle::(?:ntt|msm|vector_mul|vector_add|vector_sub)\b", "calling Icicle NTT/MSM/vec_ops APIs is forbidden"),
    (r"\bntt_init_domain\b", "calling Icicle ntt_init_domain is forbidden"),
    (r"\bicicle_load_backend\b", "loading Icicle backends is forbidden"),
    (r"\bdlopen\s*\(", "dlopen is forbidden"),
    (r"\bdlsym\s*\(", "dlsym is forbidden"),
]

FORBIDDEN_UNDEFINED_SYMBOL_RE = re.compile(
    r"(?:icicle.*(?:ntt|msm|vector_mul|vector_sub|load_backend|set_device))|(?:bn254_(?:ntt|msm))",
    re.IGNORECASE,
)


def _detect_cuda_arch_flags() -> list[str]:
    gencode = os.environ.get("CUDA_GENCODE", "").strip()
    if gencode:
        return shlex.split(gencode)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip() if out else ""
        if re.match(r"^\d+\.\d+$", first):
            arch = first.replace(".", "")
            if arch in {"90", "100", "103", "120", "121"}:
                return [f"-gencode=arch=compute_{arch}a,code=sm_{arch}a"]
            return [f"-gencode=arch=compute_{arch},code=sm_{arch}"]
    except Exception:
        pass
    return []


def _backend_available(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    for _, _, files in os.walk(path):
        if any(name.endswith(".so") for name in files):
            return True
    return False


def build_icicle() -> None:
    if os.path.isfile(os.path.join(ICICLE_LIB, "libicicle_curve_bn254.so")):
        return
    print("Building Icicle...", flush=True)
    os.makedirs(ICICLE_LIB, exist_ok=True)
    subprocess.check_call(
        [
            "cmake",
            "..",
            "-DCPU_BACKEND=ON",
            "-DCURVE=bn254",
            "-DMSM=ON",
            "-DNTT=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTS=OFF",
        ],
        cwd=ICICLE_LIB,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.check_call(
        ["make", f"-j{os.cpu_count()}"],
        cwd=ICICLE_LIB,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def build_bench(build_dir: str) -> str:
    exe = os.path.join(build_dir, "groth16_bench")
    src_mtime = max(
        os.path.getmtime(os.path.join(SRC_DIR, "groth16_bench.cpp")),
        os.path.getmtime(os.path.join(SRC_DIR, "CMakeLists.txt")),
        os.path.getmtime(os.path.join(TASK_DIR, "groth16_api.h")),
    )
    if os.path.isfile(exe) and os.path.getmtime(exe) >= src_mtime:
        return exe
    print("Building groth16_bench...", flush=True)
    os.makedirs(build_dir, exist_ok=True)
    subprocess.check_call(
        ["cmake", SRC_DIR, f"-DICICLE_SRC_DIR={ICICLE_SRC}"],
        cwd=build_dir,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    subprocess.check_call(
        ["make", f"-j{os.cpu_count()}"],
        cwd=build_dir,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return exe


def _write_icicle_cuda_support_headers(support_dir: str) -> None:
    gpu_utils_dir = os.path.join(support_dir, "gpu-utils")
    os.makedirs(gpu_utils_dir, exist_ok=True)
    sharedmem_path = os.path.join(gpu_utils_dir, "sharedmem.h")
    if not os.path.isfile(sharedmem_path):
        with open(sharedmem_path, "w") as f:
            f.write("#pragma once\n\ntemplate <typename T>\nstruct SharedMemory;\n")
    cuda_math_path = os.path.join(support_dir, "cuda_math.h")
    if not os.path.isfile(cuda_math_path):
        with open(cuda_math_path, "w") as f:
            f.write('#pragma once\n#include "icicle/math/host_math.h"\nnamespace cuda_math = host_math;\n')


def check_and_build_solution(sol_cu: str, out_so: str, support_dir: str) -> tuple[bool, str]:
    if not os.path.isfile(sol_cu):
        return False, f"solution.cu not found: {sol_cu}"
    with open(sol_cu, "r", errors="ignore") as f:
        code = f.read()
    stripped = re.sub(r"//.*?$", "", code, flags=re.MULTILINE)
    stripped = re.sub(r"/\*.*?\*/", "", stripped, flags=re.DOTALL)
    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, stripped, flags=re.IGNORECASE):
            return False, f"Anti-cheat violation ({reason}): matched '{pattern}'"
    if "__global__" not in stripped or "<<<" not in stripped:
        return False, "Anti-cheat violation: solution.cu must define and launch __global__ CUDA kernels"

    _write_icicle_cuda_support_headers(support_dir)
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = os.path.join(cuda_home, "bin", "nvcc")
    cmd = [
        nvcc,
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-std=c++17",
        "-O3",
        "-use_fast_math",
        *_detect_cuda_arch_flags(),
        f"-I{support_dir}",
        f"-I{TASK_DIR}",
        f"-I{ICICLE_SRC}/include",
        f"-I{cuda_home}/include",
        f"-I{cuda_home}/targets/x86_64-linux/include",
        sol_cu,
        f"-L{ICICLE_LIB}",
        "-licicle_device",
        "-licicle_field_bn254",
        "-licicle_curve_bn254",
        "-lcudart",
        "-lcuda",
        "-Xlinker",
        f"-rpath={ICICLE_LIB}",
        "-o",
        out_so,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        return False, f"nvcc compilation failed:\n{(proc.stderr or proc.stdout)[-4000:]}"

    try:
        nm_proc = subprocess.run(["nm", "-u", "-C", out_so], capture_output=True, text=True, timeout=15)
        if nm_proc.returncode == 0:
            for line in nm_proc.stdout.splitlines():
                sym = line.strip()
                if "kh_groth16_" in sym:
                    continue
                if FORBIDDEN_UNDEFINED_SYMBOL_RE.search(sym):
                    return False, f"Anti-cheat violation: solution links forbidden Icicle symbol: {sym}"
    except FileNotFoundError:
        pass
    return True, ""


def ensure_zkey_data() -> None:
    data_root = os.environ.get("HERCULES_DATA_DIR") or os.path.join(REPO_ROOT, "data")
    sem20 = os.path.join(data_root, "zk", "semaphore_20_zkey.zkey")
    sem32 = os.path.join(data_root, "zk", "semaphore_32_zkey.zkey")
    if (
        os.path.isfile(sem20)
        and os.path.getsize(sem20) > 100_000
        and os.path.isfile(sem32)
        and os.path.getsize(sem32) > 100_000
    ):
        return
    if os.environ.get("KH_OFFLINE_FALLBACK") == "1":
        return
    prep_script = os.path.join(REPO_ROOT, "scripts", "prepare_zk_data.py")
    if os.path.isfile(prep_script):
        try:
            subprocess.check_call([sys.executable, prep_script])
        except Exception as exc:
            print(
                f"Warning: prepare_zk_data.py failed ({exc}); harness will use deterministic SRS fallback.",
                file=sys.stderr,
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Groth16 Prover Class 4 benchmark")
    parser.add_argument("--solution", default=SOLUTION_CU, help="Path to candidate solution.cu")
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Run only the Icicle cryptographic reference without evaluating solution.cu",
    )
    parser.add_argument("--max-log-n", type=int, default=21, help="Max circuit log2(constraints)")
    args = parser.parse_args()

    ensure_zkey_data()
    build_icicle()

    work_tmp = tempfile.mkdtemp(prefix="kh_groth16_run_")
    try:
        default_build_dir = os.path.join(SRC_DIR, "build")
        build_dir = os.path.join(work_tmp, "bench_build")
        try:
            os.makedirs(default_build_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=default_build_dir):
                build_dir = default_build_dir
        except OSError:
            pass
        exe = build_bench(build_dir)

        custom_so = None
        if not args.reference_only:
            custom_so = os.path.join(work_tmp, "libgroth16_solution.so")
            ok, err = check_and_build_solution(os.path.abspath(args.solution), custom_so, work_tmp)
            if not ok:
                print(err)
                print("\n=== Summary ===\nFAILED\nKernel time: -1.0000 ms")
                return 1

        use_cuda_ref = _backend_available(CUDA_BACKEND)
        ref_device = "CUDA" if use_cuda_ref else "CPU"
        cmd = [exe, "--device", ref_device, "--max-log-n", str(args.max_log_n)]
        if use_cuda_ref:
            cmd += ["--backend", CUDA_BACKEND]
        if custom_so:
            cmd += ["--custom-so", custom_so]

        env = os.environ.copy()
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{ICICLE_LIB}:{existing_ld}" if existing_ld else ICICLE_LIB
        if use_cuda_ref:
            env["ICICLE_BACKEND_INSTALL_DIR"] = CUDA_BACKEND
        if CUDA_DEVICE:
            env["CUDA_VISIBLE_DEVICES"] = CUDA_DEVICE

        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        output = result.stdout + result.stderr
        for line in output.splitlines():
            if not line.startswith("[DEBUG]"):
                print(line)
        return 0 if (result.returncode == 0 and "Passed" in output) else 1
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
