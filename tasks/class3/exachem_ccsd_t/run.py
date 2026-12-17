#!/usr/bin/env python3
"""
Run harness for ExaChem CCSD(T) benchmark task.

Builds reference and solution kernels, verifies EVERY per-block energy entry
d_energies[0 .. 2*numBlks-1] and total Energy_T / Energy_T5 across ALL test
cases, and reports both total and geometric-mean performance.
"""
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(TASK_DIR, "src")

# Tolerance for total energy comparison (FP64, relative)
ENERGY_REL_TOL = 1e-6
PLACEHOLDER_MARKERS = {
    "solution.cu": "CUDA_HERCULES_PLACEHOLDER_SOLUTION",
    "ccsd_t_g2s_device_functions.cu": "CUDA_HERCULES_PLACEHOLDER_G2S",
    "tensor_core_helper.cuh": "CUDA_HERCULES_PLACEHOLDER_TENSOR_CORE_HELPER",
}
PRIVATE_REF_SOURCES = [
    "ccsd_t_all_fused_gpu.cu",
    "ccsd_t_g2s_device_functions.cu",
    "tensor_core_helper.cuh",
]


def run_cmd(cmd, cwd=None, timeout=300):
    """Run a command and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Timeout"


def build(target):
    """Build a target (ref or test). Returns True on success."""
    print(f"Building {target}...", flush=True)
    rc, stdout, stderr = run_cmd(["make", target], cwd=SRC_DIR, timeout=180)
    if rc != 0:
        print(f"Build failed for {target}:")
        print(stderr)
        print(stdout)
        return False
    return True


def run_benchmark(binary_name, extra_args=()):
    """Run a benchmark binary. Returns (success, stdout)."""
    binary = os.path.join(TASK_DIR, binary_name)
    if not os.path.exists(binary):
        print(f"Binary not found: {binary}")
        return False, ""

    print(f"Running {binary_name}...", flush=True)
    rc, stdout, stderr = run_cmd([binary, *extra_args], cwd=TASK_DIR, timeout=300)
    print(stdout)
    if stderr:
        print(stderr, file=sys.stderr)
    return rc == 0, stdout


def parse_indexed_energies(stdout, label):
    """Parse all indexed energy values `label[idx]: val` from stdout."""
    pattern = rf"{re.escape(label)}\[(\d+)\]:\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)"
    out = {}
    for m in re.finditer(pattern, stdout):
        out[int(m.group(1))] = float(m.group(2))
    return out


def parse_case_times(stdout):
    """Parse per-case `CASE_TIME <name>: <ms> ms` timings."""
    out = {}
    for m in re.finditer(r"CASE_TIME\s+(\S+):\s+([\d.]+)\s*ms", stdout):
        out[m.group(1)] = float(m.group(2))
    return out


def parse_kernel_time(stdout):
    """Parse total kernel time from stdout."""
    match = re.search(r"Kernel time:\s+([\d.]+)\s*ms", stdout)
    if match:
        return float(match.group(1))
    return None


def compare_all_energies(ref_t, ref_t5, sol_t, sol_t5):
    """Compare reference and solution energies across EVERY test case."""
    if not ref_t or not ref_t5:
        print("FAIL: Could not parse reference energies")
        return False
    if set(ref_t.keys()) != set(sol_t.keys()) or set(ref_t5.keys()) != set(sol_t5.keys()):
        print(f"FAIL: Case count mismatch (ref={sorted(ref_t.keys())}, sol={sorted(sol_t.keys())})")
        return False

    for idx in sorted(ref_t.keys()):
        for name, ref, sol in [
            (f"Energy_T[{idx}]", ref_t[idx], sol_t[idx]),
            (f"Energy_T5[{idx}]", ref_t5[idx], sol_t5[idx]),
        ]:
            if not (math.isfinite(ref) and math.isfinite(sol)):
                print(f"FAIL: Non-finite {name}: ref={ref}, sol={sol}")
                return False
            if ref == 0.0:
                if sol != 0.0:
                    print(f"FAIL: {name}: ref=0 but sol={sol:.15e}")
                    return False
                continue
            rel_err = abs(sol - ref) / abs(ref)
            print(f"{name}: ref={ref:.15e}, sol={sol:.15e}, rel_err={rel_err:.2e}")
            if rel_err > ENERGY_REL_TOL:
                print(f"FAIL: {name} relative error {rel_err:.2e} > tolerance {ENERGY_REL_TOL:.2e}")
                return False

    return True


REQUIRED_EXABIN_FILES = (
    "H2O_aug_cc_pvdz.exabin",
    "CH3OH_cc_pvdz.exabin",
    "PubChem_Caffeine_6_31g.exabin",
    "C6H6_6_31g.exabin",
    "PubChem_Ibuprofen_6_31g.exabin",
    "HCONH2_cc_pvdz.exabin",
    "PubChem_Aspirin_6_31g.exabin",
)


def ensure_exabin_datasets():
    """Prepare PySCF .exabin molecular datasets if missing and preparation is available."""
    cand_dirs = []
    if os.environ.get("HERCULES_DATA_DIR"):
        cand_dirs.append(os.path.join(os.environ["HERCULES_DATA_DIR"], "exachem"))
    cand_dirs.append(os.path.join(TASK_DIR, "data"))

    for d in cand_dirs:
        if all(os.path.isfile(os.path.join(d, f)) for f in REQUIRED_EXABIN_FILES):
            return

    if os.environ.get("KH_OFFLINE_FALLBACK") == "1":
        return

    prep_py = os.path.join(TASK_DIR, "prepare_data.py")
    if os.path.isfile(prep_py):
        print("Preparing ExaChem PySCF molecular & PubChem datasets...", flush=True)
        rc, stdout, stderr = run_cmd([sys.executable, prep_py], cwd=TASK_DIR, timeout=600)
        if rc != 0:
            print("Warning: prepare_data.py did not complete; harness will use offline fallback for missing files.", file=sys.stderr)
            if stderr:
                print(stderr[-1000:], file=sys.stderr)


def main():
    isolate_ref_sources = os.environ.get("KH_EXACHEM_STRIP_REF_AFTER_BUILD") == "1"
    ensure_exabin_datasets()

    run_cmd(["make", "clean"], cwd=SRC_DIR)

    if not build("ref"):
        print("FAILED: Reference build failed")
        return 1

    if isolate_ref_sources:
        # Remove reference .cu/.cuh files from the isolated copy before building
        # the candidate so solution.cu cannot #include them from src/.
        for fname in PRIVATE_REF_SOURCES:
            p = os.path.join(SRC_DIR, fname)
            if os.path.isfile(p):
                os.remove(p)

    missing_files = []
    for relpath, marker in PLACEHOLDER_MARKERS.items():
        path = os.path.join(TASK_DIR, relpath)
        try:
            with open(path) as f:
                text = f.read()
        except OSError:
            text = ""
        if marker in text:
            missing_files.append(relpath)

    if missing_files:
        print("FAILED: Candidate implementation is incomplete")
        print("Replace these placeholder files before running run.py:")
        for relpath in missing_files:
            print(f"  - tasks/class3/exachem_ccsd_t/{relpath}")
        return 1

    if not build("test"):
        print("FAILED: Solution build failed")
        return 1

    ref_dump_dir = tempfile.mkdtemp(prefix="kh_exachem_ref_blocks_")
    try:
        ref_ok, ref_stdout = run_benchmark("ref_benchmark", ["--save-ref", ref_dump_dir])
        if not ref_ok:
            print("FAILED: Reference run failed")
            return 1

        sol_ok, sol_stdout = run_benchmark("sol_benchmark", ["--check-ref", ref_dump_dir])
        if not sol_ok:
            print("FAILED: Solution run or per-block verification failed")
            return 1
    finally:
        shutil.rmtree(ref_dump_dir, ignore_errors=True)

    ref_t = parse_indexed_energies(ref_stdout, "Energy_T")
    ref_t5 = parse_indexed_energies(ref_stdout, "Energy_T5")
    ref_time = parse_kernel_time(ref_stdout)
    ref_cases = parse_case_times(ref_stdout)

    sol_t = parse_indexed_energies(sol_stdout, "Energy_T")
    sol_t5 = parse_indexed_energies(sol_stdout, "Energy_T5")
    sol_time = parse_kernel_time(sol_stdout)
    sol_cases = parse_case_times(sol_stdout)

    if not compare_all_energies(ref_t, ref_t5, sol_t, sol_t5):
        print("FAILED: Energy mismatch")
        return 1

    per_case_speedups = []
    for name, r_ms in ref_cases.items():
        s_ms = sol_cases.get(name, -1.0)
        if r_ms > 0 and s_ms > 0:
            sp = r_ms / s_ms
            per_case_speedups.append(sp)
            print(f"Case {name}: ref={r_ms:.4f} ms, sol={s_ms:.4f} ms, speedup={sp:.4f}x")

    if ref_time is not None and sol_time is not None:
        total_speedup = ref_time / sol_time if sol_time > 0 else 0.0
        geomean_speedup = (
            math.exp(sum(math.log(s) for s in per_case_speedups) / len(per_case_speedups))
            if len(per_case_speedups) == len(ref_cases) and per_case_speedups
            else total_speedup
        )
        print(f"\nRef time: {ref_time:.3f} ms")
        print(f"Kernel time: {sol_time:.3f} ms")
        print(f"Total speedup: {total_speedup:.4f} x")
        print(f"Speedup: {geomean_speedup:.4f} x")
    elif sol_time is not None:
        print(f"\nKernel time: {sol_time:.3f} ms")

    print("Passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
