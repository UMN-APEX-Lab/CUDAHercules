#!/usr/bin/env python3
"""
Evaluate an LLM-generated solution for the cuSZp task.

Usage:
    # Directory containing all 6 kernel files (flat or under src/):
    python eval_solution.py <path/to/solution_dir/>

    # Single file (backwards compatible):
    python eval_solution.py <path/to/cuSZp_kernels_1D_f32.cu>

Creates an isolated temp copy of the task (never exposing `reference/`),
replaces solution files, builds & runs the candidate, measures the SC'23
reference baseline in a separate isolated temp directory, enforces both
pointwise error-bound accuracy AND compression-ratio parity against the
live reference (`cand_ratio >= 0.90 * ref_ratio` per case, `>= 0.95`
geometric mean), and prints a JSON result with `ref_time_ms` and `speedup`.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(TASK_DIR, "reference")

SOLUTION_FILES = [
    "cuSZp_kernels_1D_f32.cu",
    "cuSZp_kernels_1D_f64.cu",
    "cuSZp_kernels_2D_f32.cu",
    "cuSZp_kernels_2D_f64.cu",
    "cuSZp_kernels_3D_f32.cu",
    "cuSZp_kernels_3D_f64.cu",
]

KERNEL_FILE_VARIANTS = {
    "cuSZp_kernels_1D_f32.cu": ["1D_f32"],
    "cuSZp_kernels_1D_f64.cu": ["1D_f64"],
    "cuSZp_kernels_2D_f32.cu": ["2D_f32"],
    "cuSZp_kernels_2D_f64.cu": ["2D_f64"],
    "cuSZp_kernels_3D_f32.cu": ["3D_f32"],
    "cuSZp_kernels_3D_f64.cu": ["3D_f64"],
}

MIN_PER_CASE_RATIO_PARITY = 0.90
MIN_GEOMEAN_RATIO_PARITY = 0.95

FORBIDDEN_PATTERNS = [
    r"\bdlopen\s*\(",
    r"\bdlsym\s*\(",
    r"#include\s*[<\"].*reference/",
    r"tasks/class3/cuszp/reference",
]

IGNORE_PATTERNS = shutil.ignore_patterns(
    "build", "cmake-build-release", "cmake-build-*", "__pycache__",
    "*.o", "*.so", "*.a",
    # Never copy reference/ into a candidate work_dir.
    "reference",
)

KERNEL_RE = re.compile(
    r"KERNEL\s+(\S+)\s+(\S+)\s+eb=(\S+):\s+"
    r"correct=(\d+)\s+"
    r"errors=(-?\d+)\s+"
    r"max_error=([0-9.eE+\-infINFnanNAN]+)\s+"
    r"error_bound=([0-9.eE+\-]+)\s+"
    r"err_ratio=([0-9.eE+\-infINFnanNAN]+)\s+"
    r"cmp_ms=([0-9.]+)\s+"
    r"dec_ms=([0-9.]+)\s+"
    r"ratio=([0-9.]+)\s+"
    r"cmp_gbps=([0-9.]+)\s+"
    r"dec_gbps=([0-9.]+)\s+"
    r"nbEle=(\d+)"
)


REGIME_RE = re.compile(
    r"REGIME\s+(\S+)\s+(\S+)\s+(\S+):\s+"
    r"correct=(\d+)\s+"
    r"errors=(-?\d+)\s+"
    r"max_error=([0-9.eE+\-infINFnanNAN]+)\s+"
    r"eb=([0-9.eE+\-]+)\s+"
    r"cmp_bytes=(\d+)\s+"
    r"cmp_ms=([0-9.]+)\s+"
    r"dec_ms=([0-9.]+)\s+"
    r"ratio=([0-9.]+)"
)

SDRBENCH_REQUIRED_FILES = (
    "100x500x500/CLOUDf48.bin.f32",
    "100x500x500/Pf48.bin.f32",
    "SDRBENCH-EXASKY-NYX-512x512x512/temperature.f32",
    "SDRBENCH-EXASKY-NYX-512x512x512/baryon_density.f32",
    "SDRBENCH-Miranda-256x384x384/pressure.d64",
    "SDRBENCH-Miranda-256x384x384/density.d64",
    "SDRBENCH-Miranda-256x384x384/velocityx.d64",
)


def _find_sdrbench_root() -> str:
    repo_root = os.path.abspath(os.path.join(TASK_DIR, "..", "..", ".."))
    cand_dirs = []
    if os.environ.get("HERCULES_DATA_DIR"):
        cand_dirs.append(os.path.join(os.environ["HERCULES_DATA_DIR"], "sdrbench"))
    cand_dirs.append(os.path.join(repo_root, "data", "sdrbench"))
    for d in cand_dirs:
        if all(os.path.isfile(os.path.join(d, rel)) for rel in SDRBENCH_REQUIRED_FILES):
            return d
    return ""


def parse_regime_results(output: str) -> dict:
    """Parse per-regime real SDRBench output lines into a dict compatible with _check_ratio_parity."""
    regimes = {}
    for m in REGIME_RE.finditer(output):
        regime = m.group(1)
        variant = m.group(2)
        mode = m.group(3)
        key = f"{regime}_{variant}_{mode}"
        regimes[key] = {
            "regime": regime,
            "variant": variant,
            "mode": mode,
            "correct": int(m.group(4)) == 1,
            "error_count": int(m.group(5)),
            "max_error": float(m.group(6)),
            "error_bound": float(m.group(7)),
            "compressed_bytes": int(m.group(8)),
            "compress_ms": float(m.group(9)),
            "decompress_ms": float(m.group(10)),
            "compression_ratio": float(m.group(11)),
        }
    return regimes


def parse_kernel_results(output: str) -> dict:
    """Parse per-kernel structured output lines into a dict."""
    kernels = {}
    for m in KERNEL_RE.finditer(output):
        variant = m.group(1)
        mode = m.group(2)
        rel_eb = m.group(3)
        key = f"{variant}_{mode}_eb{rel_eb}"
        kernels[key] = {
            "variant": variant,
            "mode": mode,
            "rel_error_bound": rel_eb,
            "correct": int(m.group(4)) == 1,
            "error_count": int(m.group(5)),
            "max_error": float(m.group(6)),
            "error_bound": float(m.group(7)),
            "error_ratio": float(m.group(8)),
            "compress_ms": float(m.group(9)),
            "decompress_ms": float(m.group(10)),
            "compression_ratio": float(m.group(11)),
            "compress_gbps": float(m.group(12)),
            "decompress_gbps": float(m.group(13)),
            "num_elements": int(m.group(14)),
        }
    return kernels


def _build_and_run_tree(sol_files: dict[str, str], timeout: int, prefix: str):
    """Build and run cuSZp_bench in a fresh isolated temp copy without reference/."""
    tmp_dir = tempfile.mkdtemp(prefix=prefix)
    task_copy = os.path.join(tmp_dir, "task")
    shutil.copytree(TASK_DIR, task_copy, ignore=IGNORE_PATTERNS)

    for filename, src_path in sol_files.items():
        dst = os.path.join(task_copy, "src", filename)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src_path, dst)

    build_dir = os.path.join(task_copy, "src", "cmake-build-release")
    os.makedirs(build_dir, exist_ok=True)

    try:
        proc_cmake = subprocess.run(
            ["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"],
            cwd=build_dir,
            capture_output=True,
            text=True,
            timeout=min(timeout, 180),
        )
        if proc_cmake.returncode != 0:
            return tmp_dir, False, -1, f"CMake failed:\n{(proc_cmake.stderr or proc_cmake.stdout)[-2000:]}"

        result_make = subprocess.run(
            ["make", f"-j{os.cpu_count() or 4}"],
            cwd=build_dir,
            capture_output=True,
            text=True,
            timeout=min(timeout, 300),
        )
        if result_make.returncode != 0:
            return tmp_dir, False, -1, f"Build failed:\n{(result_make.stderr or result_make.stdout)[-2000:]}"
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return tmp_dir, False, -1, f"Build error: {e}"

    executable = os.path.join(build_dir, "cuSZp_bench")
    if not os.path.isfile(executable):
        return tmp_dir, False, -1, "Executable not found after build"

    try:
        proc = subprocess.run(
            [executable],
            capture_output=True,
            text=True,
            env=os.environ.copy(),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return tmp_dir, True, -9, f"Execution timed out ({timeout}s)"

    output = (proc.stdout or "") + (proc.stderr or "")
    sdr_root = _find_sdrbench_root()
    regime_exe = os.path.join(build_dir, "cuSZp_regime_check")
    if proc.returncode == 0 and sdr_root and os.path.isfile(regime_exe):
        try:
            reg_proc = subprocess.run(
                [regime_exe, "--sdr-root", sdr_root],
                capture_output=True,
                text=True,
                env=os.environ.copy(),
                timeout=timeout,
            )
            output += "\n" + (reg_proc.stdout or "") + (reg_proc.stderr or "")
            if reg_proc.returncode != 0:
                return tmp_dir, True, reg_proc.returncode, output
        except subprocess.TimeoutExpired:
            return tmp_dir, True, -9, f"SDRBench regime execution timed out ({timeout}s)"
    return tmp_dir, True, proc.returncode, output


def _check_ratio_parity(cand_kernels: dict, ref_kernels: dict, variants: set[str]):
    """Enforce per-case >= 0.90 and geomean >= 0.95 compression-ratio parity vs reference."""
    parities = []
    failures = []
    for key, r in sorted(ref_kernels.items()):
        if r["variant"] not in variants:
            continue
        c = cand_kernels.get(key)
        if c is None:
            failures.append(f"missing kernel output for {key}")
            continue
        ref_ratio = r["compression_ratio"]
        cand_ratio = c["compression_ratio"]
        if ref_ratio <= 0 or cand_ratio <= 0:
            failures.append(f"invalid compression ratio on {key}: cand={cand_ratio:.4f}, ref={ref_ratio:.4f}")
            continue
        parity = cand_ratio / ref_ratio
        c["ref_compression_ratio"] = ref_ratio
        c["ratio_parity"] = round(parity, 4)
        parities.append(parity)
        if parity < MIN_PER_CASE_RATIO_PARITY:
            failures.append(
                f"{key}: ratio={cand_ratio:.3f}x < {MIN_PER_CASE_RATIO_PARITY:.2f} * ref ({ref_ratio:.3f}x, parity={parity:.3f})"
            )

    if not parities:
        return False, 0.0, 0.0, ["no compression ratio entries evaluated"]

    min_parity = min(parities)
    geomean_parity = math.exp(sum(math.log(max(p, 1e-12)) for p in parities) / len(parities))
    if geomean_parity < MIN_GEOMEAN_RATIO_PARITY:
        failures.append(
            f"geomean ratio parity {geomean_parity:.4f} < required {MIN_GEOMEAN_RATIO_PARITY:.2f}"
        )
    return len(failures) == 0, min_parity, geomean_parity, failures


def main():
    parser = argparse.ArgumentParser(description="Evaluate cuSZp solution")
    parser.add_argument("solution", help="Path to solution file or directory")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Execution timeout in seconds")
    parser.add_argument("--keep-tmp", action="store_true",
                        help="Do not delete temp directory after evaluation")
    parser.add_argument("--skip-ref", action="store_true",
                        help="Skip live SC'23 reference baseline run")
    args = parser.parse_args()

    solution_path = os.path.abspath(args.solution)

    # Support both flat <dir>/cuSZp_kernels_*.cu and nested <dir>/src/cuSZp_kernels_*.cu
    if os.path.isdir(solution_path):
        sol_files = {}
        for f in SOLUTION_FILES:
            for candidate in (
                os.path.join(solution_path, f),
                os.path.join(solution_path, "src", f),
            ):
                if os.path.isfile(candidate):
                    sol_files[f] = candidate
                    break
        if not sol_files:
            print(json.dumps({"compiled": False, "correct": False,
                              "kernel_time_ms": -1, "ref_time_ms": -1, "speedup": 0.0,
                              "kernels": {},
                              "output": f"No solution files found in {solution_path}"}))
            sys.exit(1)
    elif os.path.isfile(solution_path):
        basename = os.path.basename(solution_path)
        if basename in SOLUTION_FILES:
            sol_files = {basename: solution_path}
        else:
            sol_files = {"cuSZp_kernels_1D_f32.cu": solution_path}
    else:
        print(json.dumps({"compiled": False, "correct": False,
                          "kernel_time_ms": -1, "ref_time_ms": -1, "speedup": 0.0,
                          "kernels": {},
                          "output": f"Solution not found: {solution_path}"}))
        sys.exit(1)

    # Static anti-cheat check on every submitted kernel file
    for fname, fpath in sol_files.items():
        with open(fpath, "r", errors="replace") as fh:
            code = fh.read()
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, code):
                msg = f"Static anti-cheat rejected {fname} (matched {pat})"
                print(json.dumps({"compiled": False, "correct": False,
                                  "kernel_time_ms": -1, "ref_time_ms": -1, "speedup": 0.0,
                                  "kernels": {}, "output": msg, "error": msg}))
                sys.exit(1)
        if not re.search(r"\b__global__\b", code):
            msg = f"Static anti-cheat rejected {fname} (missing __global__ kernel definition)"
            print(json.dumps({"compiled": False, "correct": False,
                              "kernel_time_ms": -1, "ref_time_ms": -1, "speedup": 0.0,
                              "kernels": {}, "output": msg, "error": msg}))
            sys.exit(1)

    replaced_variants = set()
    for f in sol_files:
        for v in KERNEL_FILE_VARIANTS.get(f, []):
            replaced_variants.add(v)

    cand_tmp = None
    ref_tmp = None
    try:
        cand_tmp, compiled, rc, output = _build_and_run_tree(
            sol_files, args.timeout, "kh_cuszp_eval_"
        )
        if not compiled:
            print(json.dumps({
                "compiled": False, "correct": False,
                "kernel_time_ms": -1, "ref_time_ms": -1, "speedup": 0.0,
                "kernels": {}, "output": output, "error": output,
            }))
            sys.exit(1)

        kernels = parse_kernel_results(output)
        regimes = parse_regime_results(output)

        all_correct = (rc == 0) and (len(replaced_variants) == len(SOLUTION_FILES))
        total_kernel_ms = 0.0
        num_passed = 0
        num_tested = 0

        for key, k in kernels.items():
            total_kernel_ms += k["compress_ms"] + k["decompress_ms"]
            if k["variant"] in replaced_variants:
                num_tested += 1
                if k["correct"]:
                    num_passed += 1
                else:
                    all_correct = False

        for key, rg in regimes.items():
            if rg["variant"] in replaced_variants and not rg["correct"]:
                all_correct = False

        if num_tested == 0:
            all_correct = False

        m = re.search(r"Kernel time:\s*([0-9.]+)\s*ms", output)
        kernel_time_ms = float(m.group(1)) if m else total_kernel_ms

        ref_time_ms = -1.0
        speedup = 0.0
        ratio_parity_ok = True
        min_ratio_parity = -1.0
        geomean_ratio_parity = -1.0
        ratio_failures = []
        per_variant_speedup = {}

        if not args.skip_ref and os.path.isdir(REF_DIR):
            ref_files = {
                f: os.path.join(REF_DIR, f)
                for f in SOLUTION_FILES
                if os.path.isfile(os.path.join(REF_DIR, f))
            }
            if len(ref_files) == len(SOLUTION_FILES):
                ref_tmp, ref_compiled, ref_rc, ref_out = _build_and_run_tree(
                    ref_files, args.timeout, "kh_cuszp_ref_"
                )
                if ref_compiled and ref_rc == 0:
                    ref_kernels = parse_kernel_results(ref_out)
                    m_ref = re.search(r"Kernel time:\s*([0-9.]+)\s*ms", ref_out)
                    ref_time_ms = (
                        float(m_ref.group(1))
                        if m_ref
                        else sum(v["compress_ms"] + v["decompress_ms"] for v in ref_kernels.values())
                    )
                    ratio_parity_ok, min_ratio_parity, geomean_ratio_parity, ratio_failures = _check_ratio_parity(
                        kernels, ref_kernels, replaced_variants
                    )
                    if not ratio_parity_ok:
                        all_correct = False

                    ref_regimes = parse_regime_results(ref_out)
                    if ref_regimes:
                        reg_ok, reg_min_p, reg_geo_p, reg_fails = _check_ratio_parity(
                            regimes, ref_regimes, replaced_variants
                        )
                        if not reg_ok:
                            ratio_parity_ok = False
                            all_correct = False
                            ratio_failures.extend(f"[SDRBench] {msg}" for msg in reg_fails)
                        if reg_min_p > 0 and min_ratio_parity > 0:
                            min_ratio_parity = min(min_ratio_parity, reg_min_p)

                    variant_sps = []
                    for v in sorted(replaced_variants):
                        r_ms = sum(
                            rk["compress_ms"] + rk["decompress_ms"]
                            for rk in ref_kernels.values()
                            if rk["variant"] == v
                        )
                        c_ms = sum(
                            ck["compress_ms"] + ck["decompress_ms"]
                            for ck in kernels.values()
                            if ck["variant"] == v
                        )
                        if r_ms > 0 and c_ms > 0:
                            sp = r_ms / c_ms
                            per_variant_speedup[v] = round(sp, 4)
                            variant_sps.append(sp)
                    if all_correct and len(variant_sps) == len(SOLUTION_FILES):
                        speedup = math.exp(sum(math.log(s) for s in variant_sps) / len(variant_sps))
                else:
                    all_correct = False
                    ratio_failures.append("reference baseline build/run failed")

        error_msg = ""
        if not all_correct:
            if len(replaced_variants) < len(SOLUTION_FILES):
                error_msg = f"All 6 kernel files are required (got {sorted(sol_files.keys())})"
            elif ratio_failures:
                error_msg = "Compression ratio parity failed: " + "; ".join(ratio_failures[:5])
            else:
                error_msg = "One or more kernel variants failed error-bound verification"

        result = {
            "compiled": True,
            "correct": all_correct,
            "kernel_time_ms": round(kernel_time_ms, 4),
            "ref_time_ms": round(ref_time_ms, 4) if ref_time_ms > 0 else -1,
            "speedup": round(speedup, 4) if all_correct and speedup > 0 else 0.0,
            "per_variant_speedup": per_variant_speedup,
            "ratio_parity_ok": ratio_parity_ok,
            "min_ratio_parity": round(min_ratio_parity, 4) if min_ratio_parity >= 0 else -1,
            "geomean_ratio_parity": round(geomean_ratio_parity, 4) if geomean_ratio_parity >= 0 else -1,
            "num_kernels_tested": num_tested,
            "num_kernels_passed": num_passed,
            "replaced_files": list(sol_files.keys()),
            "kernels": kernels,
            "output": output[-3000:],
            "error": error_msg,
        }

        print(json.dumps(result))
        sys.exit(0 if all_correct else 1)

    finally:
        if not args.keep_tmp:
            if cand_tmp:
                shutil.rmtree(cand_tmp, ignore_errors=True)
            if ref_tmp:
                shutil.rmtree(ref_tmp, ignore_errors=True)
        else:
            print(f"Temp directory kept at: {cand_tmp}", file=sys.stderr)


if __name__ == "__main__":
    main()
