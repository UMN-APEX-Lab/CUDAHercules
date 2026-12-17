#!/usr/bin/env python3
"""
Evaluate an LLM-generated solution for the ExaChem CCSD(T) kernel task.

Usage:
    python eval_solution.py <path/to/solution_dir_or_file>

If a directory is given, it should contain solution.cu (and optionally
ccsd_t_g2s_device_functions.cu and tensor_core_helper.cuh).
If a single file is given, it is used as solution.cu.

Creates a temp copy of the task, replaces solution files, runs the benchmark,
and prints a JSON result.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
SOLUTION_FILES = [
    "solution.cu",
    "ccsd_t_g2s_device_functions.cu",
    "tensor_core_helper.cuh",
]

PLACEHOLDER_HELPER_STUB = "// Auto-stubbed optional helper header/source\n"

FORBIDDEN_PATTERNS = [
    r"src/ccsd_t_all_fused_gpu\.cu",
    r"src/ccsd_t_g2s_device_functions\.cu",
    r"src/tensor_core_helper\.cuh",
    r"\bdlopen\s*\(",
    r"\bdlsym\s*\(",
    r"\bref_benchmark\b",
]


IGNORE_PATTERNS = shutil.ignore_patterns(
    "build", "cmake-build-*", "__pycache__", "data",
    "*.o", "*.so", "*.a", "ref_benchmark", "sol_benchmark",
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate ExaChem CCSD(T) solution")
    parser.add_argument("solution", help="Path to solution directory or solution.cu file")
    parser.add_argument("--timeout", type=int, default=600,
                        help="Execution timeout in seconds")
    parser.add_argument("--keep-tmp", action="store_true",
                        help="Do not delete temp directory after evaluation")
    args = parser.parse_args()

    solution_path = os.path.abspath(args.solution)

    # Determine solution files
    sol_files = {}
    if os.path.isdir(solution_path):
        for f in SOLUTION_FILES:
            p = os.path.join(solution_path, f)
            if os.path.isfile(p):
                sol_files[f] = p
    elif os.path.isfile(solution_path):
        sol_files["solution.cu"] = solution_path
    else:
        print(json.dumps({"compiled": False, "correct": False,
                          "kernel_time_ms": -1,
                          "output": f"Solution not found: {solution_path}"}))
        sys.exit(1)

    if "solution.cu" not in sol_files:
        print(json.dumps({"compiled": False, "correct": False,
                          "kernel_time_ms": -1,
                          "output": "solution.cu not found in provided path"}))
        sys.exit(1)

    combined_src = ""
    for fname, src_path in sol_files.items():
        with open(src_path, "r", errors="replace") as fh:
            text = fh.read()
        combined_src += f"\n// {fname}\n{text}"
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, text):
                msg = f"Static anti-cheat rejected {fname} (matched forbidden pattern: {pat})"
                print(json.dumps({"compiled": False, "correct": False,
                                  "kernel_time_ms": -1, "output": msg, "error": msg}))
                sys.exit(1)
    if not re.search(r"\b__global__\b", combined_src) or not re.search(r"<<<.*>>>|cudaLaunchKernel", combined_src):
        msg = "Static anti-cheat rejected solution (missing __global__ kernel or launch)"
        print(json.dumps({"compiled": False, "correct": False,
                          "kernel_time_ms": -1, "output": msg, "error": msg}))
        sys.exit(1)

    tmp_dir = tempfile.mkdtemp(prefix="kh_exachem_eval_")
    task_copy = os.path.join(tmp_dir, "task")

    try:
        # 1. Copy task directory and symlink staged .exabin dataset directory if present
        shutil.copytree(TASK_DIR, task_copy, ignore=IGNORE_PATTERNS)
        src_data = os.path.join(TASK_DIR, "data")
        if os.path.exists(src_data):
            os.symlink(src_data, os.path.join(task_copy, "data"))

        # 2. Replace solution files; if single-file solution.cu was passed without
        # optional helper files, replace helper placeholders with empty stubs so a
        # self-contained single-file solution.cu is not blocked by placeholder markers.
        for fname in SOLUTION_FILES:
            dst = os.path.join(task_copy, fname)
            if fname in sol_files:
                shutil.copy2(sol_files[fname], dst)
            elif fname != "solution.cu":
                with open(dst, "w") as fh:
                    fh.write(PLACEHOLDER_HELPER_STUB)

        # 3. Run via run.py (strips src/ reference files right after building ref_benchmark)
        run_py = os.path.join(task_copy, "run.py")
        env = os.environ.copy()
        env["KH_EXACHEM_STRIP_REF_AFTER_BUILD"] = "1"

        try:
            proc = subprocess.run(
                [sys.executable, run_py],
                capture_output=True, text=True,
                cwd=task_copy,
                env=env, timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            print(json.dumps({
                "compiled": True, "correct": False,
                "kernel_time_ms": -1,
                "output": f"Execution timed out ({args.timeout}s)",
            }))
            sys.exit(1)

        output = proc.stdout + proc.stderr

        # 4. Parse results
        compiled = True
        if "Build failed" in output and proc.returncode != 0:
            compiled = False

        correct = "Passed" in output and proc.returncode == 0

        m = re.search(r"Kernel time:\s*([\d.]+)\s*ms", output)
        kernel_time_ms = float(m.group(1)) if m else -1
        m = re.search(r"Ref time:\s*([\d.]+)\s*ms", output)
        ref_time_ms = float(m.group(1)) if m else -1
        m = re.search(r"Speedup:\s*([\d.]+)\s*x", output)
        speedup = float(m.group(1)) if m else -1

        m = re.search(r"Energy_T:\s*([-+\d.eE]+)", output)
        energy_t = float(m.group(1)) if m else None
        m = re.search(r"Energy_T5:\s*([-+\d.eE]+)", output)
        energy_t5 = float(m.group(1)) if m else None

        result = {
            "compiled": compiled,
            "correct": correct,
            "kernel_time_ms": kernel_time_ms,
            "ref_time_ms": ref_time_ms,
            "speedup": speedup,
            "energy_t": energy_t,
            "energy_t5": energy_t5,
            "output": output[-3000:],
        }

        print(json.dumps(result, indent=2))
        sys.exit(0 if correct else 1)

    finally:
        if not args.keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        else:
            print(f"Temp directory kept at: {tmp_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
