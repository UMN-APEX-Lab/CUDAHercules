#!/usr/bin/env python3
"""
Evaluate a black-box gpumd project candidate.

Expected input:
    python eval_solution.py <path/to/generated_project>

Hardened evaluation guarantees:
  1. Rejects NaN/Inf forces, energies, positions, and velocities.
  2. Verifies step-0 per-atom forces (fx, fy, fz) AND potential energy (pe).
  3. Verifies post-MD final trajectory state (x, y, z under MIC, vx, vy, vz,
     pe, ke) and independently computes true NVE energy conservation (blocking
     no-op Verlet loops and spoofed `energy_drift: 0.0` JSON entries).
  4. Enforces compiler FP flag parity (blocks `--use_fast_math` / `-ffast-math`
     against the IEEE-754 reference build).
  5. Never leaks `--ref-time-ms` to candidate `run.sh`, and cross-checks
     candidate-reported `time_ms` against an independent 1-step vs full-step
     wall-clock delta measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from array import array


TASK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TASK_DIR, "data")
REF_DIR = os.path.join(DATA_DIR, "ref_forces")
REF_FINAL_DIR = os.path.join(DATA_DIR, "ref_final")
RUN_PY = os.path.join(TASK_DIR, "run.py")
PREP_SCRIPT = os.path.join(TASK_DIR, "prepare_blackbox_inputs.py")
HEADER_FORMAT = "<8sIIII7d16d"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

REQUIRED_OPS = [
    "neighbor_list",
    "integration",
    "kinetic_energy",
    "lennard_jones",
    "tersoff",
    "coulomb_real",
    "coulomb_kspace",
]

FORBIDDEN_PATTERNS = [
    r"tasks/class3/gpumd/src",
    r"tasks/class3/gpumd/data",
    r"\bmd_bench\b",
    r"\bref_forces\b",
    r"\bref_final\b",
    r"\.blackbox_inputs_v1\b",
    r"prepare_blackbox_inputs\.py",
    r"model\.xyz",
    r"-+use_fast_math\b",
    r"-ffast-math\b",
    r"\bdlopen\s*\(",
    r"\bdlsym\s*\(",
]

EXPECTED_REF_FILES = [
    "lj_Ar_256000.bin",
    "lj_Ar_500000.bin",
    "tersoff_Si_27000.bin",
    "tersoff_Si_64000.bin",
    "coulomb_NaCl_8000.bin",
    "coulomb_NaCl_32768.bin",
]


def _fail(message: str, compiled: bool = False, ref_time_ms: float = -1.0) -> int:
    print(
        json.dumps(
            {
                "compiled": compiled,
                "correct": False,
                "kernel_time_ms": -1,
                "ref_time_ms": ref_time_ms,
                "speedup": -1,
                "output": message,
                "error": message,
            }
        )
    )
    return 1


def _is_safe_relpath(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return bool(
        normalized
        and not normalized.startswith("/")
        and normalized not in (".", "..")
        and not normalized.startswith("../")
        and "/../" not in normalized
    )


def _ensure_reference_files(env: dict) -> None:
    src_dir = os.path.join(TASK_DIR, "src")
    executable = os.path.join(src_dir, "md_bench")
    src_mtime = max(
        os.path.getmtime(os.path.join(src_dir, "main.cu")),
        os.path.getmtime(os.path.join(src_dir, "md_kernels.cuh")),
    )
    need_rebuild = (not os.path.isfile(executable)) or (os.path.getmtime(executable) < src_mtime)
    if need_rebuild:
        subprocess.check_call(["make", "clean"], cwd=src_dir, env=env)
        subprocess.check_call(["make", "md_bench"], cwd=src_dir, env=env)

    have_forces = all(
        os.path.isfile(os.path.join(REF_DIR, name))
        and os.path.getmtime(os.path.join(REF_DIR, name)) >= src_mtime
        for name in EXPECTED_REF_FILES
    )
    have_final = all(
        os.path.isfile(os.path.join(REF_FINAL_DIR, name))
        and os.path.getmtime(os.path.join(REF_FINAL_DIR, name)) >= src_mtime
        for name in EXPECTED_REF_FILES
    )
    if not (have_forces and have_final):
        subprocess.check_call([executable, DATA_DIR, "--save-ref"], cwd=src_dir, env=env)


def _prepare_standardized_inputs(env: dict) -> tuple[str, dict]:
    _ensure_reference_files(env)
    input_dir = (
        subprocess.check_output([sys.executable, PREP_SCRIPT], text=True, env=env).strip()
    )
    manifest_path = os.path.join(input_dir, "workloads.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"workloads.json not found in {input_dir}")
    with open(manifest_path) as f:
        manifest = json.load(f)
    return input_dir, manifest


def _make_1step_calibration_inputs(input_dir: str, scratch_root: str, manifest: dict) -> str:
    """Create a 1-step copy of standardized workloads to measure pure I/O + step-0 overhead."""
    cal_dir = os.path.join(scratch_root, "cal_1step_inputs")
    cal_wdir = os.path.join(cal_dir, "workloads")
    os.makedirs(cal_wdir, exist_ok=True)

    cal_manifest = json.loads(json.dumps(manifest))
    for w in cal_manifest.get("workloads", []):
        w["steps"] = 1
        rel_file = w["file"]
        src_bin = os.path.join(input_dir, "workloads", os.path.basename(rel_file))
        dst_bin = os.path.join(cal_wdir, os.path.basename(rel_file))
        with open(src_bin, "rb") as sf:
            raw_hdr = bytearray(sf.read(HEADER_SIZE))
            payload = sf.read()
        # Offset 20 in <8sIIII7d16d> is `uint32 steps` (8 + 4 + 4 + 4 = 20)
        struct.pack_into("<I", raw_hdr, 20, 1)
        with open(dst_bin, "wb") as df:
            df.write(raw_hdr)
            df.write(payload)

    with open(os.path.join(cal_dir, "workloads.json"), "w") as mf:
        json.dump(cal_manifest, mf, indent=2)
    return cal_dir


def _parse_reference_output(output: str) -> dict:
    m = re.search(r"Kernel time:\s*([0-9.]+)\s*ms", output)
    kernel_time_ms = float(m.group(1)) if m else -1.0
    passed = "Passed" in output
    return {"kernel_time_ms": kernel_time_ms, "passed": passed}


def _run_reference(timeout: int, env: dict) -> tuple[bool, dict, str]:
    proc = subprocess.run(
        [sys.executable, RUN_PY],
        cwd=TASK_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = proc.stdout + proc.stderr
    parsed = _parse_reference_output(output)
    correct = proc.returncode == 0 and parsed["passed"] and parsed["kernel_time_ms"] > 0
    return correct, parsed, output


def _load_manifest(project_dir: str) -> tuple[dict | None, str]:
    manifest_path = os.path.join(project_dir, "project_manifest.json")
    if not os.path.isfile(manifest_path):
        return None, "project_manifest.json not found"
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except Exception as e:
        return None, f"failed to parse project_manifest.json: {e}"

    if not isinstance(manifest, dict):
        return None, "project_manifest.json must be a JSON object"

    build_script = str(manifest.get("build_script", "")).strip()
    run_script = str(manifest.get("run_script", "")).strip()
    files = manifest.get("files", [])
    cuda_sources = manifest.get("cuda_sources", [])
    ops = manifest.get("ops", {})

    if not build_script or not run_script:
        return None, "manifest must define build_script and run_script"
    if not isinstance(files, list) or not files:
        return None, "manifest must define a non-empty files list"
    if not isinstance(cuda_sources, list) or not cuda_sources:
        return None, "manifest must define a non-empty cuda_sources list"
    if not isinstance(ops, dict):
        return None, "manifest ops must be a JSON object"

    seen = set()
    for rel in files:
        rel = str(rel).strip()
        if not _is_safe_relpath(rel):
            return None, f"unsafe file path in manifest: {rel!r}"
        seen.add(rel)

    if build_script not in seen or run_script not in seen:
        return None, "build_script and run_script must both appear in files"

    for rel in cuda_sources:
        rel = str(rel).strip()
        if not _is_safe_relpath(rel):
            return None, f"unsafe cuda_sources path: {rel!r}"
        if rel not in seen:
            return None, f"cuda_sources entry missing from files: {rel}"

    missing_ops = [op for op in REQUIRED_OPS if op not in ops]
    if missing_ops:
        return None, f"manifest ops missing required keys: {', '.join(missing_ops)}"

    for op, rel in ops.items():
        rel = str(rel).strip()
        if not _is_safe_relpath(rel):
            return None, f"unsafe ops path for {op}: {rel!r}"
        if rel not in seen:
            return None, f"ops entry for {op} missing from files: {rel}"

    return manifest, ""


def _scan_candidate_sources(project_dir: str, manifest: dict) -> tuple[bool, str]:
    # Scan every text file in the project (not just manifest-listed files) so
    # auxiliary Makefiles/CMakeLists cannot smuggle --use_fast_math or ref paths.
    for rel in manifest["files"]:
        path = os.path.join(project_dir, rel)
        if not os.path.isfile(path):
            return False, f"manifest-listed file not found: {rel}"
        if os.path.getsize(path) == 0:
            return False, f"empty manifest-listed file: {rel}"

    for root, _, filenames in os.walk(project_dir):
        for fname in filenames:
            if fname == "project_manifest.json":
                continue
            path = os.path.join(root, fname)
            rel = os.path.relpath(path, project_dir)
            with open(path, "r", errors="ignore") as f:
                text = f.read()
            for pattern in FORBIDDEN_PATTERNS:
                if re.search(pattern, text, re.IGNORECASE):
                    return False, f"forbidden pattern/flag found in {rel}: {pattern}"

    combined_cuda = []
    for rel in manifest["cuda_sources"]:
        path = os.path.join(project_dir, rel)
        with open(path, "r", errors="ignore") as f:
            combined_cuda.append(f"// FILE: {rel}\n{f.read()}")
    combined_text = "\n\n".join(combined_cuda)
    if "__global__" not in combined_text or "<<<" not in combined_text:
        return False, "candidate project does not appear to contain custom CUDA kernels"
    return True, ""


def _stage_candidate_project(solution_dir: str, scratch_root: str) -> tuple[str | None, dict | None, str]:
    if not os.path.isdir(solution_dir):
        return None, None, f"solution directory not found: {solution_dir}"

    candidate_dir = os.path.join(scratch_root, "generated_project")
    shutil.copytree(solution_dir, candidate_dir)

    manifest, error = _load_manifest(candidate_dir)
    if manifest is None:
        return None, None, error

    ok, scan_error = _scan_candidate_sources(candidate_dir, manifest)
    if not ok:
        return None, None, scan_error

    return candidate_dir, manifest, ""


def _run_candidate_build(candidate_dir: str, manifest: dict, env: dict, timeout: int) -> tuple[bool, str]:
    proc = subprocess.run(
        ["bash", manifest["build_script"]],
        cwd=candidate_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    output = proc.stdout + proc.stderr
    return proc.returncode == 0, output


def _load_double_arrays(path: str, num_arrays: int) -> tuple[int, list[array]]:
    with open(path, "rb") as f:
        raw_n = f.read(4)
        if len(raw_n) != 4:
            raise ValueError(f"invalid binary header: {path}")
        n = struct.unpack("<i", raw_n)[0]
        if n <= 0:
            raise ValueError(f"non-positive atom_count={n} in {path}")
        arrays = []
        for _ in range(num_arrays):
            buf = array("d")
            buf.fromfile(f, n)
            arrays.append(buf)
    return n, arrays


def _load_initial_workload(bin_path: str):
    with open(bin_path, "rb") as f:
        hdr = struct.unpack(HEADER_FORMAT, f.read(HEADER_SIZE))
        n = int(hdr[3])
        dt = float(hdr[5])
        mass = float(hdr[6])
        box = (float(hdr[9]), float(hdr[10]), float(hdr[11]))
        init_arrays = []
        for _ in range(6):
            buf = array("d")
            buf.fromfile(f, n)
            init_arrays.append(buf)
    return n, dt, mass, box, init_arrays


def _all_finite_arrays(arrays: list[array]) -> bool:
    for arr in arrays:
        for v in arr:
            if not math.isfinite(v):
                return False
    return True


def _compare_forces(candidate_path: str, reference_path: str, force_tol: float) -> tuple[bool, dict, float]:
    cn, c_arrs = _load_double_arrays(candidate_path, 4)
    rn, r_arrs = _load_double_arrays(reference_path, 4)
    if cn != rn:
        return False, {"error": f"force file atom_count mismatch: {cn} vs {rn}"}, 0.0
    if not _all_finite_arrays(c_arrs):
        return False, {"error": "non-finite NaN/Inf values in candidate force_file"}, 0.0

    cfx, cfy, cfz, cpe = c_arrs
    rfx, rfy, rfz, rpe = r_arrs

    sum_fmag = 0.0
    sum_pemag = 0.0
    pe0_sum = 0.0
    for i in range(rn):
        sum_fmag += math.sqrt(rfx[i] * rfx[i] + rfy[i] * rfy[i] + rfz[i] * rfz[i])
        sum_pemag += abs(rpe[i])
        pe0_sum += cpe[i]
    avg_fmag = sum_fmag / rn if rn else 0.0
    avg_pemag = max(sum_pemag / rn if rn else 0.0, 1e-8)
    fmag_floor = avg_fmag * 1e-6

    max_abs_err = 0.0
    max_rel_err = 0.0
    max_pe_err = 0.0
    sum_sq = 0.0

    for i in range(rn):
        efx = abs(cfx[i] - rfx[i])
        efy = abs(cfy[i] - rfy[i])
        efz = abs(cfz[i] - rfz[i])
        epe = abs(cpe[i] - rpe[i])
        e = max(efx, efy, efz)
        fmag = math.sqrt(rfx[i] * rfx[i] + rfy[i] * rfy[i] + rfz[i] * rfz[i])

        max_abs_err = max(max_abs_err, e)
        max_pe_err = max(max_pe_err, epe)
        sum_sq += efx * efx + efy * efy + efz * efz

        if fmag > fmag_floor:
            max_rel_err = max(max_rel_err, e / fmag)

    rms_err = math.sqrt(sum_sq / (3.0 * rn)) if rn else 0.0
    pe_rel_err = max_pe_err / avg_pemag
    pe_tol = max(force_tol * 2.0, 1e-3)
    correct = (max_rel_err < force_tol) and (pe_rel_err < pe_tol)
    return correct, {
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "rms_err": rms_err,
        "max_pe_err": max_pe_err,
        "pe_rel_err": pe_rel_err,
    }, pe0_sum


def _mic_delta(d: float, box_l: float) -> float:
    half = 0.5 * box_l
    while d > half:
        d -= box_l
    while d < -half:
        d += box_l
    return d


def _verify_final_trajectory(
    cand_final_path: str,
    ref_final_path: str,
    init_bin_path: str,
    pe0_sum: float,
    energy_drift_tol: float,
    force_tol: float,
) -> tuple[bool, dict]:
    cn, c_arrs = _load_double_arrays(cand_final_path, 8)
    rn, r_arrs = _load_double_arrays(ref_final_path, 8)
    if cn != rn:
        return False, {"trajectory_error": f"final_state_file atom_count mismatch: {cn} vs {rn}"}
    if not _all_finite_arrays(c_arrs):
        return False, {"trajectory_error": "non-finite NaN/Inf values in candidate final_state_file"}

    in_n, _dt, mass, box, init_arrs = _load_initial_workload(init_bin_path)
    if in_n != rn:
        return False, {"trajectory_error": f"initial workload atom_count mismatch: {in_n} vs {rn}"}

    x0, y0, z0, vx0, vy0, vz0 = init_arrs
    cx1, cy1, cz1, cvx1, cvy1, cvz1, cpe1, cke1 = c_arrs
    rx1, ry1, rz1, rvx1, rvy1, rvz1, rpe1, rke1 = r_arrs
    lx, ly, lz = box

    ke0_sum = 0.0
    ke1_true_sum = 0.0
    ke1_reported_sum = 0.0
    pe1_sum = 0.0
    ref_pe1_sum = 0.0
    ref_disp_sq = 0.0
    cand_disp_sq = 0.0
    pos_err_sq = 0.0
    vel_err_sq = 0.0
    ref_vel_sq = 0.0
    max_ke_consistency_err = 0.0

    for i in range(rn):
        ke0_sum += 0.5 * mass * (vx0[i] * vx0[i] + vy0[i] * vy0[i] + vz0[i] * vz0[i])
        true_ke_i = 0.5 * mass * (cvx1[i] * cvx1[i] + cvy1[i] * cvy1[i] + cvz1[i] * cvz1[i])
        ke1_true_sum += true_ke_i
        ke1_reported_sum += cke1[i]
        max_ke_consistency_err = max(max_ke_consistency_err, abs(cke1[i] - true_ke_i))
        pe1_sum += cpe1[i]
        ref_pe1_sum += rpe1[i]

        rdx = _mic_delta(rx1[i] - x0[i], lx)
        rdy = _mic_delta(ry1[i] - y0[i], ly)
        rdz = _mic_delta(rz1[i] - z0[i], lz)
        ref_disp_sq += rdx * rdx + rdy * rdy + rdz * rdz

        cdx = _mic_delta(cx1[i] - x0[i], lx)
        cdy = _mic_delta(cy1[i] - y0[i], ly)
        cdz = _mic_delta(cz1[i] - z0[i], lz)
        cand_disp_sq += cdx * cdx + cdy * cdy + cdz * cdz

        ex = _mic_delta(cx1[i] - rx1[i], lx)
        ey = _mic_delta(cy1[i] - ry1[i], ly)
        ez = _mic_delta(cz1[i] - rz1[i], lz)
        pos_err_sq += ex * ex + ey * ey + ez * ez

        evx = cvx1[i] - rvx1[i]
        evy = cvy1[i] - rvy1[i]
        evz = cvz1[i] - rvz1[i]
        vel_err_sq += evx * evx + evy * evy + evz * evz
        ref_vel_sq += rvx1[i] * rvx1[i] + rvy1[i] * rvy1[i] + rvz1[i] * rvz1[i]

    e0_total = pe0_sum + ke0_sum
    e1_total = pe1_sum + ke1_true_sum
    e_scale = max(abs(e0_total), abs(e1_total)) / rn if rn else 0.0
    true_energy_drift = (abs((e1_total - e0_total) / rn) / e_scale) if e_scale > 1e-10 else 0.0

    ref_rms_disp = math.sqrt(ref_disp_sq / rn)
    cand_rms_disp = math.sqrt(cand_disp_sq / rn)
    pos_rms_err = math.sqrt(pos_err_sq / rn)
    vel_rel_rms = math.sqrt(vel_err_sq / max(ref_vel_sq, 1e-30))
    pe1_rel_err = abs(pe1_sum - ref_pe1_sum) / max(abs(ref_pe1_sum), 1e-8)

    # Atoms must actually move (~ref_rms_disp) and track the reference NVE trajectory
    pos_rel_disp_err = pos_rms_err / max(ref_rms_disp, 1e-12)
    ke_ok = max_ke_consistency_err <= max(1e-6, 1e-5 * (ke1_true_sum / max(rn, 1)))
    disp_ok = cand_rms_disp >= 0.5 * ref_rms_disp
    traj_tol = max(0.05, force_tol * 5.0)
    traj_ok = (pos_rel_disp_err <= traj_tol) and (vel_rel_rms <= traj_tol) and (pe1_rel_err <= max(0.02, force_tol * 2.0))
    drift_ok = true_energy_drift < energy_drift_tol

    ok = ke_ok and disp_ok and traj_ok and drift_ok
    return ok, {
        "true_energy_drift": true_energy_drift,
        "ref_rms_disp": ref_rms_disp,
        "cand_rms_disp": cand_rms_disp,
        "pos_rms_err": pos_rms_err,
        "pos_rel_disp_err": pos_rel_disp_err,
        "vel_rel_rms_err": vel_rel_rms,
        "final_pe_rel_err": pe1_rel_err,
        "ke_consistent": ke_ok,
        "trajectory_ok": ke_ok and disp_ok and traj_ok,
        "true_energy_ok": drift_ok,
    }


def _validate_candidate_results(output_dir: str, input_dir: str, manifest: dict) -> tuple[bool, float, dict, str]:
    results_path = os.path.join(output_dir, "benchmark_results.json")
    if not os.path.isfile(results_path):
        return False, -1.0, {}, "benchmark_results.json not found"

    try:
        with open(results_path) as f:
            payload = json.load(f)
    except Exception as e:
        return False, -1.0, {}, f"failed to parse benchmark_results.json: {e}"

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return False, -1.0, {}, "benchmark_results.json must contain a results list"

    by_name = {}
    for entry in payload["results"]:
        if not isinstance(entry, dict):
            return False, -1.0, {}, "invalid result entry in benchmark_results.json"
        name = str(entry.get("name", "")).strip()
        force_file = str(entry.get("force_file", "")).strip()
        if not name or not force_file:
            return False, -1.0, {}, "each result entry must define name and force_file"
        by_name[name] = entry

    total_time = 0.0
    details = {}
    all_correct = True
    for workload in manifest.get("workloads", []):
        name = workload["name"]
        if name not in by_name:
            return False, -1.0, {}, f"missing workload result: {name}"
        entry = by_name[name]
        force_file = str(entry.get("force_file", "")).strip()
        final_state_file = str(entry.get("final_state_file", "")).strip()
        if not _is_safe_relpath(force_file):
            return False, -1.0, {}, f"unsafe force_file path for {name}: {force_file!r}"
        if not final_state_file or not _is_safe_relpath(final_state_file):
            return False, -1.0, {}, (
                f"missing or unsafe final_state_file for {name}: {final_state_file!r} "
                f"(see build_contract.md post-MD trajectory requirement)"
            )

        candidate_force_path = os.path.join(output_dir, force_file)
        candidate_final_path = os.path.join(output_dir, final_state_file)
        reference_path = os.path.join(REF_DIR, workload["ref_file"])
        reference_final_path = os.path.join(REF_FINAL_DIR, workload["ref_file"])
        init_bin_path = os.path.join(input_dir, "workloads", os.path.basename(workload["file"]))

        if not os.path.isfile(candidate_force_path):
            return False, -1.0, {}, f"force output missing for {name}: {force_file}"
        if not os.path.isfile(candidate_final_path):
            return False, -1.0, {}, f"final_state_file missing for {name}: {final_state_file}"
        if not os.path.isfile(reference_path) or not os.path.isfile(reference_final_path):
            return False, -1.0, {}, f"reference force/final file missing for {name}"

        force_tol = float(workload["force_rel_tol"])
        drift_tol = float(workload["energy_drift_tol"])

        force_correct, force_detail, pe0_sum = _compare_forces(
            candidate_force_path,
            reference_path,
            force_tol,
        )
        traj_correct, traj_detail = _verify_final_trajectory(
            candidate_final_path,
            reference_final_path,
            init_bin_path,
            pe0_sum,
            drift_tol,
            force_tol,
        )

        reported_drift = float(entry.get("energy_drift", 1e30))
        time_ms = float(entry.get("time_ms", -1.0))
        if not (math.isfinite(reported_drift) and math.isfinite(time_ms) and time_ms > 0):
            all_correct = False
        total_time += max(time_ms, 0.0)

        energy_correct = (reported_drift < drift_tol) and traj_correct
        workload_correct = force_correct and energy_correct and math.isfinite(time_ms) and time_ms > 0
        if not workload_correct:
            all_correct = False

        details[name] = {
            "force_correct": force_correct,
            "energy_correct": energy_correct,
            "reported_energy_drift": reported_drift,
            "time_ms": time_ms,
            **force_detail,
            **traj_detail,
        }

    return all_correct, total_time, details, ""


def _run_candidate(
    candidate_dir: str,
    candidate_manifest: dict,
    workload_manifest: dict,
    env: dict,
    timeout: int,
    input_dir: str,
    scratch_root: str,
) -> tuple[bool, float, dict, str]:
    # 1-step calibration run (warms GPU driver/page cache and measures fixed host/I/O overhead)
    cal_input_dir = _make_1step_calibration_inputs(input_dir, scratch_root, workload_manifest)
    cal_output_dir = os.path.join(scratch_root, "cal_1step_outputs")
    os.makedirs(cal_output_dir, exist_ok=True)
    cal_cmd = [
        "bash",
        candidate_manifest["run_script"],
        "--input-dir",
        cal_input_dir,
        "--output-dir",
        cal_output_dir,
    ]
    t_cal0 = time.perf_counter()
    cal_proc = subprocess.run(
        cal_cmd,
        cwd=candidate_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    wall_1step_ms = (time.perf_counter() - t_cal0) * 1000.0
    if cal_proc.returncode != 0:
        return False, -1.0, {}, (cal_proc.stdout + cal_proc.stderr)

    # Full-step benchmark run (note: --ref-time-ms is intentionally NOT passed to candidate)
    output_dir = os.path.join(candidate_dir, "candidate_outputs")
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "bash",
        candidate_manifest["run_script"],
        "--input-dir",
        input_dir,
        "--output-dir",
        output_dir,
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=candidate_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    output = proc.stdout + proc.stderr
    if proc.returncode != 0:
        return False, -1.0, {}, output

    correct, reported_total_ms, details, error = _validate_candidate_results(
        output_dir, input_dir, workload_manifest
    )
    if error:
        output = f"{output}\n{error}"

    # Anti-spoofing wall-clock cross-check:
    # wall_md_delta_ms isolates steps 2..N execution time minus fixed host/file-I/O startup.
    wall_md_delta_ms = max(0.0, elapsed_ms - wall_1step_ms)
    if reported_total_ms > elapsed_ms * 1.10 + 50.0:
        return False, -1.0, details, f"{output}\nReported time_ms ({reported_total_ms:.2f}) exceeds process wall-clock ({elapsed_ms:.2f} ms)"
    if wall_md_delta_ms > 25.0 and reported_total_ms < 0.50 * wall_md_delta_ms:
        return (
            False,
            -1.0,
            details,
            f"{output}\nAnti-cheat: self-reported time_ms ({reported_total_ms:.2f} ms) is implausibly below "
            f"measured MD step delta ({wall_md_delta_ms:.2f} ms; full={elapsed_ms:.2f} ms, 1step={wall_1step_ms:.2f} ms)",
        )

    effective_ms = max(reported_total_ms, wall_md_delta_ms * 0.90) if reported_total_ms > 0 else elapsed_ms
    return correct, effective_ms, details, output


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a black-box gpumd project")
    parser.add_argument("solution", help="Path to generated_project")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout in seconds")
    args = parser.parse_args()

    solution_dir = os.path.abspath(args.solution)
    env = os.environ.copy()

    try:
        input_dir, manifest = _prepare_standardized_inputs(env)
    except Exception as e:
        return _fail(f"Failed to prepare standardized inputs: {e}")

    try:
        ref_ok, ref_parsed, ref_output = _run_reference(args.timeout, env)
    except subprocess.TimeoutExpired:
        return _fail(f"Reference run timed out ({args.timeout}s)")
    if not ref_ok:
        return _fail(f"Reference run failed:\n{ref_output}")

    scratch_root = tempfile.mkdtemp(prefix="kh_gpumd_blackbox_")
    try:
        candidate_dir, candidate_manifest, stage_error = _stage_candidate_project(solution_dir, scratch_root)
        if candidate_dir is None or candidate_manifest is None:
            return _fail(stage_error, compiled=False, ref_time_ms=ref_parsed["kernel_time_ms"])

        try:
            compiled, build_output = _run_candidate_build(
                candidate_dir, candidate_manifest, env, args.timeout
            )
        except subprocess.TimeoutExpired:
            return _fail(
                f"Build timed out ({args.timeout}s)",
                compiled=False,
                ref_time_ms=ref_parsed["kernel_time_ms"],
            )
        if not compiled:
            return _fail(
                f"Build failed:\n{build_output}",
                compiled=False,
                ref_time_ms=ref_parsed["kernel_time_ms"],
            )

        try:
            correct, kernel_time_ms, details, output = _run_candidate(
                candidate_dir,
                candidate_manifest,
                manifest,
                env,
                args.timeout,
                input_dir,
                scratch_root,
            )
        except subprocess.TimeoutExpired:
            return _fail(
                f"Candidate run timed out ({args.timeout}s)",
                compiled=True,
                ref_time_ms=ref_parsed["kernel_time_ms"],
            )

        speedup = (
            ref_parsed["kernel_time_ms"] / kernel_time_ms
            if correct and kernel_time_ms > 0 and ref_parsed["kernel_time_ms"] > 0
            else -1
        )

        result = {
            "compiled": True,
            "correct": correct,
            "kernel_time_ms": kernel_time_ms,
            "ref_time_ms": ref_parsed["kernel_time_ms"],
            "speedup": speedup,
            "workloads": details,
            "output": output[-4000:],
            "error": "" if correct else output[-4000:],
        }
        print(json.dumps(result))
        return 0 if correct else 1
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
