"""Regression tests for task correctness fixes, compiler parity, and anti-cheat hardenings."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import struct

import pytest

from cuda_hercules.backend_class1 import Class1MakeBackend
from cuda_hercules.eval import _should_use_fast_math, load_task_def
from cuda_hercules.prompt_builder import build_prompt
from cuda_hercules.result import TaskStatus
from cuda_hercules.runner import run_task
from cuda_hercules.static_checker import validate_cuda_solution
from cuda_hercules.task_schema import load_task_config

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_static_checker_blocks_dlopen_dlsym_and_symbol_address():
    base_kernel = """
    #include <cuda_runtime.h>
    __global__ void my_kernel(float* x, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            x[i] *= 2.0f;
        }
    }
    void launch(float* x, int n) {
        my_kernel<<<1, 32>>>(x, n);
    }
    """
    assert validate_cuda_solution(base_kernel).valid

    for snippet in (
        'void* h = dlopen("libref.so", 2);',
        'void* fn = dlsym(h, "ref_entry");',
        'cudaGetSymbolAddress(&ptr, sym);',
    ):
        res = validate_cuda_solution(base_kernel + "\n" + snippet)
        assert not res.valid

    cublas_code = base_kernel + "\n#include <cublasLt.h>\n"
    assert not validate_cuda_solution(cublas_code).valid
    assert validate_cuda_solution(cublas_code, allow_cublas=True).valid


def test_runner_static_gate_covers_class3_and_class4(tmp_path):
    bad_sol = tmp_path / "bad_solution.cu"
    bad_sol.write_text(
        """
        #include <dlfcn.h>
        __global__ void k() {}
        void f() {
            void* h = dlopen("libcudart.so", 2);
            (void)h;
            k<<<1, 1>>>();
        }
        """
    )

    c4_cfg = load_task_config(str(ROOT / "tasks/class4/groth16_prover/task.yaml"))
    c4_res = run_task(c4_cfg, str(bad_sol), measure_perf=False, verbose=False)
    assert c4_res.status == TaskStatus.FAIL
    assert "Static check failed" in c4_res.error_msg

    c3_cfg = load_task_config(str(ROOT / "tasks/class3/tcgnn_gcn/general/task.yaml"))
    c3_res = run_task(c3_cfg, str(bad_sol), measure_perf=False, verbose=False)
    assert c3_res.status == TaskStatus.FAIL
    assert "Static check failed" in c3_res.error_msg


def test_fast_math_policy_and_tolerance_preservation():
    fft32 = load_task_def(str(ROOT / "tasks/class2/general/fft_c2c_1d_16384_fp32"))
    fft64 = load_task_def(str(ROOT / "tasks/class2/general/fft_c2c_1d_4096_fp64"))
    fa3 = load_task_def(str(ROOT / "tasks/class2/hopper/fa3_fwd_hdim128_fp16"))

    assert not _should_use_fast_math(fft32)
    assert not _should_use_fast_math(fft64)
    assert _should_use_fast_math(fa3)
    assert fft64["TOLERANCES"]["atol"] == pytest.approx(1e-12)
    assert fft64["TOLERANCES"]["max_normalized_rms"] == pytest.approx(2e-15)


def test_source_hash_cache_invalidation_applies_to_general_tasks(monkeypatch):
    cfg = load_task_config(str(ROOT / "tasks/class1/general/00_basic_gemm/task.yaml"))
    monkeypatch.setattr("cuda_hercules.backend_class1.task_source_hash", lambda _: "current")
    monkeypatch.setattr(
        "cuda_hercules.backend_class1._load_ref_benchmarks_c1",
        lambda: {cfg.task_id: {"source_hash": "stale", "per_size": [{"ref_min_ms": 20.0}]}},
    )
    backend = Class1MakeBackend()
    backend._correct = True
    backend._stdout = "=== gemm ===\nRef time: 4 ms (min: 4 ms)\nKernel time: 2 ms (min: 2 ms)\n"
    assert backend.run_performance(cfg).speedup == pytest.approx(2.0)


def test_exachem_energy_comparison_checks_all_cases():
    exachem_run = _load_module(
        "exachem_run", ROOT / "tasks/class3/exachem_ccsd_t/run.py"
    )
    ref_t = {0: -0.123456789, 1: -1.23456789, 2: -9.87654321, 3: -0.55555555}
    ref_t5 = {0: -0.012345678, 1: -0.23456789, 2: -0.87654321, 3: -0.04444444}
    assert exachem_run.compare_all_energies(ref_t, ref_t5, ref_t, ref_t5)

    wrong_case2_t = {0: -0.123456789, 1: -1.23456789, 2: 0.0, 3: -0.55555555}
    assert not exachem_run.compare_all_energies(ref_t, ref_t5, wrong_case2_t, ref_t5)


def test_cuszp_ratio_parity_rejects_low_ratio_memcpy_cheat():
    cuszp_eval = _load_module(
        "cuszp_eval", ROOT / "tasks/class3/cuszp/eval_solution.py"
    )
    ref_kernels = {
        ("PLAIN", "f32", "REL", "1e-2"): {"variant": "PLAIN", "compression_ratio": 8.0},
        ("OUTLIER", "f32", "REL", "1e-3"): {"variant": "OUTLIER", "compression_ratio": 4.5},
    }
    good_cand = {
        ("PLAIN", "f32", "REL", "1e-2"): {"variant": "PLAIN", "compression_ratio": 7.9},
        ("OUTLIER", "f32", "REL", "1e-3"): {"variant": "OUTLIER", "compression_ratio": 4.4},
    }
    cheat_cand = {
        ("PLAIN", "f32", "REL", "1e-2"): {"variant": "PLAIN", "compression_ratio": 1.0},
        ("OUTLIER", "f32", "REL", "1e-3"): {"variant": "OUTLIER", "compression_ratio": 1.0},
    }
    variants = {"PLAIN", "OUTLIER"}
    assert cuszp_eval._check_ratio_parity(good_cand, ref_kernels, variants)[0]
    res = cuszp_eval._check_ratio_parity(cheat_cand, ref_kernels, variants)
    assert not res[0]
    assert res[-1]


def test_gpumd_force_validator_rejects_nan_and_bad_pe(tmp_path):
    gpumd_eval = _load_module(
        "gpumd_eval", ROOT / "tasks/class3/gpumd/eval_solution.py"
    )
    n = 4
    ref_path = tmp_path / "ref_force.bin"
    cand_ok = tmp_path / "cand_ok.bin"
    cand_nan = tmp_path / "cand_nan.bin"
    cand_bad_pe = tmp_path / "cand_bad_pe.bin"

    def _write_force(path: Path, fx_val: float, pe_val: float):
        buf = struct.pack("<i", n)
        buf += struct.pack(f"<{n}d", *([fx_val] * n))
        buf += struct.pack(f"<{n}d", *([0.5] * n))
        buf += struct.pack(f"<{n}d", *([-0.25] * n))
        buf += struct.pack(f"<{n}d", *([pe_val] * n))
        path.write_bytes(buf)

    _write_force(ref_path, 1.25, -10.5)
    _write_force(cand_ok, 1.25, -10.5)
    _write_force(cand_nan, float("nan"), -10.5)
    _write_force(cand_bad_pe, 1.25, 0.0)

    assert gpumd_eval._compare_forces(str(cand_ok), str(ref_path), 1e-5)[0]
    assert not gpumd_eval._compare_forces(str(cand_nan), str(ref_path), 1e-5)[0]
    assert not gpumd_eval._compare_forces(str(cand_bad_pe), str(ref_path), 1e-5)[0]


def test_groth16_prompt_includes_api_without_leaking_solution():
    task_dir = ROOT / "tasks/class4/groth16_prover"
    cfg = load_task_config(str(task_dir / "task.yaml"))
    prompt = build_prompt(str(task_dir), cfg)
    assert "KhGroth16CircuitInput" in prompt
    assert "kh_groth16_prove" in prompt
    sol_body = (task_dir / "solution.cu").read_text()
    assert "groth16_placeholder_warmup_kernel" in sol_body
    assert "groth16_placeholder_warmup_kernel" not in prompt
