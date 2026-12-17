#!/usr/bin/env python3
"""Prepare authentic converged PySCF RHF-CCSD molecular & PubChem 3D pharmaceutical datasets (.exabin).

Downloads 3D molecular structures from the NCBI PubChem REST API:
  - Caffeine (CID 2519):  PubChem_Caffeine_6_31g.exabin  (1,000,000 CCSD(T) grid blocks)
  - Ibuprofen (CID 3672): PubChem_Ibuprofen_6_31g.exabin (700,000 non-aligned CCSD(T) grid blocks)
  - Aspirin (CID 2244):   PubChem_Aspirin_6_31g.exabin   (729,000 CCSD(T) grid blocks)
alongside four real small-molecule multi-spin verification systems:
  - H2O / aug-cc-pVDZ:    H2O_aug_cc_pvdz.exabin
  - CH3OH / cc-pVDZ:      CH3OH_cc_pvdz.exabin
  - C6H6 / 6-31G:         C6H6_6_31g.exabin
  - HCONH2 / cc-pVDZ:     HCONH2_cc_pvdz.exabin

Runs strictly on CPU via PySCF (RHF + converged CCSD + exact 2-electron MO integral
anti-symmetrization + Sz spin-conservation execution masks) and writes `EXA1` binary
fixtures into `tasks/class3/exachem_ccsd_t/data/` (or `--out`).
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import time
import urllib.request


TASK_DIR = Path(__file__).resolve().parent
PUBCHEM_CIDS = {
    "caffeine_2519.sdf": 2519,
    "ibuprofen_3672.sdf": 3672,
    "aspirin_2244.sdf": 2244,
}


def _fetch_pubchem_sdf(sdf_name: str, cache_dir: Path) -> Path:
    dst = cache_dir / sdf_name
    if dst.is_file() and dst.stat().st_size > 256:
        return dst
    cid = PUBCHEM_CIDS[sdf_name]
    urls = [
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/record/SDF?record_type=3d",
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/SDF",
    ]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".sdf.part")
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CUDAHercules-DataPrep/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out, 1 << 18)
            if tmp.stat().st_size > 256:
                tmp.replace(dst)
                return dst
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download PubChem CID {cid} ({sdf_name}): {last_err}")


def _load_sdf_atoms(sdf_path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    lines = sdf_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    nat = int(lines[3][:3])
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for i in range(4, 4 + nat):
        parts = lines[i].split()
        x, y, z, elem = float(parts[0]), float(parts[1]), float(parts[2]), parts[3]
        atoms.append((elem, (x, y, z)))
    return atoms


def _benzene_atoms() -> list[tuple[str, tuple[float, float, float]]]:
    r_cc = 1.397
    r_ch = 2.481
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for k in range(6):
        ang = k * math.pi / 3.0
        atoms.append(("C", (r_cc * math.cos(ang), r_cc * math.sin(ang), 0.0)))
        atoms.append(("H", (r_ch * math.cos(ang), r_ch * math.sin(ang), 0.0)))
    return atoms


SMALL_MOLECULE_GEOMETRIES: dict[str, object] = {
    "H2O": [
        ("O", (0.0000, 0.0000, 0.1173)),
        ("H", (0.0000, 0.7572, -0.4692)),
        ("H", (0.0000, -0.7572, -0.4692)),
    ],
    "CH3OH": [
        ("C", (-0.748, -0.015, 0.024)),
        ("O", (0.558, 0.420, -0.278)),
        ("H", (0.716, 1.093, 0.391)),
        ("H", (-1.294, 0.599, -0.698)),
        ("H", (-1.116, -1.044, 0.002)),
        ("H", (-0.916, 0.378, 1.035)),
    ],
    "C6H6": _benzene_atoms(),
    "HCONH2": [
        ("C", (0.0000, 0.4040, 0.0000)),
        ("O", (1.1860, 0.6710, 0.0000)),
        ("N", (-1.0160, -0.5110, 0.0000)),
        ("H", (-0.3620, 1.4480, 0.0000)),
        ("H", (-1.9760, -0.2070, 0.0000)),
        ("H", (-0.7930, -1.4930, 0.0000)),
    ],
}


def build_exabin(
    out_path: Path,
    atoms: object,
    basis_name: str,
    occ_tile_sizes: list[int],
    vir_tile_sizes: list[int],
    macro_tiles: tuple[int, int, int, int, int, int],
    force: bool = False,
) -> None:
    if out_path.is_file() and out_path.stat().st_size > 1024 and not force:
        print(f"  [cached] {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        return

    import numpy as np
    from pyscf import ao2mo, cc, gto, lib, scf

    lib.num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    t0 = time.time()

    mol = gto.M(atom=atoms, basis=basis_name, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-10)
    assert mf.converged, f"PySCF RHF failed to converge for {out_path.name}"

    nocc_full = mol.nelectron // 2
    nmo = mol.nao_nr()
    n_active_occ = sum(occ_tile_sizes)
    n_freeze = nocc_full - n_active_occ
    assert n_freeze >= 0, f"Invalid active occupied count {n_active_occ} > {nocc_full}"
    nvir = nmo - nocc_full

    if sum(vir_tile_sizes) != nvir:
        auto_tiles = list(vir_tile_sizes[:-1])
        rem = nvir - sum(auto_tiles)
        assert rem > 0, f"vir_tile_sizes {vir_tile_sizes} exceed nvir={nvir}"
        while rem > 40:
            auto_tiles.append(40)
            rem -= 40
        auto_tiles.append(rem)
        vir_tile_sizes = auto_tiles

    mycc = cc.CCSD(mf, frozen=list(range(n_freeze)) if n_freeze > 0 else None)
    mycc.conv_tol = 1e-8
    mycc.run()
    assert mycc.converged, f"PySCF CCSD failed to converge for {out_path.name}"

    t1_rhf = np.asarray(mycc.t1, dtype=np.float64)
    t2_rhf = np.asarray(mycc.t2, dtype=np.float64)
    c_occ = np.asarray(mf.mo_coeff[:, n_freeze:nocc_full], dtype=np.float64)
    c_vir = np.asarray(mf.mo_coeff[:, nocc_full:], dtype=np.float64)
    ev_occ = np.asarray(mf.mo_energy[n_freeze:nocc_full], dtype=np.float64)
    ev_vir = np.asarray(mf.mo_energy[nocc_full:], dtype=np.float64)

    o_dim = n_active_occ
    v_dim = nvir
    eri_ovov = ao2mo.general(mol, (c_occ, c_vir, c_occ, c_vir), compact=False).reshape(o_dim, v_dim, o_dim, v_dim)
    eri_ooov = ao2mo.general(mol, (c_occ, c_occ, c_occ, c_vir), compact=False).reshape(o_dim, o_dim, o_dim, v_dim)
    eri_ovvv = ao2mo.general(mol, (c_occ, c_vir, c_vir, c_vir), compact=False).reshape(o_dim, v_dim, v_dim, v_dim)

    nto = len(occ_tile_sizes)
    ntv = len(vir_tile_sizes)
    noab = 2 * nto
    nvab = 2 * ntv
    k_range = list(occ_tile_sizes) + list(occ_tile_sizes) + list(vir_tile_sizes) + list(vir_tile_sizes)
    k_spin = [1] * nto + [2] * nto + [1] * ntv + [2] * ntv

    o_offs: list[tuple[int, int]] = []
    acc = 0
    for s in occ_tile_sizes:
        o_offs.append((acc, acc + s))
        acc += s
    v_offs: list[tuple[int, int]] = []
    acc = 0
    for s in vir_tile_sizes:
        v_offs.append((acc, acc + s))
        acc += s

    def tile_slice(b: int) -> slice:
        if b < noab:
            lo, hi = o_offs[b % nto]
            return slice(lo, hi)
        lo, hi = v_offs[(b - noab) % ntv]
        return slice(lo, hi)

    def tile_evl(b: int) -> np.ndarray:
        sl = tile_slice(b)
        return ev_occ[sl] if b < noab else ev_vir[sl]

    t_h1b, t_h2b, t_h3b, t_p4b, t_p5b, t_p6b = macro_tiles
    h1, h2, h3 = k_range[t_h1b], k_range[t_h2b], k_range[t_h3b]
    p4, p5, p6 = k_range[t_p4b], k_range[t_p5b], k_range[t_p6b]
    h7b_dims = [k_range[b] for b in range(noab)]
    p7b_dims = [k_range[noab + b] for b in range(nvab)]
    max_hdim = max(h1, h2, h3, *h7b_dims)
    max_pdim = max(p4, p5, p6, *p7b_dims)
    max_evl = max(max_hdim, max_pdim)

    def get_t1_hp(hb: int, pb: int) -> np.ndarray:
        if k_spin[hb] != k_spin[pb]:
            return np.zeros((k_range[hb], k_range[pb]), dtype=np.float64)
        return np.ascontiguousarray(t1_rhf[tile_slice(hb), tile_slice(pb)])

    def get_t2_spin(pab: int, pbb: int, hib: int, hjb: int) -> np.ndarray:
        sa, sb, si, sj = k_spin[pab], k_spin[pbb], k_spin[hib], k_spin[hjb]
        shape = (k_range[pab], k_range[pbb], k_range[hib], k_range[hjb])
        if sa + sb != si + sj:
            return np.zeros(shape, dtype=np.float64)
        sla, slb, sli, slj = tile_slice(pab), tile_slice(pbb), tile_slice(hib), tile_slice(hjb)
        if sa == sb == si == sj:
            sub1 = t2_rhf[sli, slj, sla, slb].transpose(2, 3, 0, 1)
            sub2 = t2_rhf[sli, slj, slb, sla].transpose(3, 2, 0, 1)
            return sub1 - sub2
        if sa == si and sb == sj:
            return t2_rhf[sli, slj, sla, slb].transpose(2, 3, 0, 1)
        return -t2_rhf[slj, sli, sla, slb].transpose(2, 3, 1, 0)

    def get_v2_ijab(h3b: int, h2b: int, p6b: int, p5b: int) -> np.ndarray:
        s3, s2, s6, s5 = k_spin[h3b], k_spin[h2b], k_spin[p6b], k_spin[p5b]
        sl3, sl2, sl6, sl5 = tile_slice(h3b), tile_slice(h2b), tile_slice(p6b), tile_slice(p5b)
        out = np.zeros((k_range[h3b], k_range[h2b], k_range[p6b], k_range[p5b]), dtype=np.float64)
        if s3 == s6 and s2 == s5:
            out += eri_ovov[sl3, sl6, sl2, sl5].transpose(0, 2, 1, 3)
        if s3 == s5 and s2 == s6:
            out -= eri_ovov[sl3, sl5, sl2, sl6].transpose(0, 2, 3, 1)
        return out

    def get_v2_ijka(h2b: int, h3b: int, h7b: int, p6b: int) -> np.ndarray:
        s2, s3, s7, s6 = k_spin[h2b], k_spin[h3b], k_spin[h7b], k_spin[p6b]
        sl2, sl3, sl7, sl6 = tile_slice(h2b), tile_slice(h3b), tile_slice(h7b), tile_slice(p6b)
        out = np.zeros((k_range[h2b], k_range[h3b], k_range[h7b], k_range[p6b]), dtype=np.float64)
        if s2 == s7 and s3 == s6:
            out += eri_ooov[sl2, sl7, sl3, sl6].transpose(0, 2, 1, 3)
        if s2 == s6 and s3 == s7:
            out -= eri_ooov[sl3, sl7, sl2, sl6].transpose(2, 0, 1, 3)
        return out

    def get_v2_iabc(h3b: int, p7b: int, p5b: int, p6b: int) -> np.ndarray:
        s3, s7, s5, s6 = k_spin[h3b], k_spin[p7b], k_spin[p5b], k_spin[p6b]
        sl3, sl7, sl5, sl6 = tile_slice(h3b), tile_slice(p7b), tile_slice(p5b), tile_slice(p6b)
        out = np.zeros((k_range[h3b], k_range[p7b], k_range[p5b], k_range[p6b]), dtype=np.float64)
        if s3 == s5 and s7 == s6:
            out += eri_ovvv[sl3, sl5, sl7, sl6].transpose(0, 2, 1, 3)
        if s3 == s6 and s7 == s5:
            out -= eri_ovvv[sl3, sl6, sl7, sl5].transpose(0, 2, 3, 1)
        return out

    ref_tuple = (t_p4b, t_p5b, t_p6b, t_h1b, t_h2b, t_h3b)

    def dedup9(arr9):
        res = list(arr9)
        for i in range(8):
            if res[i] is not None:
                for j in range(i + 1, 9):
                    if res[j] == res[i]:
                        res[j] = None
        return res

    a3_s1 = dedup9([
        (t_p4b, t_p5b, t_p6b, t_h1b, t_h2b, t_h3b),
        (t_p4b, t_p5b, t_p6b, t_h2b, t_h1b, t_h3b),
        (t_p4b, t_p5b, t_p6b, t_h3b, t_h1b, t_h2b),
        (t_p5b, t_p4b, t_p6b, t_h1b, t_h2b, t_h3b),
        (t_p5b, t_p4b, t_p6b, t_h2b, t_h1b, t_h3b),
        (t_p5b, t_p4b, t_p6b, t_h3b, t_h1b, t_h2b),
        (t_p6b, t_p4b, t_p5b, t_h1b, t_h2b, t_h3b),
        (t_p6b, t_p4b, t_p5b, t_h2b, t_h1b, t_h3b),
        (t_p6b, t_p4b, t_p5b, t_h3b, t_h1b, t_h2b),
    ])
    exec_s1 = [-1] * 9
    s1_t1_blocks, s1_v2_blocks = [], []
    md_s1_t1 = max_pdim * max_hdim
    md_s1_v2 = max_pdim * max_pdim * max_hdim * max_hdim
    for tup in a3_s1:
        if tup is None:
            continue
        p4b, p5b, p6b, h1b, h2b, h3b = tup
        if not (p5b <= p6b and h2b <= h3b):
            continue
        if sum(k_spin[x] for x in tup) == 12:
            continue
        if k_spin[p4b] + k_spin[p5b] + k_spin[p6b] != k_spin[h1b] + k_spin[h2b] + k_spin[h3b]:
            continue
        if k_spin[p4b] != k_spin[h1b]:
            continue
        idx_off = len(s1_t1_blocks)
        perms = [
            (p4b, p5b, p6b, h1b, h2b, h3b), (p4b, p5b, p6b, h2b, h1b, h3b), (p4b, p5b, p6b, h2b, h3b, h1b),
            (p5b, p4b, p6b, h1b, h2b, h3b), (p5b, p4b, p6b, h2b, h1b, h3b), (p5b, p4b, p6b, h2b, h3b, h1b),
            (p5b, p6b, p4b, h1b, h2b, h3b), (p5b, p6b, p4b, h2b, h1b, h3b), (p5b, p6b, p4b, h2b, h3b, h1b),
        ]
        for k, pt in enumerate(perms):
            if ref_tuple == pt:
                exec_s1[k] = idx_off
        bt1 = np.zeros(md_s1_t1, dtype=np.float64)
        arr_t1 = get_t1_hp(h1b, p4b).reshape(-1)
        bt1[: len(arr_t1)] = arr_t1
        s1_t1_blocks.append(bt1)

        bv2 = np.zeros(md_s1_v2, dtype=np.float64)
        arr_v2 = get_v2_ijab(h3b, h2b, p6b, p5b).transpose(3, 2, 1, 0).reshape(-1)
        bv2[: len(arr_v2)] = arr_v2
        s1_v2_blocks.append(bv2)

    a3_d1 = dedup9([
        (t_p4b, t_p5b, t_p6b, t_h1b, t_h2b, t_h3b),
        (t_p4b, t_p5b, t_p6b, t_h2b, t_h1b, t_h3b),
        (t_p4b, t_p5b, t_p6b, t_h3b, t_h1b, t_h2b),
        (t_p5b, t_p6b, t_p4b, t_h1b, t_h2b, t_h3b),
        (t_p5b, t_p6b, t_p4b, t_h2b, t_h1b, t_h3b),
        (t_p5b, t_p6b, t_p4b, t_h3b, t_h1b, t_h2b),
        (t_p4b, t_p6b, t_p5b, t_h1b, t_h2b, t_h3b),
        (t_p4b, t_p6b, t_p5b, t_h2b, t_h1b, t_h3b),
        (t_p4b, t_p6b, t_p5b, t_h3b, t_h1b, t_h2b),
    ])
    exec_d1 = [-1] * (9 * noab)
    d1_t2_blocks, d1_v2_blocks = [], []
    md_d1_t2 = max_pdim * max_pdim * max_hdim * max_hdim
    md_d1_v2 = max_pdim * max_hdim * max_hdim * max_hdim
    for tup in a3_d1:
        if tup is None:
            continue
        p4b, p5b, p6b, h1b, h2b, h3b = tup
        if not (p4b <= p5b and h2b <= h3b):
            continue
        if sum(k_spin[x] for x in tup) == 12:
            continue
        if k_spin[p4b] + k_spin[p5b] + k_spin[p6b] != k_spin[h1b] + k_spin[h2b] + k_spin[h3b]:
            continue
        perms = [
            (p4b, p5b, p6b, h1b, h2b, h3b), (p4b, p5b, p6b, h2b, h1b, h3b), (p4b, p5b, p6b, h2b, h3b, h1b),
            (p6b, p4b, p5b, h1b, h2b, h3b), (p6b, p4b, p5b, h2b, h1b, h3b), (p6b, p4b, p5b, h2b, h3b, h1b),
            (p4b, p6b, p5b, h1b, h2b, h3b), (p4b, p6b, p5b, h2b, h1b, h3b), (p4b, p6b, p5b, h2b, h3b, h1b),
        ]
        for h7b in range(noab):
            if k_spin[p4b] + k_spin[p5b] != k_spin[h1b] + k_spin[h7b]:
                continue
            if not (h7b <= p6b):
                continue
            idx_off = len(d1_t2_blocks)
            for k, pt in enumerate(perms):
                if ref_tuple == pt:
                    exec_d1[h7b * 9 + k] = idx_off
            bt2 = np.zeros(md_d1_t2, dtype=np.float64)
            arr_t2 = get_t2_spin(p4b, p5b, h1b, h7b).transpose(2, 1, 0, 3).reshape(-1)
            bt2[: len(arr_t2)] = arr_t2
            d1_t2_blocks.append(bt2)

            bv2 = np.zeros(md_d1_v2, dtype=np.float64)
            arr_v2 = get_v2_ijka(h2b, h3b, h7b, p6b).transpose(2, 3, 0, 1).reshape(-1)
            bv2[: len(arr_v2)] = arr_v2
            d1_v2_blocks.append(bv2)

    a3_d2 = dedup9([
        (t_p4b, t_p5b, t_p6b, t_h1b, t_h2b, t_h3b),
        (t_p4b, t_p5b, t_p6b, t_h2b, t_h3b, t_h1b),
        (t_p4b, t_p5b, t_p6b, t_h1b, t_h3b, t_h2b),
        (t_p5b, t_p4b, t_p6b, t_h1b, t_h2b, t_h3b),
        (t_p5b, t_p4b, t_p6b, t_h2b, t_h3b, t_h1b),
        (t_p5b, t_p4b, t_p6b, t_h1b, t_h3b, t_h2b),
        (t_p6b, t_p4b, t_p5b, t_h1b, t_h2b, t_h3b),
        (t_p6b, t_p4b, t_p5b, t_h2b, t_h3b, t_h1b),
        (t_p6b, t_p4b, t_p5b, t_h1b, t_h3b, t_h2b),
    ])
    exec_d2 = [-1] * (9 * nvab)
    d2_t2_blocks, d2_v2_blocks = [], []
    md_d2_t2 = max_pdim * max_pdim * max_hdim * max_hdim
    md_d2_v2 = max_pdim * max_pdim * max_pdim * max_hdim
    for tup in a3_d2:
        if tup is None:
            continue
        p4b, p5b, p6b, h1b, h2b, h3b = tup
        if not (p5b <= p6b and h1b <= h2b):
            continue
        if sum(k_spin[x] for x in tup) == 12:
            continue
        if k_spin[p4b] + k_spin[p5b] + k_spin[p6b] != k_spin[h1b] + k_spin[h2b] + k_spin[h3b]:
            continue
        perms = [
            (p4b, p5b, p6b, h1b, h2b, h3b), (p4b, p5b, p6b, h3b, h1b, h2b), (p4b, p5b, p6b, h1b, h3b, h2b),
            (p5b, p4b, p6b, h1b, h2b, h3b), (p5b, p4b, p6b, h3b, h1b, h2b), (p5b, p4b, p6b, h1b, h3b, h2b),
            (p5b, p6b, p4b, h1b, h2b, h3b), (p5b, p6b, p4b, h3b, h1b, h2b), (p5b, p6b, p4b, h1b, h3b, h2b),
        ]
        for v_idx in range(nvab):
            p7b = noab + v_idx
            if k_spin[p4b] + k_spin[p7b] != k_spin[h1b] + k_spin[h2b]:
                continue
            if not (h3b <= p7b):
                continue
            idx_off = len(d2_t2_blocks)
            for k, pt in enumerate(perms):
                if ref_tuple == pt:
                    exec_d2[v_idx * 9 + k] = idx_off
            bt2 = np.zeros(md_d2_t2, dtype=np.float64)
            arr_t2 = get_t2_spin(p4b, p7b, h1b, h2b).transpose(3, 2, 0, 1).reshape(-1)
            bt2[: len(arr_t2)] = arr_t2
            d2_t2_blocks.append(bt2)

            bv2 = np.zeros(md_d2_v2, dtype=np.float64)
            arr_v2 = get_v2_iabc(h3b, p7b, p5b, p6b).transpose(2, 3, 0, 1).reshape(-1)
            bv2[: len(arr_v2)] = arr_v2
            d2_v2_blocks.append(bv2)

    ns1, nd1, nd2 = len(s1_t1_blocks), len(d1_t2_blocks), len(d2_t2_blocks)
    assert ns1 > 0 and nd1 > 0 and nd2 > 0, f"Empty spin blocks for {out_path.name}"

    evl_vecs = []
    for tb in [t_h1b, t_h2b, t_h3b, t_p4b, t_p5b, t_p6b]:
        ev = np.zeros(max_evl, dtype=np.float64)
        src = tile_evl(tb)
        ev[: len(src)] = src
        evl_vecs.append(ev)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".exabin.part")
    with open(tmp, "wb") as fp:
        fp.write(b"EXA1")
        fp.write(struct.pack("<11i", noab, nvab, h1, h2, h3, p4, p5, p6, ns1, nd1, nd2))
        fp.write(struct.pack("<d", float(mycc.e_corr)))
        fp.write(struct.pack(f"<{noab}i", *h7b_dims))
        fp.write(struct.pack(f"<{nvab}i", *p7b_dims))
        fp.write(struct.pack("<9i", *exec_s1))
        fp.write(struct.pack(f"<{9 * noab}i", *exec_d1))
        fp.write(struct.pack(f"<{9 * nvab}i", *exec_d2))
        for ev in evl_vecs:
            fp.write(ev.tobytes(order="C"))
        fp.write(np.concatenate(s1_t1_blocks).tobytes(order="C"))
        fp.write(np.concatenate(s1_v2_blocks).tobytes(order="C"))
        fp.write(np.concatenate(d1_t2_blocks).tobytes(order="C"))
        fp.write(np.concatenate(d1_v2_blocks).tobytes(order="C"))
        fp.write(np.concatenate(d2_t2_blocks).tobytes(order="C"))
        fp.write(np.concatenate(d2_v2_blocks).tobytes(order="C"))
    tmp.replace(out_path)

    cd = lambda x: (x + 3) // 4
    nblks = cd(h3) * cd(h2) * cd(h1) * cd(p6) * cd(p5) * cd(p4)
    print(
        f"  [built] {out_path.name:32s} O={o_dim:2d} V={v_dim:3d} "
        f"h=({h1},{h2},{h3}) p=({p4},{p5},{p6}) numBlks={nblks:7d} "
        f"size={out_path.stat().st_size / (1024 * 1024):6.1f} MB ({time.time() - t0:.1f}s)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=TASK_DIR / "data",
        help="Output directory for .exabin datasets (default: tasks/class3/exachem_ccsd_t/data)",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=TASK_DIR / "data" / "_pubchem_sdf",
        help="Cache directory for downloaded PubChem 3D SDF files",
    )
    ap.add_argument("--small-only", action="store_true", help="Build only the 4 small verification molecules")
    ap.add_argument("--force", action="store_true", help="Rebuild all .exabin files even if cached")
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Preparing ExaChem converged PySCF RHF-CCSD molecular datasets...", flush=True)
    build_exabin(
        out_dir / "H2O_aug_cc_pvdz.exabin",
        SMALL_MOLECULE_GEOMETRIES["H2O"],
        "aug-cc-pvdz",
        [4],
        [18, 18],
        (0, 1, 0, 2, 3, 4),
        force=args.force,
    )
    build_exabin(
        out_dir / "CH3OH_cc_pvdz.exabin",
        SMALL_MOLECULE_GEOMETRIES["CH3OH"],
        "cc-pvdz",
        [4, 3],
        [20, 19],
        (0, 1, 2, 4, 5, 6),
        force=args.force,
    )
    build_exabin(
        out_dir / "C6H6_6_31g.exabin",
        SMALL_MOLECULE_GEOMETRIES["C6H6"],
        "6-31g",
        [8, 7],
        [23, 22],
        (0, 1, 2, 4, 5, 6),
        force=args.force,
    )
    build_exabin(
        out_dir / "HCONH2_cc_pvdz.exabin",
        SMALL_MOLECULE_GEOMETRIES["HCONH2"],
        "cc-pvdz",
        [5, 4],
        [23, 22],
        (0, 1, 2, 4, 5, 6),
        force=args.force,
    )

    if not args.small_only:
        caffeine_atoms = _load_sdf_atoms(_fetch_pubchem_sdf("caffeine_2519.sdf", args.cache_dir))
        ibuprofen_atoms = _load_sdf_atoms(_fetch_pubchem_sdf("ibuprofen_3672.sdf", args.cache_dir))
        aspirin_atoms = _load_sdf_atoms(_fetch_pubchem_sdf("aspirin_2244.sdf", args.cache_dir))

        build_exabin(
            out_dir / "PubChem_Caffeine_6_31g.exabin",
            caffeine_atoms,
            "6-31g",
            [37],
            [40, 40, 15],
            (0, 0, 1, 2, 3, 5),
            force=args.force,
        )
        build_exabin(
            out_dir / "PubChem_Ibuprofen_6_31g.exabin",
            ibuprofen_atoms,
            "6-31g",
            [40],
            [40, 40, 27, 8],
            (0, 0, 1, 2, 3, 8),
            force=args.force,
        )
        build_exabin(
            out_dir / "PubChem_Aspirin_6_31g.exabin",
            aspirin_atoms,
            "6-31g",
            [34],
            [40, 40, 6],
            (0, 0, 1, 2, 3, 5),
            force=args.force,
        )

    print("ExaChem dataset preparation complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
