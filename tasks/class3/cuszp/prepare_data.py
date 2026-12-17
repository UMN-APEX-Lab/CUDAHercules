#!/usr/bin/env python3
"""Download authentic Argonne National Laboratory SDRBench 3D scientific simulation volumes for cuSZp.

Fetches three real open-source 3D scientific simulation datasets into `$HERCULES_DATA_DIR/sdrbench`
(default: `<repo>/data/sdrbench/`):
  1. Hurricane-ISABEL (`100x500x500/{CLOUDf48.bin.f32,Pf48.bin.f32}`, weather simulation, FP32)
  2. EXASKY-NYX (`SDRBENCH-EXASKY-NYX-512x512x512/{temperature.f32,baryon_density.f32}`, cosmology, FP32)
  3. Miranda (`SDRBENCH-Miranda-256x384x384/{pressure.d64,density.d64,velocityx.d64}`, hydrodynamics, FP64)
"""

from __future__ import annotations

import argparse
import gzip
import os
from pathlib import Path
import shutil
import ssl
import tarfile
import urllib.request


TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[2]

DIRECT_HF_FILES: list[tuple[str, int, tuple[str, ...]]] = [
    (
        "SDRBENCH-Miranda-256x384x384/pressure.d64",
        301_989_888,
        ("https://huggingface.co/datasets/sdrbench/miranda/resolve/main/256x384x384/pressure.d64",),
    ),
    (
        "SDRBENCH-Miranda-256x384x384/density.d64",
        301_989_888,
        ("https://huggingface.co/datasets/sdrbench/miranda/resolve/main/256x384x384/density.d64",),
    ),
    (
        "SDRBENCH-Miranda-256x384x384/velocityx.d64",
        301_989_888,
        ("https://huggingface.co/datasets/sdrbench/miranda/resolve/main/256x384x384/velocityx.d64",),
    ),
]

TARBALL_BUNDLES: list[tuple[str, tuple[tuple[str, str, int], ...], tuple[str, ...]]] = [
    (
        "SDRBENCH-Hurricane-ISABEL-100x500x500.tar.gz",
        (
            ("CLOUDf48.bin.f32", "100x500x500/CLOUDf48.bin.f32", 100_000_000),
            ("Pf48.bin.f32", "100x500x500/Pf48.bin.f32", 100_000_000),
        ),
        (
            "https://g-8d6b0.fd635.8443.data.globus.org/ds131.2/Data-Reduction-Repo/raw-data/Hurricane-ISABEL/SDRBENCH-Hurricane-ISABEL-100x500x500.tar.gz",
        ),
    ),
    (
        "SDRBENCH-EXASKY-NYX-512x512x512.tar.gz",
        (
            ("temperature.f32", "SDRBENCH-EXASKY-NYX-512x512x512/temperature.f32", 536_870_912),
            ("baryon_density.f32", "SDRBENCH-EXASKY-NYX-512x512x512/baryon_density.f32", 536_870_912),
        ),
        (
            "https://g-8d6b0.fd635.8443.data.globus.org/ds131.2/Data-Reduction-Repo/raw-data/EXASKY/NYX/SDRBENCH-EXASKY-NYX-512x512x512.tar.gz",
        ),
    ),
]


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CUDAHercules-DataPrep/1.0"})
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=300, context=ctx) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    tmp.replace(dst)


def _extract_wanted_from_tar(tgz_path: Path, out_dir: Path, wanted: tuple[tuple[str, str, int], ...]) -> None:
    with tarfile.open(tgz_path, "r:gz") as tf:
        members = tf.getmembers()
        for suffix, rel_dst, expected_bytes in wanted:
            dst = out_dir / rel_dst
            if dst.is_file() and dst.stat().st_size == expected_bytes:
                continue
            cand = [
                m
                for m in members
                if m.isfile() and (m.name.endswith("/" + suffix) or m.name == suffix or m.name.endswith("/" + suffix + ".gz"))
            ]
            if not cand:
                raise RuntimeError(f"Could not find {suffix} inside {tgz_path}")
            m = cand[0]
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(".part")
            src_f = tf.extractfile(m)
            assert src_f is not None
            if m.name.endswith(".gz"):
                with gzip.GzipFile(fileobj=src_f) as gz_f, open(tmp, "wb") as out:
                    shutil.copyfileobj(gz_f, out, 1 << 20)
            else:
                with open(tmp, "wb") as out:
                    shutil.copyfileobj(src_f, out, 1 << 20)
            if tmp.stat().st_size != expected_bytes:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Extracted {rel_dst} size mismatch: got {tmp.stat().st_size}, expected {expected_bytes}"
                )
            tmp.replace(dst)
            print(f"  [ready] {dst} ({expected_bytes:,} bytes)", flush=True)


def prepare_sdrbench(out_dir: Path, force: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_archives"

    for rel_dst, expected_bytes, urls in DIRECT_HF_FILES:
        dst = out_dir / rel_dst
        if dst.is_file() and dst.stat().st_size == expected_bytes and not force:
            print(f"  [cached] {dst} ({expected_bytes:,} bytes)", flush=True)
            continue
        ok = False
        last_err: Exception | None = None
        for url in urls:
            try:
                print(f"  downloading {rel_dst} from {url}...", flush=True)
                _download(url, dst)
                if dst.stat().st_size == expected_bytes:
                    print(f"  [ready] {dst} ({expected_bytes:,} bytes)", flush=True)
                    ok = True
                    break
            except Exception as exc:
                last_err = exc
        if not ok:
            raise RuntimeError(f"Failed to download {rel_dst}: {last_err}")

    for archive_name, wanted, urls in TARBALL_BUNDLES:
        if not force and all((out_dir / rel_dst).is_file() and (out_dir / rel_dst).stat().st_size == sz for _, rel_dst, sz in wanted):
            for _, rel_dst, sz in wanted:
                print(f"  [cached] {out_dir / rel_dst} ({sz:,} bytes)", flush=True)
            continue
        tgz_path = cache_dir / archive_name
        if not tgz_path.is_file() or force:
            ok = False
            last_err = None
            for url in urls:
                try:
                    print(f"  downloading {archive_name} from {url}...", flush=True)
                    _download(url, tgz_path)
                    ok = True
                    break
                except Exception as exc:
                    last_err = exc
            if not ok:
                raise RuntimeError(f"Failed to download {archive_name}: {last_err}")
        _extract_wanted_from_tar(tgz_path, out_dir, wanted)


def main() -> int:
    default_root = Path(os.environ.get("HERCULES_DATA_DIR") or (REPO_ROOT / "data"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=default_root / "sdrbench",
        help="Target directory for SDRBench volumes (default: $HERCULES_DATA_DIR/sdrbench)",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = ap.parse_args()

    print(f"Preparing Argonne National Laboratory SDRBench 3D scientific datasets in {args.out}...", flush=True)
    prepare_sdrbench(args.out, force=args.force)
    print("cuSZp SDRBench dataset preparation complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
