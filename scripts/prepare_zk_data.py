#!/usr/bin/env python3
"""Download authentic PSE Ethereum Foundation Semaphore v4 BN254 Groth16 .zkey artifacts.

Downloads production Montgomery-encoded BN254 ceremony SRS & R1CS proving keys:
  - `semaphore_20_zkey.zkey` (2^13 domain, ~3.87 MB)
  - `semaphore_32_zkey.zkey` (2^14 domain, ~5.84 MB)
from official Privacy & Scaling Explorations (PSE) public mirrors into:
  $HERCULES_DATA_DIR/zk/  (default: `<repo>/data/zk/`)

Used by both `tasks/class3/icicle_zk` and `tasks/class4/groth16_prover`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import urllib.request


ROOT = Path(__file__).resolve().parents[1]

ZKEY_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "semaphore_20_zkey.zkey": (
        "https://snark-artifacts.pse.dev/semaphore/4.0.0/semaphore-20.zkey",
        "https://www.trusted-setup-pse.org/semaphore/20/semaphore.zkey",
    ),
    "semaphore_32_zkey.zkey": (
        "https://snark-artifacts.pse.dev/semaphore/4.0.0/semaphore-32.zkey",
        "https://www.trusted-setup-pse.org/semaphore/32/semaphore.zkey",
    ),
}


def _verify_zkey_header(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 100_000:
        return False
    with open(path, "rb") as f:
        magic = f.read(4)
    return magic == b"zkey"


def download_zkeys(out_dir: Path, force: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, urls in ZKEY_ARTIFACTS.items():
        dst = out_dir / fname
        if _verify_zkey_header(dst) and not force:
            print(f"  [cached] {dst} ({dst.stat().st_size:,} bytes)", flush=True)
            continue
        tmp = dst.with_suffix(".zkey.part")
        last_err: Exception | None = None
        ok = False
        for url in urls:
            try:
                print(f"  downloading {fname} from {url}...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "CUDAHercules-DataPrep/1.0"})
                with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
                    shutil.copyfileobj(resp, out, 1 << 20)
                if _verify_zkey_header(tmp):
                    tmp.replace(dst)
                    print(f"  [ready] {dst} ({dst.stat().st_size:,} bytes)", flush=True)
                    ok = True
                    break
                tmp.unlink(missing_ok=True)
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
        if not ok:
            raise RuntimeError(f"Failed to download valid .zkey artifact {fname}: {last_err}")


def main() -> int:
    default_root = Path(os.environ.get("HERCULES_DATA_DIR") or (ROOT / "data"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=default_root / "zk",
        help="Output directory for PSE Semaphore .zkey files (default: $HERCULES_DATA_DIR/zk)",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if valid .zkey files exist")
    args = ap.parse_args()

    print(f"Preparing PSE Ethereum Foundation Semaphore v4 .zkey artifacts in {args.out}...", flush=True)
    download_zkeys(args.out, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
