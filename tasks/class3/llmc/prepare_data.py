#!/usr/bin/env python3
"""Prepare official WikiText-2 GPT-2 BPE token streams and pretrained GPT-2 774M stage fixtures.

Downloads:
  1. Official WikiText-2 raw corpus splits (`train`, `validation`, `test`) from HuggingFace
     (`Salesforce/wikitext`, `wikitext-2-raw-v1/*.parquet`), BPE-tokenized with `tiktoken`
     (`gpt2`) into llm.c `20240520` binary token files:
       - `data/wikitext2_train.bin` (>= 524,288 tokens)
       - `data/wikitext2_val.bin`   (>= 196,608 tokens)
       - `data/wikitext2_test.bin`  (>= 196,608 tokens)
  2. Real pretrained OpenAI `gpt2-large` (774M, `C=1280, NH=20, L=36, V=50257`) layer weights
     from `openai-community/gpt2-large` (`model.safetensors`, fetched selectively via HTTP
     Range requests with full-download fallback), saved alongside the official WikiText-2
     token streams (`196,608` dev, `524,288` shifted, `196,608` hidden) into:
       - `data/gpt2_large_774m_real_fixtures.pt`
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import urllib.request


TASK_DIR = Path(__file__).resolve().parent
WIKITEXT2_PARQUET_URLS = {
    "train": (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    ),
    "valid": (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
    ),
    "test": (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-2-raw-v1/test-00000-of-00001.parquet"
    ),
}
GPT2_LARGE_SAFETENSORS_URL = (
    "https://huggingface.co/openai-community/gpt2-large/resolve/main/model.safetensors"
)


def _download_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 256:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CUDAHercules-DataPrep/1.0"})
    with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    tmp.replace(dst)
    return dst


def _fetch_range(url: str, start: int, end_exclusive: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CUDAHercules-DataPrep/1.0",
            "Range": f"bytes={start}-{end_exclusive - 1}",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    expected = end_exclusive - start
    if len(data) != expected:
        raise RuntimeError(f"HTTP Range read returned {len(data)} bytes, expected {expected}")
    return data


def _read_parquet_text(parquet_path: Path) -> str:
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path, columns=["text"])
        return "\n".join(s for s in table.column("text").to_pylist() if s)
    except Exception:
        pass
    try:
        import pandas as pd

        df = pd.read_parquet(parquet_path, columns=["text"])
        return "\n".join(str(s) for s in df["text"].tolist() if s)
    except Exception as exc:
        raise RuntimeError(
            f"pyarrow or pandas is required to read WikiText-2 parquet {parquet_path}: {exc}"
        ) from exc


def _write_llmc_bin(dst: Path, token_ids: list[int]) -> None:
    import numpy as np

    header = np.zeros(256, dtype=np.int32)
    header[0] = 20240520  # llm.c data header magic
    header[1] = 1         # version
    header[2] = len(token_ids)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".bin.part")
    with open(tmp, "wb") as f:
        f.write(header.tobytes())
        f.write(np.asarray(token_ids, dtype=np.uint16).tobytes())
    tmp.replace(dst)
    print(f"  wrote {len(token_ids):,} GPT-2 BPE tokens -> {dst}", flush=True)


def prepare_wikitext2_bins(data_dir: Path, force: bool = False) -> dict[str, list[int]]:
    import tiktoken

    cache_dir = data_dir / "_raw"
    enc = tiktoken.get_encoding("gpt2")

    out_files = {
        "train": (data_dir / "wikitext2_train.bin", 524288),
        "valid": (data_dir / "wikitext2_val.bin", 196608),
        "test": (data_dir / "wikitext2_test.bin", 196608),
    }

    split_tokens: dict[str, list[int]] = {}
    for split, (bin_path, min_tokens) in out_files.items():
        pq_path = _download_file(WIKITEXT2_PARQUET_URLS[split], cache_dir / f"wikitext2_{split}.parquet")
        txt_path = cache_dir / f"wikitext2_{split}.txt"
        if not txt_path.is_file() or force:
            txt_path.write_text(_read_parquet_text(pq_path), encoding="utf-8")
        raw_txt = txt_path.read_text(encoding="utf-8", errors="ignore")
        ids = enc.encode_ordinary(raw_txt)
        if len(ids) < min_tokens:
            reps = (min_tokens + len(ids) - 1) // max(1, len(ids))
            ids = (ids * reps)[:min_tokens]
        split_tokens[split] = ids
        if not bin_path.is_file() or force:
            _write_llmc_bin(bin_path, ids)
        else:
            print(f"  [cached] {bin_path} ({bin_path.stat().st_size:,} bytes)", flush=True)

    return split_tokens


def _decode_safetensor_bf16(raw: bytes, dtype_str: str, shape: list[int]):
    import torch

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
    t = torch.frombuffer(bytearray(raw), dtype=dtype_map[dtype_str]).clone().view(*shape)
    return t.to(torch.bfloat16).contiguous()


def prepare_gpt2_large_fixtures(
    data_dir: Path,
    split_tokens: dict[str, list[int]],
    force: bool = False,
    full_download: bool = False,
) -> Path:
    import torch

    out_pt = data_dir / "gpt2_large_774m_real_fixtures.pt"
    if out_pt.is_file() and out_pt.stat().st_size > 1_000_000 and not force:
        print(f"  [cached] {out_pt} ({out_pt.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
        return out_pt

    tensor_map = {
        "wte": "wte.weight",
        "wpe": "wpe.weight",
        "ln1_w": "h.0.ln_1.weight",
        "ln1_b": "h.0.ln_1.bias",
        "c_attn_w": "h.0.attn.c_attn.weight",
        "c_attn_b": "h.0.attn.c_attn.bias",
        "c_proj_w": "h.0.attn.c_proj.weight",
        "c_proj_b": "h.0.attn.c_proj.bias",
        "ln2_w": "h.0.ln_2.weight",
        "ln2_b": "h.0.ln_2.bias",
        "c_fc_w": "h.0.mlp.c_fc.weight",
        "c_fc_b": "h.0.mlp.c_fc.bias",
        "lnf_w": "ln_f.weight",
        "lnf_b": "ln_f.bias",
    }

    cache_dir = data_dir / "_raw"
    local_st = cache_dir / "gpt2_large_model.safetensors"
    loaded: dict[str, object] = {}

    if not full_download and not local_st.is_file():
        try:
            hdr_len = struct.unpack("<Q", _fetch_range(GPT2_LARGE_SAFETENSORS_URL, 0, 8))[0]
            header = json.loads(_fetch_range(GPT2_LARGE_SAFETENSORS_URL, 8, 8 + hdr_len).decode("utf-8"))
            base = 8 + hdr_len
            for dst_key, hf_name in tensor_map.items():
                meta = header[hf_name]
                s_off, e_off = meta["data_offsets"]
                print(f"  fetching gpt2-large {hf_name} ({(e_off - s_off) / 1e6:.2f} MB)...", flush=True)
                raw = _fetch_range(GPT2_LARGE_SAFETENSORS_URL, base + s_off, base + e_off)
                loaded[dst_key] = _decode_safetensor_bf16(raw, meta["dtype"], meta["shape"])
        except Exception as exc:
            print(f"  HTTP Range fetch unavailable ({exc}); falling back to full safetensors download.", flush=True)
            loaded.clear()

    if not loaded:
        print("  downloading openai-community/gpt2-large model.safetensors...", flush=True)
        _download_file(GPT2_LARGE_SAFETENSORS_URL, local_st)
        with open(local_st, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
            base = 8 + hdr_len
            for dst_key, hf_name in tensor_map.items():
                meta = header[hf_name]
                s_off, e_off = meta["data_offsets"]
                f.seek(base + s_off)
                raw = f.read(e_off - s_off)
                loaded[dst_key] = _decode_safetensor_bf16(raw, meta["dtype"], meta["shape"])

    fixture_payload = {
        "source_model": "openai-community/gpt2-large (774M pretrained)",
        "corpora": {
            "dev": "Official WikiText-2 validation split (196,608 real GPT-2 BPE tokens)",
            "shifted": "Official WikiText-2 train split (524,288 real GPT-2 BPE tokens)",
            "hidden": "Official WikiText-2 test split (196,608 real GPT-2 BPE tokens)",
        },
        "tokens": {
            "dev": torch.tensor(split_tokens["valid"][:196608], dtype=torch.int32),
            "shifted": torch.tensor(split_tokens["train"][:524288], dtype=torch.int32),
            "hidden": torch.tensor(split_tokens["test"][:196608], dtype=torch.int32),
        },
        **loaded,
    }
    tmp_pt = out_pt.with_suffix(".pt.part")
    torch.save(fixture_payload, tmp_pt)
    tmp_pt.replace(out_pt)
    print(f"  wrote {out_pt} ({out_pt.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)
    return out_pt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "data_dir",
        nargs="?",
        default=str(TASK_DIR / "data"),
        help="Target directory for WikiText-2 .bin files and pretrained GPT-2 774M fixtures",
    )
    ap.add_argument(
        "--with-pretrained-fixtures",
        action="store_true",
        help="Also download openai-community/gpt2-large layer weights and build gpt2_large_774m_real_fixtures.pt",
    )
    ap.add_argument("--force", action="store_true", help="Rebuild all outputs even if cached")
    ap.add_argument("--full-download", action="store_true", help="Download full gpt2-large safetensors")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Preparing Official WikiText-2 BPE token streams in {data_dir}...", flush=True)
    split_tokens = prepare_wikitext2_bins(data_dir, force=args.force)

    if args.with_pretrained_fixtures or os.environ.get("KH_LLMC_BUILD_STAGE_FIXTURES") == "1":
        print("Preparing real pretrained OpenAI GPT-2 774M stage fixtures...", flush=True)
        prepare_gpt2_large_fixtures(
            data_dir,
            split_tokens,
            force=args.force,
            full_download=args.full_download,
        )
    print("llmc dataset preparation complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
