#!/usr/bin/env python3
"""Prepare authentic pretrained Mamba-2 2.7B sequence projection banks for Hopper TK tasks.

Downloads pretrained weights from `AntonV/mamba2-2.7b-hf` (`model.safetensors`) and three
real open-source text/code corpora:
  1. TinyShakespeare (`karpathy/char-rnn`)
  2. Official WikiText-2 (`Salesforce/wikitext`)
  3. Real CUDA/C++ source files from this repository

Runs the Mamba-2 2.7B embedding, RMSNorm, input projection, causal depthwise Conv1d + SiLU,
and selective state-space decay (`dt`, `A`) on CPU to produce the `MMB2` binary fixture:
  $HERCULES_DATA_DIR/sequence_models/mamba2_2.7b_real_projections.bin
(default: `<repo>/data/sequence_models/mamba2_2.7b_real_projections.bin`).

The Hopper `tk_mamba2`, `tk_linear_attention`, `tk_based`, and `tk_hedgehog` harnesses load
this projection bank automatically when present and fall back to device-generated heavy-tailed
selective-decay distributions when running offline.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
MAMBA2_MODEL_URL = "https://huggingface.co/AntonV/mamba2-2.7b-hf/resolve/main/model.safetensors"
MAMBA2_TOKENIZER_URL = "https://huggingface.co/AntonV/mamba2-2.7b-hf/resolve/main/tokenizer.json"
TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
WIKITEXT2_VAL_PARQUET_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-2-raw-v1/validation-00000-of-00001.parquet"
)
WIKITEXT2_TRAIN_PARQUET_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-2-raw-v1/train-00000-of-00001.parquet"
)

T_BANK = 32768
H_BANK = 80
D_MODEL = 2560
D_INNER = 5120
D_STATE = 128
HEADDIM = 64
CONV_KERNEL = 4


def _download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "CUDAHercules-DataPrep/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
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


def _decode_safetensor_bytes(raw: bytes, dtype_str: str, shape: list[int]):
    import torch

    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
    }
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
    arr = torch.frombuffer(bytearray(raw), dtype=dtype_map[dtype_str]).clone()
    return arr.view(*shape).float()


def _load_mamba2_layer_weights(cache_dir: Path, layer_idx: int, full_download: bool) -> dict[str, object]:
    prefix = f"backbone.layers.{layer_idx}"
    wanted = [
        "backbone.embeddings.weight",
        f"{prefix}.norm.weight",
        f"{prefix}.mixer.in_proj.weight",
        f"{prefix}.mixer.conv1d.weight",
        f"{prefix}.mixer.conv1d.bias",
        f"{prefix}.mixer.dt_bias",
        f"{prefix}.mixer.A_log",
    ]
    local_st = cache_dir / "mamba2_2.7b_model.safetensors"
    if not full_download and not local_st.exists():
        try:
            hdr_len = struct.unpack("<Q", _fetch_range(MAMBA2_MODEL_URL, 0, 8))[0]
            header = json.loads(_fetch_range(MAMBA2_MODEL_URL, 8, 8 + hdr_len).decode("utf-8"))
            base = 8 + hdr_len
            tensors = {}
            for name in wanted:
                meta = header[name]
                s_off, e_off = meta["data_offsets"]
                print(f"  fetching tensor {name} ({(e_off - s_off) / 1e6:.2f} MB)...", flush=True)
                raw = _fetch_range(MAMBA2_MODEL_URL, base + s_off, base + e_off)
                tensors[name] = _decode_safetensor_bytes(raw, meta["dtype"], meta["shape"])
            return tensors
        except Exception as exc:
            print(f"  HTTP Range fetch unavailable ({exc}); falling back to full download.", flush=True)

    print("  downloading Mamba-2 2.7B safetensors...", flush=True)
    _download_file(MAMBA2_MODEL_URL, local_st)
    with open(local_st, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        tensors = {}
        for name in wanted:
            meta = header[name]
            s_off, e_off = meta["data_offsets"]
            f.seek(base + s_off)
            raw = f.read(e_off - s_off)
            tensors[name] = _decode_safetensor_bytes(raw, meta["dtype"], meta["shape"])
    return tensors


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
            f"pyarrow or pandas is required to read WikiText parquet {parquet_path}: {exc}"
        ) from exc


def _collect_cuda_code_corpus() -> str:
    chunks: list[str] = []
    search_roots = [
        ROOT / "tasks" / "class1",
        ROOT / "tasks" / "class2",
        ROOT / "tasks" / "class3",
    ]
    total_chars = 0
    for sroot in search_roots:
        if not sroot.exists():
            continue
        for p in sorted(sroot.rglob("*")):
            if p.suffix in {".cu", ".cuh", ".cpp", ".h"} and p.is_file() and p.stat().st_size < 200_000:
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                chunks.append(txt)
                total_chars += len(txt)
                if total_chars >= 400_000:
                    return "\n".join(chunks)
    return "\n".join(chunks)


def _tokenize_segment(text: str, length: int, tok_path: Path | None) -> list[int]:
    ids: list[int] = []
    if tok_path is not None and tok_path.exists():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tok_path))
            ids = tok.encode(text).ids
        except Exception:
            ids = []
    if not ids:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode_ordinary(text)
    if not ids:
        raise RuntimeError("Failed to tokenize text corpus segment")
    while len(ids) < length:
        ids = ids + ids
    return ids[:length]


def build_projection_bank(out_path: Path, cache_dir: Path, layer_idx: int = 32, full_download: bool = False) -> None:
    import torch
    import torch.nn.functional as F

    cache_dir.mkdir(parents=True, exist_ok=True)
    shakespeare_txt = _download_file(TINY_SHAKESPEARE_URL, cache_dir / "tinyshakespeare.txt").read_text(
        encoding="utf-8", errors="ignore"
    )
    wt_val_pq = _download_file(WIKITEXT2_VAL_PARQUET_URL, cache_dir / "wikitext2_val.parquet")
    wt_train_pq = _download_file(WIKITEXT2_TRAIN_PARQUET_URL, cache_dir / "wikitext2_train.parquet")
    wikitext_txt = _read_parquet_text(wt_val_pq) + "\n" + _read_parquet_text(wt_train_pq)[:600_000]
    cuda_txt = _collect_cuda_code_corpus()

    tok_path = None
    try:
        tok_path = _download_file(MAMBA2_TOKENIZER_URL, cache_dir / "mamba2_tokenizer.json")
    except Exception:
        tok_path = None

    seg0 = _tokenize_segment(shakespeare_txt, 12288, tok_path)
    seg1 = _tokenize_segment(wikitext_txt, 12288, tok_path)
    seg2 = _tokenize_segment(cuda_txt, 8192, tok_path)
    all_tokens = torch.tensor(seg0 + seg1 + seg2, dtype=torch.long)
    assert all_tokens.numel() == T_BANK

    weights = _load_mamba2_layer_weights(cache_dir, layer_idx=layer_idx, full_download=full_download)
    prefix = f"backbone.layers.{layer_idx}"
    emb_w = weights["backbone.embeddings.weight"]
    norm_w = weights[f"{prefix}.norm.weight"]
    in_proj_w = weights[f"{prefix}.mixer.in_proj.weight"]
    conv_w = weights[f"{prefix}.mixer.conv1d.weight"]
    conv_b = weights[f"{prefix}.mixer.conv1d.bias"]
    dt_bias = weights[f"{prefix}.mixer.dt_bias"]
    a_log = weights[f"{prefix}.mixer.A_log"]

    with torch.no_grad():
        tokens_clamped = torch.clamp(all_tokens, 0, emb_w.shape[0] - 1)
        h = emb_w[tokens_clamped]  # [T_BANK, 2560]
        rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        x_norm = h * rms * norm_w[None, :]
        zxbcdt = x_norm @ in_proj_w.t()  # [T_BANK, 10576]

        xbc_dim = D_INNER + 2 * D_STATE  # 5376
        xbc = zxbcdt[:, D_INNER : D_INNER + xbc_dim]  # [T_BANK, 5376]
        dt_raw = zxbcdt[:, D_INNER + xbc_dim : D_INNER + xbc_dim + H_BANK]  # [T_BANK, 80]

        # Causal depthwise conv1d over sequence dimension + SiLU
        xbc_t = xbc.t().unsqueeze(0)  # [1, 5376, T_BANK]
        xbc_pad = F.pad(xbc_t, (CONV_KERNEL - 1, 0))
        xbc_conv = F.silu(F.conv1d(xbc_pad, conv_w, conv_b, groups=xbc_dim)).squeeze(0).t().contiguous()

        v_tensor = xbc_conv[:, :D_INNER].view(T_BANK, H_BANK, HEADDIM).to(torch.bfloat16).contiguous()
        k_tensor = xbc_conv[:, D_INNER : D_INNER + D_STATE].to(torch.bfloat16).contiguous()
        q_tensor = xbc_conv[:, D_INNER + D_STATE : D_INNER + 2 * D_STATE].to(torch.bfloat16).contiguous()

        dt = F.softplus(dt_raw + dt_bias[None, :])
        a_head = -torch.exp(a_log.float())
        a_tensor = torch.clamp(dt * a_head[None, :], min=-8.0, max=-1e-5).to(torch.float32).contiguous()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".bin.part")
    with open(tmp, "wb") as f:
        f.write(b"MMB2")
        f.write(struct.pack("<ii", T_BANK, H_BANK))
        f.write(bytes(q_tensor.view(torch.uint16).numpy().tobytes()))
        f.write(bytes(k_tensor.view(torch.uint16).numpy().tobytes()))
        f.write(bytes(v_tensor.view(torch.uint16).numpy().tobytes()))
        f.write(bytes(a_tensor.numpy().tobytes()))
    tmp.replace(out_path)

    meta = {
        "source_model": MAMBA2_MODEL_URL,
        "layer_idx": layer_idx,
        "T_bank": T_BANK,
        "H_bank": H_BANK,
        "A_min": float(a_tensor.min().item()),
        "A_max": float(a_tensor.max().item()),
        "A_median": float(a_tensor.median().item()),
        "Q_abs_max": float(q_tensor.float().abs().max().item()),
        "V_abs_max": float(v_tensor.float().abs().max().item()),
        "bytes": out_path.stat().st_size,
    }
    meta_path = out_path.parent / "mamba2_2.7b_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({meta['bytes']:,} bytes)", flush=True)


def main() -> int:
    default_root = Path(os.environ.get("HERCULES_DATA_DIR") or (ROOT / "data"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=default_root / "sequence_models" / "mamba2_2.7b_real_projections.bin",
        help="Output MMB2 binary path (default: $HERCULES_DATA_DIR/sequence_models/mamba2_2.7b_real_projections.bin)",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=default_root / "sequence_models" / "_cache",
        help="Temporary download cache directory",
    )
    ap.add_argument("--layer", type=int, default=32, help="Mamba-2 2.7B layer index (default: 32)")
    ap.add_argument("--force", action="store_true", help="Rebuild even if output file already exists")
    ap.add_argument("--full-download", action="store_true", help="Download full safetensors instead of HTTP Range")
    args = ap.parse_args()

    expected_bytes = 12 + (T_BANK * 128 * 2) * 2 + (T_BANK * H_BANK * 64 * 2) + (T_BANK * H_BANK * 4)
    if args.out.exists() and args.out.stat().st_size == expected_bytes and not args.force:
        print(f"Already prepared: {args.out} ({expected_bytes:,} bytes)")
        return 0

    build_projection_bank(args.out, args.cache_dir, layer_idx=args.layer, full_download=args.full_download)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
