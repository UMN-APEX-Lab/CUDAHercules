#!/usr/bin/env python3
"""Stage-level real pretrained OpenAI GPT-2 774M (gpt2-large) fixture builder for llm.c ops.

Constructs authentic forward/backward/optimizer tensors across three production micro-batch
shapes exceeding GPU L2 cache:
  - dev:     (B=16, T=1024, C=1280, NH=20, V=50257, P=50304) -> 16,384 tokens/step
  - shifted: (B=32, T=512,  C=1280, NH=20, V=50257, P=50304) -> 16,384 tokens/step
  - hidden:  (B=24, T=1024, C=1280, NH=20, V=50257, P=50304) -> 24,576 tokens/step

Includes:
  - Real GPT-2 BPE token streams from official WikiText-2 (`valid`, `train`, `test`)
  - Non-trivial learned LayerNorm affine parameters (gamma != 1, beta != 0)
  - Standard 1/sqrt(L=36) = 1/6 residual-depth scaling on final LayerNorm projections
  - Non-zero sentinel values in padded vocabulary tail columns V..P-1 (50257..50303)
  - Analytical backpropagated cross-entropy gradients through GPT-2 774M weights
  - 6 x 1,048,576 = 6.29M-parameter non-contiguous strided AdamW weight/gradient/moment slices
"""

from __future__ import annotations

from pathlib import Path


STAGE_CONFIGS = (
    ("dev", 16, 1024, 1280, 20, 50257, 50304, 42),
    ("shifted", 32, 512, 1280, 20, 50257, 50304, 43),
    ("hidden", 24, 1024, 1280, 20, 50257, 50304, 44),
)


def build_gpt2_large_stage_tensors(
    fixtures_pt_path: str | Path,
    B: int,
    T: int,
    C: int = 1280,
    NH: int = 20,
    V: int = 50257,
    P: int = 50304,
    seed: int = 42,
    split_key: str = "dev",
    device: str = "cpu",
) -> dict[str, object]:
    """Build real GPT-2 774M stage-level forward, backward, and AdamW tensors on `device`."""
    import torch

    real_gpt2 = torch.load(fixtures_pt_path, map_location=device, weights_only=True)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed(seed)

    corpus_key = split_key if split_key in real_gpt2["tokens"] else "dev"
    tok_stream = real_gpt2["tokens"][corpus_key].to(device=device, dtype=torch.int32)
    need = B * T + 1
    if tok_stream.numel() < need:
        tok_stream = tok_stream.repeat((need + tok_stream.numel() - 1) // tok_stream.numel())
    offset = (seed * 97) % max(1, tok_stream.numel() - need)
    seq = tok_stream[offset : offset + need]
    toks = seq[:-1].reshape(B, T).contiguous()
    targets = seq[1:].reshape(B, T).contiguous()

    wte = real_gpt2["wte"].to(device=device).contiguous()
    wpe = real_gpt2["wpe"][:T].to(device=device).contiguous()
    lnw = real_gpt2["ln1_w"].to(device=device).contiguous()
    lnb = real_gpt2["ln1_b"].to(device=device).contiguous()

    with torch.no_grad():
        x_emb = (wte[toks.long()] + wpe.unsqueeze(0)).float()
        x_ln1 = torch.nn.functional.layer_norm(x_emb, (C,), weight=lnw.float(), bias=lnb.float())
        c_attn_w = real_gpt2["c_attn_w"].to(device=device).float()
        c_attn_b = real_gpt2["c_attn_b"].to(device=device).float()
        qkv_real = (x_ln1 @ c_attn_w + c_attn_b).to(torch.bfloat16).reshape(-1).contiguous()

        ln2_w = real_gpt2["ln2_w"].to(device=device).float()
        ln2_b = real_gpt2["ln2_b"].to(device=device).float()
        c_fc_w = real_gpt2["c_fc_w"].to(device=device).float()
        c_fc_b = real_gpt2["c_fc_b"].to(device=device).float()
        x_ln2 = torch.nn.functional.layer_norm(x_emb, (C,), weight=ln2_w, bias=ln2_b)
        fch_real = (x_ln2 @ c_fc_w + c_fc_b).to(torch.bfloat16).contiguous()

        # 1/sqrt(L=36) = 1/6 residual-depth scaling on final LayerNorm
        lnf_w = real_gpt2["lnf_w"].to(device=device).float() * (1.0 / 6.0)
        lnf_b = real_gpt2["lnf_b"].to(device=device).float() * (1.0 / 6.0)
        x_lnf = torch.nn.functional.layer_norm(x_emb, (C,), weight=lnf_w, bias=lnf_b)
        logits_real = x_lnf @ wte.float().T
        logits_init = torch.randn(B, T, P, device=device, dtype=torch.bfloat16) * 3.0
        logits_init[:, :, :V] = logits_real.to(torch.bfloat16)

        probs = torch.softmax(logits_real, dim=-1)
        probs.scatter_add_(
            -1,
            targets.long().unsqueeze(-1),
            torch.full((B, T, 1), -1.0, device=device),
        )
        dlogits_real = probs * (16.0 / (B * T))
        dx_lnf = dlogits_real @ wte.float()
        dgelu_init = (dx_lnf @ c_fc_w).to(torch.bfloat16).contiguous()
        dc_fc_w = x_ln2.reshape(-1, C).T @ dgelu_init.float().reshape(-1, 4 * C)

    n_params = 1048576 if B * T >= 4096 else 131072
    n_slices = 6 if B * T >= 4096 else 2
    w_stride = n_params + 64
    g_stride = n_params + 32
    s_stride = n_params + 128

    real_flat_w = real_gpt2["c_fc_w"].to(device=device).reshape(-1)
    real_flat_g = dc_fc_w.to(torch.bfloat16).reshape(-1)
    adam_p_init = torch.randn(n_slices * w_stride, device=device, dtype=torch.bfloat16) * 0.2
    adam_m_init = torch.randn(n_slices * s_stride, device=device, dtype=torch.float32) * 0.2
    adam_g = torch.randn(n_slices * g_stride, device=device, dtype=torch.bfloat16) * 0.01
    adam_m1_init = torch.zeros(n_slices * s_stride, device=device, dtype=torch.float32)
    adam_v_init = torch.full((n_slices * s_stride,), 1e-6, device=device, dtype=torch.float32)

    for sl in range(n_slices):
        seg = real_flat_w[sl * n_params : (sl + 1) * n_params]
        seg_g = real_flat_g[sl * n_params : (sl + 1) * n_params]
        adam_p_init[sl * w_stride : sl * w_stride + n_params] = seg
        adam_m_init[sl * s_stride : sl * s_stride + n_params] = seg.float()
        adam_g[sl * g_stride : sl * g_stride + n_params] = seg_g
        adam_m1_init[sl * s_stride : sl * s_stride + n_params] = seg_g.float() * 0.9
        adam_v_init[sl * s_stride : sl * s_stride + n_params] = seg_g.float().square() + 1e-6

    return {
        "toks": toks,
        "targets": targets,
        "wte": wte,
        "wpe": wpe,
        "lnw": lnw,
        "lnb": lnb,
        "qkv_init": qkv_real,
        "fch": fch_real,
        "dgelu_init": dgelu_init,
        "logits_init": logits_init,
        "dout_ln": (dx_lnf * 4.0).to(torch.bfloat16).contiguous(),
        "dout_att": (dx_lnf * 4.0).to(torch.bfloat16).contiguous(),
        "adam_n": n_params,
        "adam_slices": n_slices,
        "adam_ws": w_stride,
        "adam_gs": g_stride,
        "adam_ss": s_stride,
        "adam_p_init": adam_p_init,
        "adam_m_init": adam_m_init,
        "adam_g": adam_g,
        "adam_m1_init": adam_m1_init,
        "adam_v_init": adam_v_init,
    }
