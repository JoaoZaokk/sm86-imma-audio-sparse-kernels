#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real GPU parity & micro-benchmark suite for sm86-imma-audio-sparse-kernels.

Run with:
    CUDA_VISIBLE_DEVICES=1 python3 tests/test_and_bench.py --out benchmarks/bench_sm86.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "build" / "torch-cuda"))

import sm86_imma_audio_sparse as K  # noqa: E402


def bench_cuda_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / iters


def unpack_s4_nibbles(packed_i8: torch.Tensor, k: int) -> torch.Tensor:
    u = packed_i8.view(torch.uint8)
    lo = (u & 0x0F).to(torch.int16)
    hi = ((u >> 4) & 0x0F).to(torch.int16)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack([lo, hi], dim=-1).reshape(*packed_i8.shape[:-1], k)


def pack_s4_nibbles(vals_i8: torch.Tensor) -> torch.Tensor:
    lo = vals_i8[..., 0::2].to(torch.int16) & 0x0F
    hi = vals_i8[..., 1::2].to(torch.int16) & 0x0F
    return ((lo | (hi << 4)) & 0xFF).to(torch.uint8).view(torch.int8).contiguous()


def build_varlen_tiles_py(cu: list[int], bq: int, dev):
    cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
    n_seqs_t = torch.tensor([len(cu) - 1], dtype=torch.int32, device=dev)
    max_tiles = sum((cu[i + 1] - cu[i] + bq - 1) // bq for i in range(len(cu) - 1)) + 8
    t_seq = torch.zeros(max_tiles, dtype=torch.int32, device=dev)
    t_qoff = torch.zeros(max_tiles, dtype=torch.int32, device=dev)
    n_tiles = torch.zeros(1, dtype=torch.int32, device=dev)
    K.cortex_build_varlen_tiles(cu_t, n_seqs_t, t_seq, t_qoff, n_tiles, bq, max_tiles)
    return cu_t, t_seq, t_qoff, n_tiles, max_tiles


def test_imma(dev, results: list[dict]) -> None:
    # 1. Pack & quantize S8/S4 (R-FWHT-256 and R-FWHT-2048)
    torch.manual_seed(42)
    M, N, Kdim = 128, 2048, 2048
    A_bf = torch.randn((M, Kdim), dtype=torch.bfloat16, device=dev) * 0.25
    W_bf = torch.randn((N, Kdim), dtype=torch.bfloat16, device=dev) * 0.25

    for qmode, label, n_bits in [(1, "s8", 8), (2, "s4", 4)]:
        qbytes = Kdim if qmode == 1 else Kdim // 2
        for fwht in (0, 1, 2):
            A_q = torch.empty((M, qbytes), dtype=torch.int8, device=dev)
            W_q = torch.empty((N, qbytes), dtype=torch.int8, device=dev)
            xs = torch.empty((M,), dtype=torch.float32, device=dev)
            ws = torch.empty((N,), dtype=torch.float32, device=dev)
            K.imma_quant_2048_v2(A_bf, A_q, xs, M, M, 1.0, qmode, fwht)
            K.imma_pack_weight_v2(W_bf, W_q, ws, N, Kdim, 1.0, qmode, fwht)

            # Verify orthogonality / GEMM accuracy vs BF16 reference (with R-FWHT preserved)
            D = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            ws_i32 = torch.empty((4 * M * N,), dtype=torch.int32, device=dev)
            fn_gemm = K.imma_s8_gemm_64x64 if qmode == 1 else K.imma_s4_gemm_64x64
            fn_gemm(A_q, W_q, xs, ws, D, ws_i32, M, N, Kdim, split_k=1)

            ref_bf = (A_bf.float() @ W_bf.float().T)
            cos = F.cosine_similarity(D.float().flatten(), ref_bf.flatten(), dim=0).item()
            if fwht == 0:
                min_cos = 0.999 if qmode == 1 else 0.965
            else:
                min_cos = 0.999 if qmode == 1 else 0.965
            assert cos > min_cos, f"imma_{label}_fwht{fwht} cos={cos}"
            # Exact integer parity check (decode same quantized A_q/W_q)
            if qmode == 1:
                Ai = A_q.float()
                Wi = W_q.float()
            else:
                Ai = unpack_s4_nibbles(A_q, Kdim).float()
                Wi = unpack_s4_nibbles(W_q, Kdim).float()
            ref_int = ((Ai @ Wi.T) * xs[:, None] * ws[None, :]).to(torch.bfloat16)
            exact_max = (D.float() - ref_int.float()).abs().max().item()
            assert exact_max == 0.0, f"imma_{label}_fwht{fwht} exact_max={exact_max}"

            if fwht == 2:
                # Benchmark Split-K=1 vs 2 vs 4 on M=128, N=2048, K=2048
                best_ms, best_sk = 1e9, 1
                for sk in (1, 2, 4):
                    D2 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
                    fn_gemm(A_q, W_q, xs, ws, D2, ws_i32, M, N, Kdim, split_k=sk)
                    assert (D2.float() - ref_int.float()).abs().max().item() == 0.0
                    ms = bench_cuda_ms(lambda sk=sk: fn_gemm(A_q, W_q, xs, ws, D2, ws_i32, M, N, Kdim, split_k=sk))
                    if ms < best_ms:
                        best_ms, best_sk = ms, sk
                tops = (2.0 * M * N * Kdim) / (best_ms * 1e-3) / 1e12
                results.append({
                    "family": "imma",
                    "kernel": f"imma_{label}_gemm_64x64_sk{best_sk}_rfwht2048",
                    "shape": f"M={M},N={N},K={Kdim}",
                    "status": "PASS",
                    "exact_max_abs_diff": exact_max,
                    "cosine_vs_bf16": round(cos, 6),
                    "latency_ms": round(best_ms, 5),
                    "effective_tops": round(tops, 2),
                })

    # Tail M=73 test (not multiple of 64)
    M_t, N_t, K_t = 73, 1024, 512
    for qmode, label in [(1, "s8"), (2, "s4")]:
        qb = K_t if qmode == 1 else K_t // 2
        if qmode == 1:
            Ai = torch.randint(-64, 64, (M_t, K_t), dtype=torch.int8, device=dev)
            Wi = torch.randint(-64, 64, (N_t, K_t), dtype=torch.int8, device=dev)
            Aq, Wq = Ai, Wi
        else:
            Ai = torch.randint(-7, 8, (M_t, K_t), dtype=torch.int8, device=dev)
            Wi = torch.randint(-7, 8, (N_t, K_t), dtype=torch.int8, device=dev)
            Aq, Wq = pack_s4_nibbles(Ai), pack_s4_nibbles(Wi)
        xs = torch.rand((M_t,), device=dev) * 0.05 + 0.01
        ws = torch.rand((N_t,), device=dev) * 0.05 + 0.01
        D = torch.empty((M_t, N_t), dtype=torch.bfloat16, device=dev)
        ws_i32 = torch.empty((4 * M_t * N_t,), dtype=torch.int32, device=dev)
        fn = K.imma_s8_gemm_64x64 if qmode == 1 else K.imma_s4_gemm_64x64
        fn(Aq, Wq, xs, ws, D, ws_i32, M_t, N_t, K_t, split_k=2)
        ref = ((Ai.float() @ Wi.float().T) * xs[:, None] * ws[None, :]).to(torch.bfloat16)
        md = (D.float() - ref.float()).abs().max().item()
        assert md == 0.0, f"tail {label} md={md}"
        results.append({
            "family": "imma",
            "kernel": f"imma_{label}_gemm_64x64_tail_sk2",
            "shape": f"M={M_t},N={N_t},K={K_t}",
            "status": "PASS",
            "exact_max_abs_diff": md,
        })

    # 2. Fused IMMA LM-Head + Argmax (with N_active < N_pad256 and optional inv_perm)
    M_lm, N_pad, N_act, K_lm = 135, 16384, 16111, 2048
    npn = N_pad // 256
    for qmode, label in [(1, "s8"), (2, "s4")]:
        if qmode == 1:
            Ai = torch.randint(-64, 64, (M_lm, K_lm), dtype=torch.int8, device=dev)
            Wi = torch.randint(-64, 64, (N_pad, K_lm), dtype=torch.int8, device=dev)
            Aq, Wq = Ai, Wi
        else:
            Ai = torch.randint(-7, 8, (M_lm, K_lm), dtype=torch.int8, device=dev)
            Wi = torch.randint(-7, 8, (N_pad, K_lm), dtype=torch.int8, device=dev)
            Aq, Wq = pack_s4_nibbles(Ai), pack_s4_nibbles(Wi)
        xs = torch.rand((M_lm,), device=dev) * 0.05 + 0.01
        ws = torch.rand((N_pad,), device=dev) * 0.05 + 0.01
        pv = torch.empty((M_lm, npn), dtype=torch.float32, device=dev)
        pi = torch.empty((M_lm, npn), dtype=torch.int32, device=dev)
        out_t = torch.empty((M_lm,), dtype=torch.int32, device=dev)
        inv_perm = torch.randperm(N_pad, dtype=torch.int32, device=dev)
        fn_lm = K.imma_lmhead_argmax_s8 if qmode == 1 else K.imma_lmhead_argmax_s4
        fn_lm(Aq, Wq, xs, ws, pv, pi, None, out_t, M_lm, N_pad, N_act, K_lm)
        logits = (Ai.float() @ Wi[:N_act].float().T) * xs[:, None] * ws[:N_act][None, :]
        ref_ids = logits.argmax(dim=-1).to(torch.int32)
        mism = int((out_t != ref_ids).sum().item())
        assert mism == 0, f"lmhead_{label} mism={mism}"
        # With inv_perm
        fn_lm(Aq, Wq, xs, ws, pv, pi, inv_perm, out_t, M_lm, N_pad, N_act, K_lm)
        assert int((out_t != inv_perm[ref_ids.long()]).sum().item()) == 0
        ms = bench_cuda_ms(lambda: fn_lm(Aq, Wq, xs, ws, pv, pi, None, out_t, M_lm, N_pad, N_act, K_lm))
        tops = (2.0 * M_lm * N_pad * K_lm) / (ms * 1e-3) / 1e12
        results.append({
            "family": "imma",
            "kernel": f"imma_lmhead_argmax_{label}",
            "shape": f"M={M_lm},N_act={N_act}/{N_pad},K={K_lm}",
            "status": "PASS",
            "exact_id_mismatches": mism,
            "latency_ms": round(ms, 5),
            "effective_tops": round(tops, 2),
        })

    # 3. ShortConv-7 tiled prefill + ring decode
    L = 128
    bcx = torch.randn((L, 3 * 2048), dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn((2048, 7), dtype=torch.bfloat16, device=dev) * 0.2
    out_sc = torch.empty((L, 2048), dtype=torch.bfloat16, device=dev)
    K.imma_shortconv7_prefill_2048(bcx, cw, out_sc, L)
    b_t, c_t, x_t = bcx.float().split(2048, dim=1)
    bx = b_t * x_t
    ref_sc = torch.zeros_like(bx)
    for ktap in range(7):
        if ktap == 6:
            ref_sc += bx * cw[:, 6].float()
        else:
            shift = 6 - ktap
            ref_sc[shift:] += bx[: L - shift] * cw[:, ktap].float()
    ref_sc = (c_t * ref_sc).to(torch.bfloat16)
    sc_diff = (out_sc.float() - ref_sc.float()).abs().max().item()
    assert sc_diff < 0.05, f"shortconv7 prefill diff={sc_diff}"
    ms_sc = bench_cuda_ms(lambda: K.imma_shortconv7_prefill_2048(bcx, cw, out_sc, L))
    results.append({
        "family": "imma",
        "kernel": "imma_shortconv7_prefill_2048",
        "shape": f"L={L},D=2048,K=7",
        "status": "PASS",
        "max_abs_diff": round(sc_diff, 5),
        "latency_ms": round(ms_sc, 5),
    })

    # Ring decode (run 10 steps on batch B=8, compare last step against direct conv)
    B_sc = 8
    cw_soa = torch.empty((7, 2048), dtype=torch.bfloat16, device=dev)
    K.imma_transpose_conv_w_soa_2048(cw, cw_soa)
    state = torch.zeros((B_sc, 6, 2048), dtype=torch.bfloat16, device=dev)
    bcx_seq = torch.randn((10, B_sc, 3 * 2048), dtype=torch.bfloat16, device=dev) * 0.5
    out_dec = torch.empty((B_sc, 2048), dtype=torch.bfloat16, device=dev)
    for t in range(10):
        pos_t = torch.tensor([t], dtype=torch.int32, device=dev)
        K.imma_shortconv7_decode_ring_2048_bf16(bcx_seq[t], cw_soa, state, pos_t, out_dec, B_sc)
    # Reference at t=9
    bx_seq = (bcx_seq[:, :, :2048].float() * bcx_seq[:, :, 4096:].float())
    ref_dec = torch.zeros((B_sc, 2048), device=dev)
    for ktap in range(7):
        ref_dec += bx_seq[9 - (6 - ktap)] * cw[:, ktap].float()
    ref_dec = (bcx_seq[9, :, 2048:4096].float() * ref_dec).to(torch.bfloat16)
    dec_diff = (out_dec.float() - ref_dec.float()).abs().max().item()
    assert dec_diff < 0.05, f"shortconv7 decode diff={dec_diff}"
    results.append({
        "family": "imma",
        "kernel": "imma_shortconv7_decode_ring_2048_bf16",
        "shape": f"B={B_sc},D=2048,K=7",
        "status": "PASS",
        "max_abs_diff": round(dec_diff, 5),
    })


def test_cortex(dev, results: list[dict]) -> None:
    torch.manual_seed(7)
    cu = [0, 37, 110, 174]
    T = cu[-1]

    # 1. D=32 ALiBi FP32 varlen FlashAttention
    H32, D32 = 12, 32
    Q = torch.randn((T, H32 * D32), dtype=torch.float32, device=dev) * 0.5
    Kk = torch.randn((T, H32 * D32), dtype=torch.float32, device=dev) * 0.5
    V = torch.randn((T, H32 * D32), dtype=torch.float32, device=dev) * 0.5
    O = torch.empty((T, H32 * D32), dtype=torch.float16, device=dev)
    cu_t, t_seq, t_qoff, n_tiles, max_t = build_varlen_tiles_py(cu, 4, dev)
    scale32, max_bias = 1.0 / math.sqrt(D32), 8.0
    K.cortex_flash_attn_varlen_d32_alibi_f32(
        Q, Kk, V, O, H32 * D32, H32 * D32, H32 * D32, H32 * D32,
        cu_t, t_seq, t_qoff, n_tiles, max_t, H32, scale32, max_bias
    )
    # Reference (exact alibi_slope_exact)
    ref_o = torch.zeros((T, H32, D32), dtype=torch.float32, device=dev)
    for s_i in range(len(cu) - 1):
        a, b = cu[s_i], cu[s_i + 1]
        L = b - a
        qs = Q[a:b].view(L, H32, D32).transpose(0, 1)
        ks = Kk[a:b].view(L, H32, D32).transpose(0, 1)
        vs = V[a:b].view(L, H32, D32).transpose(0, 1)
        scores = torch.matmul(qs, ks.transpose(-1, -2)) * scale32
        pos = torch.arange(L, device=dev)
        dist = (pos[:, None] - pos[None, :]).abs().float()
        n_po2 = 1 << (H32.bit_length() - 1)
        m0 = 2.0 ** (-max_bias / n_po2)
        m1 = 2.0 ** (-(max_bias * 0.5) / n_po2)
        slopes = [m0 ** (h + 1) if h < n_po2 else m1 ** (2 * (h - n_po2) + 1) for h in range(H32)]
        sl_t = torch.tensor(slopes, device=dev, dtype=torch.float32)[:, None, None]
        scores = scores - sl_t * dist[None, :, :]
        probs = torch.softmax(scores, dim=-1)
        ref_o[a:b] = torch.matmul(probs, vs).transpose(0, 1)
    diff32 = (O.float() - ref_o.reshape(T, H32 * D32)).abs().max().item()
    assert diff32 < 2e-2, f"cortex_fa_d32_alibi diff={diff32}"
    ms32 = bench_cuda_ms(lambda: K.cortex_flash_attn_varlen_d32_alibi_f32(
        Q, Kk, V, O, H32 * D32, H32 * D32, H32 * D32, H32 * D32,
        cu_t, t_seq, t_qoff, n_tiles, max_t, H32, scale32, max_bias
    ))
    results.append({
        "family": "cortex",
        "kernel": "cortex_flash_attn_varlen_d32_alibi_f32",
        "shape": f"cu={cu},H={H32},D={D32}",
        "status": "PASS",
        "max_abs_diff": round(diff32, 5),
        "latency_ms": round(ms32, 5),
    })

    # 2. D=64 FP16 varlen FlashAttention
    H64, D64 = 16, 64
    Q = torch.randn((T, H64 * D64), dtype=torch.float16, device=dev) * 0.5
    Kk = torch.randn((T, H64 * D64), dtype=torch.float16, device=dev) * 0.5
    V = torch.randn((T, H64 * D64), dtype=torch.float16, device=dev) * 0.5
    O = torch.empty_like(Q)
    cu_t, t_seq, t_qoff, n_tiles, max_t = build_varlen_tiles_py(cu, 64, dev)
    sc64 = 1.0 / math.sqrt(D64)
    K.cortex_flash_attn_varlen_d64_f16(
        Q, Kk, V, O, H64 * D64, H64 * D64, H64 * D64, H64 * D64,
        cu_t, t_seq, t_qoff, n_tiles, max_t, H64, sc64
    )
    ref_o = torch.zeros((T, H64, D64), dtype=torch.float32, device=dev)
    for s_i in range(len(cu) - 1):
        a, b = cu[s_i], cu[s_i + 1]
        L = b - a
        qs = Q[a:b].float().view(L, H64, D64).transpose(0, 1)
        ks = Kk[a:b].float().view(L, H64, D64).transpose(0, 1)
        vs = V[a:b].float().view(L, H64, D64).transpose(0, 1)
        p = torch.softmax(torch.matmul(qs, ks.transpose(-1, -2)) * sc64, dim=-1)
        ref_o[a:b] = torch.matmul(p, vs).transpose(0, 1)
    diff64 = (O.float() - ref_o.reshape(T, H64 * D64)).abs().max().item()
    assert diff64 < 5e-3, f"cortex_fa_d64 diff={diff64}"
    ms64 = bench_cuda_ms(lambda: K.cortex_flash_attn_varlen_d64_f16(
        Q, Kk, V, O, H64 * D64, H64 * D64, H64 * D64, H64 * D64,
        cu_t, t_seq, t_qoff, n_tiles, max_t, H64, sc64
    ))
    results.append({
        "family": "cortex",
        "kernel": "cortex_flash_attn_varlen_d64_f16",
        "shape": f"cu={cu},H={H64},D={D64}",
        "status": "PASS",
        "max_abs_diff": round(diff64, 5),
        "latency_ms": round(ms64, 5),
    })

    # 3. D=256 SWA GQA BF16 varlen FlashAttention
    Hq, Hkv, D256, n_swa = 4, 2, 256, 64
    Q = torch.randn((T, Hq * D256), dtype=torch.bfloat16, device=dev) * 0.25
    Kk = torch.randn((T, Hkv * D256), dtype=torch.bfloat16, device=dev) * 0.25
    V = torch.randn((T, Hkv * D256), dtype=torch.bfloat16, device=dev) * 0.25
    O = torch.empty_like(Q)
    cu_t, t_seq, t_qoff, n_tiles, max_t = build_varlen_tiles_py(cu, 16, dev)
    sc256 = 1.0 / math.sqrt(D256)
    K.cortex_flash_attn_varlen_d256_swa_bf16(
        Q, Kk, V, O, Hq * D256, Hkv * D256, Hkv * D256, Hq * D256,
        cu_t, t_seq, t_qoff, n_tiles, max_t, Hq, Hkv, sc256, n_swa
    )
    ref_o = torch.zeros((T, Hq, D256), dtype=torch.float32, device=dev)
    for s_i in range(len(cu) - 1):
        a, b = cu[s_i], cu[s_i + 1]
        L = b - a
        qs = Q[a:b].float().view(L, Hq, D256).transpose(0, 1)
        ks = Kk[a:b].float().view(L, Hkv, D256).repeat_interleave(Hq // Hkv, dim=1).transpose(0, 1)
        vs = V[a:b].float().view(L, Hkv, D256).repeat_interleave(Hq // Hkv, dim=1).transpose(0, 1)
        pos = torch.arange(L, device=dev)
        mask = (pos[:, None] - pos[None, :]).abs() >= (n_swa // 2)
        sc = torch.matmul(qs, ks.transpose(-1, -2)) * sc256
        sc = sc.masked_fill(mask[None, :, :], float("-inf"))
        ref_o[a:b] = torch.matmul(torch.softmax(sc, dim=-1), vs).transpose(0, 1)
    diff256 = (O.float() - ref_o.reshape(T, Hq * D256)).abs().max().item()
    assert diff256 < 0.05, f"cortex_fa_d256_swa diff={diff256}"
    ms256 = bench_cuda_ms(lambda: K.cortex_flash_attn_varlen_d256_swa_bf16(
        Q, Kk, V, O, Hq * D256, Hkv * D256, Hkv * D256, Hq * D256,
        cu_t, t_seq, t_qoff, n_tiles, max_t, Hq, Hkv, sc256, n_swa
    ))
    results.append({
        "family": "cortex",
        "kernel": "cortex_flash_attn_varlen_d256_swa_bf16",
        "shape": f"cu={cu},Hq={Hq},Hkv={Hkv},D={D256},swa={n_swa}",
        "status": "PASS",
        "max_abs_diff": round(diff256, 5),
        "latency_ms": round(ms256, 5),
    })

    # 4. D=512 Global GQA BF16 varlen FlashAttention
    Hq5, Hkv5, D512 = 4, 1, 512
    Q = torch.randn((T, Hq5 * D512), dtype=torch.bfloat16, device=dev) * 0.25
    Kk = torch.randn((T, Hkv5 * D512), dtype=torch.bfloat16, device=dev) * 0.25
    V = torch.randn((T, Hkv5 * D512), dtype=torch.bfloat16, device=dev) * 0.25
    O = torch.empty_like(Q)
    cu_t, t_seq, t_qoff, n_tiles, max_t = build_varlen_tiles_py(cu, 16, dev)
    sc512 = 1.0 / math.sqrt(D512)
    K.cortex_flash_attn_varlen_d512_global_bf16(
        Q, Kk, V, O, Hq5 * D512, Hkv5 * D512, Hkv5 * D512, Hq5 * D512,
        cu_t, t_seq, t_qoff, n_tiles, max_t, Hq5, Hkv5, sc512
    )
    ref_o = torch.zeros((T, Hq5, D512), dtype=torch.float32, device=dev)
    for s_i in range(len(cu) - 1):
        a, b = cu[s_i], cu[s_i + 1]
        L = b - a
        qs = Q[a:b].float().view(L, Hq5, D512).transpose(0, 1)
        ks = Kk[a:b].float().view(L, Hkv5, D512).repeat_interleave(Hq5 // Hkv5, dim=1).transpose(0, 1)
        vs = V[a:b].float().view(L, Hkv5, D512).repeat_interleave(Hq5 // Hkv5, dim=1).transpose(0, 1)
        p = torch.softmax(torch.matmul(qs, ks.transpose(-1, -2)) * sc512, dim=-1)
        ref_o[a:b] = torch.matmul(p, vs).transpose(0, 1)
    diff512 = (O.float() - ref_o.reshape(T, Hq5 * D512)).abs().max().item()
    assert diff512 < 0.05, f"cortex_fa_d512 diff={diff512}"
    ms512 = bench_cuda_ms(lambda: K.cortex_flash_attn_varlen_d512_global_bf16(
        Q, Kk, V, O, Hq5 * D512, Hkv5 * D512, Hkv5 * D512, Hq5 * D512,
        cu_t, t_seq, t_qoff, n_tiles, max_t, Hq5, Hkv5, sc512
    ))
    results.append({
        "family": "cortex",
        "kernel": "cortex_flash_attn_varlen_d512_global_bf16",
        "shape": f"cu={cu},Hq={Hq5},Hkv={Hkv5},D={D512}",
        "status": "PASS",
        "max_abs_diff": round(diff512, 5),
        "latency_ms": round(ms512, 5),
    })

    # 5. FP16 HMMA GEMM with FP32 epilogues (0=BIAS_F16, 1=BIAS_GELU_F16, 2=BIAS_F32)
    M, N, Kdim = 256, 1024, 1024
    A = torch.randn((M, Kdim), dtype=torch.float16, device=dev) * 0.25
    W = torch.randn((N, Kdim), dtype=torch.float16, device=dev) * 0.25
    bias = torch.randn((N,), dtype=torch.float32, device=dev) * 0.1
    ref_lin = A.float() @ W.float().T + bias[None, :]
    for epi, ename in [(0, "bias_f16"), (1, "bias_gelu_f16"), (2, "bias_f32")]:
        out_dt = torch.float32 if epi == 2 else torch.float16
        D = torch.empty((M, N), dtype=out_dt, device=dev)
        K.cortex_gemm_f16_epi_sm86(A, W, bias, D, M, N, Kdim, epi)
        ref = F.gelu(ref_lin, approximate="tanh") if epi == 1 else ref_lin
        md = (D.float() - ref).abs().max().item()
        assert md < 5e-3, f"cortex_gemm_f16_epi_{ename} diff={md}"
        ms = bench_cuda_ms(lambda epi=epi, D=D: K.cortex_gemm_f16_epi_sm86(A, W, bias, D, M, N, Kdim, epi))
        tflops = (2.0 * M * N * Kdim) / (ms * 1e-3) / 1e12
        results.append({
            "family": "cortex",
            "kernel": f"cortex_gemm_f16_epi_{ename}",
            "shape": f"M={M},N={N},K={Kdim}",
            "status": "PASS",
            "max_abs_diff": round(md, 6),
            "latency_ms": round(ms, 5),
            "effective_tflops": round(tflops, 2),
        })

    # 6. Small-M Split-K BF16 & Q8_0 SoA HMMA GEMM
    Ms, Ns, Ks = 32, 512, 1024
    Ab = torch.randn((Ms, Ks), dtype=torch.bfloat16, device=dev) * 0.25
    Wb = torch.randn((Ns, Ks), dtype=torch.bfloat16, device=dev) * 0.25
    Db = torch.empty((Ms, Ns), dtype=torch.bfloat16, device=dev)
    sk_buf = torch.empty((4 * Ms * Ns,), dtype=torch.float32, device=dev)
    K.cortex_gemm_bf16_smallm_splitk_sm86(Ab, Wb, Db, sk_buf, Ms, Ns, Ks)
    md_b = (Db.float() - (Ab.float() @ Wb.float().T)).abs().max().item()
    assert md_b < 0.05, f"smallm_bf16 diff={md_b}"
    ms_b = bench_cuda_ms(lambda: K.cortex_gemm_bf16_smallm_splitk_sm86(Ab, Wb, Db, sk_buf, Ms, Ns, Ks))
    results.append({
        "family": "cortex",
        "kernel": "cortex_gemm_bf16_smallm_splitk_sm86",
        "shape": f"M={Ms},N={Ns},K={Ks}",
        "status": "PASS",
        "max_abs_diff": round(md_b, 5),
        "latency_ms": round(ms_b, 5),
    })

    Wq_s = torch.randint(-64, 64, (Ns, Ks), dtype=torch.int8, device=dev)
    Wd = (torch.rand((Ns, Ks // 32), dtype=torch.float16, device=dev) * 0.01 + 0.002)
    K.cortex_gemm_q8_0_soa_smallm_splitk_sm86(Ab, Wq_s, Wd, Db, sk_buf, Ms, Ns, Ks)
    Wd_exp = Wd.float().repeat_interleave(32, dim=1)
    ref_q8 = Ab.float() @ (Wq_s.float() * Wd_exp).T
    md_q8 = (Db.float() - ref_q8).abs().max().item()
    assert md_q8 < 0.1, f"smallm_q8_0 diff={md_q8}"
    ms_q8 = bench_cuda_ms(lambda: K.cortex_gemm_q8_0_soa_smallm_splitk_sm86(Ab, Wq_s, Wd, Db, sk_buf, Ms, Ns, Ks))
    results.append({
        "family": "cortex",
        "kernel": "cortex_gemm_q8_0_soa_smallm_splitk_sm86",
        "shape": f"M={Ms},N={Ns},K={Ks}",
        "status": "PASS",
        "max_abs_diff": round(md_q8, 5),
        "latency_ms": round(ms_q8, 5),
    })

    # 7. Fused elementwise / norm ops (cortex_rmsnorm_bf16 & postnorm_res_prenorm_bf16 require D=512)
    x_bf = torch.randn((64, 512), dtype=torch.bfloat16, device=dev)
    w_f = torch.randn((512,), dtype=torch.float32, device=dev)
    o_bf = torch.empty_like(x_bf)
    K.cortex_rmsnorm_bf16(x_bf, w_f, o_bf, 64, 512, 1e-6)
    ref_rms = (x_bf.float() * torch.rsqrt(x_bf.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w_f).to(torch.bfloat16)
    d_rms = (o_bf.float() - ref_rms.float()).abs().max().item()
    assert d_rms < 0.05, f"rmsnorm diff={d_rms}"
    results.append({"family": "cortex", "kernel": "cortex_rmsnorm_bf16", "shape": "64x512", "status": "PASS", "max_abs_diff": round(d_rms, 5)})

    gu_bf = torch.randn((64, 2 * 1024), dtype=torch.bfloat16, device=dev)
    go_bf = torch.empty((64, 1024), dtype=torch.bfloat16, device=dev)
    K.cortex_geglu_bf16(gu_bf, go_bf, 64, 1024)
    g, u = gu_bf.float().split(1024, dim=1)
    d_ge = (go_bf.float() - (F.gelu(g, approximate="tanh") * u)).abs().max().item()
    assert d_ge < 0.05, f"geglu_bf16 diff={d_ge}"
    results.append({"family": "cortex", "kernel": "cortex_geglu_bf16", "shape": "64x1024", "status": "PASS", "max_abs_diff": round(d_ge, 5)})

    gu_f32 = gu_bf.float()
    go_f16 = torch.empty((64, 1024), dtype=torch.float16, device=dev)
    K.cortex_geglu_f32_to_f16(gu_f32, go_f16, 64, 1024)
    d_ge16 = (go_f16.float() - (F.gelu(g, approximate="tanh") * u)).abs().max().item()
    assert d_ge16 < 5e-3, f"geglu_f32_to_f16 diff={d_ge16}"
    results.append({"family": "cortex", "kernel": "cortex_geglu_f32_to_f16", "shape": "64x1024", "status": "PASS", "max_abs_diff": round(d_ge16, 5)})

    for D_ln in (384, 1024):
        xf = torch.randn((64, D_ln), dtype=torch.float32, device=dev)
        rf = torch.randn((64, D_ln), dtype=torch.float32, device=dev)
        lnw = torch.randn((D_ln,), dtype=torch.float32, device=dev)
        lnb = torch.randn((D_ln,), dtype=torch.float32, device=dev)
        of32 = torch.empty_like(xf)
        of16 = torch.empty((64, D_ln), dtype=torch.float16, device=dev)
        K.cortex_res_layernorm_f32_to_f16(xf, rf, lnw, lnb, of32, of16, 64, D_ln, 1e-5)
        ref_ln = F.layer_norm(xf + rf, (D_ln,), lnw, lnb, 1e-5)
        d_ln = (of32 - ref_ln).abs().max().item()
        assert d_ln < 1e-4, f"res_ln D={D_ln} diff={d_ln}"
        results.append({"family": "cortex", "kernel": f"cortex_res_layernorm_f32_to_f16_d{D_ln}", "shape": f"64x{D_ln}", "status": "PASS", "max_abs_diff": round(d_ln, 6)})

    # postnorm_res_prenorm_bf16 (D=512)
    res_bf = torch.randn((64, 512), dtype=torch.bfloat16, device=dev)
    pw_f = torch.randn((512,), dtype=torch.float32, device=dev)
    prw_f = torch.randn((512,), dtype=torch.float32, device=dev)
    rout_bf = torch.empty_like(res_bf)
    nout_bf = torch.empty_like(res_bf)
    K.cortex_postnorm_res_prenorm_bf16(x_bf, res_bf, pw_f, prw_f, rout_bf, nout_bf, 64, 512, 1e-6)
    def rms(t, w, eps=1e-6):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps) * w
    ref_rout = res_bf.float() + rms(x_bf.float(), pw_f)
    ref_nout = rms(ref_rout, prw_f)
    d_pn = max((rout_bf.float() - ref_rout).abs().max().item(), (nout_bf.float() - ref_nout).abs().max().item())
    assert d_pn < 0.1, f"postnorm_res_prenorm diff={d_pn}"
    results.append({"family": "cortex", "kernel": "cortex_postnorm_res_prenorm_bf16", "shape": "64x512", "status": "PASS", "max_abs_diff": round(d_pn, 5)})


def test_fish(dev, results: list[dict]) -> None:
    torch.manual_seed(99)
    # 1. DAC Snake1d (bf16x2 even, bf16 odd, fp16, fp32)
    for dt, fn, T, tag in [
        (torch.bfloat16, K.fish_dac_snake1d_bf16, 4096, "bf16x2"),
        (torch.bfloat16, K.fish_dac_snake1d_bf16, 4095, "bf16_scalar"),
        (torch.float16, K.fish_dac_snake1d_fp16, 4096, "fp16"),
        (torch.float32, K.fish_dac_snake1d_fp32, 4096, "fp32"),
    ]:
        B, C = 2, 256
        x = torch.randn((B, C, T), dtype=dt, device=dev)
        alpha = torch.rand((C,), dtype=torch.float32, device=dev) * 3.0 + 0.1
        inv_a = 1.0 / (alpha + 1e-9)
        y = torch.empty_like(x)
        fn(x, alpha, inv_a, y, B, C, T)
        xf = x.float()
        ref = xf + inv_a[None, :, None] * torch.sin(alpha[None, :, None] * xf).pow(2)
        md = (y.float() - ref).abs().max().item()
        tol = 0.05 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-4)
        assert md < tol, f"snake1d_{tag} diff={md}"
        ms = bench_cuda_ms(lambda fn=fn, x=x, y=y, T=T: fn(x, alpha, inv_a, y, B, C, T))
        gbps = (2 * x.numel() * x.element_size()) / (ms * 1e-3) / 1e9
        results.append({
            "family": "fish_tts",
            "kernel": f"fish_dac_snake1d_{tag}",
            "shape": f"B={B},C={C},T={T}",
            "status": "PASS",
            "max_abs_diff": round(md, 6),
            "latency_ms": round(ms, 5),
            "bandwidth_gbps": round(gbps, 1),
        })

    # 2. Standalone W4A16 group-128 pack + GEMV (M = 1, 2, 4, with & without residual)
    N, Kdim = 2560, 4096
    W = torch.randn((N, Kdim), dtype=torch.bfloat16, device=dev) * 0.1
    Wq = torch.empty((N // 8, Kdim // 32, 32), dtype=torch.int32, device=dev)
    scales = torch.empty((Kdim // 128, N), dtype=torch.bfloat16, device=dev)
    K.fish_pack_w4a16_g128_bf16(W, Wq, scales, N, Kdim)
    # Build exact dequantized weight reference from same W group-128 quantization
    Wg = W.float().view(N, Kdim // 128, 128)
    s_ref = (Wg.abs().amax(dim=-1) / 7.0).clamp_min(0.0).to(torch.bfloat16).float()
    s_ref_nz = torch.where(s_ref > 0, s_ref, torch.ones_like(s_ref))
    q_ref = torch.clamp(torch.round(Wg / s_ref_nz.unsqueeze(-1)) + 8, 0, 15) - 8.0
    W_deq = (q_ref * s_ref.unsqueeze(-1)).view(N, Kdim)
    for M in (1, 2, 4):
        A = torch.randn((M, Kdim), dtype=torch.bfloat16, device=dev) * 0.25
        res = torch.randn((M, N), dtype=torch.bfloat16, device=dev) * 0.1
        D = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        K.fish_w4a16_g128_gemv_bf16(A, Wq, scales, None, D, M, N, Kdim)
        ref = (A.float() @ W_deq.T).to(torch.bfloat16)
        md = (D.float() - ref.float()).abs().max().item()
        assert md < 0.08, f"fish_w4a16_gemv M={M} diff={md}"
        D2 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        K.fish_w4a16_g128_gemv_bf16(A, Wq, scales, res, D2, M, N, Kdim)
        ref2 = (A.float() @ W_deq.T + res.float()).to(torch.bfloat16)
        md2 = (D2.float() - ref2.float()).abs().max().item()
        assert md2 < 0.08, f"fish_w4a16_gemv_res M={M} diff={md2}"
        ms = bench_cuda_ms(lambda M=M, A=A, D=D: K.fish_w4a16_g128_gemv_bf16(A, Wq, scales, None, D, M, N, Kdim))
        # W bytes = N*K/2 + scales
        w_bytes = N * Kdim // 2 + (Kdim // 128) * N * 2 + (M * Kdim + M * N) * 2
        gbps = w_bytes / (ms * 1e-3) / 1e9
        results.append({
            "family": "fish_tts",
            "kernel": f"fish_w4a16_g128_gemv_m{M}",
            "shape": f"M={M},N={N},K={Kdim}",
            "status": "PASS",
            "max_abs_diff": round(md, 5),
            "latency_ms": round(ms, 5),
            "effective_gbps": round(gbps, 1),
        })


def test_asr(dev, results: list[dict]) -> None:
    torch.manual_seed(123)
    # 1. fa_d64_sm86_launch (BLHD layout, non-causal & causal)
    B, H, Lq, Lk, D = 2, 8, 128, 128, 64
    Q = torch.randn((B, Lq, H, D), dtype=torch.float16, device=dev) * 0.3
    Kk = torch.randn((B, Lk, H, D), dtype=torch.float16, device=dev) * 0.3
    V = torch.randn((B, Lk, H, D), dtype=torch.float16, device=dev) * 0.3
    O = torch.empty_like(Q)
    sc = 1.0 / math.sqrt(D)
    for causal in (0, 1):
        K.fa_d64_sm86_launch(Q, Kk, V, O, B, H, Lq, Lk, sc, causal)
        ref = F.scaled_dot_product_attention(
            Q.float().transpose(1, 2), Kk.float().transpose(1, 2), V.float().transpose(1, 2),
            is_causal=bool(causal)
        ).transpose(1, 2)
        md = (O.float() - ref).abs().max().item()
        assert md < 5e-3, f"fa_d64 causal={causal} diff={md}"
        ms = bench_cuda_ms(lambda c=causal: K.fa_d64_sm86_launch(Q, Kk, V, O, B, H, Lq, Lk, sc, c))
        results.append({
            "family": "asr",
            "kernel": f"fa_d64_sm86_causal{causal}",
            "shape": f"B={B},H={H},L={Lq},D={D}",
            "status": "PASS",
            "max_abs_diff": round(md, 5),
            "latency_ms": round(ms, 5),
        })

    # 2. ASR ops
    rows, D_op = 64, 512
    xr = torch.randn((rows, D_op), dtype=torch.float16, device=dev)
    delta = torch.randn((rows, D_op), dtype=torch.float16, device=dev)
    lnw = torch.randn((D_op,), dtype=torch.float32, device=dev)
    lnb = torch.randn((D_op,), dtype=torch.float32, device=dev)
    yo = torch.empty_like(xr)
    xr_copy = xr.clone()
    K.asr_fused_add_layernorm_f16(xr_copy, delta, lnw, lnb, yo, rows, D_op, 0.5, 1e-5)
    ref_x = xr.float() + 0.5 * delta.float()
    ref_y = F.layer_norm(ref_x, (D_op,), lnw, lnb, 1e-5)
    md = (yo.float() - ref_y).abs().max().item()
    assert md < 0.01, f"asr_add_ln diff={md}"
    results.append({"family": "asr", "kernel": "asr_fused_add_layernorm_f16", "shape": f"{rows}x{D_op}", "status": "PASS", "max_abs_diff": round(md, 5)})

    x_g = torch.randn((rows, D_op), dtype=torch.float16, device=dev)
    bias = torch.randn((D_op,), dtype=torch.float32, device=dev) * 0.2
    x_in = x_g.clone()
    K.asr_fused_bias_gelu_f16(x_in, bias, rows, D_op)
    md = (x_in.float() - F.gelu(x_g.float() + bias)).abs().max().item()
    assert md < 0.01, f"asr_bias_gelu diff={md}"
    results.append({"family": "asr", "kernel": "asr_fused_bias_gelu_f16", "shape": f"{rows}x{D_op}", "status": "PASS", "max_abs_diff": round(md, 5)})

    x_in = x_g.clone()
    K.asr_fused_bias_silu_f16(x_in, bias, rows, D_op)
    md = (x_in.float() - F.silu(x_g.float() + bias)).abs().max().item()
    assert md < 0.01, f"asr_bias_silu diff={md}"
    results.append({"family": "asr", "kernel": "asr_fused_bias_silu_f16", "shape": f"{rows}x{D_op}", "status": "PASS", "max_abs_diff": round(md, 5)})

    x_in = x_g.clone()
    K.asr_fused_layernorm_silu_f16(x_in, lnw, lnb, rows, D_op, 1e-5)
    md = (x_in.float() - F.silu(F.layer_norm(x_g.float(), (D_op,), lnw, lnb, 1e-5))).abs().max().item()
    assert md < 0.02, f"asr_ln_silu diff={md}"
    results.append({"family": "asr", "kernel": "asr_fused_layernorm_silu_f16", "shape": f"{rows}x{D_op}", "status": "PASS", "max_abs_diff": round(md, 5)})

    # Quantize row f16 -> s8
    s8_o = torch.empty((rows, D_op), dtype=torch.int8, device=dev)
    xs_o = torch.empty((rows,), dtype=torch.float32, device=dev)
    K.asr_quantize_row_f16_to_s8(x_g, s8_o, xs_o, rows, D_op)
    deq = s8_o.float() * xs_o[:, None]
    cos = F.cosine_similarity(deq.flatten(), x_g.float().flatten(), dim=0).item()
    assert cos > 0.999
    results.append({"family": "asr", "kernel": "asr_quantize_row_f16_to_s8", "shape": f"{rows}x{D_op}", "status": "PASS", "cosine": round(cos, 6)})

    # argmax_f32
    lg = torch.randn((8192,), dtype=torch.float32, device=dev)
    oid = torch.empty((1,), dtype=torch.int32, device=dev)
    K.asr_argmax_f32(lg, 8192, oid)
    assert int(oid.item()) == int(lg.argmax().item())
    results.append({"family": "asr", "kernel": "asr_argmax_f32", "shape": "N=8192", "status": "PASS", "exact_match": True})

    # FastConformer ops
    x_fc = torch.randn((256, 256), dtype=torch.float16, device=dev)
    x_fc_o = x_fc.clone()
    K.fc_relu_f16(x_fc_o, x_fc_o.numel())
    assert (x_fc_o - F.relu(x_fc)).abs().max().item() == 0.0
    results.append({"family": "asr", "kernel": "fc_relu_f16", "shape": "256x256", "status": "PASS", "max_abs_diff": 0.0})

    e1 = torch.randn((512,), dtype=torch.float16, device=dev)
    p1 = torch.randn((512,), dtype=torch.float16, device=dev)
    jo = torch.empty_like(e1)
    K.fc_joint_add_relu_f16(e1, p1, jo, 512)
    assert (jo.float() - F.relu(e1.float() + p1.float())).abs().max().item() < 2e-3
    results.append({"family": "asr", "kernel": "fc_joint_add_relu_f16", "shape": "H=512", "status": "PASS"})

    tdt_lg = torch.randn((1029,), dtype=torch.float32, device=dev)
    tdt_pair = torch.empty((2,), dtype=torch.int32, device=dev)
    K.fc_tdt_rnnt_argmax(tdt_lg, 1024, 5, 1023, 0.0, tdt_pair)
    assert int(tdt_pair[0].item()) == int(tdt_lg[:1024].argmax().item())
    assert int(tdt_pair[1].item()) == int(tdt_lg[1024:1029].argmax().item())
    results.append({"family": "asr", "kernel": "fc_tdt_rnnt_argmax", "shape": "V=1024+5", "status": "PASS", "exact_match": True})

    # Whisper ops
    qkv = torch.randn((64, 3 * 512), dtype=torch.float16, device=dev)
    wq = torch.empty((64, 512), dtype=torch.float16, device=dev)
    wk = torch.empty((64, 512), dtype=torch.float16, device=dev)
    wv = torch.empty((64, 512), dtype=torch.float16, device=dev)
    K.whisper_unpack_qkv_f16(qkv, wq, wk, wv, 64, 512)
    assert torch.equal(wq, qkv[:, :512]) and torch.equal(wk, qkv[:, 512:1024]) and torch.equal(wv, qkv[:, 1024:])
    results.append({"family": "asr", "kernel": "whisper_unpack_qkv_f16", "shape": "64x3x512", "status": "PASS", "max_abs_diff": 0.0})

    xv = torch.randn((1024,), dtype=torch.float16, device=dev) * 0.2
    Wv = torch.randn((512, 1024), dtype=torch.float16, device=dev) * 0.2
    bv = torch.randn((512,), dtype=torch.float32, device=dev) * 0.1
    ov16 = torch.empty((512,), dtype=torch.float16, device=dev)
    ov32 = torch.empty((512,), dtype=torch.float32, device=dev)
    K.sm86_gemv_f16_f32acc(xv, Wv, bv, ov16, ov32, 512, 1024)
    ref_v = (Wv.float() @ xv.float()) + bv
    md_v = (ov32 - ref_v).abs().max().item()
    assert md_v < 2e-3, f"sm86_gemv_f16_f32acc diff={md_v}"
    results.append({"family": "asr", "kernel": "sm86_gemv_f16_f32acc", "shape": "N=512,K=1024", "status": "PASS", "max_abs_diff": round(md_v, 6)})

    w_lg = torch.randn((4096,), dtype=torch.float32, device=dev)
    d_tok = torch.zeros((1,), dtype=torch.int32, device=dev)
    d_pos = torch.tensor([5], dtype=torch.int32, device=dev)
    K.whisper_argmax_step(w_lg, 4095, 0, d_tok, d_pos, 1)
    assert int(d_tok.item()) == int(w_lg.argmax().item()) and int(d_pos.item()) == 6
    K.whisper_argmax_step(w_lg, 4095, 1, d_tok, d_pos, 0)
    assert int(d_tok.item()) == int(w_lg[:4095].argmax().item()) and int(d_pos.item()) == 6
    results.append({"family": "asr", "kernel": "whisper_argmax_step", "shape": "V=4096", "status": "PASS", "exact_match": True})


def _pack_sp24_int4(wq: torch.Tensor, manter: torch.Tensor):
    from torch.sparse._semi_structured_conversions import (
        _calculate_meta_reordering_scatter_offsets as _offsets,
    )
    n, k = wq.shape
    g = wq.reshape(n, k // 8, 4, 2)
    ordem = manter.to(torch.int8).argsort(dim=-1, descending=True, stable=True)[..., :2]
    idx, _ = ordem.sort(dim=-1)
    vals = torch.gather(g, 2, idx.unsqueeze(-1).expand(-1, -1, -1, 2))
    A = pack_s4_nibbles(vals.reshape(n, k // 2).contiguous())
    nib = (idx[..., 0] | (idx[..., 1] << 2)).to(torch.int64).reshape(n, k // 64, 8)
    desloc = torch.arange(8, device=wq.device, dtype=torch.int64) * 4
    palavra = (nib << desloc).sum(-1)
    palavra = torch.where(palavra >= (1 << 31), palavra - (1 << 32), palavra).to(torch.int32)
    rows, cols = palavra.shape
    reord = palavra.new_empty((rows * cols,))
    reord.scatter_(0, _offsets(rows, cols, torch.int32, wq.device), palavra.reshape(-1))
    return A, reord.view(rows, cols).contiguous()


def test_sp24(dev, results: list[dict]) -> dict:
    info = {}
    if not K.has_sp24_lib():
        info["available"] = False
        return info

    from torch.sparse._semi_structured_conversions import (
        sparse_semi_structured_from_dense_cutlass as pack_cutlass,
    )
    prop = torch.cuda.get_device_properties(dev)
    smem_limit = prop.shared_memory_per_block_optin
    info["available"] = True
    info["device_smem_optin_bytes"] = smem_limit

    bf_names = ["256x128x64_s4", "256x128x64_s2", "128x128x64_s3", "128x128x64_s2"]
    bf_smems = {bf_names[i]: K.sp24_bf16_smem_bytes(i) for i in range(4)}
    info["bf16_smem_bytes"] = bf_smems

    int_names = ["int8_128x128x128_s3", "int8_128x128x128_s2", "int4_128x128x256_s3", "int4_128x128x256_s2"]
    info["int_smem_bytes"] = {int_names[i]: K.sp24_int_smem_bytes(i) for i in range(4)}
    info["int_params"] = {int_names[i]: list(K.sp24_int_params(i)) for i in range(4)}

    torch.manual_seed(0)
    # BF16 2:4 Sparse GEMM
    M, N, Kdim = 1024, 1024, 1024
    w = torch.randn((M, Kdim), dtype=torch.bfloat16, device=dev) * 0.2
    g = w.abs().reshape(M, Kdim // 4, 4)
    idx = g.argsort(dim=-1)[..., :2]
    mask = torch.ones_like(g, dtype=torch.bool).scatter_(-1, idx, False)
    w_pruned = (w.reshape(M, Kdim // 4, 4) * mask).reshape(M, Kdim).contiguous()
    a_comp, meta = pack_cutlass(w_pruned)
    b = torch.randn((Kdim, N), dtype=torch.bfloat16, device=dev) * 0.2
    ref_bf = w_pruned @ b
    for cfg in range(4):
        if bf_smems[bf_names[cfg]] > smem_limit:
            results.append({
                "family": "sparse24",
                "kernel": f"sp24_bf16_{bf_names[cfg]}",
                "shape": f"M={M},N={N},K={Kdim}",
                "status": "SKIPPED_EXCEEDS_SMEM",
                "smem_bytes": bf_smems[bf_names[cfg]],
                "device_smem_limit": smem_limit,
            })
            continue
        out = K.sp24_bf16_mm(a_comp, b, meta, cfg=cfg)
        md = (out.float() - ref_bf.float()).abs().max().item()
        assert md < 0.05, f"sp24_bf16 cfg={cfg} diff={md}"
        ms = bench_cuda_ms(lambda c=cfg: K.sp24_bf16_mm(a_comp, b, meta, cfg=c, out=out))
        tflops = (2.0 * M * N * Kdim) / (ms * 1e-3) / 1e12
        results.append({
            "family": "sparse24",
            "kernel": f"sp24_bf16_{bf_names[cfg]}",
            "shape": f"M={M},N={N},K={Kdim}",
            "status": "PASS",
            "smem_bytes": bf_smems[bf_names[cfg]],
            "max_abs_diff": round(md, 5),
            "latency_ms": round(ms, 5),
            "dense_equiv_tflops": round(tflops, 2),
        })

    # INT8 2:4 Sparse GEMM (exact int32 parity!)
    wi = torch.randint(-64, 64, (M, Kdim), dtype=torch.int8, device=dev)
    g = wi.abs().reshape(M, Kdim // 4, 4)
    idx = g.argsort(dim=-1)[..., :2]
    mask = torch.ones_like(g, dtype=torch.bool).scatter_(-1, idx, False)
    wi_p = (wi.reshape(M, Kdim // 4, 4) * mask).reshape(M, Kdim).contiguous()
    a8, meta8 = pack_cutlass(wi_p)
    b8_row = torch.randint(-64, 64, (N, Kdim), dtype=torch.int8, device=dev).contiguous()  # ColMajor [K, N]
    ref_i8 = (wi_p.float() @ b8_row.float().T).to(torch.int32)
    for cfg in (0, 1):
        out8 = K.sp24_int_mm(a8, b8_row, meta8, M, N, Kdim, cfg=cfg)
        md = int((out8 - ref_i8).abs().max().item())
        assert md == 0, f"sp24_int8 cfg={cfg} diff={md}"
        ms = bench_cuda_ms(lambda c=cfg: K.sp24_int_mm(a8, b8_row, meta8, M, N, Kdim, cfg=c, out=out8))
        tops = (2.0 * M * N * Kdim) / (ms * 1e-3) / 1e12
        results.append({
            "family": "sparse24",
            "kernel": f"sp24_{int_names[cfg]}",
            "shape": f"M={M},N={N},K={Kdim}",
            "status": "PASS",
            "exact_max_abs_diff": md,
            "latency_ms": round(ms, 5),
            "dense_equiv_tops": round(tops, 2),
        })

    # INT4 pair-wise 2:4 Sparse GEMM (exact int32 parity!)
    w4_raw = torch.randint(-7, 8, (M, Kdim), dtype=torch.int8, device=dev)
    g4 = w4_raw.reshape(M, Kdim // 8, 4, 2)
    score = g4.abs().sum(-1)
    weak = score.argsort(dim=-1)[..., :2]
    keep = torch.ones_like(score, dtype=torch.bool).scatter_(-1, weak, False)
    w4_p = (g4 * keep.unsqueeze(-1)).reshape(M, Kdim).contiguous()
    a4, meta4 = _pack_sp24_int4(w4_p, keep)
    b4_vals = torch.randint(-7, 8, (N, Kdim), dtype=torch.int8, device=dev)
    b4_pk = pack_s4_nibbles(b4_vals)
    ref_i4 = (w4_p.float() @ b4_vals.float().T).to(torch.int32)
    for cfg in (2, 3):
        out4 = K.sp24_int_mm(a4, b4_pk, meta4, M, N, Kdim, cfg=cfg)
        md = int((out4 - ref_i4).abs().max().item())
        assert md == 0, f"sp24_int4 cfg={cfg} diff={md}"
        ms = bench_cuda_ms(lambda c=cfg: K.sp24_int_mm(a4, b4_pk, meta4, M, N, Kdim, cfg=c, out=out4))
        tops = (2.0 * M * N * Kdim) / (ms * 1e-3) / 1e12
        results.append({
            "family": "sparse24",
            "kernel": f"sp24_{int_names[cfg]}",
            "shape": f"M={M},N={N},K={Kdim}",
            "status": "PASS",
            "exact_max_abs_diff": md,
            "latency_ms": round(ms, 5),
            "dense_equiv_tops": round(tops, 2),
        })

    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(ROOT / "benchmarks" / "bench_sm86.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    prop = torch.cuda.get_device_properties(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    results: list[dict] = []
    t0 = time.perf_counter()
    test_imma(dev, results)
    test_cortex(dev, results)
    test_fish(dev, results)
    test_asr(dev, results)
    sp24_info = test_sp24(dev, results)
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)

    report = {
        "device": prop.name,
        "compute_capability": f"{prop.major}.{prop.minor}",
        "sm_count": prop.multi_processor_count,
        "shared_memory_per_block_optin_bytes": prop.shared_memory_per_block_optin,
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "peak_vram_allocated_mib": round(peak_mib, 2),
        "total_test_time_s": round(elapsed, 2),
        "sp24_info": sp24_info,
        "summary": {
            "total": len(results),
            "passed": sum(1 for r in results if r["status"] == "PASS"),
            "skipped_exceeds_smem": sum(1 for r in results if r["status"] == "SKIPPED_EXCEEDS_SMEM"),
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"ALL TESTS DONE in {elapsed:.2f}s | peak VRAM={peak_mib:.1f} MiB | "
          f"passed={report['summary']['passed']}/{report['summary']['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
