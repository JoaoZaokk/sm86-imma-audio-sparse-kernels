# SPDX-License-Identifier: Apache-2.0
"""ctypes bindings for libsm86_imma_audio_sparse.so and libsp24_sm86.so."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import torch

_PKG_DIR = Path(__file__).resolve().parent
_MAIN_LIB_PATH = _PKG_DIR / "libsm86_imma_audio_sparse.so"
_SP24_LIB_PATH = _PKG_DIR / "libsp24_sm86.so"

_main_lib: Optional[ctypes.CDLL] = None
_sp24_lib: Optional[ctypes.CDLL] = None
_inited = False

_P = ctypes.c_void_p
_I = ctypes.c_int
_I32 = ctypes.c_int32
_I64 = ctypes.c_int64
_U64 = ctypes.c_size_t
_F = ctypes.c_float


def _stream_ptr(stream: Optional[int] = None) -> _P:
    if stream is not None:
        return _P(int(stream))
    return _P(int(torch.cuda.current_stream().cuda_stream))


def _ptr(t: Optional[torch.Tensor]) -> _P:
    return _P(0) if t is None else _P(int(t.data_ptr()))


def _get_main_lib() -> ctypes.CDLL:
    global _main_lib, _inited
    if _main_lib is None:
        if not _MAIN_LIB_PATH.exists():
            raise FileNotFoundError(f"Missing native library: {_MAIN_LIB_PATH}")
        _main_lib = ctypes.CDLL(str(_MAIN_LIB_PATH))
        _bind_main(_main_lib)
    if not _inited:
        rc = _main_lib.imma_lmhead_argmax_init()
        if rc != 0:
            raise RuntimeError(f"imma_lmhead_argmax_init failed: {rc}")
        rc = _main_lib.cortex_init_sm86_kernel_attrs()
        if rc != 0:
            raise RuntimeError(f"cortex_init_sm86_kernel_attrs failed: {rc}")
        _inited = True
    return _main_lib


def has_sp24_lib() -> bool:
    return _SP24_LIB_PATH.exists()


def _get_sp24_lib() -> ctypes.CDLL:
    global _sp24_lib
    if _sp24_lib is None:
        if not _SP24_LIB_PATH.exists():
            raise FileNotFoundError(f"Missing optional 2:4 sparse library: {_SP24_LIB_PATH}")
        _sp24_lib = ctypes.CDLL(str(_SP24_LIB_PATH))
        _bind_sp24(_sp24_lib)
    return _sp24_lib


def _check_rc(name: str, rc: int) -> None:
    if rc != 0:
        raise RuntimeError(f"{name} failed with error code {rc}")


def _bind_main(lib: ctypes.CDLL) -> None:
    # IMMA
    lib.imma_s4_gemm_64x64.argtypes = [_P, _P, _P, _P, _P, _P, _I, _I, _I, _I, _P]
    lib.imma_s4_gemm_64x64.restype = _I
    lib.imma_s8_gemm_64x64.argtypes = [_P, _P, _P, _P, _P, _P, _I, _I, _I, _I, _P]
    lib.imma_s8_gemm_64x64.restype = _I
    lib.imma_lmhead_argmax_init.argtypes = []
    lib.imma_lmhead_argmax_init.restype = _I
    lib.imma_lmhead_argmax_s4.argtypes = [_P, _P, _P, _P, _P, _P, _P, _P, _I, _I, _I, _I, _P]
    lib.imma_lmhead_argmax_s4.restype = _I
    lib.imma_lmhead_argmax_s8.argtypes = [_P, _P, _P, _P, _P, _P, _P, _P, _I, _I, _I, _I, _P]
    lib.imma_lmhead_argmax_s8.restype = _I
    lib.imma_pack_weight_v2.argtypes = [_P, _P, _P, _I, _I, _F, _I, _I, _P]
    lib.imma_pack_weight_v2.restype = _I
    lib.imma_quant_2048_v2.argtypes = [_P, _P, _P, _I, _I, _F, _I, _I, _P]
    lib.imma_quant_2048_v2.restype = _I
    lib.imma_shortconv7_prefill_2048.argtypes = [_P, _P, _P, _I, _P]
    lib.imma_shortconv7_prefill_2048.restype = _I
    lib.imma_transpose_conv_w_soa_2048.argtypes = [_P, _P, _P]
    lib.imma_transpose_conv_w_soa_2048.restype = _I
    lib.imma_shortconv7_decode_ring_2048_bf16.argtypes = [_P, _P, _P, _P, _P, _I, _P]
    lib.imma_shortconv7_decode_ring_2048_bf16.restype = _I

    # Cortex
    lib.cortex_init_sm86_kernel_attrs.argtypes = []
    lib.cortex_init_sm86_kernel_attrs.restype = _I
    lib.cortex_build_varlen_tiles.argtypes = [_P, _P, _P, _P, _P, _I, _I, _P]
    lib.cortex_build_varlen_tiles.restype = _I
    lib.cortex_flash_attn_varlen_d32_alibi_f32.argtypes = [
        _P, _P, _P, _P, _I, _I, _I, _I, _P, _P, _P, _P, _I, _I, _F, _F, _P
    ]
    lib.cortex_flash_attn_varlen_d32_alibi_f32.restype = _I
    lib.cortex_flash_attn_varlen_d64_f16.argtypes = [
        _P, _P, _P, _P, _I, _I, _I, _I, _P, _P, _P, _P, _I, _I, _F, _P
    ]
    lib.cortex_flash_attn_varlen_d64_f16.restype = _I
    lib.cortex_flash_attn_varlen_d256_swa_bf16.argtypes = [
        _P, _P, _P, _P, _I, _I, _I, _I, _P, _P, _P, _P, _I, _I, _I, _F, _I, _P
    ]
    lib.cortex_flash_attn_varlen_d256_swa_bf16.restype = _I
    lib.cortex_flash_attn_varlen_d512_global_bf16.argtypes = [
        _P, _P, _P, _P, _I, _I, _I, _I, _P, _P, _P, _P, _I, _I, _I, _F, _P
    ]
    lib.cortex_flash_attn_varlen_d512_global_bf16.restype = _I
    lib.cortex_gemm_f16_epi_sm86.argtypes = [_P, _P, _P, _P, _I, _I, _I, _I, _P]
    lib.cortex_gemm_f16_epi_sm86.restype = _I
    lib.cortex_gemm_bf16_smallm_splitk_sm86.argtypes = [_P, _P, _P, _P, _I, _I, _I, _P]
    lib.cortex_gemm_bf16_smallm_splitk_sm86.restype = _I
    lib.cortex_gemm_q8_0_soa_smallm_splitk_sm86.argtypes = [_P, _P, _P, _P, _P, _I, _I, _I, _P]
    lib.cortex_gemm_q8_0_soa_smallm_splitk_sm86.restype = _I
    lib.cortex_rmsnorm_bf16.argtypes = [_P, _P, _P, _I, _I, _F, _P]
    lib.cortex_rmsnorm_bf16.restype = _I
    lib.cortex_qkv_rmsnorm_rope_bf16.argtypes = [_P, _I, _P, _P, _P, _I, _I, _I, _I, _F, _F, _P]
    lib.cortex_qkv_rmsnorm_rope_bf16.restype = _I
    lib.cortex_postnorm_res_prenorm_bf16.argtypes = [_P, _P, _P, _P, _P, _P, _I, _I, _F, _P]
    lib.cortex_postnorm_res_prenorm_bf16.restype = _I
    lib.cortex_geglu_bf16.argtypes = [_P, _P, _I, _I, _P]
    lib.cortex_geglu_bf16.restype = _I
    lib.cortex_geglu_f32_to_f16.argtypes = [_P, _P, _I, _I, _P]
    lib.cortex_geglu_f32_to_f16.restype = _I
    lib.cortex_res_layernorm_f32_to_f16.argtypes = [_P, _P, _P, _P, _P, _P, _I, _I, _F, _P]
    lib.cortex_res_layernorm_f32_to_f16.restype = _I
    lib.cortex_bert_embed_ln_f16.argtypes = [_P, _P, _P, _P, _P, _P, _P, _P, _P, _I, _I, _F, _P]
    lib.cortex_bert_embed_ln_f16.restype = _I

    # Fish TTS
    lib.fish_dac_snake1d_bf16.argtypes = [_P, _P, _P, _P, _I, _I, _I, _P]
    lib.fish_dac_snake1d_bf16.restype = _I
    lib.fish_dac_snake1d_fp16.argtypes = [_P, _P, _P, _P, _I, _I, _I, _P]
    lib.fish_dac_snake1d_fp16.restype = _I
    lib.fish_dac_snake1d_fp32.argtypes = [_P, _P, _P, _P, _I, _I, _I, _P]
    lib.fish_dac_snake1d_fp32.restype = _I
    lib.fish_pack_w4a16_g128_bf16.argtypes = [_P, _P, _P, _I, _I, _P]
    lib.fish_pack_w4a16_g128_bf16.restype = _I
    lib.fish_w4a16_g128_gemv_bf16.argtypes = [_P, _P, _P, _P, _P, _I, _I, _I, _P]
    lib.fish_w4a16_g128_gemv_bf16.restype = _I

    # ASR FlashAttention
    lib.fa_d64_sm86_launch.argtypes = [_P, _P, _P, _P, _I, _I, _I, _I, _F, _I, _P]
    lib.fa_d64_sm86_launch.restype = _I
    lib.relpos_fa_d128_sm86_launch.argtypes = [
        _P, _P, _P, _P, _P, _P, _P, _I, _I, _I, _I, _I, _I, _F, _F, _F, _I, _F, _P
    ]
    lib.relpos_fa_d128_sm86_launch.restype = _I

    # ASR ops
    lib.asr_fused_add_layernorm_f16.argtypes = [_P, _P, _P, _P, _P, _I, _I, _F, _F, _P]
    lib.asr_fused_add_layernorm_f16.restype = _I
    lib.asr_fused_bias_gelu_f16.argtypes = [_P, _P, _I, _I, _P]
    lib.asr_fused_bias_gelu_f16.restype = _I
    lib.asr_fused_bias_silu_f16.argtypes = [_P, _P, _I, _I, _P]
    lib.asr_fused_bias_silu_f16.restype = _I
    lib.asr_fused_conformer_dwconv_f16.argtypes = [_P, _P, _P, _P, _P, _P, _I, _I, _I, _I, _I, _P]
    lib.asr_fused_conformer_dwconv_f16.restype = _I
    lib.asr_fused_layernorm_silu_f16.argtypes = [_P, _P, _P, _I, _I, _F, _P]
    lib.asr_fused_layernorm_silu_f16.restype = _I
    lib.asr_quantize_row_f16_to_s8.argtypes = [_P, _P, _P, _I, _I, _P]
    lib.asr_quantize_row_f16_to_s8.restype = _I
    lib.asr_bf16_to_f16_add.argtypes = [_P, _P, _P, _I, _I, _F, _I, _P]
    lib.asr_bf16_to_f16_add.restype = _I
    lib.asr_argmax_f32.argtypes = [_P, _I, _P, _P]
    lib.asr_argmax_f32.restype = _I

    # FastConformer
    lib.fc_nemo_logmel_norm.argtypes = [_P, _I, _I, _I, _F, _I, _P]
    lib.fc_nemo_logmel_norm.restype = _I
    lib.fc_relu_f16.argtypes = [_P, _U64, _P]
    lib.fc_relu_f16.restype = _I
    lib.fc_joint_add_relu_f16.argtypes = [_P, _P, _P, _I, _P]
    lib.fc_joint_add_relu_f16.restype = _I
    lib.fc_gen_rel_pos_enc_f16.argtypes = [_P, _I, _I, _P]
    lib.fc_gen_rel_pos_enc_f16.restype = _I
    lib.fc_tdt_rnnt_argmax.argtypes = [_P, _I, _I, _I, _F, _P, _P]
    lib.fc_tdt_rnnt_argmax.restype = _I

    # Whisper
    lib.whisper_im2col_k3_f16.argtypes = [_P, _P, _I, _I, _I, _I, _P]
    lib.whisper_im2col_k3_f16.restype = _I
    lib.whisper_gelu_add_pe_f16.argtypes = [_P, _P, _P, _I, _I, _P]
    lib.whisper_gelu_add_pe_f16.restype = _I
    lib.whisper_unpack_qkv_f16.argtypes = [_P, _P, _P, _P, _I, _I, _P]
    lib.whisper_unpack_qkv_f16.restype = _I
    lib.sm86_gemv_f16_f32acc.argtypes = [_P, _P, _P, _P, _P, _I, _I, _P]
    lib.sm86_gemv_f16_f32acc.restype = _I
    lib.whisper_argmax_step.argtypes = [_P, _I, _I, _P, _P, _I, _P]
    lib.whisper_argmax_step.restype = _I
    lib.whisper_bf16_to_f32_bias.argtypes = [_P, _P, _P, _I, _P]
    lib.whisper_bf16_to_f32_bias.restype = _I
    lib.whisper_bf16_to_f16_bias.argtypes = [_P, _P, _P, _I, _P]
    lib.whisper_bf16_to_f16_bias.restype = _I
    lib.whisper_f16_to_bf16.argtypes = [_P, _P, _I, _P]
    lib.whisper_f16_to_bf16.restype = _I


def _bind_sp24(lib: ctypes.CDLL) -> None:
    lib.sp24_bf16_smem_bytes.argtypes = [_I]
    lib.sp24_bf16_smem_bytes.restype = _I64
    lib.sp24_int_smem_bytes.argtypes = [_I]
    lib.sp24_int_smem_bytes.restype = _I64
    lib.sp24_int_params.argtypes = [_I, _P]
    lib.sp24_int_params.restype = _I
    lib.sp24_bf16_workspace_size.argtypes = [_I, _I, _I, _I]
    lib.sp24_bf16_workspace_size.restype = _U64
    lib.sp24_int_workspace_size.argtypes = [_I, _I, _I, _I]
    lib.sp24_int_workspace_size.restype = _U64
    lib.sp24_bf16_mm.argtypes = [_P, _P, _P, _P, _P, _U64, _I, _I, _I, _I, _P]
    lib.sp24_bf16_mm.restype = _I
    lib.sp24_int_mm.argtypes = [_P, _P, _P, _P, _P, _U64, _I, _I, _I, _I, _P]
    lib.sp24_int_mm.restype = _I


# ---------------------------------------------------------------------------
# Public Python API
# ---------------------------------------------------------------------------

def imma_lmhead_argmax_init() -> None:
    _get_main_lib()


def cortex_init_sm86_kernel_attrs() -> None:
    _get_main_lib()


def imma_s4_gemm_64x64(
    a_q4: torch.Tensor, b_q4: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor,
    d_bf16: torch.Tensor, ws_i32: Optional[torch.Tensor],
    m: int, n: int, k: int, split_k: int = 1, stream: Optional[int] = None,
) -> None:
    _check_rc("imma_s4_gemm_64x64", _get_main_lib().imma_s4_gemm_64x64(
        _ptr(a_q4), _ptr(b_q4), _ptr(xs), _ptr(ws), _ptr(d_bf16), _ptr(ws_i32),
        int(m), int(n), int(k), int(split_k), _stream_ptr(stream)))


def imma_s8_gemm_64x64(
    a_q8: torch.Tensor, b_q8: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor,
    d_bf16: torch.Tensor, ws_i32: Optional[torch.Tensor],
    m: int, n: int, k: int, split_k: int = 1, stream: Optional[int] = None,
) -> None:
    _check_rc("imma_s8_gemm_64x64", _get_main_lib().imma_s8_gemm_64x64(
        _ptr(a_q8), _ptr(b_q8), _ptr(xs), _ptr(ws), _ptr(d_bf16), _ptr(ws_i32),
        int(m), int(n), int(k), int(split_k), _stream_ptr(stream)))


def imma_lmhead_argmax_s4(
    a_q4: torch.Tensor, b_q4: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor,
    partial_v: torch.Tensor, partial_i: torch.Tensor, inv_perm: Optional[torch.Tensor],
    out_toks: torch.Tensor, m: int, n_pad256: int, n_active: int, k: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("imma_lmhead_argmax_s4", _get_main_lib().imma_lmhead_argmax_s4(
        _ptr(a_q4), _ptr(b_q4), _ptr(xs), _ptr(ws),
        _ptr(partial_v), _ptr(partial_i), _ptr(inv_perm), _ptr(out_toks),
        int(m), int(n_pad256), int(n_active), int(k), _stream_ptr(stream)))


def imma_lmhead_argmax_s8(
    a_q8: torch.Tensor, b_q8: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor,
    partial_v: torch.Tensor, partial_i: torch.Tensor, inv_perm: Optional[torch.Tensor],
    out_toks: torch.Tensor, m: int, n_pad256: int, n_active: int, k: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("imma_lmhead_argmax_s8", _get_main_lib().imma_lmhead_argmax_s8(
        _ptr(a_q8), _ptr(b_q8), _ptr(xs), _ptr(ws),
        _ptr(partial_v), _ptr(partial_i), _ptr(inv_perm), _ptr(out_toks),
        int(m), int(n_pad256), int(n_active), int(k), _stream_ptr(stream)))


def imma_pack_weight_v2(
    w_bf16: torch.Tensor, w_q: torch.Tensor, ws_f32: torch.Tensor,
    n: int, k: int, clip_ratio: float = 1.0, qmode: int = 1, fwht_mode: int = 1,
    stream: Optional[int] = None,
) -> None:
    _check_rc("imma_pack_weight_v2", _get_main_lib().imma_pack_weight_v2(
        _ptr(w_bf16), _ptr(w_q), _ptr(ws_f32),
        int(n), int(k), float(clip_ratio), int(qmode), int(fwht_mode), _stream_ptr(stream)))


def imma_quant_2048_v2(
    a_bf16: torch.Tensor, a_q: torch.Tensor, xs_f32: torch.Tensor,
    m_real: int, m_pad: int, clip_ratio: float = 1.0, qmode: int = 1, fwht_mode: int = 1,
    stream: Optional[int] = None,
) -> None:
    _check_rc("imma_quant_2048_v2", _get_main_lib().imma_quant_2048_v2(
        _ptr(a_bf16), _ptr(a_q), _ptr(xs_f32),
        int(m_real), int(m_pad), float(clip_ratio), int(qmode), int(fwht_mode), _stream_ptr(stream)))


def imma_shortconv7_prefill_2048(
    bcx_bf16: torch.Tensor, cw_bf16: torch.Tensor, out_bf16: torch.Tensor, length: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("imma_shortconv7_prefill_2048", _get_main_lib().imma_shortconv7_prefill_2048(
        _ptr(bcx_bf16), _ptr(cw_bf16), _ptr(out_bf16), int(length), _stream_ptr(stream)))


def imma_transpose_conv_w_soa_2048(
    cw_bf16: torch.Tensor, cw_soa_bf16: torch.Tensor, stream: Optional[int] = None,
) -> None:
    _check_rc("imma_transpose_conv_w_soa_2048", _get_main_lib().imma_transpose_conv_w_soa_2048(
        _ptr(cw_bf16), _ptr(cw_soa_bf16), _stream_ptr(stream)))


def imma_shortconv7_decode_ring_2048_bf16(
    bcx_bf16: torch.Tensor, cw_soa_bf16: torch.Tensor, state_ring_bf16: torch.Tensor,
    d_pos: torch.Tensor, out_bf16: torch.Tensor, b_real: int, stream: Optional[int] = None,
) -> None:
    _check_rc("imma_shortconv7_decode_ring_2048_bf16", _get_main_lib().imma_shortconv7_decode_ring_2048_bf16(
        _ptr(bcx_bf16), _ptr(cw_soa_bf16), _ptr(state_ring_bf16),
        _ptr(d_pos), _ptr(out_bf16), int(b_real), _stream_ptr(stream)))


def cortex_build_varlen_tiles(
    d_cu_seqlens: torch.Tensor, d_n_seqs: torch.Tensor, d_tile_seq: torch.Tensor,
    d_tile_qoff: torch.Tensor, d_n_tiles: torch.Tensor, bq: int, max_tiles: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_build_varlen_tiles", _get_main_lib().cortex_build_varlen_tiles(
        _ptr(d_cu_seqlens), _ptr(d_n_seqs), _ptr(d_tile_seq), _ptr(d_tile_qoff),
        _ptr(d_n_tiles), int(bq), int(max_tiles), _stream_ptr(stream)))


def cortex_flash_attn_varlen_d32_alibi_f32(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o_f16: torch.Tensor,
    stride_q: int, stride_k: int, stride_v: int, stride_o: int,
    d_cu_seqlens: torch.Tensor, d_tile_seq: torch.Tensor, d_tile_qoff: torch.Tensor,
    d_n_tiles: torch.Tensor, max_tiles: int, n_head: int, scale: float, max_bias: float,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_flash_attn_varlen_d32_alibi_f32", _get_main_lib().cortex_flash_attn_varlen_d32_alibi_f32(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o_f16),
        int(stride_q), int(stride_k), int(stride_v), int(stride_o),
        _ptr(d_cu_seqlens), _ptr(d_tile_seq), _ptr(d_tile_qoff), _ptr(d_n_tiles),
        int(max_tiles), int(n_head), float(scale), float(max_bias), _stream_ptr(stream)))


def cortex_flash_attn_varlen_d64_f16(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
    stride_q: int, stride_k: int, stride_v: int, stride_o: int,
    d_cu_seqlens: torch.Tensor, d_tile_seq: torch.Tensor, d_tile_qoff: torch.Tensor,
    d_n_tiles: torch.Tensor, max_tiles: int, n_head: int, scale: float,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_flash_attn_varlen_d64_f16", _get_main_lib().cortex_flash_attn_varlen_d64_f16(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o),
        int(stride_q), int(stride_k), int(stride_v), int(stride_o),
        _ptr(d_cu_seqlens), _ptr(d_tile_seq), _ptr(d_tile_qoff), _ptr(d_n_tiles),
        int(max_tiles), int(n_head), float(scale), _stream_ptr(stream)))


def cortex_flash_attn_varlen_d256_swa_bf16(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
    stride_q: int, stride_k: int, stride_v: int, stride_o: int,
    d_cu_seqlens: torch.Tensor, d_tile_seq: torch.Tensor, d_tile_qoff: torch.Tensor,
    d_n_tiles: torch.Tensor, max_tiles: int, n_head: int, n_head_kv: int,
    scale: float, n_swa: int, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_flash_attn_varlen_d256_swa_bf16", _get_main_lib().cortex_flash_attn_varlen_d256_swa_bf16(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o),
        int(stride_q), int(stride_k), int(stride_v), int(stride_o),
        _ptr(d_cu_seqlens), _ptr(d_tile_seq), _ptr(d_tile_qoff), _ptr(d_n_tiles),
        int(max_tiles), int(n_head), int(n_head_kv), float(scale), int(n_swa), _stream_ptr(stream)))


def cortex_flash_attn_varlen_d512_global_bf16(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
    stride_q: int, stride_k: int, stride_v: int, stride_o: int,
    d_cu_seqlens: torch.Tensor, d_tile_seq: torch.Tensor, d_tile_qoff: torch.Tensor,
    d_n_tiles: torch.Tensor, max_tiles: int, n_head: int, n_head_kv: int,
    scale: float, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_flash_attn_varlen_d512_global_bf16", _get_main_lib().cortex_flash_attn_varlen_d512_global_bf16(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o),
        int(stride_q), int(stride_k), int(stride_v), int(stride_o),
        _ptr(d_cu_seqlens), _ptr(d_tile_seq), _ptr(d_tile_qoff), _ptr(d_n_tiles),
        int(max_tiles), int(n_head), int(n_head_kv), float(scale), _stream_ptr(stream)))


def cortex_gemm_f16_epi_sm86(
    a_f16: torch.Tensor, w_f16: torch.Tensor, bias_f32: Optional[torch.Tensor],
    d_out: torch.Tensor, m: int, n: int, k: int, epi: int = 0, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_gemm_f16_epi_sm86", _get_main_lib().cortex_gemm_f16_epi_sm86(
        _ptr(a_f16), _ptr(w_f16), _ptr(bias_f32), _ptr(d_out),
        int(m), int(n), int(k), int(epi), _stream_ptr(stream)))


def cortex_gemm_bf16_smallm_splitk_sm86(
    a_bf16: torch.Tensor, w_bf16: torch.Tensor, d_bf16: torch.Tensor, d_splitk_f32: torch.Tensor,
    m: int, n: int, k: int, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_gemm_bf16_smallm_splitk_sm86", _get_main_lib().cortex_gemm_bf16_smallm_splitk_sm86(
        _ptr(a_bf16), _ptr(w_bf16), _ptr(d_bf16), _ptr(d_splitk_f32),
        int(m), int(n), int(k), _stream_ptr(stream)))


def cortex_gemm_q8_0_soa_smallm_splitk_sm86(
    a_bf16: torch.Tensor, w_qs: torch.Tensor, w_d_f16: torch.Tensor,
    d_bf16: torch.Tensor, d_splitk_f32: torch.Tensor,
    m: int, n: int, k: int, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_gemm_q8_0_soa_smallm_splitk_sm86", _get_main_lib().cortex_gemm_q8_0_soa_smallm_splitk_sm86(
        _ptr(a_bf16), _ptr(w_qs), _ptr(w_d_f16), _ptr(d_bf16), _ptr(d_splitk_f32),
        int(m), int(n), int(k), _stream_ptr(stream)))


def cortex_rmsnorm_bf16(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, t: int, d: int, eps: float = 1e-6,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_rmsnorm_bf16", _get_main_lib().cortex_rmsnorm_bf16(
        _ptr(x), _ptr(w), _ptr(out), int(t), int(d), float(eps), _stream_ptr(stream)))


def cortex_qkv_rmsnorm_rope_bf16(
    qkv: torch.Tensor, stride_qkv: int, q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    d_positions: torch.Tensor, t: int, n_head: int, n_head_kv: int, head_dim: int,
    freq_base: float, eps: float, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_qkv_rmsnorm_rope_bf16", _get_main_lib().cortex_qkv_rmsnorm_rope_bf16(
        _ptr(qkv), int(stride_qkv), _ptr(q_norm_w), _ptr(k_norm_w), _ptr(d_positions),
        int(t), int(n_head), int(n_head_kv), int(head_dim), float(freq_base), float(eps), _stream_ptr(stream)))


def cortex_postnorm_res_prenorm_bf16(
    x: torch.Tensor, res: torch.Tensor, post_w: torch.Tensor, pre_w: torch.Tensor,
    res_out: torch.Tensor, norm_out: torch.Tensor, t: int, d: int, eps: float = 1e-6,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_postnorm_res_prenorm_bf16", _get_main_lib().cortex_postnorm_res_prenorm_bf16(
        _ptr(x), _ptr(res), _ptr(post_w), _ptr(pre_w), _ptr(res_out), _ptr(norm_out),
        int(t), int(d), float(eps), _stream_ptr(stream)))


def cortex_geglu_bf16(
    gate_up: torch.Tensor, out: torch.Tensor, t: int, ff: int, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_geglu_bf16", _get_main_lib().cortex_geglu_bf16(
        _ptr(gate_up), _ptr(out), int(t), int(ff), _stream_ptr(stream)))


def cortex_geglu_f32_to_f16(
    gate_up_f32: torch.Tensor, out_f16: torch.Tensor, t: int, ff: int, stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_geglu_f32_to_f16", _get_main_lib().cortex_geglu_f32_to_f16(
        _ptr(gate_up_f32), _ptr(out_f16), int(t), int(ff), _stream_ptr(stream)))


def cortex_res_layernorm_f32_to_f16(
    x_f32: torch.Tensor, res_f32: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor,
    out_f32: torch.Tensor, out_f16: torch.Tensor, t: int, d: int, eps: float = 1e-5,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_res_layernorm_f32_to_f16", _get_main_lib().cortex_res_layernorm_f32_to_f16(
        _ptr(x_f32), _ptr(res_f32), _ptr(ln_w), _ptr(ln_b), _ptr(out_f32), _ptr(out_f16),
        int(t), int(d), float(eps), _stream_ptr(stream)))


def cortex_bert_embed_ln_f16(
    tok_embd_f16: torch.Tensor, type_embd0: torch.Tensor, pos_embd: torch.Tensor,
    ln_w: torch.Tensor, ln_b: torch.Tensor, d_tokens: torch.Tensor, d_positions: torch.Tensor,
    out_f32: torch.Tensor, out_f16: torch.Tensor, t: int, d: int, eps: float = 1e-12,
    stream: Optional[int] = None,
) -> None:
    _check_rc("cortex_bert_embed_ln_f16", _get_main_lib().cortex_bert_embed_ln_f16(
        _ptr(tok_embd_f16), _ptr(type_embd0), _ptr(pos_embd), _ptr(ln_w), _ptr(ln_b),
        _ptr(d_tokens), _ptr(d_positions), _ptr(out_f32), _ptr(out_f16),
        int(t), int(d), float(eps), _stream_ptr(stream)))


def fish_dac_snake1d_bf16(
    x: torch.Tensor, alpha: torch.Tensor, inv_a: torch.Tensor, y: torch.Tensor,
    b: int, c: int, t: int, stream: Optional[int] = None,
) -> None:
    _check_rc("fish_dac_snake1d_bf16", _get_main_lib().fish_dac_snake1d_bf16(
        _ptr(x), _ptr(alpha), _ptr(inv_a), _ptr(y), int(b), int(c), int(t), _stream_ptr(stream)))


def fish_dac_snake1d_fp16(
    x: torch.Tensor, alpha: torch.Tensor, inv_a: torch.Tensor, y: torch.Tensor,
    b: int, c: int, t: int, stream: Optional[int] = None,
) -> None:
    _check_rc("fish_dac_snake1d_fp16", _get_main_lib().fish_dac_snake1d_fp16(
        _ptr(x), _ptr(alpha), _ptr(inv_a), _ptr(y), int(b), int(c), int(t), _stream_ptr(stream)))


def fish_dac_snake1d_fp32(
    x: torch.Tensor, alpha: torch.Tensor, inv_a: torch.Tensor, y: torch.Tensor,
    b: int, c: int, t: int, stream: Optional[int] = None,
) -> None:
    _check_rc("fish_dac_snake1d_fp32", _get_main_lib().fish_dac_snake1d_fp32(
        _ptr(x), _ptr(alpha), _ptr(inv_a), _ptr(y), int(b), int(c), int(t), _stream_ptr(stream)))


def fish_pack_w4a16_g128_bf16(
    w_bf16: torch.Tensor, w_q4: torch.Tensor, scales_bf16: torch.Tensor, n: int, k: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("fish_pack_w4a16_g128_bf16", _get_main_lib().fish_pack_w4a16_g128_bf16(
        _ptr(w_bf16), _ptr(w_q4), _ptr(scales_bf16), int(n), int(k), _stream_ptr(stream)))


def fish_w4a16_g128_gemv_bf16(
    a_bf16: torch.Tensor, w_q4: torch.Tensor, scales_bf16: torch.Tensor,
    residual_bf16: Optional[torch.Tensor], d_bf16: torch.Tensor, m: int, n: int, k: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("fish_w4a16_g128_gemv_bf16", _get_main_lib().fish_w4a16_g128_gemv_bf16(
        _ptr(a_bf16), _ptr(w_q4), _ptr(scales_bf16), _ptr(residual_bf16), _ptr(d_bf16),
        int(m), int(n), int(k), _stream_ptr(stream)))


def fa_d64_sm86_launch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
    b: int, h: int, lq: int, lk: int, scale: float, causal: int = 0, stream: Optional[int] = None,
) -> None:
    _check_rc("fa_d64_sm86_launch", _get_main_lib().fa_d64_sm86_launch(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o), int(b), int(h), int(lq), int(lk),
        float(scale), int(causal), _stream_ptr(stream)))


def relpos_fa_d128_sm86_launch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p: torch.Tensor,
    pos_bias_u: torch.Tensor, pos_bias_v: torch.Tensor, o: torch.Tensor,
    h: int, t: int, pos_len: int, left_ctx: int, right_ctx: int, chunk_size: int,
    scale: float, content_scale: float, pos_scale: float, use_sink: int = 0,
    sink_logit: float = 0.0, stream: Optional[int] = None,
) -> None:
    _check_rc("relpos_fa_d128_sm86_launch", _get_main_lib().relpos_fa_d128_sm86_launch(
        _ptr(q), _ptr(k), _ptr(v), _ptr(p), _ptr(pos_bias_u), _ptr(pos_bias_v), _ptr(o),
        int(h), int(t), int(pos_len), int(left_ctx), int(right_ctx), int(chunk_size),
        float(scale), float(content_scale), float(pos_scale), int(use_sink), float(sink_logit),
        _stream_ptr(stream)))


def asr_fused_add_layernorm_f16(
    x_res: torch.Tensor, delta: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor,
    y_out: torch.Tensor, rows: int, d: int, res_scale: float = 1.0, eps: float = 1e-5,
    stream: Optional[int] = None,
) -> None:
    _check_rc("asr_fused_add_layernorm_f16", _get_main_lib().asr_fused_add_layernorm_f16(
        _ptr(x_res), _ptr(delta), _ptr(ln_w), _ptr(ln_b), _ptr(y_out),
        int(rows), int(d), float(res_scale), float(eps), _stream_ptr(stream)))


def asr_fused_bias_gelu_f16(
    x: torch.Tensor, bias: torch.Tensor, rows: int, d: int, stream: Optional[int] = None,
) -> None:
    _check_rc("asr_fused_bias_gelu_f16", _get_main_lib().asr_fused_bias_gelu_f16(
        _ptr(x), _ptr(bias), int(rows), int(d), _stream_ptr(stream)))


def asr_fused_bias_silu_f16(
    x: torch.Tensor, bias: torch.Tensor, rows: int, d: int, stream: Optional[int] = None,
) -> None:
    _check_rc("asr_fused_bias_silu_f16", _get_main_lib().asr_fused_bias_silu_f16(
        _ptr(x), _ptr(bias), int(rows), int(d), _stream_ptr(stream)))


def asr_fused_conformer_dwconv_f16(
    pw1: torch.Tensor, dw_w: torch.Tensor, dw_b: Optional[torch.Tensor],
    bn_scale: Optional[torch.Tensor], bn_bias: Optional[torch.Tensor], out: torch.Tensor,
    t: int, d: int, k: int, causal: int = 0, apply_bn_silu: int = 1, stream: Optional[int] = None,
) -> None:
    _check_rc("asr_fused_conformer_dwconv_f16", _get_main_lib().asr_fused_conformer_dwconv_f16(
        _ptr(pw1), _ptr(dw_w), _ptr(dw_b), _ptr(bn_scale), _ptr(bn_bias), _ptr(out),
        int(t), int(d), int(k), int(causal), int(apply_bn_silu), _stream_ptr(stream)))


def asr_fused_layernorm_silu_f16(
    x: torch.Tensor, ln_w: torch.Tensor, ln_b: torch.Tensor, rows: int, d: int,
    eps: float = 1e-5, stream: Optional[int] = None,
) -> None:
    _check_rc("asr_fused_layernorm_silu_f16", _get_main_lib().asr_fused_layernorm_silu_f16(
        _ptr(x), _ptr(ln_w), _ptr(ln_b), int(rows), int(d), float(eps), _stream_ptr(stream)))


def asr_quantize_row_f16_to_s8(
    x: torch.Tensor, out_s8: torch.Tensor, out_xs: torch.Tensor, rows: int, k: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("asr_quantize_row_f16_to_s8", _get_main_lib().asr_quantize_row_f16_to_s8(
        _ptr(x), _ptr(out_s8), _ptr(out_xs), int(rows), int(k), _stream_ptr(stream)))


def asr_bf16_to_f16_add(
    src_bf16: torch.Tensor, dst_f16: torch.Tensor, bias: Optional[torch.Tensor],
    rows: int, d: int, scale: float = 1.0, add_to_dst: int = 0, stream: Optional[int] = None,
) -> None:
    _check_rc("asr_bf16_to_f16_add", _get_main_lib().asr_bf16_to_f16_add(
        _ptr(src_bf16), _ptr(dst_f16), _ptr(bias), int(rows), int(d),
        float(scale), int(add_to_dst), _stream_ptr(stream)))


def asr_argmax_f32(
    logits: torch.Tensor, n: int, out_id: torch.Tensor, stream: Optional[int] = None,
) -> None:
    _check_rc("asr_argmax_f32", _get_main_lib().asr_argmax_f32(
        _ptr(logits), int(n), _ptr(out_id), _stream_ptr(stream)))


def fc_nemo_logmel_norm(
    mel: torch.Tensor, t: int, valid_frames: int, n_mels: int, log_guard: float = 2**-24,
    do_norm: int = 1, stream: Optional[int] = None,
) -> None:
    _check_rc("fc_nemo_logmel_norm", _get_main_lib().fc_nemo_logmel_norm(
        _ptr(mel), int(t), int(valid_frames), int(n_mels), float(log_guard), int(do_norm), _stream_ptr(stream)))


def fc_relu_f16(x: torch.Tensor, total: int, stream: Optional[int] = None) -> None:
    _check_rc("fc_relu_f16", _get_main_lib().fc_relu_f16(_ptr(x), int(total), _stream_ptr(stream)))


def fc_joint_add_relu_f16(
    enc_proj_t: torch.Tensor, pred_proj: torch.Tensor, out: torch.Tensor, h: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("fc_joint_add_relu_f16", _get_main_lib().fc_joint_add_relu_f16(
        _ptr(enc_proj_t), _ptr(pred_proj), _ptr(out), int(h), _stream_ptr(stream)))


def fc_gen_rel_pos_enc_f16(
    pe: torch.Tensor, pos_len: int, d: int, stream: Optional[int] = None,
) -> None:
    _check_rc("fc_gen_rel_pos_enc_f16", _get_main_lib().fc_gen_rel_pos_enc_f16(
        _ptr(pe), int(pos_len), int(d), _stream_ptr(stream)))


def fc_tdt_rnnt_argmax(
    logits: torch.Tensor, token_count: int, num_dur: int, blank_id: int,
    blank_penalty: float, out_pair: torch.Tensor, stream: Optional[int] = None,
) -> None:
    _check_rc("fc_tdt_rnnt_argmax", _get_main_lib().fc_tdt_rnnt_argmax(
        _ptr(logits), int(token_count), int(num_dur), int(blank_id),
        float(blank_penalty), _ptr(out_pair), _stream_ptr(stream)))


def whisper_im2col_k3_f16(
    inp: torch.Tensor, out: torch.Tensor, t_in: int, t_out: int, c_in: int, stride: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_im2col_k3_f16", _get_main_lib().whisper_im2col_k3_f16(
        _ptr(inp), _ptr(out), int(t_in), int(t_out), int(c_in), int(stride), _stream_ptr(stream)))


def whisper_gelu_add_pe_f16(
    x: torch.Tensor, bias: Optional[torch.Tensor], pe: Optional[torch.Tensor],
    t: int, d: int, stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_gelu_add_pe_f16", _get_main_lib().whisper_gelu_add_pe_f16(
        _ptr(x), _ptr(bias), _ptr(pe), int(t), int(d), _stream_ptr(stream)))


def whisper_unpack_qkv_f16(
    qkv: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    t: int, d: int, stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_unpack_qkv_f16", _get_main_lib().whisper_unpack_qkv_f16(
        _ptr(qkv), _ptr(q), _ptr(k), _ptr(v), int(t), int(d), _stream_ptr(stream)))


def sm86_gemv_f16_f32acc(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor],
    out_f16: Optional[torch.Tensor], out_f32: Optional[torch.Tensor],
    n: int, k: int, stream: Optional[int] = None,
) -> None:
    _check_rc("sm86_gemv_f16_f32acc", _get_main_lib().sm86_gemv_f16_f32acc(
        _ptr(x), _ptr(w), _ptr(bias), _ptr(out_f16), _ptr(out_f32), int(n), int(k), _stream_ptr(stream)))


def whisper_argmax_step(
    logits: torch.Tensor, token_eot: int, suppress_eot: int, d_tok: torch.Tensor,
    d_pos: torch.Tensor, inc_pos: int, stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_argmax_step", _get_main_lib().whisper_argmax_step(
        _ptr(logits), int(token_eot), int(suppress_eot), _ptr(d_tok), _ptr(d_pos),
        int(inc_pos), _stream_ptr(stream)))


def whisper_bf16_to_f32_bias(
    inp: torch.Tensor, bias: Optional[torch.Tensor], out: torch.Tensor, n: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_bf16_to_f32_bias", _get_main_lib().whisper_bf16_to_f32_bias(
        _ptr(inp), _ptr(bias), _ptr(out), int(n), _stream_ptr(stream)))


def whisper_bf16_to_f16_bias(
    inp: torch.Tensor, bias: Optional[torch.Tensor], out: torch.Tensor, n: int,
    stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_bf16_to_f16_bias", _get_main_lib().whisper_bf16_to_f16_bias(
        _ptr(inp), _ptr(bias), _ptr(out), int(n), _stream_ptr(stream)))


def whisper_f16_to_bf16(
    inp: torch.Tensor, out: torch.Tensor, n: int, stream: Optional[int] = None,
) -> None:
    _check_rc("whisper_f16_to_bf16", _get_main_lib().whisper_f16_to_bf16(
        _ptr(inp), _ptr(out), int(n), _stream_ptr(stream)))


# ---------------------------------------------------------------------------
# Optional CUTLASS 2:4 Structured Sparse Tensor Core GEMMs
# ---------------------------------------------------------------------------

def sp24_bf16_smem_bytes(cfg: int) -> int:
    return int(_get_sp24_lib().sp24_bf16_smem_bytes(int(cfg)))


def sp24_int_smem_bytes(cfg: int) -> int:
    return int(_get_sp24_lib().sp24_int_smem_bytes(int(cfg)))


def sp24_int_params(cfg: int) -> tuple[int, int, int, int]:
    arr = (ctypes.c_int64 * 4)()
    _check_rc("sp24_int_params", _get_sp24_lib().sp24_int_params(int(cfg), ctypes.byref(arr)))
    return (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]))


def sp24_bf16_workspace_size(cfg: int, m: int, n: int, k: int) -> int:
    return int(_get_sp24_lib().sp24_bf16_workspace_size(int(cfg), int(m), int(n), int(k)))


def sp24_int_workspace_size(cfg: int, m: int, n: int, k: int) -> int:
    return int(_get_sp24_lib().sp24_int_workspace_size(int(cfg), int(m), int(n), int(k)))


def sp24_bf16_mm(
    a_comp: torch.Tensor, b: torch.Tensor, meta: torch.Tensor,
    cfg: int = 2, out: Optional[torch.Tensor] = None, stream: Optional[int] = None,
) -> torch.Tensor:
    m, k = int(a_comp.shape[0]), int(b.shape[0])
    n = int(b.shape[1])
    if out is None:
        out = torch.empty((m, n), dtype=a_comp.dtype, device=a_comp.device)
    ws_sz = sp24_bf16_workspace_size(cfg, m, n, k)
    ws = torch.empty((max(ws_sz, 1),), dtype=torch.uint8, device=a_comp.device)
    _check_rc("sp24_bf16_mm", _get_sp24_lib().sp24_bf16_mm(
        _ptr(a_comp), _ptr(b), _ptr(meta), _ptr(out), _ptr(ws), ws_sz,
        m, n, k, int(cfg), _stream_ptr(stream)))
    return out


def sp24_int_mm(
    a_comp: torch.Tensor, b: torch.Tensor, meta: torch.Tensor,
    m: int, n: int, k: int, cfg: int = 0, out: Optional[torch.Tensor] = None,
    stream: Optional[int] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty((m, n), dtype=torch.int32, device=a_comp.device)
    ws_sz = sp24_int_workspace_size(cfg, m, n, k)
    ws = torch.empty((max(ws_sz, 1),), dtype=torch.uint8, device=a_comp.device)
    _check_rc("sp24_int_mm", _get_sp24_lib().sp24_int_mm(
        _ptr(a_comp), _ptr(b), _ptr(meta), _ptr(out), _ptr(ws), ws_sz,
        int(m), int(n), int(k), int(cfg), _stream_ptr(stream)))
    return out


__all__ = [
    "imma_s4_gemm_64x64",
    "imma_s8_gemm_64x64",
    "imma_lmhead_argmax_init",
    "imma_lmhead_argmax_s4",
    "imma_lmhead_argmax_s8",
    "imma_pack_weight_v2",
    "imma_quant_2048_v2",
    "imma_shortconv7_prefill_2048",
    "imma_transpose_conv_w_soa_2048",
    "imma_shortconv7_decode_ring_2048_bf16",
    "cortex_init_sm86_kernel_attrs",
    "cortex_build_varlen_tiles",
    "cortex_flash_attn_varlen_d32_alibi_f32",
    "cortex_flash_attn_varlen_d64_f16",
    "cortex_flash_attn_varlen_d256_swa_bf16",
    "cortex_flash_attn_varlen_d512_global_bf16",
    "cortex_gemm_f16_epi_sm86",
    "cortex_gemm_bf16_smallm_splitk_sm86",
    "cortex_gemm_q8_0_soa_smallm_splitk_sm86",
    "cortex_rmsnorm_bf16",
    "cortex_qkv_rmsnorm_rope_bf16",
    "cortex_postnorm_res_prenorm_bf16",
    "cortex_geglu_bf16",
    "cortex_geglu_f32_to_f16",
    "cortex_res_layernorm_f32_to_f16",
    "cortex_bert_embed_ln_f16",
    "fish_dac_snake1d_bf16",
    "fish_dac_snake1d_fp16",
    "fish_dac_snake1d_fp32",
    "fish_pack_w4a16_g128_bf16",
    "fish_w4a16_g128_gemv_bf16",
    "fa_d64_sm86_launch",
    "relpos_fa_d128_sm86_launch",
    "asr_fused_add_layernorm_f16",
    "asr_fused_bias_gelu_f16",
    "asr_fused_bias_silu_f16",
    "asr_fused_conformer_dwconv_f16",
    "asr_fused_layernorm_silu_f16",
    "asr_quantize_row_f16_to_s8",
    "asr_bf16_to_f16_add",
    "asr_argmax_f32",
    "fc_nemo_logmel_norm",
    "fc_relu_f16",
    "fc_joint_add_relu_f16",
    "fc_gen_rel_pos_enc_f16",
    "fc_tdt_rnnt_argmax",
    "whisper_im2col_k3_f16",
    "whisper_gelu_add_pe_f16",
    "whisper_unpack_qkv_f16",
    "sm86_gemv_f16_f32acc",
    "whisper_argmax_step",
    "whisper_bf16_to_f32_bias",
    "whisper_bf16_to_f16_bias",
    "whisper_f16_to_bf16",
    "has_sp24_lib",
    "sp24_bf16_smem_bytes",
    "sp24_int_smem_bytes",
    "sp24_int_params",
    "sp24_bf16_workspace_size",
    "sp24_int_workspace_size",
    "sp24_bf16_mm",
    "sp24_int_mm",
]
