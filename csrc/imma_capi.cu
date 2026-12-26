// SPDX-License-Identifier: Apache-2.0
// Pure C ABI wrappers for IMMA INT4/INT8 small-M Split-K GEMM, fused LM-head argmax,
// R-FWHT-256/2048 quantization/packing, and tiled ShortConv-7 kernels.
#include "lfm3_imma_gemm_smallm.cuh"
#include "lfm3_imma_lmhead_argmax.cuh"
#include "lfm3_imma_kernels_v3.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

// ---------------------------------------------------------------------------
// 1. Wave-filling 64x64 + Split-K IMMA.16864.S4 / IMMA.16832.S8 GEMMs
// ---------------------------------------------------------------------------
int imma_s4_gemm_64x64(
    const void* A_q4, const void* B_q4, const float* xs, const float* ws,
    void* D_bf16, int32_t* ws_i32, int M, int N, int K, int split_k, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((N & 63) != 0 || (K & 127) != 0) return -2;
    if (split_k != 1 && split_k != 2 && split_k != 4) return -3;
    lfm3_imma_smallm::launch_imma_64x64<true>(
        A_q4, B_q4, xs, ws, static_cast<__nv_bfloat16*>(D_bf16), ws_i32,
        M, N, K, split_k, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int imma_s8_gemm_64x64(
    const void* A_q8, const void* B_q8, const float* xs, const float* ws,
    void* D_bf16, int32_t* ws_i32, int M, int N, int K, int split_k, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((N & 63) != 0 || (K & 63) != 0) return -2;
    if (split_k != 1 && split_k != 2 && split_k != 4) return -3;
    lfm3_imma_smallm::launch_imma_64x64<false>(
        A_q8, B_q8, xs, ws, static_cast<__nv_bfloat16*>(D_bf16), ws_i32,
        M, N, K, split_k, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

// ---------------------------------------------------------------------------
// 2. Zero-logit-traffic fused IMMA.16864.S4 / IMMA.16832.S8 LM-Head + Argmax
// ---------------------------------------------------------------------------
int imma_lmhead_argmax_init() {
    lfm3_imma_lm::init_lmhead_argmax_smem();
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int imma_lmhead_argmax_s4(
    const void* A_q4, const void* B_q4, const float* xs, const float* ws,
    float* partial_v, int32_t* partial_i, const int32_t* inv_perm, int32_t* out_toks,
    int M, int N_pad256, int N_active, int K, void* stream) {
    if (M <= 0 || N_pad256 <= 0 || N_active <= 0 || K <= 0) return 0;
    if ((N_pad256 & 255) != 0 || (K & 127) != 0 || N_active > N_pad256) return -2;
    lfm3_imma_lm::launch_imma_lmhead_argmax<true>(
        A_q4, B_q4, xs, ws, partial_v, partial_i, inv_perm, out_toks,
        M, N_pad256, N_active, K, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int imma_lmhead_argmax_s8(
    const void* A_q8, const void* B_q8, const float* xs, const float* ws,
    float* partial_v, int32_t* partial_i, const int32_t* inv_perm, int32_t* out_toks,
    int M, int N_pad256, int N_active, int K, void* stream) {
    if (M <= 0 || N_pad256 <= 0 || N_active <= 0 || K <= 0) return 0;
    if ((N_pad256 & 255) != 0 || (K & 63) != 0 || N_active > N_pad256) return -2;
    lfm3_imma_lm::launch_imma_lmhead_argmax<false>(
        A_q8, B_q8, xs, ws, partial_v, partial_i, inv_perm, out_toks,
        M, N_pad256, N_active, K, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

// ---------------------------------------------------------------------------
// 3. R-FWHT Weight/Activation Quantizers (K=2048 for FWHT_MODE=2, mult of 256 for 0/1)
// ---------------------------------------------------------------------------
int imma_pack_weight_v2(
    const void* W_bf16, void* W_q, float* ws_f32,
    int N, int K, float clip_ratio, int qmode, int fwht_mode, void* stream) {
    if (N <= 0 || K <= 0) return 0;
    if (qmode != 1 && qmode != 2) return -2;
    if ((K & 255) != 0) return -3;
    if (fwht_mode == 2 && K != lfm3_imma_v3::D_MODEL) return -4;
    auto st = static_cast<cudaStream_t>(stream);
    const auto* W = static_cast<const __nv_bfloat16*>(W_bf16);
    if (qmode == 1) {
        if (fwht_mode == 0) lfm3_imma_v3::pack_weight_v2_kernel<1, 0><<<N, 256, 0, st>>>(W, W_q, ws_f32, N, K, clip_ratio);
        else if (fwht_mode == 1) lfm3_imma_v3::pack_weight_v2_kernel<1, 1><<<N, 256, 0, st>>>(W, W_q, ws_f32, N, K, clip_ratio);
        else if (fwht_mode == 2) lfm3_imma_v3::pack_weight_v2_kernel<1, 2><<<N, 256, 0, st>>>(W, W_q, ws_f32, N, K, clip_ratio);
        else return -5;
    } else {
        if (fwht_mode == 0) lfm3_imma_v3::pack_weight_v2_kernel<2, 0><<<N, 256, 0, st>>>(W, W_q, ws_f32, N, K, clip_ratio);
        else if (fwht_mode == 1) lfm3_imma_v3::pack_weight_v2_kernel<2, 1><<<N, 256, 0, st>>>(W, W_q, ws_f32, N, K, clip_ratio);
        else if (fwht_mode == 2) lfm3_imma_v3::pack_weight_v2_kernel<2, 2><<<N, 256, 0, st>>>(W, W_q, ws_f32, N, K, clip_ratio);
        else return -5;
    }
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int imma_quant_2048_v2(
    const void* A_bf16, void* A_q, float* xs_f32,
    int M_real, int M_pad, float clip_ratio, int qmode, int fwht_mode, void* stream) {
    if (M_pad <= 0) return 0;
    if (qmode != 1 && qmode != 2) return -2;
    auto st = static_cast<cudaStream_t>(stream);
    const auto* A = static_cast<const __nv_bfloat16*>(A_bf16);
    if (qmode == 1) {
        if (fwht_mode == 0) lfm3_imma_v3::quant_2048_v2_kernel<1, 0><<<M_pad, 256, 0, st>>>(A, A_q, xs_f32, M_real, M_pad, clip_ratio);
        else if (fwht_mode == 1) lfm3_imma_v3::quant_2048_v2_kernel<1, 1><<<M_pad, 256, 0, st>>>(A, A_q, xs_f32, M_real, M_pad, clip_ratio);
        else if (fwht_mode == 2) lfm3_imma_v3::quant_2048_v2_kernel<1, 2><<<M_pad, 256, 0, st>>>(A, A_q, xs_f32, M_real, M_pad, clip_ratio);
        else return -5;
    } else {
        if (fwht_mode == 0) lfm3_imma_v3::quant_2048_v2_kernel<2, 0><<<M_pad, 256, 0, st>>>(A, A_q, xs_f32, M_real, M_pad, clip_ratio);
        else if (fwht_mode == 1) lfm3_imma_v3::quant_2048_v2_kernel<2, 1><<<M_pad, 256, 0, st>>>(A, A_q, xs_f32, M_real, M_pad, clip_ratio);
        else if (fwht_mode == 2) lfm3_imma_v3::quant_2048_v2_kernel<2, 2><<<M_pad, 256, 0, st>>>(A, A_q, xs_f32, M_real, M_pad, clip_ratio);
        else return -5;
    }
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

// ---------------------------------------------------------------------------
// 4. Register-Streaming Tiled ShortConv-7 Prefill (D_MODEL=2048, K=7)
// ---------------------------------------------------------------------------
int imma_shortconv7_prefill_2048(
    const void* bcx_bf16, const void* cw_bf16, void* out_bf16, int L, void* stream) {
    if (L <= 0) return 0;
    dim3 grid(lfm3_imma_v3::D_MODEL / 256, (L + 63) / 64);
    lfm3_imma_v3::sm86_v2_shortconv7_prefill_tiled_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(bcx_bf16),
        static_cast<const __nv_bfloat16*>(cw_bf16),
        static_cast<__nv_bfloat16*>(out_bf16), L);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int imma_transpose_conv_w_soa_2048(
    const void* cw_bf16, void* cw_soa_bf16, void* stream) {
    lfm3_imma_v3::transpose_conv_w_soa_kernel<<<(lfm3_imma_v3::D_MODEL + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(cw_bf16),
        static_cast<__nv_bfloat16*>(cw_soa_bf16));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int imma_shortconv7_decode_ring_2048_bf16(
    const void* bcx_bf16, const void* cw_soa_bf16, void* state_ring_bf16,
    const int32_t* d_pos, void* out_bf16, int B_real, void* stream) {
    if (B_real <= 0) return 0;
    lfm3_imma_v3::sm86_v2_shortconv7_decode_ring_kernel<0, 0><<<B_real, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(bcx_bf16),
        static_cast<const __nv_bfloat16*>(cw_soa_bf16),
        static_cast<__nv_bfloat16*>(state_ring_bf16),
        d_pos,
        static_cast<__nv_bfloat16*>(out_bf16),
        nullptr, nullptr, B_real, B_real, 1.0f);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

}  // extern "C"
