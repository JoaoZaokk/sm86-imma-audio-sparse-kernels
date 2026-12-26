// SPDX-License-Identifier: Apache-2.0
// Pure C ABI wrappers for Cortex sm_86 direct-in-kernel CUDA primitives.
#include "cortex_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

int cortex_init_sm86_kernel_attrs() {
    cortex_sm86::init_sm86_kernel_attrs();
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_build_varlen_tiles(
    const int32_t* d_cu_seqlens,
    const int32_t* d_n_seqs,
    int32_t* d_tile_seq,
    int32_t* d_tile_qoff,
    int32_t* d_n_tiles,
    int bq,
    int max_tiles,
    void* stream) {
    cortex_sm86::launch_build_varlen_tiles(
        d_cu_seqlens, d_n_seqs, d_tile_seq, d_tile_qoff, d_n_tiles, bq, max_tiles,
        static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_flash_attn_varlen_d32_alibi_f32(
    const float* Q, const float* K, const float* V, void* O_f16,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, float scale, float max_bias,
    void* stream) {
    cortex_sm86::launch_flash_attn_varlen_d32_alibi_f32(
        Q, K, V, static_cast<__half*>(O_f16),
        stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, max_tiles,
        n_head, scale, max_bias, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_flash_attn_varlen_d64_f16(
    const void* Q_f16, const void* K_f16, const void* V_f16, void* O_f16,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, float scale,
    void* stream) {
    cortex_sm86::launch_flash_attn_varlen_d64_f16(
        static_cast<const __half*>(Q_f16), static_cast<const __half*>(K_f16),
        static_cast<const __half*>(V_f16), static_cast<__half*>(O_f16),
        stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, max_tiles,
        n_head, scale, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_flash_attn_varlen_d256_swa_bf16(
    const void* Q_bf16, const void* K_bf16, const void* V_bf16, void* O_bf16,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, int n_head_kv, float scale, int n_swa,
    void* stream) {
    cortex_sm86::launch_flash_attn_varlen_d256_swa_bf16(
        static_cast<const __nv_bfloat16*>(Q_bf16), static_cast<const __nv_bfloat16*>(K_bf16),
        static_cast<const __nv_bfloat16*>(V_bf16), static_cast<__nv_bfloat16*>(O_bf16),
        stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, max_tiles,
        n_head, n_head_kv, scale, n_swa, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_flash_attn_varlen_d512_global_bf16(
    const void* Q_bf16, const void* K_bf16, const void* V_bf16, void* O_bf16,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, int n_head_kv, float scale,
    void* stream) {
    cortex_sm86::launch_flash_attn_varlen_d512_global_bf16(
        static_cast<const __nv_bfloat16*>(Q_bf16), static_cast<const __nv_bfloat16*>(K_bf16),
        static_cast<const __nv_bfloat16*>(V_bf16), static_cast<__nv_bfloat16*>(O_bf16),
        stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, max_tiles,
        n_head, n_head_kv, scale, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_gemm_f16_epi_sm86(
    const void* A_f16, const void* W_f16, const float* bias_f32, void* D_out,
    int M, int N, int K, int epi, void* stream) {
    cortex_sm86::launch_gemm_f16_epi_sm86(
        static_cast<const __half*>(A_f16), static_cast<const __half*>(W_f16),
        bias_f32, D_out, M, N, K,
        static_cast<cortex_sm86::GemmEpilogue>(epi),
        static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_gemm_bf16_smallm_splitk_sm86(
    const void* A_bf16, const void* W_bf16, void* D_bf16, float* d_splitk_f32,
    int M, int N, int K, void* stream) {
    cortex_sm86::launch_gemm_bf16_smallm_splitk_sm86(
        static_cast<const __nv_bfloat16*>(A_bf16), static_cast<const __nv_bfloat16*>(W_bf16),
        static_cast<__nv_bfloat16*>(D_bf16), d_splitk_f32, M, N, K,
        static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_gemm_q8_0_soa_smallm_splitk_sm86(
    const void* A_bf16, const int8_t* W_qs, const void* W_d_f16,
    void* D_bf16, float* d_splitk_f32, int M, int N, int K, void* stream) {
    cortex_sm86::launch_gemm_q8_0_soa_smallm_splitk_sm86(
        static_cast<const __nv_bfloat16*>(A_bf16), W_qs,
        static_cast<const __half*>(W_d_f16),
        static_cast<__nv_bfloat16*>(D_bf16), d_splitk_f32, M, N, K,
        static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_rmsnorm_bf16(
    const void* x, const float* w, void* out, int T, int D, float eps, void* stream) {
    cortex_sm86::launch_rmsnorm_bf16(
        static_cast<const __nv_bfloat16*>(x), w, static_cast<__nv_bfloat16*>(out),
        T, D, eps, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_qkv_rmsnorm_rope_bf16(
    void* qkv, int stride_qkv, const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_positions, int T, int n_head, int n_head_kv, int head_dim,
    float freq_base, float eps, void* stream) {
    cortex_sm86::launch_qkv_rmsnorm_rope_bf16(
        static_cast<__nv_bfloat16*>(qkv), stride_qkv, q_norm_w, k_norm_w,
        d_positions, T, n_head, n_head_kv, head_dim, freq_base, eps,
        static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_postnorm_res_prenorm_bf16(
    const void* x, const void* res, const float* post_w, const float* pre_w,
    void* res_out, void* norm_out, int T, int D, float eps, void* stream) {
    cortex_sm86::launch_postnorm_res_prenorm_bf16(
        static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(res),
        post_w, pre_w, static_cast<__nv_bfloat16*>(res_out), static_cast<__nv_bfloat16*>(norm_out),
        T, D, eps, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_geglu_bf16(const void* gate_up, void* out, int T, int ff, void* stream) {
    cortex_sm86::launch_geglu_bf16(
        static_cast<const __nv_bfloat16*>(gate_up), static_cast<__nv_bfloat16*>(out),
        T, ff, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_geglu_f32_to_f16(const float* gate_up_f32, void* out_f16, int T, int ff, void* stream) {
    cortex_sm86::launch_geglu_f32_to_f16(
        gate_up_f32, static_cast<__half*>(out_f16), T, ff, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_res_layernorm_f32_to_f16(
    const float* x_f32, const float* res_f32, const float* ln_w, const float* ln_b,
    float* out_f32, void* out_f16, int T, int D, float eps, void* stream) {
    cortex_sm86::launch_res_layernorm_f32_to_f16(
        x_f32, res_f32, ln_w, ln_b, out_f32, static_cast<__half*>(out_f16),
        T, D, eps, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int cortex_bert_embed_ln_f16(
    const void* tok_embd_f16, const float* type_embd0, const float* pos_embd,
    const float* ln_w, const float* ln_b, const int32_t* d_tokens, const int32_t* d_positions,
    float* out_f32, void* out_f16, int T, int D, float eps, void* stream) {
    cortex_sm86::launch_bert_embed_ln_f16(
        static_cast<const __half*>(tok_embd_f16), type_embd0, pos_embd, ln_w, ln_b,
        d_tokens, d_positions, out_f32, static_cast<__half*>(out_f16),
        T, D, eps, static_cast<cudaStream_t>(stream));
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

}  // extern "C"
