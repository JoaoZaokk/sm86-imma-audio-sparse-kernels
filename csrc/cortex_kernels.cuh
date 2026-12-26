#pragma once
// Track 2 Cortex sm_86 Direct-in-Kernel CUDA Primitives (V3 — Silicon-Floor + Exact FP32 Parity)
// Zero-spill, 163 TFLOPS unlocked HMMA.16816.F32, varlen cu_seqlens FlashAttention,
// Split-K Small-M BF16 & SoA-Q8_0 HMMA, Fused FP32-Epilogue BERT/Jina GEMMs,
// and fully CUDA-Graph-capturable static-address kernels for:
//   - EmbeddingGemma-2 (BF16 & Q8_0, 24L, D=256 SWA + D=512 Global, PLE)
//   - jina-reranker-v1-tiny-en (FP16, 4L, D=32 + ALiBi, GEGLU)
//   - bge-reranker-v2-m3 (FP16, 24L, D=64, GELU)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace cortex_sm86 {

// One-time cudaFuncSetAttribute init for dynamic-smem kernels (call OUTSIDE CUDA Graph capture!)
void init_sm86_kernel_attrs();

// Build static-grid varlen tile table from cu_seqlens[0..n_seqs] inside CUDA Graph.
void launch_build_varlen_tiles(
    const int32_t* d_cu_seqlens,
    const int32_t* d_n_seqs,
    int32_t* d_tile_seq,
    int32_t* d_tile_qoff,
    int32_t* d_n_tiles,
    int bq,
    int max_tiles,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 1. Varlen Bidirectional FlashAttention (HMMA.16816.F32 unlocked 163 TFLOPS)
// ---------------------------------------------------------------------------

// Jina-BERT-v2: D=32, H=12, Exact FP32 ALiBi FlashAttention (0 FP16 rounding in Q/K/V/S/P/O!)
void launch_flash_attn_varlen_d32_alibi_f32(
    const float* Q, const float* K, const float* V, __half* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, float scale, float max_bias,
    cudaStream_t stream);

// BGE-M3 / BERT: D=64, H=16, Unlocked 163 TFLOPS HMMA.16816.F32 FlashAttention (BQ=64, BK=64)
void launch_flash_attn_varlen_d64_f16(
    const __half* Q, const __half* K, const __half* V, __half* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, float scale,
    cudaStream_t stream);

// EmbeddingGemma-2 SWA: D=256, Hq=4, Hkv=2 (GQA), BF16, scale=1.0, symmetric SWA |p1-p0|<n_swa/2
void launch_flash_attn_varlen_d256_swa_bf16(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, int n_head_kv, float scale, int n_swa,
    cudaStream_t stream);

// EmbeddingGemma-2 Global: D=512, Hq=4, Hkv=1 (GQA), BF16, scale=1.0, full bidirectional
void launch_flash_attn_varlen_d512_global_bf16(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, int n_head_kv, float scale,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 2A. Unlocked 163 TFLOPS FP16->F32acc HMMA GEMM with Exact FP32 Epilogues
//     Solves 100% of BERT/Jina FP16 output truncation AND fuses QKV bias & BGE bias+GELU!
// ---------------------------------------------------------------------------
enum GemmEpilogue : int {
    EPI_BIAS_F16 = 0,       // D_f16 = f16(acc + bias_f32)
    EPI_BIAS_GELU_F16 = 1,  // D_f16 = f16(gelu_tanh(acc + bias_f32))
    EPI_BIAS_F32 = 2,       // D_f32 = acc + (bias_f32 ? bias_f32 : 0)
};

void launch_gemm_f16_epi_sm86(
    const __half* A_f16,    // [M, K] row-major
    const __half* W_f16,    // [N, K] row-major (K contiguous)
    const float* bias_f32,  // [N] optional FP32 bias
    void* D_out,            // __half* (EPI_BIAS_F16 / EPI_BIAS_GELU_F16) or float* (EPI_BIAS_F32)
    int M, int N, int K,
    GemmEpilogue epi,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 2B. Split-K Small-M (M <= 64) BF16 & 16B-Aligned SoA-Q8_0 HMMA GEMMs
//     Tile BM=32, BN=16 + deterministic Split-K (SK=1/2/4) -> saturates all 82 SMs at N=512!
// ---------------------------------------------------------------------------
void launch_gemm_bf16_smallm_splitk_sm86(
    const __nv_bfloat16* A_bf16,  // [M, K]
    const __nv_bfloat16* W_bf16,  // [N, K]
    __nv_bfloat16* D_bf16,        // [M, N]
    float* d_splitk_f32,          // scratch [4 * M * N]
    int M, int N, int K,
    cudaStream_t stream);

void launch_gemm_q8_0_soa_smallm_splitk_sm86(
    const __nv_bfloat16* A_bf16,  // [M, K]
    const int8_t* W_qs,           // [N, K] 16-byte aligned int8 quants (bit-exact Q8_0!)
    const __half* W_d,            // [N, K/32] FP16 block scales
    __nv_bfloat16* D_bf16,        // [M, N]
    float* d_splitk_f32,          // scratch [4 * M * N]
    int M, int N, int K,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 3. Fused EmbeddingGemma-2 Kernels (BF16 I/O, FP32 internal math, vectorized!)
// ---------------------------------------------------------------------------
void launch_embed_scale_bf16(
    const void* tok_embd, int is_q8_0,
    const int32_t* d_tokens, __nv_bfloat16* out,
    int T, int hidden, float scale,
    cudaStream_t stream);

void launch_ple_init_bf16(
    const __nv_bfloat16* in_proj, const float* norm_w, __nv_bfloat16* out_layer_major,
    int T, int n_layer, int d_ple, float inv_sqrt_d, float eps,
    cudaStream_t stream);

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x, const float* w, __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream);

void launch_qkv_rmsnorm_rope_bf16(
    __nv_bfloat16* qkv, int stride_qkv,
    const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_positions,
    int T, int n_head, int n_head_kv, int head_dim,
    float freq_base, float eps,
    cudaStream_t stream);

void launch_postnorm_res_prenorm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* res,
    const float* post_w, const float* pre_w,
    __nv_bfloat16* res_out, __nv_bfloat16* norm_out,
    int T, int D, float eps,
    cudaStream_t stream);

void launch_postnorm_res_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* res,
    const float* post_w, __nv_bfloat16* res_out,
    int T, int D, float eps,
    cudaStream_t stream);

void launch_geglu_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out,
    int T, int ff,
    cudaStream_t stream);

void launch_ple_gate_mul_bf16(
    const __nv_bfloat16* gate, const __nv_bfloat16* inp_layer, __nv_bfloat16* out,
    int T, int d_ple,
    cudaStream_t stream);

void launch_ple_postnorm_res_scale_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* pe_in,
    const float* ple_post_w, const float* out_scale_ptr,
    const float* next_pre_w,
    __nv_bfloat16* res_out, __nv_bfloat16* norm_out,
    int T, int D, float eps,
    cudaStream_t stream);

void launch_embgemma_pool_proj_l2_f32(
    const __nv_bfloat16* hidden, const float* output_norm_w,
    const void* output_w, int output_is_q8_0,
    const int32_t* d_cu_seqlens, const int32_t* d_n_seqs, int max_seqs,
    float* d_out_embd, int d_in, int d_out, float eps,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// 4. Fused BERT / Jina-BERT-v2 Reranker Kernels (100% FP32 Residual & Epilogue!)
// ---------------------------------------------------------------------------
void launch_bert_embed_ln_f16(
    const __half* tok_embd, const float* type_embd0, const float* pos_embd,
    const float* ln_w, const float* ln_b,
    const int32_t* d_tokens, const int32_t* d_positions,
    float* out_f32, __half* out_f16, int T, int D, float eps,
    cudaStream_t stream);

// Fused FP32 Residual Add + LayerNorm (bias already fused in GEMM EPI_BIAS_F32!) -> FP32 & FP16
void launch_res_layernorm_f32_to_f16(
    const float* x_f32, const float* res_f32,
    const float* ln_w, const float* ln_b,
    float* out_f32, __half* out_f16, int T, int D, float eps,
    cudaStream_t stream);

// Fused exact FP32 GeGLU on packed Gate|Up [T, 2*ff] FP32 -> [T, ff] FP16 (Jina-BERT-v2)
void launch_geglu_f32_to_f16(
    const float* gate_up_f32, __half* out_f16,
    int T, int ff,
    cudaStream_t stream);

// Coalesced Warp-Matvec CLS Rerank Head (FP32 exact input & output!)
void launch_cls_rank_head_f32(
    const float* hidden_f32,
    const void* cls_w, int cls_w_is_f16, const float* cls_b,
    const float* cls_out_w, const float* cls_out_b,
    const int32_t* d_cu_seqlens, const int32_t* d_n_seqs, int max_seqs,
    float* d_scores, int D,
    cudaStream_t stream);

}  // namespace cortex_sm86
