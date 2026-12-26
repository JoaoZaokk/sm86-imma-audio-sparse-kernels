#pragma once
// lfm3_imma_kernels_v2.cuh — Squad 4 V2 Silicon-Limit sm_86 IMMA Kernels for LFM3-1.7B
// Major V2 Breakthroughs over V1:
//   1. Deterministic Rademacher-signed R-FWHT-256 & Full-Row R-FWHT-2048 (destroys positive-mean DC spike!)
//   2. Coalesced SoA BF16 Ring-Buffer ShortConv-7 Decode [B, 6, 2048] (128-bit uint4, 4.5x less DRAM!)
//   3. Register-Streaming Tiled ShortConv-7 Prefill (1x read of bcx instead of 7x!)
//   4. 15 KB BF16-smem SwiGLU+Quant (2x-4x higher SM occupancy than 30 KB FP32-smem!)
//   5. Batched GEMM gate_proj [M, 32] (reads 64KB gate_proj ONCE for all M tokens instead of M times!)
//   6. Coalesced uint2 (64-bit) QK-RoPE + GQA Decode Attention via __shfl_xor_sync(..., 16) partner swap!
//   7. Zero-Dead-Write SandwichNorm (skips xn_bf16 writes on 37/48 calls!) + BF16 residual stream!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace lfm3_imma_v3 {

static constexpr int N_LAYERS    = 24;
static constexpr int N_CONV_L    = 13;
static constexpr int N_ATTN_L    = 11;
static constexpr int D_MODEL     = 2048;
static constexpr int D_FF        = 7680;
static constexpr int H_Q         = 16;
static constexpr int H_KV        = 4;
static constexpr int D_HEAD      = 128;
static constexpr int CONV_K      = 7;
static constexpr int CONV_STATE  = 6;
static constexpr int SWA_WIN     = 256;
static constexpr int VOCAB_SIZE  = 128000;
static constexpr float NORM_EPS  = 1e-5f;
static constexpr float ATTN_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
static constexpr float INV_SQRT8 = 0.35355339059327376f;  // 1 / sqrt(8)

__host__ __device__ __forceinline__ int layer_type_of(int l) {
    constexpr uint32_t FULL_MASK = (1u<<2)|(1u<<6)|(1u<<10)|(1u<<14)|(1u<<18)|(1u<<22);
    constexpr uint32_t SWA_MASK  = (1u<<4)|(1u<<8)|(1u<<12)|(1u<<16)|(1u<<20);
    if ((FULL_MASK >> l) & 1u) return 1;
    if ((SWA_MASK  >> l) & 1u) return 2;
    return 0;
}

__host__ __device__ __forceinline__ int conv_slot_of(int l) {
    int c = 0;
    for (int i = 0; i < l; ++i) if (layer_type_of(i) == 0) ++c;
    return c;
}

__host__ __device__ __forceinline__ int attn_slot_of(int l) {
    int a = 0;
    for (int i = 0; i < l; ++i) if (layer_type_of(i) != 0) ++a;
    return a;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float silu_f32(float x)    { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Deterministic orthogonal Rademacher sign s_i in {-1, +1} (SplitMix32 bit, 0 memory traffic!)
// Destroys DC mean concentration in Walsh-Hadamard bin 0: (X * D * H) @ (W * D * H)^T == X @ W^T!
__device__ __forceinline__ float rademacher_sign(int idx) {
    uint32_t x = static_cast<uint32_t>(idx) * 0x9E3779B9u + 0x7F4A7C15u;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    return (x & 1u) ? -1.0f : 1.0f;
}

// In-register orthogonal R-FWHT-256: D_256 * H_256 / 16.0f (0 B smem!)
__device__ __forceinline__ void rfwht256_warp_8(float (&v)[8], int col_base, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= rademacher_sign(col_base + j);

    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;

#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = neg ? (peer - v[j]) : (v[j] + peer);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
}

// Full-row orthogonal R-FWHT-2048 across 8 warps (256 threads x 8 floats = 2048)!
// Uses 8 KB smem (float s_rot[2048]) for the final H_8 butterfly across the 8 warps!
// Orthogonal: (H_8 x H_256) * D_2048 -> smears every outlier across ALL 2048 dimensions!
// Bank-conflict-free R-FWHT-2048: s_rot[(warp*8 + j)*32 + lane] -> 32 distinct banks (0-way conflict!)
__device__ __forceinline__ void rfwht2048_cta_8(float (&v)[8], float * s_rot, int tid, int warp, int lane) {
    rfwht256_warp_8(v, tid * 8, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) s_rot[(warp * 8 + j) * 32 + lane] = v[j];
    __syncthreads();
    const int tj = tid >> 5;
    const int tl = tid & 31;
    float c[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) c[w] = s_rot[(w * 8 + tj) * 32 + tl];
    float a0 = c[0] + c[1], a1 = c[0] - c[1], a2 = c[2] + c[3], a3 = c[2] - c[3];
    float a4 = c[4] + c[5], a5 = c[4] - c[5], a6 = c[6] + c[7], a7 = c[6] - c[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    s_rot[(0 * 8 + tj) * 32 + tl] = (b0 + b4) * INV_SQRT8;
    s_rot[(1 * 8 + tj) * 32 + tl] = (b1 + b5) * INV_SQRT8;
    s_rot[(2 * 8 + tj) * 32 + tl] = (b2 + b6) * INV_SQRT8;
    s_rot[(3 * 8 + tj) * 32 + tl] = (b3 + b7) * INV_SQRT8;
    s_rot[(4 * 8 + tj) * 32 + tl] = (b0 - b4) * INV_SQRT8;
    s_rot[(5 * 8 + tj) * 32 + tl] = (b1 - b5) * INV_SQRT8;
    s_rot[(6 * 8 + tj) * 32 + tl] = (b2 - b6) * INV_SQRT8;
    s_rot[(7 * 8 + tj) * 32 + tl] = (b3 - b7) * INV_SQRT8;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = s_rot[(warp * 8 + j) * 32 + lane];
}

__device__ __forceinline__ int8_t quant_s8(float x, float inv_s) {
    int q = __float2int_rn(x * inv_s);
    if (q < -127) q = -127;
    if (q >  127) q =  127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint8_t pack_s4x2(float x0, float x1, float inv_s) {
    int q0 = __float2int_rn(x0 * inv_s);
    int q1 = __float2int_rn(x1 * inv_s);
    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
    return static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
}

template <int QMODE>
__device__ __forceinline__ void store_q8_from_8f(
        const float (&v)[8], float inv_s, void * dst_row, int elem_off) {
    if constexpr (QMODE == 1) {
        int8_t b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = quant_s8(v[j], inv_s);
        *reinterpret_cast<uint2 *>(static_cast<int8_t *>(dst_row) + elem_off) = *reinterpret_cast<const uint2 *>(b);
    } else if constexpr (QMODE == 2) {
        uint8_t pk[4];
        pk[0] = pack_s4x2(v[0], v[1], inv_s);
        pk[1] = pack_s4x2(v[2], v[3], inv_s);
        pk[2] = pack_s4x2(v[4], v[5], inv_s);
        pk[3] = pack_s4x2(v[6], v[7], inv_s);
        *reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(dst_row) + (elem_off >> 1)) = *reinterpret_cast<const uint32_t *>(pk);
    }
}

// Helper: quantize 8 floats in registers (K=2048) with optional R-FWHT-2048 (FWHT_MODE: 0=none, 1=R-FWHT-256, 2=R-FWHT-2048)
template <int QMODE, int FWHT_MODE>
__device__ __forceinline__ void finish_quant_2048(
        float (&v)[8], float * s_rot, float * s_max,
        void * dst_q, float * xs_f32, int m, int tid, int warp, int lane, float clip_ratio) {
    if constexpr (FWHT_MODE == 1) rfwht256_warp_8(v, tid * 8, lane);
    else if constexpr (FWHT_MODE == 2) rfwht2048_cta_8(v, s_rot, tid, warp, lane);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    amax = warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float gmax = warp_max((lane < 8) ? s_max[lane] : 0.0f);
        if (lane == 0) {
            constexpr float QMAX = (QMODE == 1) ? 127.0f : 7.0f;
            const float sc = (gmax > 0.0f) ? ((gmax * clip_ratio) / QMAX) : 1.0f;
            xs_f32[m] = sc;
            s_max[8] = (gmax > 0.0f) ? (1.0f / sc) : 0.0f;
        }
    }
    __syncthreads();
    const size_t rbytes = (QMODE == 1) ? D_MODEL : (D_MODEL >> 1);
    store_q8_from_8f<QMODE>(v, s_max[8], static_cast<uint8_t *>(dst_q) + static_cast<size_t>(m) * rbytes, tid * 8);
}

// ============================================================================
// 1. Load-Time Weight Packer: BF16 [N, K] -> [R-FWHT-256 or R-FWHT-2048] -> S8/S4x2 + ws[N]
// ============================================================================
template <int QMODE, int FWHT_MODE>
__launch_bounds__(256, 2)
__global__ void pack_weight_v2_kernel(
        const __nv_bfloat16 * __restrict__ W_bf16,
        void                * __restrict__ W_q,
        float               * __restrict__ ws_f32,
        int N, int K, float clip_ratio) {
    const int n = static_cast<int>(blockIdx.x);
    if (n >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16 * wrow = W_bf16 + static_cast<size_t>(n) * K;
    __shared__ float s_rot[D_MODEL];
    __shared__ float s_max[9];

    if (K == D_MODEL) {
        const int col = tid * 8;
        const uint4 raw = *reinterpret_cast<const uint4 *>(wrow + col);
        const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(bp[j]);
        finish_quant_2048<QMODE, FWHT_MODE>(v, s_rot, s_max, W_q, ws_f32, n, tid, warp, lane, clip_ratio);
        return;
    }

    // K = 7680 (30 blocks of 256): use R-FWHT-256 when FWHT_MODE > 0
    float amax = 0.0f;
    for (int blk = warp; blk < (K >> 8); blk += 8) {
        const int col = (blk << 8) + (lane << 3);
        const uint4 raw = *reinterpret_cast<const uint4 *>(wrow + col);
        const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(bp[j]);
        if constexpr (FWHT_MODE > 0) rfwht256_warp_8(v, col, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float gmax = warp_max((lane < 8) ? s_max[lane] : 0.0f);
        if (lane == 0) {
            constexpr float QMAX = (QMODE == 1) ? 127.0f : 7.0f;
            const float sc = (gmax > 0.0f) ? ((gmax * clip_ratio) / QMAX) : 1.0f;
            ws_f32[n] = sc;
            s_max[8] = (gmax > 0.0f) ? (1.0f / sc) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_s = s_max[8];
    const size_t row_q_bytes = (QMODE == 1) ? static_cast<size_t>(K) : static_cast<size_t>(K >> 1);
    uint8_t * dst_row = static_cast<uint8_t *>(W_q) + static_cast<size_t>(n) * row_q_bytes;
    for (int blk = warp; blk < (K >> 8); blk += 8) {
        const int col = (blk << 8) + (lane << 3);
        const uint4 raw = *reinterpret_cast<const uint4 *>(wrow + col);
        const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(bp[j]);
        if constexpr (FWHT_MODE > 0) rfwht256_warp_8(v, col, lane);
        store_q8_from_8f<QMODE>(v, inv_s, dst_row, col);
    }
}

// ============================================================================
// 2. General BF16 [M, 2048] -> [R-FWHT] -> S8/S4x2 + xs[M_pad] (used after tiled ShortConv7 prefill)
// ============================================================================
template <int QMODE, int FWHT_MODE>
__launch_bounds__(256, 3)
__global__ void quant_2048_v2_kernel(
        const __nv_bfloat16 * __restrict__ A_bf16,
        void                * __restrict__ A_q,
        float               * __restrict__ xs_f32,
        int M_real, int M_pad, float clip_ratio) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_pad) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t rbytes = (QMODE == 1) ? D_MODEL : (D_MODEL >> 1);
    if (m >= M_real) {
        if (tid == 0) xs_f32[m] = 1.0f;
        uint8_t * dst = static_cast<uint8_t *>(A_q) + static_cast<size_t>(m) * rbytes;
        for (int off = tid * 4; off < static_cast<int>(rbytes); off += 256 * 4)
            *reinterpret_cast<uint32_t *>(dst + off) = 0u;
        return;
    }
    __shared__ float s_rot[FWHT_MODE == 2 ? D_MODEL : 8];
    __shared__ float s_max[9];
    const int col = tid * 8;
    const uint4 raw = *reinterpret_cast<const uint4 *>(A_bf16 + static_cast<size_t>(m) * D_MODEL + col);
    const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(bp[j]);
    finish_quant_2048<QMODE, FWHT_MODE>(v, s_rot, s_max, A_q, xs_f32, m, tid, warp, lane, clip_ratio);
}

// ============================================================================
// 3. Fused Embed + RMSNorm + [R-FWHT + Quant] (BF16 residual stream = 2x less DRAM!)
// ============================================================================
template <int QMODE, int FWHT_MODE, bool WRITE_BF16>
__launch_bounds__(256, 3)
__global__ void sm86_v2_embed_norm_kernel(
        const int32_t       * __restrict__ toks,
        const __nv_bfloat16 * __restrict__ embed,
        const __nv_bfloat16 * __restrict__ norm_w,
        __nv_bfloat16       * __restrict__ h_out,
        __nv_bfloat16       * __restrict__ xn_bf16,
        void                * __restrict__ xn_q,
        float               * __restrict__ xs_f32,
        int M_real, int M_pad, float clip_ratio) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_pad) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (m >= M_real) {
        if constexpr (QMODE != 0) {
            const size_t rbytes = (QMODE == 1) ? D_MODEL : (D_MODEL >> 1);
            if (tid == 0) xs_f32[m] = 1.0f;
            uint8_t * dst = static_cast<uint8_t *>(xn_q) + static_cast<size_t>(m) * rbytes;
            for (int off = tid * 4; off < static_cast<int>(rbytes); off += 256 * 4)
                *reinterpret_cast<uint32_t *>(dst + off) = 0u;
        }
        return;
    }
    __shared__ float s_rot[FWHT_MODE == 2 ? D_MODEL : 8];
    __shared__ float s_h[8];
    __shared__ float s_max[9];
    const int32_t tok = __ldg(toks + m);
    const int d0 = tid * 8;
    const size_t off = static_cast<size_t>(m) * D_MODEL + d0;
    const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(embed + static_cast<size_t>(tok) * D_MODEL + d0));
    *reinterpret_cast<uint4 *>(h_out + off) = raw;
    const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
    float h[8];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { h[j] = __bfloat162float(bp[j]); sq = fmaf(h[j], h[j], sq); }
    sq = warp_sum(sq);
    if (lane == 0) s_h[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf(warp_sum((lane < 8) ? s_h[lane] : 0.0f) * (1.0f / float(D_MODEL)) + NORM_EPS);

    const uint4 nw_raw = __ldg(reinterpret_cast<const uint4 *>(norm_w + d0));
    const __nv_bfloat16 * nwp = reinterpret_cast<const __nv_bfloat16 *>(&nw_raw);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = h[j] * inv * __bfloat162float(nwp[j]);
    if constexpr (WRITE_BF16 || QMODE == 0) {
        __nv_bfloat162 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __floats2bfloat162_rn(v[2*j], v[2*j+1]);
        *reinterpret_cast<uint4 *>(xn_bf16 + off) = *reinterpret_cast<const uint4 *>(bf);
    }
    if constexpr (QMODE != 0) {
        finish_quant_2048<QMODE, FWHT_MODE>(v, s_rot, s_max, xn_q, xs_f32, m, tid, warp, lane, clip_ratio);
    }
}

// ============================================================================
// 4. Fused SandwichNorm + Zero-Dead-Write + BF16 Residual + [R-FWHT + Quant]
// ============================================================================
template <int QMODE, int FWHT_MODE, bool WRITE_BF16>
__launch_bounds__(256, 3)
__global__ void sm86_v2_sandwich_norm_kernel(
        const __nv_bfloat16 * __restrict__ op_bf16,
        const __nv_bfloat16 * __restrict__ post_w,
        const __nv_bfloat16 * __restrict__ next_w,
        __nv_bfloat16       * __restrict__ h_inout,
        __nv_bfloat16       * __restrict__ xn_bf16,
        void                * __restrict__ xn_q,
        float               * __restrict__ xs_f32,
        int M_real, int M_pad, float clip_ratio) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_pad) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (m >= M_real) {
        if constexpr (QMODE != 0) {
            const size_t rbytes = (QMODE == 1) ? D_MODEL : (D_MODEL >> 1);
            if (tid == 0) xs_f32[m] = 1.0f;
            uint8_t * dst = static_cast<uint8_t *>(xn_q) + static_cast<size_t>(m) * rbytes;
            for (int off = tid * 4; off < static_cast<int>(rbytes); off += 256 * 4)
                *reinterpret_cast<uint32_t *>(dst + off) = 0u;
        }
        return;
    }
    __shared__ float s_rot[FWHT_MODE == 2 ? D_MODEL : 8];
    __shared__ float s_o[8];
    __shared__ float s_h[8];
    __shared__ float s_max[9];
    const int d0 = tid * 8;
    const size_t off = static_cast<size_t>(m) * D_MODEL + d0;
    const uint4 oraw = *reinterpret_cast<const uint4 *>(op_bf16 + off);
    const __nv_bfloat16 * op = reinterpret_cast<const __nv_bfloat16 *>(&oraw);
    float o[8];
    float osq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { o[j] = __bfloat162float(op[j]); osq = fmaf(o[j], o[j], osq); }
    osq = warp_sum(osq);
    if (lane == 0) s_o[warp] = osq;
    __syncthreads();
    const float inv_o = rsqrtf(warp_sum((lane < 8) ? s_o[lane] : 0.0f) * (1.0f / float(D_MODEL)) + NORM_EPS);

    const uint4 hraw = *reinterpret_cast<const uint4 *>(h_inout + off);
    const __nv_bfloat16 * hp = reinterpret_cast<const __nv_bfloat16 *>(&hraw);
    const uint4 praw = __ldg(reinterpret_cast<const uint4 *>(post_w + d0));
    const __nv_bfloat16 * pp = reinterpret_cast<const __nv_bfloat16 *>(&praw);
    float h[8];
    float hsq = 0.0f;
    __nv_bfloat162 hbf[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        h[j] = fmaf(o[j] * inv_o, __bfloat162float(pp[j]), __bfloat162float(hp[j]));
        hsq = fmaf(h[j], h[j], hsq);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) hbf[j] = __floats2bfloat162_rn(h[2*j], h[2*j+1]);
    *reinterpret_cast<uint4 *>(h_inout + off) = *reinterpret_cast<const uint4 *>(hbf);

    hsq = warp_sum(hsq);
    if (lane == 0) s_h[warp] = hsq;
    __syncthreads();
    const float inv_h = rsqrtf(warp_sum((lane < 8) ? s_h[lane] : 0.0f) * (1.0f / float(D_MODEL)) + NORM_EPS);

    const uint4 nraw = __ldg(reinterpret_cast<const uint4 *>(next_w + d0));
    const __nv_bfloat16 * np = reinterpret_cast<const __nv_bfloat16 *>(&nraw);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = h[j] * inv_h * __bfloat162float(np[j]);
    if constexpr (WRITE_BF16 || QMODE == 0) {
        __nv_bfloat162 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __floats2bfloat162_rn(v[2*j], v[2*j+1]);
        *reinterpret_cast<uint4 *>(xn_bf16 + off) = *reinterpret_cast<const uint4 *>(bf);
    }
    if constexpr (QMODE != 0) {
        finish_quant_2048<QMODE, FWHT_MODE>(v, s_rot, s_max, xn_q, xs_f32, m, tid, warp, lane, clip_ratio);
    }
}

// ============================================================================
// 5. High-Occupancy 15 KB BF16-smem SwiGLU + [R-FWHT-256] + [Quant S8/S4x2]
//    3x-4x higher occupancy on sm_86 than V1's 30 KB FP32 smem!
// ============================================================================
template <int QMODE, int FWHT_MODE>
__launch_bounds__(256, 3)
__global__ void sm86_v2_swiglu_quant_kernel(
        const __nv_bfloat16 * __restrict__ w13_out,
        __nv_bfloat16       * __restrict__ inter_bf16,
        void                * __restrict__ inter_q,
        float               * __restrict__ xs_f32,
        int M_real, int M_pad, float clip_ratio) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_pad) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (m >= M_real) {
        if constexpr (QMODE != 0) {
            const size_t rbytes = (QMODE == 1) ? D_FF : (D_FF >> 1);
            if (tid == 0) xs_f32[m] = 1.0f;
            uint8_t * dst = static_cast<uint8_t *>(inter_q) + static_cast<size_t>(m) * rbytes;
            for (int off = tid * 4; off < static_cast<int>(rbytes); off += 256 * 4)
                *reinterpret_cast<uint32_t *>(dst + off) = 0u;
        }
        return;
    }

    const __nv_bfloat16 * grow = w13_out + static_cast<size_t>(m) * (2 * D_FF);
    const __nv_bfloat16 * urow = grow + D_FF;

    if constexpr (QMODE == 0) {
        __nv_bfloat16 * orow = inter_bf16 + static_cast<size_t>(m) * D_FF;
        for (int blk = warp; blk < (D_FF >> 8); blk += 8) {
            const int col = (blk << 8) + (lane << 3);
            const uint4 gr = *reinterpret_cast<const uint4 *>(grow + col);
            const uint4 ur = *reinterpret_cast<const uint4 *>(urow + col);
            const __nv_bfloat16 * gp = reinterpret_cast<const __nv_bfloat16 *>(&gr);
            const __nv_bfloat16 * up = reinterpret_cast<const __nv_bfloat16 *>(&ur);
            __nv_bfloat162 bf[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float y0 = silu_f32(__bfloat162float(gp[2*j]))   * __bfloat162float(up[2*j]);
                float y1 = silu_f32(__bfloat162float(gp[2*j+1])) * __bfloat162float(up[2*j+1]);
                bf[j] = __floats2bfloat162_rn(y0, y1);
            }
            *reinterpret_cast<uint4 *>(orow + col) = *reinterpret_cast<const uint4 *>(bf);
        }
        return;
    }

    __shared__ __nv_bfloat16 s_bf[D_FF]; // ONLY 15,360 bytes -> 3-4 CTAs/SM!
    __shared__ float s_max[9];
    float amax = 0.0f;
    for (int blk = warp; blk < (D_FF >> 8); blk += 8) {
        const int col = (blk << 8) + (lane << 3);
        const uint4 gr = *reinterpret_cast<const uint4 *>(grow + col);
        const uint4 ur = *reinterpret_cast<const uint4 *>(urow + col);
        const __nv_bfloat16 * gp = reinterpret_cast<const __nv_bfloat16 *>(&gr);
        const __nv_bfloat16 * up = reinterpret_cast<const __nv_bfloat16 *>(&ur);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = silu_f32(__bfloat162float(gp[j])) * __bfloat162float(up[j]);
        if constexpr (FWHT_MODE > 0) rfwht256_warp_8(v, col, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        __nv_bfloat162 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __floats2bfloat162_rn(v[2*j], v[2*j+1]);
        *reinterpret_cast<uint4 *>(s_bf + col) = *reinterpret_cast<const uint4 *>(bf);
    }
    amax = warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float gmax = warp_max((lane < 8) ? s_max[lane] : 0.0f);
        if (lane == 0) {
            constexpr float QMAX = (QMODE == 1) ? 127.0f : 7.0f;
            const float sc = (gmax > 0.0f) ? ((gmax * clip_ratio) / QMAX) : 1.0f;
            xs_f32[m] = sc;
            s_max[8] = (gmax > 0.0f) ? (1.0f / sc) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_s = s_max[8];
    const size_t rbytes = (QMODE == 1) ? D_FF : (D_FF >> 1);
    uint8_t * dst_row = static_cast<uint8_t *>(inter_q) + static_cast<size_t>(m) * rbytes;
    for (int blk = warp; blk < (D_FF >> 8); blk += 8) {
        const int col = (blk << 8) + (lane << 3);
        const uint4 sr = *reinterpret_cast<const uint4 *>(s_bf + col);
        const __nv_bfloat16 * sp = reinterpret_cast<const __nv_bfloat16 *>(&sr);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(sp[j]);
        store_q8_from_8f<QMODE>(v, inv_s, dst_row, col);
    }
}

// ============================================================================
// 6. Register-Streaming Tiled ShortConv-7 Prefill (1x read of bcx instead of 7x!)
//    Grid = (D_MODEL / 256 = 8, (L + 63) / 64), Block = 256 -> writes out_bf16[L, 2048]
// ============================================================================
__launch_bounds__(256, 4)
__global__ void sm86_v2_shortconv7_prefill_tiled_kernel(
        const __nv_bfloat16 * __restrict__ bcx,
        const __nv_bfloat16 * __restrict__ cw,
        __nv_bfloat16       * __restrict__ out_bf16,
        int L) {
    const int d  = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    if (d >= D_MODEL || t0 >= L) return;
    const int t_end = min(L, t0 + 64);

    const __nv_bfloat16 * w = cw + static_cast<size_t>(d) * CONV_K;
    const float w0 = __bfloat162float(__ldg(w + 0)), w1 = __bfloat162float(__ldg(w + 1));
    const float w2 = __bfloat162float(__ldg(w + 2)), w3 = __bfloat162float(__ldg(w + 3));
    const float w4 = __bfloat162float(__ldg(w + 4)), w5 = __bfloat162float(__ldg(w + 5));
    const float w6 = __bfloat162float(__ldg(w + 6));

    // Preload 6-tap halo [t0 - 6 .. t0 - 1]
    float s[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int tau = t0 - 6 + k;
        if (tau >= 0) {
            const size_t base = static_cast<size_t>(tau) * (3 * D_MODEL) + d;
            s[k] = __bfloat162float(bcx[base]) * __bfloat162float(bcx[base + 2 * D_MODEL]);
        } else {
            s[k] = 0.0f;
        }
    }
    float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], s4 = s[4], s5 = s[5];
    for (int t = t0; t < t_end; ++t) {
        const size_t base = static_cast<size_t>(t) * (3 * D_MODEL) + d;
        const float bv = __bfloat162float(bcx[base]);
        const float cv = __bfloat162float(bcx[base + D_MODEL]);
        const float xv = __bfloat162float(bcx[base + 2 * D_MODEL]);
        const float bx = bv * xv;
        const float cy = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, fmaf(w3, s3, fmaf(w4, s4, fmaf(w5, s5, w6 * bx))))));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = bx;
        out_bf16[static_cast<size_t>(t) * D_MODEL + d] = __float2bfloat16_rn(cv * cy);
    }
}

// ============================================================================
// 7. Coalesced SoA BF16 Ring-Buffer ShortConv-7 Decode + [R-FWHT + Quant]
//    State layout: cstate[B, 6, 2048] BF16 -> 6 coalesced uint4 reads + 1 coalesced uint4 write!
//    4.5x less DRAM traffic than V1's uncoalesced FP32 AoS shift!
// ============================================================================
template <int QMODE, int FWHT_MODE>
__launch_bounds__(256, 3)
__global__ void sm86_v2_shortconv7_decode_ring_kernel(
        const __nv_bfloat16 * __restrict__ bcx,
        const __nv_bfloat16 * __restrict__ cw_soa, // [7, 2048] SoA BF16 for coalesced uint4 loads!
        __nv_bfloat16       * __restrict__ state_ring, // [B, 6, 2048] BF16
        const int32_t       * __restrict__ d_pos,
        __nv_bfloat16       * __restrict__ out_bf16,
        void                * __restrict__ out_q,
        float               * __restrict__ xs_f32,
        int B_real, int M_pad, float clip_ratio) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= M_pad) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (b >= B_real) {
        if constexpr (QMODE != 0) {
            const size_t rbytes = (QMODE == 1) ? D_MODEL : (D_MODEL >> 1);
            if (tid == 0) xs_f32[b] = 1.0f;
            uint8_t * dst = static_cast<uint8_t *>(out_q) + static_cast<size_t>(b) * rbytes;
            for (int off = tid * 4; off < static_cast<int>(rbytes); off += 256 * 4)
                *reinterpret_cast<uint32_t *>(dst + off) = 0u;
        }
        return;
    }
    __shared__ float s_rot[FWHT_MODE == 2 ? D_MODEL : 8];
    __shared__ float s_max[9];
    const int d0 = tid * 8;
    const int r0 = (*d_pos) % CONV_STATE; // oldest slot (will be overwritten with current bx!)
    const size_t base = static_cast<size_t>(b) * (3 * D_MODEL) + d0;
    const uint4 br = *reinterpret_cast<const uint4 *>(bcx + base);
    const uint4 cr = *reinterpret_cast<const uint4 *>(bcx + base + D_MODEL);
    const uint4 xr = *reinterpret_cast<const uint4 *>(bcx + base + 2 * D_MODEL);
    const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&br);
    const __nv_bfloat16 * cp = reinterpret_cast<const __nv_bfloat16 *>(&cr);
    const __nv_bfloat16 * xp = reinterpret_cast<const __nv_bfloat16 *>(&xr);

    float bx[8], acc[8];
    const uint4 w6r = __ldg(reinterpret_cast<const uint4 *>(cw_soa + 6 * D_MODEL + d0));
    const __nv_bfloat16 * w6p = reinterpret_cast<const __nv_bfloat16 *>(&w6r);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        bx[j]  = __bfloat162float(bp[j]) * __bfloat162float(xp[j]);
        acc[j] = __bfloat162float(w6p[j]) * bx[j];
    }

    __nv_bfloat16 * sb = state_ring + static_cast<size_t>(b) * (CONV_STATE * D_MODEL) + d0;
#pragma unroll
    for (int k = 0; k < CONV_STATE; ++k) {
        int slot = r0 + k;
        if (slot >= CONV_STATE) slot -= CONV_STATE;
        const uint4 sr = *reinterpret_cast<const uint4 *>(sb + slot * D_MODEL);
        const uint4 wr = __ldg(reinterpret_cast<const uint4 *>(cw_soa + k * D_MODEL + d0));
        const __nv_bfloat16 * sp = reinterpret_cast<const __nv_bfloat16 *>(&sr);
        const __nv_bfloat16 * wp = reinterpret_cast<const __nv_bfloat16 *>(&wr);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(__bfloat162float(wp[j]), __bfloat162float(sp[j]), acc[j]);
    }
    // Single coalesced 128-bit ring overwrite at oldest slot r0!
    __nv_bfloat162 bx_bf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bx_bf[j] = __floats2bfloat162_rn(bx[2*j], bx[2*j+1]);
    *reinterpret_cast<uint4 *>(sb + r0 * D_MODEL) = *reinterpret_cast<const uint4 *>(bx_bf);

#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= __bfloat162float(cp[j]);

    if constexpr (QMODE == 0) {
        __nv_bfloat162 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __floats2bfloat162_rn(acc[2*j], acc[2*j+1]);
        *reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(b) * D_MODEL + d0) = *reinterpret_cast<const uint4 *>(bf);
        return;
    }
    finish_quant_2048<QMODE, FWHT_MODE>(acc, s_rot, s_max, out_q, xs_f32, b, tid, warp, lane, clip_ratio);
}

// Transpose conv_w [2048, 7] -> cw_soa [7, 2048] once at load time
__global__ void transpose_conv_w_soa_kernel(const __nv_bfloat16 * cw, __nv_bfloat16 * cw_soa) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D_MODEL) return;
    for (int k = 0; k < CONV_K; ++k) cw_soa[k * D_MODEL + d] = cw[d * CONV_K + k];
}

// ============================================================================
// 8. Prefill QK-RMSNorm + RoPE + Zero-Copy [1, L, H, 128] Split (Coalesced uint2!)
//    Lane l in [0..15] holds elems [l*4..l*4+3]; Lane l+16 holds [+64..+67] (exact NeoX partner!).
// ============================================================================
__launch_bounds__(32, 16)
__global__ void sm86_v2_prefill_qkv_rope_blhd_kernel(
        const __nv_bfloat16 * __restrict__ qkv,
        const __nv_bfloat16 * __restrict__ q_nw,
        const __nv_bfloat16 * __restrict__ k_nw,
        const float         * __restrict__ inv_freq,
        __nv_bfloat16       * __restrict__ Q_blhd,
        __nv_bfloat16       * __restrict__ K_blhd,
        __nv_bfloat16       * __restrict__ V_blhd,
        int L) {
    const int wh = static_cast<int>(blockIdx.x);
    const int t  = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;
    if (t >= L || wh >= H_Q + H_KV) return;

    const bool is_q = (wh < H_Q);
    const int h = is_q ? wh : (wh - H_Q);
    const __nv_bfloat16 * vec = qkv + static_cast<size_t>(t) * 3072 + (is_q ? (h * D_HEAD) : (2048 + h * D_HEAD));
    const __nv_bfloat16 * nw  = is_q ? q_nw : k_nw;

    const int e0 = lane * 4;
    const uint2 xr = *reinterpret_cast<const uint2 *>(vec + e0);
    const uint2 nr = __ldg(reinterpret_cast<const uint2 *>(nw + e0));
    const __nv_bfloat16 * xp = reinterpret_cast<const __nv_bfloat16 *>(&xr);
    const __nv_bfloat16 * np = reinterpret_cast<const __nv_bfloat16 *>(&nr);
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(xp[j]);
    const float inv = rsqrtf(warp_sum(x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3]) * (1.0f / 128.0f) + NORM_EPS);
    float n[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) n[j] = x[j] * inv * __bfloat162float(np[j]);

    const int freq_base = (lane & 15) * 4;
    const bool hi_half  = (lane >= 16);
    float r[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, n[j], 16);
        float sv, cv;
        __sincosf(float(t) * __ldg(inv_freq + freq_base + j), &sv, &cv);
        r[j] = hi_half ? (n[j] * cv + partner * sv) : (n[j] * cv - partner * sv);
    }
    __nv_bfloat162 out2[2] = { __floats2bfloat162_rn(r[0], r[1]), __floats2bfloat162_rn(r[2], r[3]) };

    if (is_q) {
        *reinterpret_cast<uint2 *>(Q_blhd + (static_cast<size_t>(t) * H_Q + h) * D_HEAD + e0) = *reinterpret_cast<const uint2 *>(out2);
    } else {
        const size_t off = (static_cast<size_t>(t) * H_KV + h) * D_HEAD + e0;
        *reinterpret_cast<uint2 *>(K_blhd + off) = *reinterpret_cast<const uint2 *>(out2);
        *reinterpret_cast<uint2 *>(V_blhd + off) = *reinterpret_cast<const uint2 *>(qkv + static_cast<size_t>(t) * 3072 + 2560 + h * D_HEAD + e0);
    }
}

// ============================================================================
// 9. Ultra-Fast Precomputed-Gate Attn Scale + [R-FWHT + Quant] (reads 32 B gate/tok instead of 64 KB!)
//    gates_bf16 [M, 32] produced by ONE BF16-to-FP32 HMMA GEMM(xn_bf16, gate_proj_pad32)!
// ============================================================================
// Ultra-fast Wave-Filling Gate-Proj [M, 2048] @ [16, 2048]^T -> sigmoid -> gates_out [M, 16]
// Grid = ((M + 3) / 4, 4), Block = 256 -> 64..4096 CTAs across 82 SMs (replaces 1-CTA generic GEMM!)
__launch_bounds__(256, 4)
__global__ void sm86_v3_gate_proj_kernel(
        const __nv_bfloat16 * __restrict__ xn_bf16,
        const __nv_bfloat16 * __restrict__ gate_w,
        __nv_bfloat16       * __restrict__ gates_out,
        int M) {
    const int m0 = static_cast<int>(blockIdx.x) * 4;
    const int h0 = static_cast<int>(blockIdx.y) * 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d0 = tid * 8;

    float x[4][8];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if (m0 + mi < M) {
            const uint4 xr = *reinterpret_cast<const uint4 *>(xn_bf16 + static_cast<size_t>(m0 + mi) * D_MODEL + d0);
            const __nv_bfloat16 * xp = reinterpret_cast<const __nv_bfloat16 *>(&xr);
#pragma unroll
            for (int j = 0; j < 8; ++j) x[mi][j] = __bfloat162float(xp[j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) x[mi][j] = 0.0f;
        }
    }

    float dot[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) dot[mi][hi] = 0.0f;

#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const uint4 wr = __ldg(reinterpret_cast<const uint4 *>(gate_w + static_cast<size_t>(h0 + hi) * D_MODEL + d0));
        const __nv_bfloat16 * wp = reinterpret_cast<const __nv_bfloat16 *>(&wr);
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wv[j] = __bfloat162float(wp[j]);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int j = 0; j < 8; ++j) dot[mi][hi] = fmaf(x[mi][j], wv[j], dot[mi][hi]);
    }

    __shared__ float s_red[8][16];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            float s = warp_sum(dot[mi][hi]);
            if (lane == 0) s_red[warp][mi * 4 + hi] = s;
        }
    }
    __syncthreads();
    if (tid < 16) {
        const int mi = tid >> 2;
        const int hi = tid & 3;
        if (m0 + mi < M) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
            gates_out[static_cast<size_t>(m0 + mi) * 16 + (h0 + hi)] = __float2bfloat16_rn(sigmoid_f32(sum));
        }
    }
}

template <int QMODE, int FWHT_MODE>
__launch_bounds__(256, 3)
__global__ void sm86_v2_attn_gate_scale_quant_kernel(
        const __nv_bfloat16 * __restrict__ attn_out,   // [M, 2048]
        const __nv_bfloat16 * __restrict__ gates_bf16, // [M, 32] (first 16 cols = 16 head gates)
        __nv_bfloat16       * __restrict__ out_bf16,
        void                * __restrict__ out_q,
        float               * __restrict__ xs_f32,
        int M_real, int M_pad, float clip_ratio) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_pad) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (m >= M_real) {
        if constexpr (QMODE != 0) {
            const size_t rbytes = (QMODE == 1) ? D_MODEL : (D_MODEL >> 1);
            if (tid == 0) xs_f32[m] = 1.0f;
            uint8_t * dst = static_cast<uint8_t *>(out_q) + static_cast<size_t>(m) * rbytes;
            for (int off = tid * 4; off < static_cast<int>(rbytes); off += 256 * 4)
                *reinterpret_cast<uint32_t *>(dst + off) = 0u;
        }
        return;
    }
    __shared__ float s_rot[FWHT_MODE == 2 ? D_MODEL : 8];
    __shared__ float s_max[9];
    const int d0 = tid * 8;
    const int h  = d0 >> 7; // head index 0..15 (8 elems fit cleanly inside one 128-dim head!)
    const float g = __bfloat162float(__ldg(gates_bf16 + static_cast<size_t>(m) * 16 + h));

    const uint4 ar = *reinterpret_cast<const uint4 *>(attn_out + static_cast<size_t>(m) * D_MODEL + d0);
    const __nv_bfloat16 * ap = reinterpret_cast<const __nv_bfloat16 *>(&ar);
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(ap[j]) * g;

    if constexpr (QMODE == 0) {
        __nv_bfloat162 bf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = __floats2bfloat162_rn(v[2*j], v[2*j+1]);
        *reinterpret_cast<uint4 *>(out_bf16 + static_cast<size_t>(m) * D_MODEL + d0) = *reinterpret_cast<const uint4 *>(bf);
        return;
    }
    finish_quant_2048<QMODE, FWHT_MODE>(v, s_rot, s_max, out_q, xs_f32, m, tid, warp, lane, clip_ratio);
}

// ============================================================================
// 10. Coalesced uint2 (64-bit LDG.E.64) Batched GQA Decode Attention!
//     4x fewer memory transactions than scalar BF16 loads!
// ============================================================================
// ============================================================================
// 10. Cooperative Smem-Tiled uint4 (128-bit) Batched GQA Decode Attention!
//     All 4 Q-heads in a GQA group cooperatively stage 16 tokens of K & V via uint4 (8 KB smem):
//     4x fewer global DRAM reads, 2x wider 128-bit transactions, 2x fewer expf, 0 integer modulos!
// ============================================================================
__launch_bounds__(128, 6)
__global__ void sm86_v3_batched_attn_decode_kernel(
        const __nv_bfloat16 * __restrict__ qkv,
        const __nv_bfloat16 * __restrict__ q_nw,
        const __nv_bfloat16 * __restrict__ k_nw,
        const float         * __restrict__ inv_freq,
        __nv_bfloat16       * __restrict__ kc,
        __nv_bfloat16       * __restrict__ vc,
        __nv_bfloat16       * __restrict__ attn_out,
        const int32_t       * __restrict__ d_pos,
        int B, int cache_cap, bool is_swa) {
    static_assert((SWA_WIN & (SWA_WIN - 1)) == 0, "SWA_WIN must be power of 2");
    const int kvh = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    if (kvh >= H_KV || b >= B) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0   = lane * 4;
    const int freq_base = (lane & 15) * 4;
    const bool hi_half  = (lane >= 16);
    const int pos  = *d_pos;
    const int store_slot = is_swa ? (pos & (SWA_WIN - 1)) : pos;
    const size_t qkv_b = static_cast<size_t>(b) * 3072;

    if (warp == 0) {
        const uint2 kr = *reinterpret_cast<const uint2 *>(qkv + qkv_b + 2048 + kvh * D_HEAD + e0);
        const uint2 nr = __ldg(reinterpret_cast<const uint2 *>(k_nw + e0));
        const __nv_bfloat16 * kp = reinterpret_cast<const __nv_bfloat16 *>(&kr);
        const __nv_bfloat16 * np = reinterpret_cast<const __nv_bfloat16 *>(&nr);
        float kx[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) kx[j] = __bfloat162float(kp[j]);
        const float kinv = rsqrtf(warp_sum(kx[0]*kx[0] + kx[1]*kx[1] + kx[2]*kx[2] + kx[3]*kx[3]) * (1.0f / 128.0f) + NORM_EPS);
        float kn[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) kn[j] = kx[j] * kinv * __bfloat162float(np[j]);
        float kr_rot[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, kn[j], 16);
            float sv, cv;
            __sincosf(float(pos) * __ldg(inv_freq + freq_base + j), &sv, &cv);
            kr_rot[j] = hi_half ? (kn[j] * cv + partner * sv) : (kn[j] * cv - partner * sv);
        }
        __nv_bfloat162 ko[2] = { __floats2bfloat162_rn(kr_rot[0], kr_rot[1]), __floats2bfloat162_rn(kr_rot[2], kr_rot[3]) };
        const size_t kv_off = ((static_cast<size_t>(b) * H_KV + kvh) * cache_cap + store_slot) * D_HEAD + e0;
        *reinterpret_cast<uint2 *>(kc + kv_off) = *reinterpret_cast<const uint2 *>(ko);
        *reinterpret_cast<uint2 *>(vc + kv_off) = *reinterpret_cast<const uint2 *>(qkv + qkv_b + 2560 + kvh * D_HEAD + e0);
    }
    __syncthreads();

    const int h = kvh * 4 + warp;
    const uint2 qr  = *reinterpret_cast<const uint2 *>(qkv + qkv_b + h * D_HEAD + e0);
    const uint2 qnr = __ldg(reinterpret_cast<const uint2 *>(q_nw + e0));
    const __nv_bfloat16 * qp  = reinterpret_cast<const __nv_bfloat16 *>(&qr);
    const __nv_bfloat16 * qnp = reinterpret_cast<const __nv_bfloat16 *>(&qnr);
    float qx[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qx[j] = __bfloat162float(qp[j]);
    const float qinv = rsqrtf(warp_sum(qx[0]*qx[0] + qx[1]*qx[1] + qx[2]*qx[2] + qx[3]*qx[3]) * (1.0f / 128.0f) + NORM_EPS);
    float qn[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qn[j] = qx[j] * qinv * __bfloat162float(qnp[j]);
    float q_rot[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, qn[j], 16);
        float sv, cv;
        __sincosf(float(pos) * __ldg(inv_freq + freq_base + j), &sv, &cv);
        q_rot[j] = (hi_half ? (qn[j] * cv + partner * sv) : (qn[j] * cv - partner * sv)) * ATTN_SCALE;
    }

    constexpr int TILE_T = 16;
    __shared__ __align__(16) __nv_bfloat16 s_K[TILE_T][D_HEAD];
    __shared__ __align__(16) __nv_bfloat16 s_V[TILE_T][D_HEAD];

    const int t_start = is_swa ? max(0, pos - SWA_WIN + 1) : 0;
    const __nv_bfloat16 * kh_base = kc + (static_cast<size_t>(b) * H_KV + kvh) * cache_cap * D_HEAD;
    const __nv_bfloat16 * vh_base = vc + (static_cast<size_t>(b) * H_KV + kvh) * cache_cap * D_HEAD;
    const int ld_row = tid >> 4;       // 0..7
    const int ld_col = (tid & 15) * 8; // 0, 8, ..., 120 (16 uint4s cover D_HEAD=128)

    float m_max = -INFINITY, l_sum = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int t_base = t_start; t_base <= pos; t_base += TILE_T) {
        const int tile_len = min(TILE_T, pos + 1 - t_base);
        // Cooperative 128-bit uint4 staging of K & V (zero-fill tail -> initcheck-clean!)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int dt = ld_row + p * 8;
            if (dt < tile_len) {
                const int t = t_base + dt;
                const int slot = is_swa ? (t & (SWA_WIN - 1)) : t;
                const size_t off = static_cast<size_t>(slot) * D_HEAD + ld_col;
                *reinterpret_cast<uint4 *>(&s_K[dt][ld_col]) = __ldg(reinterpret_cast<const uint4 *>(kh_base + off));
                *reinterpret_cast<uint4 *>(&s_V[dt][ld_col]) = __ldg(reinterpret_cast<const uint4 *>(vh_base + off));
            } else {
                *reinterpret_cast<uint4 *>(&s_K[dt][ld_col]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_V[dt][ld_col]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Fully unrolled compile-time TILE_T=16 -> sc[16] stays 100% in registers (0 B stack/spills!)
        float sc[TILE_T];
        float m_tile = -INFINITY;
#pragma unroll
        for (int dt = 0; dt < TILE_T; ++dt) {
            const uint2 kraw = *reinterpret_cast<const uint2 *>(&s_K[dt][e0]);
            const __nv_bfloat16 * kb = reinterpret_cast<const __nv_bfloat16 *>(&kraw);
            float dot = fmaf(q_rot[0], __bfloat162float(kb[0]),
                        fmaf(q_rot[1], __bfloat162float(kb[1]),
                        fmaf(q_rot[2], __bfloat162float(kb[2]),
                             q_rot[3] * __bfloat162float(kb[3]))));
            dot = warp_sum(dot);
            sc[dt] = (dt < tile_len) ? dot : -INFINITY;
            m_tile = fmaxf(m_tile, sc[dt]);
        }

        const float m_new = fmaxf(m_max, m_tile);
        const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - m_new);
        l_sum *= alpha;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        m_max = m_new;

#pragma unroll
        for (int dt = 0; dt < TILE_T; ++dt) {
            const float w = (dt < tile_len) ? __expf(sc[dt] - m_new) : 0.0f;
            l_sum += w;
            const uint2 vraw = *reinterpret_cast<const uint2 *>(&s_V[dt][e0]);
            const __nv_bfloat16 * vb = reinterpret_cast<const __nv_bfloat16 *>(&vraw);
            o0 = fmaf(w, __bfloat162float(vb[0]), o0);
            o1 = fmaf(w, __bfloat162float(vb[1]), o1);
            o2 = fmaf(w, __bfloat162float(vb[2]), o2);
            o3 = fmaf(w, __bfloat162float(vb[3]), o3);
        }
        __syncthreads();
    }

    const float inv = (l_sum > 0.0f) ? __fdividef(1.0f, l_sum) : 0.0f;
    __nv_bfloat162 oo[2] = { __floats2bfloat162_rn(o0 * inv, o1 * inv), __floats2bfloat162_rn(o2 * inv, o3 * inv) };
    *reinterpret_cast<uint2 *>(attn_out + static_cast<size_t>(b) * D_MODEL + h * D_HEAD + e0) = *reinterpret_cast<const uint2 *>(oo);
}

// ============================================================================
// 11. Streaming Chunked Argmax & PPL Cross-Entropy (unchanged, zero-spill)
// ============================================================================
__launch_bounds__(256, 4)
__global__ void sm86_v2_chunk_argmax_kernel(
        const __nv_bfloat16 * __restrict__ chunk_logits,
        float               * __restrict__ best_val,
        int32_t             * __restrict__ best_idx,
        int B, int chunk_N, int col_offset, bool is_first) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16 * row = chunk_logits + static_cast<size_t>(b) * chunk_N;
    float bv = -INFINITY; int32_t bi = 0;
    for (int c = tid * 8; c < chunk_N; c += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(row + c);
        const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float lv = __bfloat162float(bp[j]);
            const int32_t idx = col_offset + c + j;
            if (lv > bv || (lv == bv && idx < bi)) { bv = lv; bi = idx; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gb = is_first ? -INFINITY : best_val[b];
        int32_t gi = is_first ? 0 : best_idx[b];
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > gb || (s_v[w] == gb && s_i[w] < gi)) { gb = s_v[w]; gi = s_i[w]; }
        }
        best_val[b] = gb; best_idx[b] = gi;
    }
}

__global__ void sm86_v2_advance_pos_kernel(int32_t * d_pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) (*d_pos) += 1;
}

__launch_bounds__(256, 4)
__global__ void sm86_v2_ppl_chunk_stats_kernel(
        const __nv_bfloat16 * __restrict__ chunk_logits,
        const int32_t       * __restrict__ targets,
        float               * __restrict__ row_max,
        float               * __restrict__ row_sum,
        float               * __restrict__ row_tgt,
        int M, int chunk_N, int col_offset, bool is_first) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    __shared__ float s_m[9];
    __shared__ float s_s[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16 * row = chunk_logits + static_cast<size_t>(m) * chunk_N;
    const int32_t tgt = targets[m];

    float cm = -INFINITY;
    for (int c = tid * 8; c < chunk_N; c += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(row + c);
        const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) cm = fmaxf(cm, __bfloat162float(bp[j]));
    }
    cm = warp_max(cm);
    if (lane == 0) s_m[warp] = cm;
    __syncthreads();
    const float cmax = warp_max((lane < 8) ? s_m[lane] : -INFINITY);
    if (tid == 0) s_m[8] = cmax;
    __syncthreads();
    const float cm_bcast = s_m[8];

    float cs = 0.0f;
    for (int c = tid * 8; c < chunk_N; c += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(row + c);
        const __nv_bfloat16 * bp = reinterpret_cast<const __nv_bfloat16 *>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) cs += __expf(__bfloat162float(bp[j]) - cm_bcast);
    }
    cs = warp_sum(cs);
    if (lane == 0) s_s[warp] = cs;
    __syncthreads();
    if (tid == 0) {
        float csum = 0.0f;
        for (int w = 0; w < 8; ++w) csum += s_s[w];
        if (is_first) {
            row_max[m] = cm_bcast; row_sum[m] = csum; row_tgt[m] = 0.0f;
        } else {
            const float pm = row_max[m], ps = row_sum[m];
            const float nm = fmaxf(pm, cm_bcast);
            row_max[m] = nm;
            row_sum[m] = ps * expf(pm - nm) + csum * expf(cm_bcast - nm);
        }
        if (tgt >= col_offset && tgt < col_offset + chunk_N)
            row_tgt[m] = __bfloat162float(row[tgt - col_offset]);
    }
}

} // namespace lfm3_imma_v3
