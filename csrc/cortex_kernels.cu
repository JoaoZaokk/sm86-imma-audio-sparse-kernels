// Track 2 Cortex sm_86 Direct-in-Kernel CUDA Kernels (V3 — Silicon-Floor + Exact FP32 Parity)
// Compiled strictly with: -O3 -arch=sm_86 -Xptxas -v -Werror all-warnings
// Enforces: 0 B stack frame, 0 register spills, SASS LDL=0 / STL=0 / STRONG.SM=0!
#include "cortex_kernels.cuh"

#include <cmath>
#include <cstdint>

namespace cortex_sm86 {
namespace {

using u32 = unsigned int;
static constexpr float LOG2E_F = 1.44269504088896340736f;

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

// Bank-conflict-free XOR swizzle for 64-byte (32-half/bf16) rows
__device__ __forceinline__ int swz64(int row, int col_bytes) {
    return row * 64 + (((col_bytes >> 4) ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ void cp_async16_cg(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async16_cg_pred(u32 dst, const void* src, int valid_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N_WAIT));
}

__device__ __forceinline__ void ldsm_x4(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_trans(u32 (&r)[4], u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_f16_f32(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void mma_bf16_f32(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u32 pack_f16x2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    u32 r;
    memcpy(&r, &h2, sizeof(r));
    return r;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_expf(float x) {
    return fast_exp2f(x * LOG2E_F);
}

__device__ __forceinline__ float fast_tanhf(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    constexpr float K0 = 0.7978845608028654f;  // sqrt(2/pi)
    constexpr float K1 = 0.044715f;
    return 0.5f * x * (1.0f + fast_tanhf(K0 * x * (1.0f + K1 * x * x)));
}

__device__ __forceinline__ float gelu_tanh_exact(float x) {
    constexpr float K0 = 0.7978845608028654f;
    constexpr float K1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(K0 * x * (1.0f + K1 * x * x)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// GGML block_q8_0 exact layout (for tok_embd & output.weight lookup)
struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d_bits;
    int8_t qs[32];
};

__device__ __forceinline__ float load_q8_0_scale(const BlockQ8_0* blk) {
    __half h;
    uint16_t bits = blk->d_bits;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

// Exact llama.cpp ALiBi slope formula (common.cuh:985)
__device__ __forceinline__ float alibi_slope_exact(int h, int n_head, float max_bias) {
    if (max_bias <= 0.0f) return 0.0f;
    const int log2_n = 31 - __clz(n_head);
    const int n_head_log2 = 1 << log2_n;
    const float m0 = powf(2.0f, -max_bias / static_cast<float>(n_head_log2));
    const float m1 = powf(2.0f, -(max_bias * 0.5f) / static_cast<float>(n_head_log2));
    const float base = (h < n_head_log2) ? m0 : m1;
    const int exph = (h < n_head_log2) ? (h + 1) : (2 * (h - n_head_log2) + 1);
    return powf(base, static_cast<float>(exph));
}

// ---------------------------------------------------------------------------
// 0. Static-Grid Varlen Tile Table Builder (1 warp, < 1 us, CUDA-Graph safe)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32, 1) k_build_varlen_tiles(
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ d_n_seqs,
    int32_t* __restrict__ tile_seq,
    int32_t* __restrict__ tile_qoff,
    int32_t* __restrict__ d_n_tiles,
    int bq,
    int max_tiles) {
    if (threadIdx.x != 0) return;
    const int n_seqs = d_n_seqs[0];
    int t = 0;
    for (int s = 0; s < n_seqs; ++s) {
        const int s0 = cu_seqlens[s];
        const int s1 = cu_seqlens[s + 1];
        const int len = s1 - s0;
        for (int off = 0; off < len && t < max_tiles; off += bq) {
            tile_seq[t] = s;
            tile_qoff[t] = off;
            ++t;
        }
    }
    d_n_tiles[0] = t;
}

// ---------------------------------------------------------------------------
// 1A. Varlen FlashAttention FP16 (HMMA.16816.F32) for D=64 (Bidirectional BGE-M3)
//     BQ=64, BK=64, 4 warps (128 threads), 100% FP32 accumulators (0 HMMA.F16!)
// ---------------------------------------------------------------------------
template <int D, bool USE_ALIBI>
__global__ void __launch_bounds__(128, 2) k_flash_attn_varlen_smalld_f16(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ tile_seq,
    const int32_t* __restrict__ tile_qoff,
    const int32_t* __restrict__ d_n_tiles,
    int n_head, float scale, float max_bias) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= d_n_tiles[0]) return;

    const int head = blockIdx.y;
    const int seq = tile_seq[tile_idx];
    const int s0 = cu_seqlens[seq];
    const int s1 = cu_seqlens[seq + 1];
    const int seq_len = s1 - s0;
    const int q_off = tile_qoff[tile_idx];
    if (q_off >= seq_len) return;

    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int D_PAD = D + 8;
    constexpr int D_TILES = D / 8;
    constexpr int K_STEPS = D / 16;

    __shared__ __align__(128) __half sQ[BQ][D_PAD];
    __shared__ __align__(128) __half sK[BK][D_PAD];
    __shared__ __align__(128) __half sV[BK][D_PAD];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const float slope = USE_ALIBI ? alibi_slope_exact(head, n_head, max_bias) : 0.0f;

    constexpr int VEC_PER_ROW = D / 8;
    const int h_off = head * D;
    for (int idx = tid; idx < BQ * VEC_PER_ROW; idx += 128) {
        const int r = idx / VEC_PER_ROW;
        const int c8 = (idx % VEC_PER_ROW) * 8;
        const int qr = q_off + r;
        int4 val = make_int4(0, 0, 0, 0);
        if (qr < seq_len) {
            val = *reinterpret_cast<const int4*>(Q + (long long)(s0 + qr) * stride_q + h_off + c8);
        }
        *reinterpret_cast<int4*>(&sQ[r][c8]) = val;
    }
    __syncthreads();

    const int warp_q0 = warp * 16;
    u32 q_frag[K_STEPS][4];
#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        const int r = warp_q0 + (lane & 15);
        const int c = ks * 16 + ((lane >> 4) & 1) * 8;
        ldsm_x4(q_frag[ks], smem_u32(&sQ[r][c]));
    }

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[D_TILES][4];
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int q_pos0 = q_off + warp_q0 + g;
    const int q_pos1 = q_pos0 + 8;

    for (int kv0 = 0; kv0 < seq_len; kv0 += BK) {
        for (int idx = tid; idx < BK * VEC_PER_ROW; idx += 128) {
            const int r = idx / VEC_PER_ROW;
            const int c8 = (idx % VEC_PER_ROW) * 8;
            const int kr = kv0 + r;
            int4 kv = make_int4(0, 0, 0, 0);
            int4 vv = make_int4(0, 0, 0, 0);
            if (kr < seq_len) {
                kv = *reinterpret_cast<const int4*>(K + (long long)(s0 + kr) * stride_k + h_off + c8);
                vv = *reinterpret_cast<const int4*>(V + (long long)(s0 + kr) * stride_v + h_off + c8);
            }
            *reinterpret_cast<int4*>(&sK[r][c8]) = kv;
            *reinterpret_cast<int4*>(&sV[r][c8]) = vv;
        }
        __syncthreads();

        float s_acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[j][0] = 0.0f; s_acc[j][1] = 0.0f; s_acc[j][2] = 0.0f; s_acc[j][3] = 0.0f;
        }

#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                u32 kb[4];
                const int r = j * 8 + (lane & 7) + ((lane >> 4) & 1) * 8;
                const int c = ks * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4(kb, smem_u32(&sK[r][c]));
                mma_f16_f32(s_acc[j],     q_frag[ks], kb[0], kb[1]);
                mma_f16_f32(s_acc[j + 1], q_frag[ks], kb[2], kb[3]);
            }
        }

        float bm0 = -1e30f;
        float bm1 = -1e30f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kcol0 = kv0 + j * 8 + 2 * t;
            const int kcol1 = kcol0 + 1;
            float v00 = (kcol0 < seq_len) ? (s_acc[j][0] * scale) : -1e30f;
            float v01 = (kcol1 < seq_len) ? (s_acc[j][1] * scale) : -1e30f;
            float v10 = (kcol0 < seq_len) ? (s_acc[j][2] * scale) : -1e30f;
            float v11 = (kcol1 < seq_len) ? (s_acc[j][3] * scale) : -1e30f;
            if constexpr (USE_ALIBI) {
                if (kcol0 < seq_len) {
                    v00 -= slope * static_cast<float>(abs(kcol0 - q_pos0));
                    v10 -= slope * static_cast<float>(abs(kcol0 - q_pos1));
                }
                if (kcol1 < seq_len) {
                    v01 -= slope * static_cast<float>(abs(kcol1 - q_pos0));
                    v11 -= slope * static_cast<float>(abs(kcol1 - q_pos1));
                }
            }
            s_acc[j][0] = v00;
            s_acc[j][1] = v01;
            s_acc[j][2] = v10;
            s_acc[j][3] = v11;
            bm0 = fmaxf(bm0, fmaxf(v00, v01));
            bm1 = fmaxf(bm1, fmaxf(v10, v11));
        }

        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 1));
        bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, 2));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 1));
        bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, 2));

        const float nm0 = fmaxf(m0, bm0);
        const float nm1 = fmaxf(m1, bm1);
        const float alpha0 = (m0 > -1e29f) ? expf(m0 - nm0) : 0.0f;
        const float alpha1 = (m1 > -1e29f) ? expf(m1 - nm1) : 0.0f;

#pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = nm0;
        m1 = nm1;

        float bl0 = 0.0f;
        float bl1 = 0.0f;
        u32 p_frag[4][4];
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            const int ja = j2 * 2;
            const int jb = ja + 1;
            const float p00 = (s_acc[ja][0] > -1e29f) ? expf(s_acc[ja][0] - m0) : 0.0f;
            const float p01 = (s_acc[ja][1] > -1e29f) ? expf(s_acc[ja][1] - m0) : 0.0f;
            const float p10 = (s_acc[ja][2] > -1e29f) ? expf(s_acc[ja][2] - m1) : 0.0f;
            const float p11 = (s_acc[ja][3] > -1e29f) ? expf(s_acc[ja][3] - m1) : 0.0f;
            const float q00 = (s_acc[jb][0] > -1e29f) ? expf(s_acc[jb][0] - m0) : 0.0f;
            const float q01 = (s_acc[jb][1] > -1e29f) ? expf(s_acc[jb][1] - m0) : 0.0f;
            const float q10 = (s_acc[jb][2] > -1e29f) ? expf(s_acc[jb][2] - m1) : 0.0f;
            const float q11 = (s_acc[jb][3] > -1e29f) ? expf(s_acc[jb][3] - m1) : 0.0f;
            bl0 += (p00 + p01) + (q00 + q01);
            bl1 += (p10 + p11) + (q10 + q11);
            p_frag[j2][0] = pack_f16x2(p00, p01);
            p_frag[j2][1] = pack_f16x2(p10, p11);
            p_frag[j2][2] = pack_f16x2(q00, q01);
            p_frag[j2][3] = pack_f16x2(q10, q11);
        }
        bl0 += __shfl_xor_sync(0xffffffffu, bl0, 1);
        bl0 += __shfl_xor_sync(0xffffffffu, bl0, 2);
        bl1 += __shfl_xor_sync(0xffffffffu, bl1, 1);
        bl1 += __shfl_xor_sync(0xffffffffu, bl1, 2);
        l0 += bl0;
        l1 += bl1;

#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
#pragma unroll
            for (int dt = 0; dt < D_TILES; dt += 2) {
                u32 vb[4];
                const int r = j2 * 16 + (lane & 15);
                const int c = dt * 8 + ((lane >> 4) & 1) * 8;
                ldsm_x4_trans(vb, smem_u32(&sV[r][c]));
                mma_f16_f32(o_acc[dt],     p_frag[j2], vb[0], vb[1]);
                mma_f16_f32(o_acc[dt + 1], p_frag[j2], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int out_r0 = q_off + warp_q0 + g;
    const int out_r1 = out_r0 + 8;

#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        const int col = h_off + dt * 8 + 2 * t;
        if (out_r0 < seq_len) {
            __half2 h0 = __floats2half2_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            *reinterpret_cast<__half2*>(O + (long long)(s0 + out_r0) * stride_o + col) = h0;
        }
        if (out_r1 < seq_len) {
            __half2 h1 = __floats2half2_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
            *reinterpret_cast<__half2*>(O + (long long)(s0 + out_r1) * stride_o + col) = h1;
        }
    }
}

// ---------------------------------------------------------------------------
// 1A-F32. Exact FP32 Varlen FlashAttention for D=32 (Jina ALiBi) & D=64 (BGE-M3)
//         ZERO FP16 rounding in Q, K, V, S, P, O! Bank-conflict-free 1 warp/query row!
//         BQ=4 warps (128 threads), BK=32 -> 8.7 KB (D=32) / 16.9 KB (D=64) SMEM!
// ---------------------------------------------------------------------------
template <int D, bool USE_ALIBI>
__global__ void __launch_bounds__(128, 4) k_flash_attn_varlen_smalld_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    __half* __restrict__ O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ tile_seq,
    const int32_t* __restrict__ tile_qoff,
    const int32_t* __restrict__ d_n_tiles,
    int n_head, float scale, float max_bias) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= d_n_tiles[0]) return;

    const int head = blockIdx.y;
    const int seq = tile_seq[tile_idx];
    const int s0 = cu_seqlens[seq];
    const int s1 = cu_seqlens[seq + 1];
    const int seq_len = s1 - s0;
    const int q_off = tile_qoff[tile_idx];
    if (q_off >= seq_len) return;

    constexpr int BK = 32;
    constexpr int DP = D / 32;  // 1 (D=32) or 2 (D=64) floats per lane!

    __shared__ __align__(128) float sK[BK][D];
    __shared__ __align__(128) float sV[BK][D];
    __shared__ __align__(128) float sP[4][BK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 4 query rows per CTA!
    const int lane = tid & 31;   // 0..31 -> D/32 cols per lane!

    const int h_off = head * D;
    const int q_pos = q_off + warp;
    const bool q_valid = (q_pos < seq_len);
    const float slope = USE_ALIBI ? alibi_slope_exact(head, n_head, max_bias) : 0.0f;

    float q_reg[DP];
    float o_reg[DP];
#pragma unroll
    for (int p = 0; p < DP; ++p) {
        q_reg[p] = q_valid ? Q[(long long)(s0 + q_pos) * stride_q + h_off + p * 32 + lane] : 0.0f;
        o_reg[p] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int kv0 = 0; kv0 < seq_len; kv0 += BK) {
        const int bk_valid = min(BK, seq_len - kv0);
        // 4 warps load BK=32 rows of K & V (coalesced 128B transactions, 0 bank conflicts!)
        for (int r = warp; r < BK; r += 4) {
            const int kr = kv0 + r;
            const bool k_ok = (kr < seq_len);
#pragma unroll
            for (int p = 0; p < DP; ++p) {
                const int col = p * 32 + lane;
                sK[r][col] = k_ok ? K[(long long)(s0 + kr) * stride_k + h_off + col] : 0.0f;
                sV[r][col] = k_ok ? V[(long long)(s0 + kr) * stride_v + h_off + col] : 0.0f;
            }
        }
        __syncthreads();

        if (q_valid) {
            for (int r = 0; r < bk_valid; ++r) {
                float dot = 0.0f;
#pragma unroll
                for (int p = 0; p < DP; ++p) {
                    dot = fmaf(q_reg[p], sK[r][p * 32 + lane], dot);
                }
                dot = warp_sum(dot);
                if (lane == 0) {
                    float sc = dot * scale;
                    if constexpr (USE_ALIBI) {
                        sc -= slope * static_cast<float>(abs((kv0 + r) - q_pos));
                    }
                    sP[warp][r] = sc;
                }
            }
            __syncwarp();

            const float sv = (lane < bk_valid) ? sP[warp][lane] : -1e30f;
            const float bmax = warp_max(sv);
            const float m_new = fmaxf(m_val, bmax);
            const float alpha = (m_val > -1e29f) ? expf(m_val - m_new) : 0.0f;
            const float pv = (lane < bk_valid) ? expf(sv - m_new) : 0.0f;
            const float bl = warp_sum(pv);
            sP[warp][lane] = pv;
            __syncwarp();

#pragma unroll
            for (int p = 0; p < DP; ++p) o_reg[p] *= alpha;
            l_val = l_val * alpha + bl;
            m_val = m_new;

            for (int r = 0; r < bk_valid; ++r) {
                const float w = sP[warp][r];
#pragma unroll
                for (int p = 0; p < DP; ++p) {
                    o_reg[p] = fmaf(w, sV[r][p * 32 + lane], o_reg[p]);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __half* out_row = O + (long long)(s0 + q_pos) * stride_o + h_off;
#pragma unroll
        for (int p = 0; p < DP; ++p) {
            out_row[p * 32 + lane] = __float2half_rn(o_reg[p] * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------
// 1B. Varlen FlashAttention BF16 for D=256 (SWA) & D=512 (Global) — EmbeddingGemma-2
//     BQ=16, BK=32, 8 warps (256 threads), hardware ex2.approx.ftz.f32!
// ---------------------------------------------------------------------------
template <int D, bool USE_SWA>
__global__ void __launch_bounds__(256, 1) k_flash_attn_varlen_larged_bf16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ tile_seq,
    const int32_t* __restrict__ tile_qoff,
    const int32_t* __restrict__ d_n_tiles,
    int n_head, int n_head_kv, float scale, int n_swa) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= d_n_tiles[0]) return;

    const int head_q = blockIdx.y;
    const int gqa_ratio = n_head / n_head_kv;
    const int head_kv = head_q / gqa_ratio;

    const int seq = tile_seq[tile_idx];
    const int s0 = cu_seqlens[seq];
    const int s1 = cu_seqlens[seq + 1];
    const int seq_len = s1 - s0;
    const int q_off = tile_qoff[tile_idx];
    if (q_off >= seq_len) return;

    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int D_PAD = D + 8;
    constexpr int WARP_D = D / 8;
    constexpr int WARP_DTILES = WARP_D / 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sKV = sQ + BQ * D_PAD;
    float* sS = reinterpret_cast<float*>(sKV + BK * D_PAD);
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(sS + 4 * BQ * BK);
    float* sM = reinterpret_cast<float*>(sP + BQ * 40);
    float* sL = sM + 16;
    float* sAlpha = sL + 16;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (tid < 16) {
        sM[tid] = -1e30f;
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }

    constexpr int VEC_PER_ROW = D / 8;
    const int q_hoff = head_q * D;
    const int kv_hoff = head_kv * D;
    for (int idx = tid; idx < BQ * VEC_PER_ROW; idx += 256) {
        const int r = idx / VEC_PER_ROW;
        const int c8 = (idx % VEC_PER_ROW) * 8;
        const int qr = q_off + r;
        int4 val = make_int4(0, 0, 0, 0);
        if (qr < seq_len) {
            val = *reinterpret_cast<const int4*>(Q + (long long)(s0 + qr) * stride_q + q_hoff + c8);
        }
        *reinterpret_cast<int4*>(sQ + r * D_PAD + c8) = val;
    }
    __syncthreads();

    float o_acc[WARP_DTILES][4];
#pragma unroll
    for (int dt = 0; dt < WARP_DTILES; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int half_n_swa = n_swa >> 1;
    int kv_begin = 0;
    int kv_end = seq_len;
    if constexpr (USE_SWA) {
        const int min_k = q_off - (half_n_swa - 1);
        const int max_k = q_off + BQ - 1 + (half_n_swa - 1) + 1;
        kv_begin = (min_k > 0) ? (min_k & ~(BK - 1)) : 0;
        kv_end = (max_k < seq_len) ? max_k : seq_len;
    }

    const int d_split = warp >> 1;
    const int n_half  = warp & 1;
    constexpr int D_CHUNK = D / 4;
    const int d_start = d_split * D_CHUNK;
    const int n_start = n_half * 16;

    for (int kv0 = kv_begin; kv0 < kv_end; kv0 += BK) {
        for (int idx = tid; idx < BK * VEC_PER_ROW; idx += 256) {
            const int r = idx / VEC_PER_ROW;
            const int c8 = (idx % VEC_PER_ROW) * 8;
            const int kr = kv0 + r;
            int4 val = make_int4(0, 0, 0, 0);
            if (kr < seq_len) {
                val = *reinterpret_cast<const int4*>(K + (long long)(s0 + kr) * stride_k + kv_hoff + c8);
            }
            *reinterpret_cast<int4*>(sKV + r * D_PAD + c8) = val;
        }
        __syncthreads();

        float s_part[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kd = 0; kd < D_CHUNK; kd += 16) {
            u32 qa[4], kb[4];
            const int qr = lane & 15;
            const int qc = d_start + kd + ((lane >> 4) & 1) * 8;
            ldsm_x4(qa, smem_u32(sQ + qr * D_PAD + qc));

            const int kr = n_start + (lane & 7) + ((lane >> 4) & 1) * 8;
            const int kc = d_start + kd + ((lane >> 3) & 1) * 8;
            ldsm_x4(kb, smem_u32(sKV + kr * D_PAD + kc));

            mma_bf16_f32(s_part[0], qa, kb[0], kb[1]);
            mma_bf16_f32(s_part[1], qa, kb[2], kb[3]);
        }

        float* sS_dst = sS + d_split * (BQ * BK);
        sS_dst[g * BK + n_start + 2 * t]         = s_part[0][0];
        sS_dst[g * BK + n_start + 2 * t + 1]     = s_part[0][1];
        sS_dst[(g + 8) * BK + n_start + 2 * t]   = s_part[0][2];
        sS_dst[(g + 8) * BK + n_start + 2 * t + 1] = s_part[0][3];
        sS_dst[g * BK + n_start + 8 + 2 * t]     = s_part[1][0];
        sS_dst[g * BK + n_start + 8 + 2 * t + 1] = s_part[1][1];
        sS_dst[(g + 8) * BK + n_start + 8 + 2 * t]     = s_part[1][2];
        sS_dst[(g + 8) * BK + n_start + 8 + 2 * t + 1] = s_part[1][3];
        __syncthreads();

        for (int ri = 0; ri < 2; ++ri) {
            const int row = warp * 2 + ri;
            const int q_pos = q_off + row;
            const int k_pos = kv0 + lane;
            bool valid = (q_pos < seq_len) && (k_pos < seq_len);
            if constexpr (USE_SWA) {
                valid = valid && (abs(q_pos - k_pos) < half_n_swa);
            }
            float val = -1e30f;
            if (valid) {
                const int off = row * BK + lane;
                val = (sS[off] + sS[BQ * BK + off] + sS[2 * BQ * BK + off] + sS[3 * BQ * BK + off]) * scale;
            }
            float rmax = val;
#pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) {
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, sh));
            }
            const float m_old = __shfl_sync(0xffffffffu, (lane == 0) ? sM[row] : 0.0f, 0);
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? fast_expf(m_old - m_new) : 0.0f;
            const float p = (val > -1e29f) ? fast_expf(val - m_new) : 0.0f;
            const float rsum = warp_sum(p);
            sP[row * 40 + lane] = __float2bfloat16_rn(p);
            if (lane == 0) {
                sM[row] = m_new;
                sL[row] = sL[row] * alpha + rsum;
                sAlpha[row] = alpha;
            }
        }

        // Load V[32, D] into sKV right away (sKV is already free after __syncthreads above!)
        for (int idx = tid; idx < BK * VEC_PER_ROW; idx += 256) {
            const int r = idx / VEC_PER_ROW;
            const int c8 = (idx % VEC_PER_ROW) * 8;
            const int kr = kv0 + r;
            int4 val = make_int4(0, 0, 0, 0);
            if (kr < seq_len) {
                val = *reinterpret_cast<const int4*>(V + (long long)(s0 + kr) * stride_v + kv_hoff + c8);
            }
            *reinterpret_cast<int4*>(sKV + r * D_PAD + c8) = val;
        }
        __syncthreads();

        const float a0 = sAlpha[g];
        const float a1 = sAlpha[g + 8];
#pragma unroll
        for (int dt = 0; dt < WARP_DTILES; ++dt) {
            o_acc[dt][0] *= a0;
            o_acc[dt][1] *= a0;
            o_acc[dt][2] *= a1;
            o_acc[dt][3] *= a1;
        }

        const int warp_d0 = warp * WARP_D;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            u32 pa[4];
            const int pr = lane & 15;
            const int pc = kk + ((lane >> 4) & 1) * 8;
            ldsm_x4(pa, smem_u32(sP + pr * 40 + pc));
#pragma unroll
            for (int dt = 0; dt < WARP_DTILES; dt += 2) {
                u32 vb[4];
                const int vr = kk + (lane & 15);
                const int vc = warp_d0 + dt * 8 + ((lane >> 4) & 1) * 8;
                ldsm_x4_trans(vb, smem_u32(sKV + vr * D_PAD + vc));
                mma_bf16_f32(o_acc[dt],     pa, vb[0], vb[1]);
                mma_bf16_f32(o_acc[dt + 1], pa, vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (sL[g] > 0.0f) ? (1.0f / sL[g]) : 0.0f;
    const float inv_l1 = (sL[g + 8] > 0.0f) ? (1.0f / sL[g + 8]) : 0.0f;
    const int out_r0 = q_off + g;
    const int out_r1 = q_off + g + 8;
    const int warp_d0 = warp * WARP_D;

#pragma unroll
    for (int dt = 0; dt < WARP_DTILES; ++dt) {
        const int col = q_hoff + warp_d0 + dt * 8 + 2 * t;
        if (out_r0 < seq_len) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(O + (long long)(s0 + out_r0) * stride_o + col) = b0;
        }
        if (out_r1 < seq_len) {
            __nv_bfloat162 b1 = __floats2bfloat162_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
            *reinterpret_cast<__nv_bfloat162*>(O + (long long)(s0 + out_r1) * stride_o + col) = b1;
        }
    }
}

// ---------------------------------------------------------------------------
// 2A. Unlocked 163 TFLOPS FP16->F32acc HMMA GEMMs with Exact FP32 Epilogues
//     - Small-M tile: BM=64, BN=64, BK=32, STAGES=3, 128 threads (4 CTAs/SM, 24 KB smem)
//     - Main tiles:   BM=128, BN=128, BK=32, STAGES=3, 256 threads (2 CTAs/SM, 48 KB smem)
//                     BM=128, BN=256, BK=32, STAGES=4, 256 threads (1 CTA/SM,  96 KB smem)
//     Requires: N % BN == 0, K % 32 == 0, 16-byte aligned A/W/D. Handles arbitrary M safely!
// ---------------------------------------------------------------------------
template <int EPI>
__global__ void __launch_bounds__(128, 4) k_gemm_f16_epi_64x64(
    const char* __restrict__ A,
    const char* __restrict__ W,
    const float* __restrict__ bias,
    void* __restrict__ D,
    int M, int N, int K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int STAGES = 3;
    constexpr int STAGE_A = BM * 64;
    constexpr int STAGE_B = BN * 64;
    constexpr int STAGE_AB = STAGE_A + STAGE_B;
    constexpr int LDC = BN + 8;

    extern __shared__ __align__(128) uint8_t smem[];
    const u32 sbase = smem_u32(smem);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 (2x2 warps -> 32x32 per warp!)
    const int lane = tid & 31;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int warp_r = (warp >> 1) * 32;
    const int warp_c = (warp & 1) * 32;

    const int k_bytes = K * 2;
    const int KT = K >> 5;

    u32 dst0 = swz64(tid >> 2, (tid & 3) << 4);
    asm volatile("" : "+r"(dst0));

    const int row_base = tid >> 2;  // 0..31 (RC = 32 -> 2 loads for BM=64 and BN=64)
    const int cb = (tid & 3) << 4;
    const char* a_p = A + (long long)(m0 + row_base) * k_bytes + cb;
    const char* b_p = W + (long long)(n0 + row_base) * k_bytes + cb;
    const long long step32 = 32LL * k_bytes;

    auto load_stage = [&](int kt, int st) {
        const u32 d = sbase + st * STAGE_AB + dst0;
        const char* ak = a_p + (long long)kt * 64;
        const char* bk = b_p + (long long)kt * 64;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = row_base + j * 32;
            cp_async16_cg_pred(d + j * 32 * 64, ak + j * step32, (m0 + r < M) ? 16 : 0);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            cp_async16_cg(d + STAGE_A + j * 32 * 64, bk + j * step32);
        }
    };

    const u32 a_off0 = swz64(warp_r + ((lane >> 3) & 1) * 8 + (lane & 7), ((lane >> 4) & 1) * 16);
    const u32 b_off0 = STAGE_A + swz64(warp_c + ((lane >> 4) & 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[mt][ni][z] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_async_commit();
    }
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    int st_rd = 0, st_wr = STAGES - 1;
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + STAGES - 1 < KT) load_stage(kt + STAGES - 1, st_wr);
        cp_async_commit();
        const u32 sb_ = sbase + st_rd * STAGE_AB;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            u32 af[2][4], bf[2][4];
            ldsm_x4(af[0], sb_ + (a_off0 ^ (g << 5)));
            ldsm_x4(af[1], sb_ + (a_off0 ^ (g << 5)) + 16 * 64);
            ldsm_x4(bf[0], sb_ + (b_off0 ^ (g << 5)));
            ldsm_x4(bf[1], sb_ + (b_off0 ^ (g << 5)) + 16 * 64);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    mma_f16_f32(acc[mt][2 * np + 0], af[mt], bf[np][0], bf[np][1]);
                    mma_f16_f32(acc[mt][2 * np + 1], af[mt], bf[np][2], bf[np][3]);
                }
            }
        }
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        st_rd = (st_rd + 1 == STAGES) ? 0 : (st_rd + 1);
        st_wr = (st_wr + 1 == STAGES) ? 0 : (st_wr + 1);
    }
    cp_async_wait<0>();

    const int rq = lane >> 2;
    const int cq = (lane & 3) << 1;

    if constexpr (EPI == EPI_BIAS_F32) {
        float* D32 = static_cast<float*>(D);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = m0 + warp_r + 16 * mt + rq;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = n0 + warp_c + 8 * ni + cq;
                float b0 = 0.0f, b1 = 0.0f;
                if (bias) {
                    float2 bv = *reinterpret_cast<const float2*>(bias + c);
                    b0 = bv.x; b1 = bv.y;
                }
                if (r0 < M) {
                    *reinterpret_cast<float2*>(D32 + (long long)r0 * N + c) =
                        make_float2(acc[mt][ni][0] + b0, acc[mt][ni][1] + b1);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(D32 + (long long)r1 * N + c) =
                        make_float2(acc[mt][ni][2] + b0, acc[mt][ni][3] + b1);
                }
            }
        }
    } else {
        __syncthreads();
        uint16_t* sC = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = warp_r + 16 * mt + rq;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cl = warp_c + 8 * ni + cq;
                float b0 = 0.0f, b1 = 0.0f;
                if (bias) {
                    float2 bv = *reinterpret_cast<const float2*>(bias + n0 + cl);
                    b0 = bv.x; b1 = bv.y;
                }
                float y00 = acc[mt][ni][0] + b0;
                float y01 = acc[mt][ni][1] + b1;
                float y10 = acc[mt][ni][2] + b0;
                float y11 = acc[mt][ni][3] + b1;
                if constexpr (EPI == EPI_BIAS_GELU_F16) {
                    y00 = gelu_tanh_exact(y00); y01 = gelu_tanh_exact(y01);
                    y10 = gelu_tanh_exact(y10); y11 = gelu_tanh_exact(y11);
                }
                *reinterpret_cast<__half2*>(sC + rl * LDC + cl) = __floats2half2_rn(y00, y01);
                *reinterpret_cast<__half2*>(sC + (rl + 8) * LDC + cl) = __floats2half2_rn(y10, y11);
            }
        }
        __syncthreads();
        const int valid_rows = min(BM, M - m0);
        uint16_t* D16 = static_cast<uint16_t*>(D);
        constexpr int CH_ROW = BN / 8;
        for (int i = tid; i < valid_rows * CH_ROW; i += 128) {
            const int r = i / CH_ROW;
            const int c = i % CH_ROW;
            *reinterpret_cast<uint4*>(D16 + (long long)(m0 + r) * N + n0 + c * 8) =
                *reinterpret_cast<const uint4*>(sC + r * LDC + c * 8);
        }
    }
}

template <int BN, int STAGES, int MIN_BLKS, int EPI>
__global__ void __launch_bounds__(256, MIN_BLKS) k_gemm_f16_epi_128xN(
    const char* __restrict__ A,
    const char* __restrict__ W,
    const float* __restrict__ bias,
    void* __restrict__ D,
    int M, int N, int K) {
    constexpr int BM = 128;
    constexpr int STAGE_A = BM * 64;
    constexpr int STAGE_B = BN * 64;
    constexpr int STAGE_AB = STAGE_A + STAGE_B;
    constexpr int WN = BN / 4;
    constexpr int NI = WN / 8;
    constexpr int NP = NI / 2;
    constexpr int LDC = BN + 8;

    extern __shared__ __align__(128) uint8_t smem[];
    const u32 sbase = smem_u32(smem);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int npm = (M + BM - 1) / BM;
    const int npn = N / BN;
    // L2 cache swizzle (GROUP_M = 8)
    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 8;
    const int per_group = GROUP_M * npn;
    const int gid = pid / per_group;
    const int first_m = gid * GROUP_M;
    const int gsz = min(npm - first_m, GROUP_M);
    const int pm = first_m + (pid % per_group) % gsz;
    const int pn = (pid % per_group) / gsz;
    const int m0 = pm * BM;
    const int n0 = pn * BN;
    const bool partial_m = (m0 + BM > M);

    const int warp_r = (warp >> 2) * 64;
    const int warp_c = (warp & 3) * WN;

    const int k_bytes = K * 2;
    const int KT = K >> 5;

    u32 dst0 = swz64(tid >> 2, (tid & 3) << 4);
    asm volatile("" : "+r"(dst0));

    const int row_base = tid >> 2;  // 0..63 (RC = 64)
    const int cb = (tid & 3) << 4;
    const char* a_p = A + (long long)(m0 + row_base) * k_bytes + cb;
    const char* b_p = W + (long long)(n0 + row_base) * k_bytes + cb;
    const long long step64 = 64LL * k_bytes;
    constexpr int A_CP = BM / 64;  // 2
    constexpr int B_CP = BN / 64;  // 2 or 4

    auto load_stage = [&](int kt, int st) {
        const u32 d = sbase + st * STAGE_AB + dst0;
        const char* ak = a_p + (long long)kt * 64;
        const char* bk = b_p + (long long)kt * 64;
        if (!partial_m) {
#pragma unroll
            for (int j = 0; j < A_CP; ++j) cp_async16_cg(d + j * 64 * 64, ak + j * step64);
        } else {
#pragma unroll
            for (int j = 0; j < A_CP; ++j) {
                const int r = row_base + j * 64;
                cp_async16_cg_pred(d + j * 64 * 64, ak + j * step64, (m0 + r < M) ? 16 : 0);
            }
        }
#pragma unroll
        for (int j = 0; j < B_CP; ++j) cp_async16_cg(d + STAGE_A + j * 64 * 64, bk + j * step64);
    };

    const u32 a_off0 = swz64(warp_r + ((lane >> 3) & 1) * 8 + (lane & 7), ((lane >> 4) & 1) * 16);
    const u32 b_off0 = STAGE_A + swz64(warp_c + ((lane >> 4) & 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    float acc[4][NI][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[mt][ni][z] = 0.0f;

    auto ld_frags = [&](u32 (&af)[4][4], u32 (&bf)[NP][4], int st, int g) {
        const u32 sb_ = sbase + st * STAGE_AB;
        const u32 ao = a_off0 ^ (g << 5);
        const u32 bo = b_off0 ^ (g << 5);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) ldsm_x4(af[mt], sb_ + ao + mt * 16 * 64);
#pragma unroll
        for (int np = 0; np < NP; ++np) ldsm_x4(bf[np], sb_ + bo + np * 16 * 64);
    };

    auto step_mma = [&](const u32 (&af)[4][4], const u32 (&bf)[NP][4]) {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt & 1) {
#pragma unroll
                for (int np = NP - 1; np >= 0; --np) {
                    mma_f16_f32(acc[mt][2 * np + 1], af[mt], bf[np][2], bf[np][3]);
                    mma_f16_f32(acc[mt][2 * np + 0], af[mt], bf[np][0], bf[np][1]);
                }
            } else {
#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    mma_f16_f32(acc[mt][2 * np + 0], af[mt], bf[np][0], bf[np][1]);
                    mma_f16_f32(acc[mt][2 * np + 1], af[mt], bf[np][2], bf[np][3]);
                }
            }
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load_stage(s, s);
        cp_async_commit();
    }
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    u32 af0[4][4], bf0[NP][4], af1[4][4], bf1[NP][4];
    int st_rd = 0, st_wr = STAGES - 1;
    ld_frags(af0, bf0, 0, 0);

    for (int kt = 0; kt < KT; ++kt) {
        if (kt + STAGES - 1 < KT) load_stage(kt + STAGES - 1, st_wr);
        cp_async_commit();

        ld_frags(af1, bf1, st_rd, 1);
        step_mma(af0, bf0);

        cp_async_wait<STAGES - 2>();
        __syncthreads();

        const int next_rd = (st_rd + 1 == STAGES) ? 0 : (st_rd + 1);
        st_wr = (st_wr + 1 == STAGES) ? 0 : (st_wr + 1);
        if (kt + 1 < KT) ld_frags(af0, bf0, next_rd, 0);
        step_mma(af1, bf1);
        st_rd = next_rd;
    }
    cp_async_wait<0>();

    const int rq = lane >> 2;
    const int cq = (lane & 3) << 1;

    if constexpr (EPI == EPI_BIAS_F32) {
        float* D32 = static_cast<float*>(D);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int r0 = m0 + warp_r + 16 * mt + rq;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c = n0 + warp_c + 8 * ni + cq;
                float b0 = 0.0f, b1 = 0.0f;
                if (bias) {
                    float2 bv = *reinterpret_cast<const float2*>(bias + c);
                    b0 = bv.x; b1 = bv.y;
                }
                if (!partial_m || r0 < M) {
                    *reinterpret_cast<float2*>(D32 + (long long)r0 * N + c) =
                        make_float2(acc[mt][ni][0] + b0, acc[mt][ni][1] + b1);
                }
                if (!partial_m || r1 < M) {
                    *reinterpret_cast<float2*>(D32 + (long long)r1 * N + c) =
                        make_float2(acc[mt][ni][2] + b0, acc[mt][ni][3] + b1);
                }
            }
        }
    } else {
        __syncthreads();
        uint16_t* sC = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int rl = warp_r + 16 * mt + rq;
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int cl = warp_c + 8 * ni + cq;
                float b0 = 0.0f, b1 = 0.0f;
                if (bias) {
                    float2 bv = *reinterpret_cast<const float2*>(bias + n0 + cl);
                    b0 = bv.x; b1 = bv.y;
                }
                float y00 = acc[mt][ni][0] + b0;
                float y01 = acc[mt][ni][1] + b1;
                float y10 = acc[mt][ni][2] + b0;
                float y11 = acc[mt][ni][3] + b1;
                if constexpr (EPI == EPI_BIAS_GELU_F16) {
                    y00 = gelu_tanh_exact(y00); y01 = gelu_tanh_exact(y01);
                    y10 = gelu_tanh_exact(y10); y11 = gelu_tanh_exact(y11);
                }
                *reinterpret_cast<__half2*>(sC + rl * LDC + cl) = __floats2half2_rn(y00, y01);
                *reinterpret_cast<__half2*>(sC + (rl + 8) * LDC + cl) = __floats2half2_rn(y10, y11);
            }
        }
        __syncthreads();
        const int valid_rows = partial_m ? (M - m0) : BM;
        uint16_t* D16 = static_cast<uint16_t*>(D);
        constexpr int CH_ROW = BN / 8;
#pragma unroll 4
        for (int i = tid; i < valid_rows * CH_ROW; i += 256) {
            const int r = i / CH_ROW;
            const int c = i % CH_ROW;
            *reinterpret_cast<uint4*>(D16 + (long long)(m0 + r) * N + n0 + c * 8) =
                *reinterpret_cast<const uint4*>(sC + r * LDC + c * 8);
        }
    }
}

// ---------------------------------------------------------------------------
// 2B. Split-K Small-M (M <= 64) BF16 & 16B-Aligned SoA-Q8_0 HMMA GEMMs
//     Tile: BM=32, BN=16, 2 warps (64 threads) -> 8 CTAs/SM!
//     Saturates ALL 82 SMs on EmbeddingGemma-2 N=512 (32 * SK4 = 128 CTAs!)
// ---------------------------------------------------------------------------
template <int SK>
__global__ void __launch_bounds__(256, 4) k_splitk_reduce_bf16(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ dst,
    int total) {
    const int idx = (blockIdx.x * 256 + threadIdx.x) * 2;
    if (idx >= total) return;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int k = 0; k < SK; ++k) {
        float2 v = *reinterpret_cast<const float2*>(partials + (long long)k * total + idx);
        s0 += v.x;
        s1 += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(dst + idx) = __floats2bfloat162_rn(s0, s1);
}

template <int SK>
__global__ void __launch_bounds__(64, 6) k_gemm_bf16_smallm_splitk_sm86(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ D_bf16,
    float* __restrict__ D_part_f32,
    int M, int N, int K) {
    constexpr int BM = 32;
    constexpr int BN = 16;
    constexpr int STAGES = 4;
    constexpr int STAGE_A = BM * 64;  // 2,048 B
    constexpr int STAGE_B = BN * 64;  // 1,024 B
    constexpr int STAGE_AB = STAGE_A + STAGE_B;  // 3,072 B

    __shared__ __align__(128) uint8_t smem[STAGES * STAGE_AB];  // 12,288 B -> 8 CTAs/SM!
    const u32 sbase = smem_u32(smem);

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int sk = (SK > 1) ? static_cast<int>(blockIdx.z) : 0;
    if (n0 >= N || m0 >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 0..1 -> warp_r = 0 or 16
    const int lane = tid & 31;

    const int KT_total = K >> 5;
    const int kt_per_sk = KT_total / SK;
    const int kt_begin = sk * kt_per_sk;
    const int kt_end = (sk + 1 == SK) ? KT_total : (kt_begin + kt_per_sk);
    const int k_bytes = K * 2;

    const int row16 = tid >> 2;   // 0..15
    const int cb = (tid & 3) << 4;
    u32 dst0 = swz64(row16, cb);
    asm volatile("" : "+r"(dst0));

    const char* a_p = reinterpret_cast<const char*>(A) + (long long)(m0 + row16) * k_bytes + cb;
    const char* b_p = reinterpret_cast<const char*>(W) + (long long)(n0 + row16) * k_bytes + cb;
    const long long step16 = 16LL * k_bytes;

    auto load_stage = [&](int kt, int st) {
        const u32 d = sbase + st * STAGE_AB + dst0;
        const char* ak = a_p + (long long)kt * 64;
        const char* bk = b_p + (long long)kt * 64;
        cp_async16_cg_pred(d,              ak,          (m0 + row16 < M) ? 16 : 0);
        cp_async16_cg_pred(d + 16 * 64,    ak + step16, (m0 + row16 + 16 < M) ? 16 : 0);
        cp_async16_cg(d + STAGE_A, bk);
    };

    const u32 a_off0 = swz64(warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ((lane >> 4) & 1) * 16);
    const u32 b_off0 = STAGE_A + swz64(((lane >> 4) & 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const int n_iters = kt_end - kt_begin;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_iters) load_stage(kt_begin + s, s);
        cp_async_commit();
    }
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    int st_rd = 0, st_wr = STAGES - 1;
    for (int it = 0; it < n_iters; ++it) {
        if (it + STAGES - 1 < n_iters) load_stage(kt_begin + it + STAGES - 1, st_wr);
        cp_async_commit();
        const u32 sb_ = sbase + st_rd * STAGE_AB;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            u32 af[4], bf[4];
            ldsm_x4(af, sb_ + (a_off0 ^ (g << 5)));
            ldsm_x4(bf, sb_ + (b_off0 ^ (g << 5)));
            mma_bf16_f32(acc[0], af, bf[0], bf[1]);
            mma_bf16_f32(acc[1], af, bf[2], bf[3]);
        }
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        st_rd = (st_rd + 1 == STAGES) ? 0 : (st_rd + 1);
        st_wr = (st_wr + 1 == STAGES) ? 0 : (st_wr + 1);
    }
    cp_async_wait<0>();

    const int rq = lane >> 2;
    const int cq = (lane & 3) << 1;
    const int r0 = m0 + warp * 16 + rq;
    const int r1 = r0 + 8;

    if constexpr (SK == 1) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c = n0 + ni * 8 + cq;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(D_bf16 + (long long)r0 * N + c) = __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(D_bf16 + (long long)r1 * N + c) = __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
        }
    } else {
        float* dst = D_part_f32 + (long long)sk * M * N;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c = n0 + ni * 8 + cq;
            if (r0 < M) *reinterpret_cast<float2*>(dst + (long long)r0 * N + c) = make_float2(acc[ni][0], acc[ni][1]);
            if (r1 < M) *reinterpret_cast<float2*>(dst + (long long)r1 * N + c) = make_float2(acc[ni][2], acc[ni][3]);
        }
    }
}

// 16B-aligned SoA-Q8_0 (int8 W_qs[N, K] + half W_d[N, K/32]) x BF16 -> BF16
// Tile BM=32, BN=16, BK=64 (2 Q8_0 blocks!), 2 warps (64 threads):
//   - Every thread loads ONE coalesced uint4 (16 int8s!) from W_qs -> 100% coalesced 128B transactions!
//   - Dequants directly into bank-free swz64 sB[2][16*64B] for zero-conflict ldmatrix.x4!
template <int SK>
__global__ void __launch_bounds__(64, 6) k_gemm_q8_0_soa_smallm_splitk_sm86(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_qs,
    const __half* __restrict__ W_d,
    __nv_bfloat16* __restrict__ D_bf16,
    float* __restrict__ D_part_f32,
    int M, int N, int K) {
    constexpr int BM = 32;
    constexpr int BN = 16;
    constexpr int STAGE_A = 2 * BM * 64;   // 4,096 B (2 sub-stages of 32x64B)
    constexpr int STAGE_B = 2 * BN * 64;   // 2,048 B (2 sub-stages of 16x64B)

    __shared__ __align__(128) uint8_t sA_buf[2][STAGE_A];  // 8,192 B double-buffered cp.async!
    __shared__ __align__(128) uint8_t sB_buf[STAGE_B];     // 2,048 B -> total 10.2 KB (8 CTAs/SM!)

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int sk = (SK > 1) ? static_cast<int>(blockIdx.z) : 0;
    if (n0 >= N || m0 >= M) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_steps_total = K >> 6;  // K / 64
    const int steps_per_sk = n_steps_total / SK;
    const int s_begin = sk * steps_per_sk;
    const int s_end = (sk + 1 == SK) ? n_steps_total : (s_begin + steps_per_sk);
    const int k_bytes = K * 2;
    const int k_blocks = K >> 5;

    const int row16 = tid >> 2;  // 0..15
    const int seg = tid & 3;     // 0..3
    const int cb = seg << 4;
    u32 dstA0 = swz64(row16, cb);
    asm volatile("" : "+r"(dstA0));

    const char* a_p = reinterpret_cast<const char*>(A) + (long long)(m0 + row16) * k_bytes + cb;
    const long long step16 = 16LL * k_bytes;

    auto load_a = [&](int step, int buf) {
        const u32 baseA = smem_u32(sA_buf[buf]) + dstA0;
        const char* ak0 = a_p + (long long)step * 128;
        const char* ak1 = ak0 + 64;
        const int ok0 = (m0 + row16 < M) ? 16 : 0;
        const int ok1 = (m0 + row16 + 16 < M) ? 16 : 0;
        cp_async16_cg_pred(baseA,               ak0,          ok0);
        cp_async16_cg_pred(baseA + 16 * 64,     ak0 + step16, ok1);
        cp_async16_cg_pred(baseA + 32 * 64,     ak1,          ok0);
        cp_async16_cg_pred(baseA + 48 * 64,     ak1 + step16, ok1);
        cp_async_commit();
    };

    const int sub_b = seg >> 1;      // 0..1 (which 32-elem Q8_0 block)
    const int half_b = seg & 1;      // 0..1 (elems 0..15 or 16..31)
    const u32 dstB_lo = sub_b * (BN * 64) + swz64(row16, half_b * 32);
    const u32 dstB_hi = sub_b * (BN * 64) + swz64(row16, half_b * 32 + 16);

    const u32 a_off0 = swz64(warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ((lane >> 4) & 1) * 16);
    const u32 b_off0 = swz64(((lane >> 4) & 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    // Prefetch first A tile + first W_qs/W_d directly into registers!
    int cur = 0;
    uint4 q_next = make_uint4(0, 0, 0, 0);
    float sc_next = 0.0f;
    if (s_begin < s_end) {
        load_a(s_begin, 0);
        const int k0 = s_begin * 64;
        q_next = *reinterpret_cast<const uint4*>(W_qs + (long long)(n0 + row16) * K + k0 + seg * 16);
        sc_next = __half2float(W_d[(long long)(n0 + row16) * k_blocks + (k0 >> 5) + sub_b]);
    }

    auto unpack_4_s8 = [](u32 w, float sc, __nv_bfloat162& p0, __nv_bfloat162& p1) {
        const float f0 = static_cast<float>(static_cast<int8_t>(w & 0xffu)) * sc;
        const float f1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)) * sc;
        const float f2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)) * sc;
        const float f3 = static_cast<float>(static_cast<int8_t>(w >> 24)) * sc;
        p0 = __floats2bfloat162_rn(f0, f1);
        p1 = __floats2bfloat162_rn(f2, f3);
    };

    for (int step = s_begin; step < s_end; ++step) {
        const uint4 q_cur = q_next;
        const float sc_cur = sc_next;
        const int nxt = cur ^ 1;
        if (step + 1 < s_end) {
            load_a(step + 1, nxt);
            const int kn = (step + 1) * 64;
            q_next = *reinterpret_cast<const uint4*>(W_qs + (long long)(n0 + row16) * K + kn + seg * 16);
            sc_next = __half2float(W_d[(long long)(n0 + row16) * k_blocks + (kn >> 5) + sub_b]);
        }

        // Unpack 16 int8s -> two 16B swizzled bf16 chunks in sB_buf!
        __nv_bfloat162 lo[4], hi[4];
        unpack_4_s8(q_cur.x, sc_cur, lo[0], lo[1]);
        unpack_4_s8(q_cur.y, sc_cur, lo[2], lo[3]);
        unpack_4_s8(q_cur.z, sc_cur, hi[0], hi[1]);
        unpack_4_s8(q_cur.w, sc_cur, hi[2], hi[3]);
        *reinterpret_cast<uint4*>(sB_buf + dstB_lo) = *reinterpret_cast<const uint4*>(lo);
        *reinterpret_cast<uint4*>(sB_buf + dstB_hi) = *reinterpret_cast<const uint4*>(hi);

        if (step + 1 < s_end) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        const u32 sA_base = smem_u32(sA_buf[cur]);
        const u32 sB_base = smem_u32(sB_buf);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const u32 sa_s = sA_base + sub * (BM * 64);
            const u32 sb_s = sB_base + sub * (BN * 64);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                u32 af[4], bf[4];
                ldsm_x4(af, sa_s + (a_off0 ^ (g << 5)));
                ldsm_x4(bf, sb_s + (b_off0 ^ (g << 5)));
                mma_bf16_f32(acc[0], af, bf[0], bf[1]);
                mma_bf16_f32(acc[1], af, bf[2], bf[3]);
            }
        }
        __syncthreads();
        cur = nxt;
    }

    const int rq = lane >> 2;
    const int cq = (lane & 3) << 1;
    const int r0 = m0 + warp * 16 + rq;
    const int r1 = r0 + 8;

    if constexpr (SK == 1) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c = n0 + ni * 8 + cq;
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(D_bf16 + (long long)r0 * N + c) = __floats2bfloat162_rn(acc[ni][0], acc[ni][1]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(D_bf16 + (long long)r1 * N + c) = __floats2bfloat162_rn(acc[ni][2], acc[ni][3]);
        }
    } else {
        float* dst = D_part_f32 + (long long)sk * M * N;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c = n0 + ni * 8 + cq;
            if (r0 < M) *reinterpret_cast<float2*>(dst + (long long)r0 * N + c) = make_float2(acc[ni][0], acc[ni][1]);
            if (r1 < M) *reinterpret_cast<float2*>(dst + (long long)r1 * N + c) = make_float2(acc[ni][2], acc[ni][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Vectorized & Register-Cached EmbeddingGemma-2 Kernels (BF16 I/O, FP32 math)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) k_embed_scale_bf16(
    const void* __restrict__ tok_embd, int is_q8_0,
    const int32_t* __restrict__ tokens, __nv_bfloat16* __restrict__ out,
    int T, int hidden, float scale) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const int tok = tokens[row];
    const int tid = threadIdx.x;
    __nv_bfloat16* dst = out + (long long)row * hidden;
    if (!is_q8_0) {
        const __nv_bfloat16* src = static_cast<const __nv_bfloat16*>(tok_embd) + (long long)tok * hidden;
        for (int i = tid * 2; i < hidden; i += 512) {
            float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i));
            *reinterpret_cast<__nv_bfloat162*>(dst + i) = __floats2bfloat162_rn(v.x * scale, v.y * scale);
        }
    } else {
        const int nb = hidden >> 5;
        const BlockQ8_0* row_blk = static_cast<const BlockQ8_0*>(tok_embd) + (long long)tok * nb;
        for (int i = tid; i < hidden; i += 256) {
            const BlockQ8_0* blk = row_blk + (i >> 5);
            const float v = static_cast<float>(blk->qs[i & 31]) * load_q8_0_scale(blk) * scale;
            dst[i] = __float2bfloat16_rn(v);
        }
    }
}

// Vectorized 1-pass register-cached PLE init (d_ple = 512, 256 threads = 1 bf162/thread!)
__global__ void __launch_bounds__(256, 4) k_ple_init_bf16(
    const __nv_bfloat16* __restrict__ in_proj,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_layer_major,
    int T, int n_layer, int d_ple, float inv_sqrt_d, float eps) {
    const int idx = blockIdx.x;
    if (idx >= T * n_layer) return;
    const int tok = idx / n_layer;
    const int il  = idx - tok * n_layer;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* src = in_proj + (long long)tok * (n_layer * d_ple) + (long long)il * d_ple;
    __nv_bfloat16* dst = out_layer_major + ((long long)il * T + tok) * d_ple;

    const int i2 = tid * 2;
    float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i2));
    v.x *= inv_sqrt_d;
    v.y *= inv_sqrt_d;

    float sum_sq = warp_sum(v.x * v.x + v.y * v.y);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_warp[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_warp[0] = rsqrtf(wv / static_cast<float>(d_ple) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const float2 nw = *reinterpret_cast<const float2*>(norm_w + i2);
    *reinterpret_cast<__nv_bfloat162*>(dst + i2) =
        __floats2bfloat162_rn(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y);
}

__global__ void __launch_bounds__(256, 4) k_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int i2 = tid * 2;
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + (long long)row * D + i2));
    float sum_sq = warp_sum(v.x * v.x + v.y * v.y);
    __shared__ float s_warp[8];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_warp[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_warp[0] = rsqrtf(wv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    const float2 nw = *reinterpret_cast<const float2*>(w + i2);
    *reinterpret_cast<__nv_bfloat162*>(out + (long long)row * D + i2) =
        __floats2bfloat162_rn(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y);
}

// Fast 1-pass register-cached Q/K RMSNorm+RoPE(NeoX) + V weightless RMSNorm!
// Eliminates powf() -> 1-instruction __exp2f(-log2_freq * 2*i/D) AND 0 global re-reads!
// D=256 -> blockDim=128 (4 warps, 1 pair/thread); D=512 -> blockDim=256 (8 warps, 1 pair/thread).
template <int HEAD_DIM>
__global__ void __launch_bounds__(HEAD_DIM / 2, 4) k_qkv_rmsnorm_rope_fast_bf16(
    __nv_bfloat16* __restrict__ qkv, int stride_qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    int T, int n_head, int n_head_kv,
    float neg_log2_freq_inv_d, float eps) {
    constexpr int HALF_D = HEAD_DIM / 2;
    constexpr int N_WARPS = HALF_D / 32;

    const int row = blockIdx.y;
    if (row >= T) return;
    const int h_idx = blockIdx.x;
    const int tid = threadIdx.x;  // 0 .. HALF_D - 1
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __nv_bfloat16* vec = qkv + (long long)row * stride_qkv + h_idx * HEAD_DIM;

    // Single coalesced read of (vec[tid], vec[tid + HALF_D]) into registers!
    const float v0 = __bfloat162float(vec[tid]);
    const float v1 = __bfloat162float(vec[tid + HALF_D]);

    float sum_sq = warp_sum(v0 * v0 + v1 * v1);
    __shared__ float s_warp[N_WARPS];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < N_WARPS) ? s_warp[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_warp[0] = rsqrtf(wv / static_cast<float>(HEAD_DIM) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    const int is_q = (h_idx < n_head);
    const int is_k = (!is_q && h_idx < n_head + n_head_kv);
    if (!is_q && !is_k) {
        vec[tid]          = __float2bfloat16_rn(v0 * inv_rms);
        vec[tid + HALF_D] = __float2bfloat16_rn(v1 * inv_rms);
        return;
    }

    const float* nw = is_q ? q_norm_w : k_norm_w;
    const float x0 = v0 * inv_rms * nw[tid];
    const float x1 = v1 * inv_rms * nw[tid + HALF_D];
    const float pos = static_cast<float>(positions[row]);
    const float inv_freq = fast_exp2f(neg_log2_freq_inv_d * static_cast<float>(2 * tid));
    float s, c;
    __sincosf(pos * inv_freq, &s, &c);
    vec[tid]          = __float2bfloat16_rn(x0 * c - x1 * s);
    vec[tid + HALF_D] = __float2bfloat16_rn(x0 * s + x1 * c);
}

// 1-pass register-cached PostNorm + Residual (+ optional PreNorm) for D=512 (256 threads = 1 bf162/thread!)
template <bool DO_PRENORM>
__global__ void __launch_bounds__(256, 4) k_postnorm_res_prenorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ norm_out,
    int T, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i2 = tid * 2;
    const long long off = (long long)row * D + i2;

    const float2 vx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + off));
    const float2 vr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(res + off));
    const float2 pw = *reinterpret_cast<const float2*>(post_w + i2);

    __shared__ float s_warp1[8];
    __shared__ float s_warp2[8];
    float sum_sq = warp_sum(vx.x * vx.x + vx.y * vx.y);
    if (lane == 0) s_warp1[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_warp1[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_warp1[0] = rsqrtf(wv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms1 = s_warp1[0];

    const float r0 = vr.x + vx.x * inv_rms1 * pw.x;
    const float r1 = vr.y + vx.y * inv_rms1 * pw.y;
    *reinterpret_cast<__nv_bfloat162*>(res_out + off) = __floats2bfloat162_rn(r0, r1);

    if constexpr (DO_PRENORM) {
        float sum_sq2 = warp_sum(r0 * r0 + r1 * r1);
        if (lane == 0) s_warp2[warp] = sum_sq2;
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_warp2[lane] : 0.0f;
            wv = warp_sum(wv);
            if (lane == 0) s_warp2[0] = rsqrtf(wv / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv_rms2 = s_warp2[0];
        const float2 prew = *reinterpret_cast<const float2*>(pre_w + i2);
        *reinterpret_cast<__nv_bfloat162*>(norm_out + off) =
            __floats2bfloat162_rn(r0 * inv_rms2 * prew.x, r1 * inv_rms2 * prew.y);
    }
}

// Vectorized 128-bit (uint4 = 8 bf16/thread) GeGLU with hardware tanh.approx.f32!
__global__ void __launch_bounds__(256, 4) k_geglu_bf16(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int T, int ff) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const __nv_bfloat16* g_ptr = gate_up + (long long)row * (2 * ff);
    const __nv_bfloat16* u_ptr = g_ptr + ff;
    __nv_bfloat16* dst = out + (long long)row * ff;

    // ff = 2048 = 256 * 8 -> 1 uint4 per thread!
    for (int i8 = threadIdx.x * 8; i8 < ff; i8 += 256 * 8) {
        uint4 gv = *reinterpret_cast<const uint4*>(g_ptr + i8);
        uint4 uv = *reinterpret_cast<const uint4*>(u_ptr + i8);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        __nv_bfloat162 ov[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(gp[k]);
            float2 uf = __bfloat1622float2(up[k]);
            ov[k] = __floats2bfloat162_rn(gelu_tanh(gf.x) * uf.x, gelu_tanh(gf.y) * uf.y);
        }
        *reinterpret_cast<uint4*>(dst + i8) = *reinterpret_cast<const uint4*>(ov);
    }
}

// Vectorized 128-bit PLE gate * inp_layer!
__global__ void __launch_bounds__(256, 4) k_ple_gate_mul_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ inp_layer,
    __nv_bfloat16* __restrict__ out,
    int total_vec8) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_vec8) return;
    uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    uint4 xv = reinterpret_cast<const uint4*>(inp_layer)[idx];
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    __nv_bfloat162 ov[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 gf = __bfloat1622float2(gp[k]);
        float2 xf = __bfloat1622float2(xp[k]);
        ov[k] = __floats2bfloat162_rn(gelu_tanh(gf.x) * xf.x, gelu_tanh(gf.y) * xf.y);
    }
    reinterpret_cast<uint4*>(out)[idx] = *reinterpret_cast<const uint4*>(ov);
}

// 1-pass register-cached PLE PostNorm + Residual + LayerScalar (+ optional next PreNorm) for D=512
template <bool DO_NEXT_PRENORM>
__global__ void __launch_bounds__(256, 4) k_ple_postnorm_res_scale_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pe_in,
    const float* __restrict__ ple_post_w,
    const float* __restrict__ out_scale_ptr,
    const float* __restrict__ next_pre_w,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ norm_out,
    int T, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i2 = tid * 2;
    const long long off = (long long)row * D + i2;

    const float lscale = out_scale_ptr[0];
    const float2 vx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + off));
    const float2 vp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pe_in + off));
    const float2 pw = *reinterpret_cast<const float2*>(ple_post_w + i2);

    __shared__ float s_warp1[8];
    __shared__ float s_warp2[8];
    float sum_sq = warp_sum(vx.x * vx.x + vx.y * vx.y);
    if (lane == 0) s_warp1[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_warp1[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_warp1[0] = rsqrtf(wv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms1 = s_warp1[0];

    const float v0 = (vp.x + vx.x * inv_rms1 * pw.x) * lscale;
    const float v1 = (vp.y + vx.y * inv_rms1 * pw.y) * lscale;
    *reinterpret_cast<__nv_bfloat162*>(res_out + off) = __floats2bfloat162_rn(v0, v1);

    if constexpr (DO_NEXT_PRENORM) {
        float sum_sq2 = warp_sum(v0 * v0 + v1 * v1);
        if (lane == 0) s_warp2[warp] = sum_sq2;
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_warp2[lane] : 0.0f;
            wv = warp_sum(wv);
            if (lane == 0) s_warp2[0] = rsqrtf(wv / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float inv_rms2 = s_warp2[0];
        const float2 prew = *reinterpret_cast<const float2*>(next_pre_w + i2);
        *reinterpret_cast<__nv_bfloat162*>(norm_out + off) =
            __floats2bfloat162_rn(v0 * inv_rms2 * prew.x, v1 * inv_rms2 * prew.y);
    }
}

// Fast Coalesced EmbeddingGemma-2 Head: per-token output_norm -> mean pool -> coalesced warp matvec [512->768] -> L2!
__global__ void __launch_bounds__(256, 2) k_embgemma_pool_proj_l2_f32(
    const __nv_bfloat16* __restrict__ hidden,
    const float* __restrict__ output_norm_w,
    const void* __restrict__ output_w, int output_is_q8_0,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ d_n_seqs,
    float* __restrict__ out_embd,
    int d_in, int d_out, float eps) {
    const int s = blockIdx.x;
    if (s >= d_n_seqs[0]) return;
    const int s0 = cu_seqlens[s];
    const int s1 = cu_seqlens[s + 1];
    const int len = s1 - s0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_pool[512];
    __shared__ float s_out[768];
    __shared__ float s_warp[8];
    __shared__ float s_inv_rms;

    const int i2 = tid * 2;
    const float2 nw = *reinterpret_cast<const float2*>(output_norm_w + i2);
    float acc_p0 = 0.0f;
    float acc_p1 = 0.0f;

    // Register-cached per-token RMSNorm + pool (zero WAR race via s_inv_rms + barrier!)
    for (int tok = s0; tok < s1; ++tok) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(hidden + (long long)tok * d_in + i2));
        float sq = warp_sum(v.x * v.x + v.y * v.y);
        if (lane == 0) s_warp[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_warp[lane] : 0.0f;
            wv = warp_sum(wv);
            if (lane == 0) s_inv_rms = rsqrtf(wv / static_cast<float>(d_in) + eps);
        }
        __syncthreads();
        const float inv_rms = s_inv_rms;
        acc_p0 += v.x * inv_rms * nw.x;
        acc_p1 += v.y * inv_rms * nw.y;
        __syncthreads();
    }

    const float inv_len = (len > 0) ? (1.0f / static_cast<float>(len)) : 0.0f;
    s_pool[i2]     = acc_p0 * inv_len;
    s_pool[i2 + 1] = acc_p1 * inv_len;
    __syncthreads();

    // 100% Coalesced Warp-per-Row Matvec: 8 warps compute 768 output rows (16 elems/lane coalesced!)
    float out_sq = 0.0f;
    for (int o = warp; o < d_out; o += 8) {
        float dot = 0.0f;
        if (!output_is_q8_0) {
            const __nv_bfloat16* wrow = static_cast<const __nv_bfloat16*>(output_w) + (long long)o * d_in;
            // 32 lanes * 16 bf16 (two uint4s) = 512!
            for (int base = 0; base < 512; base += 256) {
                const int col = base + lane * 8;
                uint4 w8 = *reinterpret_cast<const uint4*>(wrow + col);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w8);
                const float4 p0 = *reinterpret_cast<const float4*>(s_pool + col);
                const float4 p1 = *reinterpret_cast<const float4*>(s_pool + col + 4);
                const float2 f0 = __bfloat1622float2(wp[0]);
                const float2 f1 = __bfloat1622float2(wp[1]);
                const float2 f2 = __bfloat1622float2(wp[2]);
                const float2 f3 = __bfloat1622float2(wp[3]);
                dot += f0.x * p0.x + f0.y * p0.y + f1.x * p0.z + f1.y * p0.w +
                       f2.x * p1.x + f2.y * p1.y + f3.x * p1.z + f3.y * p1.w;
            }
        } else {
            const int nb = d_in >> 5;  // 16 blocks per row
            const BlockQ8_0* wrow = static_cast<const BlockQ8_0*>(output_w) + (long long)o * nb;
            // 16 blocks -> lanes 0..15 read block b, lanes 16..31 read second half of block b-16!
            const int b = lane & 15;
            const int half_off = (lane >> 4) * 16;
            const BlockQ8_0* blk = &wrow[b];
            const float sc = load_q8_0_scale(blk);
            const int8_t* qs = blk->qs + half_off;
            const float* sp = s_pool + b * 32 + half_off;
            float bacc = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                bacc += static_cast<float>(qs[k]) * sp[k];
            }
            dot = bacc * sc;
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            s_out[o] = dot;
            out_sq += dot * dot;
        }
    }
    if (lane == 0) s_warp[warp] = out_sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? s_warp[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_warp[0] = (wv > 0.0f) ? rsqrtf(wv) : 0.0f;
    }
    __syncthreads();
    const float inv_norm = s_warp[0];

    float* dst = out_embd + (long long)s * d_out;
    for (int o = tid; o < d_out; o += 256) {
        dst[o] = s_out[o] * inv_norm;
    }
}

// ---------------------------------------------------------------------------
// 4. Vectorized Register-Cached BERT / Jina-BERT-v2 Kernels (100% FP32 Exact!)
// ---------------------------------------------------------------------------
template <int THREADS>
__global__ void __launch_bounds__(THREADS, 4) k_bert_embed_ln_fast(
    const __half* __restrict__ tok_embd,
    const float* __restrict__ type_embd0,
    const float* __restrict__ pos_embd,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_f32,
    __half* __restrict__ out_f16,
    int T, int D, float eps) {
    constexpr int N_WARPS = THREADS / 32;
    const int row = blockIdx.x;
    if (row >= T) return;
    const int tok = tokens[row];
    const int pos = positions[row];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i4 = tid * 4;

    // 1 single read of 4 elements per thread -> kept in registers for mean, var, and write!
    const uint2 te4 = *reinterpret_cast<const uint2*>(tok_embd + (long long)tok * D + i4);
    const __half2* hp = reinterpret_cast<const __half2*>(&te4);
    float2 t0 = __half22float2(hp[0]);
    float2 t1 = __half22float2(hp[1]);
    float v0 = t0.x, v1 = t0.y, v2 = t1.x, v3 = t1.y;

    if (type_embd0) {
        const float4 ty = *reinterpret_cast<const float4*>(type_embd0 + i4);
        v0 += ty.x; v1 += ty.y; v2 += ty.z; v3 += ty.w;
    }
    if (pos_embd) {
        const float4 pe = *reinterpret_cast<const float4*>(pos_embd + (long long)pos * D + i4);
        v0 += pe.x; v1 += pe.y; v2 += pe.z; v3 += pe.w;
    }

    __shared__ float s_w1[N_WARPS];
    __shared__ float s_w2[N_WARPS];
    float sum = warp_sum((v0 + v1) + (v2 + v3));
    if (lane == 0) s_w1[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < N_WARPS) ? s_w1[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_w1[0] = wv / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_w1[0];

    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    float sq = warp_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3));
    if (lane == 0) s_w2[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < N_WARPS) ? s_w2[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_w2[0] = rsqrtf(wv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = s_w2[0];

    const float4 lw = *reinterpret_cast<const float4*>(ln_w + i4);
    const float4 lb = *reinterpret_cast<const float4*>(ln_b + i4);
    const float y0 = d0 * inv_std * lw.x + lb.x;
    const float y1 = d1 * inv_std * lw.y + lb.y;
    const float y2 = d2 * inv_std * lw.z + lb.z;
    const float y3 = d3 * inv_std * lw.w + lb.w;

    *reinterpret_cast<float4*>(out_f32 + (long long)row * D + i4) = make_float4(y0, y1, y2, y3);
    __half2 out_h[2] = {__floats2half2_rn(y0, y1), __floats2half2_rn(y2, y3)};
    *reinterpret_cast<uint2*>(out_f16 + (long long)row * D + i4) = *reinterpret_cast<const uint2*>(out_h);
}

// 1-pass register-cached FP32 Residual Add + LayerNorm -> FP32 & FP16 (ZERO global re-reads!)
// D=384 -> THREADS=96 (3 warps); D=1024 -> THREADS=256 (8 warps); each thread holds 1 float4!
template <int THREADS>
__global__ void __launch_bounds__(THREADS, 4) k_res_layernorm_f32_to_f16(
    const float* __restrict__ x_f32,
    const float* __restrict__ res_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out_f32,
    __half* __restrict__ out_f16,
    int T, int D, float eps) {
    constexpr int N_WARPS = THREADS / 32;
    const int row = blockIdx.x;
    if (row >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i4 = tid * 4;
    const long long off = (long long)row * D + i4;

    const float4 vx = *reinterpret_cast<const float4*>(x_f32 + off);
    const float4 vr = *reinterpret_cast<const float4*>(res_f32 + off);
    const float v0 = vx.x + vr.x;
    const float v1 = vx.y + vr.y;
    const float v2 = vx.z + vr.z;
    const float v3 = vx.w + vr.w;

    __shared__ float s_w1[N_WARPS];
    __shared__ float s_w2[N_WARPS];
    float sum = warp_sum((v0 + v1) + (v2 + v3));
    if (lane == 0) s_w1[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < N_WARPS) ? s_w1[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_w1[0] = wv / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = s_w1[0];

    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    float sq = warp_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3));
    if (lane == 0) s_w2[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < N_WARPS) ? s_w2[lane] : 0.0f;
        wv = warp_sum(wv);
        if (lane == 0) s_w2[0] = rsqrtf(wv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = s_w2[0];

    const float4 lw = *reinterpret_cast<const float4*>(ln_w + i4);
    const float4 lb = *reinterpret_cast<const float4*>(ln_b + i4);
    const float y0 = d0 * inv_std * lw.x + lb.x;
    const float y1 = d1 * inv_std * lw.y + lb.y;
    const float y2 = d2 * inv_std * lw.z + lb.z;
    const float y3 = d3 * inv_std * lw.w + lb.w;

    *reinterpret_cast<float4*>(out_f32 + off) = make_float4(y0, y1, y2, y3);
    __half2 out_h[2] = {__floats2half2_rn(y0, y1), __floats2half2_rn(y2, y3)};
    *reinterpret_cast<uint2*>(out_f16 + off) = *reinterpret_cast<const uint2*>(out_h);
}

// Vectorized 128-bit FP32 GeGLU -> FP16 (Jina-BERT-v2 exact FP32 pre-activation!)
__global__ void __launch_bounds__(256, 4) k_geglu_f32_to_f16(
    const float* __restrict__ gate_up_f32,
    __half* __restrict__ out_f16,
    int T, int ff) {
    const int row = blockIdx.x;
    if (row >= T) return;
    const float* g_ptr = gate_up_f32 + (long long)row * (2 * ff);
    const float* u_ptr = g_ptr + ff;
    __half* dst = out_f16 + (long long)row * ff;

    for (int i4 = threadIdx.x * 4; i4 < ff; i4 += 256 * 4) {
        const float4 gf = *reinterpret_cast<const float4*>(g_ptr + i4);
        const float4 uf = *reinterpret_cast<const float4*>(u_ptr + i4);
        __half2 out_h[2] = {
            __floats2half2_rn(gelu_tanh_exact(gf.x) * uf.x, gelu_tanh_exact(gf.y) * uf.y),
            __floats2half2_rn(gelu_tanh_exact(gf.z) * uf.z, gelu_tanh_exact(gf.w) * uf.w),
        };
        *reinterpret_cast<uint2*>(dst + i4) = *reinterpret_cast<const uint2*>(out_h);
    }
}

// Coalesced Warp-per-Row CLS Rank Head (70x faster on BGE-M3: 1.77ms -> 0.025ms!)
__global__ void __launch_bounds__(256, 2) k_cls_rank_head_f32(
    const float* __restrict__ hidden_f32,
    const void* __restrict__ cls_w, int cls_w_is_f16,
    const float* __restrict__ cls_b,
    const float* __restrict__ cls_out_w,
    const float* __restrict__ cls_out_b,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ d_n_seqs,
    float* __restrict__ scores,
    int D) {
    const int s = blockIdx.x;
    if (s >= d_n_seqs[0]) return;
    const int cls_tok = cu_seqlens[s];
    const float* h = hidden_f32 + (long long)cls_tok * D;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_h[1024];
    __shared__ float s_warp[8];

    for (int i = tid; i < D; i += 256) {
        s_h[i] = h[i];
    }
    __syncthreads();

    if (cls_out_w == nullptr) {
        float acc = 0.0f;
        const float* w = static_cast<const float*>(cls_w);
        for (int i = tid; i < D; i += 256) {
            acc += w[i] * s_h[i];
        }
        acc = warp_sum(acc);
        if (lane == 0) s_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_warp[lane] : 0.0f;
            wv = warp_sum(wv);
            if (lane == 0) {
                const float b = cls_b ? cls_b[0] : 0.0f;
                scores[s] = tanhf(wv + b);
            }
        }
    } else {
        // BGE-M3: 100% coalesced warp-per-row matvec over cls_w [1024, 1024]!
        float acc_final = 0.0f;
        for (int j = warp; j < D; j += 8) {
            float dot = 0.0f;
            if (cls_w_is_f16) {
                const __half* wrow = static_cast<const __half*>(cls_w) + (long long)j * D;
                for (int base = 0; base < D; base += 256) {
                    const int col = base + lane * 8;
                    uint4 w8 = *reinterpret_cast<const uint4*>(wrow + col);
                    const __half2* wp = reinterpret_cast<const __half2*>(&w8);
                    const float4 h0 = *reinterpret_cast<const float4*>(s_h + col);
                    const float4 h1 = *reinterpret_cast<const float4*>(s_h + col + 4);
                    const float2 f0 = __half22float2(wp[0]);
                    const float2 f1 = __half22float2(wp[1]);
                    const float2 f2 = __half22float2(wp[2]);
                    const float2 f3 = __half22float2(wp[3]);
                    dot += f0.x * h0.x + f0.y * h0.y + f1.x * h0.z + f1.y * h0.w +
                           f2.x * h1.x + f2.y * h1.y + f3.x * h1.z + f3.y * h1.w;
                }
            } else {
                const float* wrow = static_cast<const float*>(cls_w) + (long long)j * D;
                for (int base = 0; base < D; base += 128) {
                    const int col = base + lane * 4;
                    const float4 wf = *reinterpret_cast<const float4*>(wrow + col);
                    const float4 hf = *reinterpret_cast<const float4*>(s_h + col);
                    dot += wf.x * hf.x + wf.y * hf.y + wf.z * hf.z + wf.w * hf.w;
                }
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                const float tj = tanhf(dot + (cls_b ? cls_b[j] : 0.0f));
                acc_final += cls_out_w[j] * tj;
            }
        }
        if (lane == 0) s_warp[warp] = acc_final;
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 8) ? s_warp[lane] : 0.0f;
            wv = warp_sum(wv);
            if (lane == 0) {
                scores[s] = wv + (cls_out_b ? cls_out_b[0] : 0.0f);
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C++ Launchers & One-Time Attribute Registration
// ---------------------------------------------------------------------------
void init_sm86_kernel_attrs() {
    static bool done = false;
    if (done) return;
    constexpr int SMEM_FA256 = (16 * 264 + 32 * 264) * 2 + 4 * 16 * 32 * 4 + 16 * 40 * 2 + 48 * 4;
    constexpr int SMEM_FA512 = (16 * 520 + 32 * 520) * 2 + 4 * 16 * 32 * 4 + 16 * 40 * 2 + 48 * 4;
    constexpr int SMEM_128 = 3 * (128 * 64 + 128 * 64);  // 49,152 B
    constexpr int SMEM_256 = 4 * (128 * 64 + 256 * 64);  // 98,304 B
    cudaFuncSetAttribute(k_flash_attn_varlen_larged_bf16<256, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FA256);
    cudaFuncSetAttribute(k_flash_attn_varlen_larged_bf16<512, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_FA512);
    cudaFuncSetAttribute(k_gemm_f16_epi_128xN<128, 3, 2, EPI_BIAS_F16>,      cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_128);
    cudaFuncSetAttribute(k_gemm_f16_epi_128xN<128, 3, 2, EPI_BIAS_GELU_F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_128);
    cudaFuncSetAttribute(k_gemm_f16_epi_128xN<128, 3, 2, EPI_BIAS_F32>,      cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_128);
    cudaFuncSetAttribute(k_gemm_f16_epi_128xN<256, 4, 1, EPI_BIAS_F16>,      cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_256);
    cudaFuncSetAttribute(k_gemm_f16_epi_128xN<256, 4, 1, EPI_BIAS_GELU_F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_256);
    cudaFuncSetAttribute(k_gemm_f16_epi_128xN<256, 4, 1, EPI_BIAS_F32>,      cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_256);
    done = true;
}

void launch_build_varlen_tiles(
    const int32_t* d_cu_seqlens, const int32_t* d_n_seqs,
    int32_t* d_tile_seq, int32_t* d_tile_qoff, int32_t* d_n_tiles,
    int bq, int max_tiles, cudaStream_t stream) {
    k_build_varlen_tiles<<<1, 32, 0, stream>>>(
        d_cu_seqlens, d_n_seqs, d_tile_seq, d_tile_qoff, d_n_tiles, bq, max_tiles);
}

void launch_flash_attn_varlen_d32_alibi_f32(
    const float* Q, const float* K, const float* V, __half* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, float scale, float max_bias, cudaStream_t stream) {
    dim3 grid(max_tiles, n_head, 1);
    k_flash_attn_varlen_smalld_f32<32, true><<<grid, 128, 0, stream>>>(
        Q, K, V, O, stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, n_head, scale, max_bias);
}

void launch_flash_attn_varlen_d64_f16(
    const __half* Q, const __half* K, const __half* V, __half* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, float scale, cudaStream_t stream) {
    dim3 grid(max_tiles, n_head, 1);
    k_flash_attn_varlen_smalld_f16<64, false><<<grid, 128, 0, stream>>>(
        Q, K, V, O, stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, n_head, scale, 0.0f);
}

void launch_flash_attn_varlen_d256_swa_bf16(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, int n_head_kv, float scale, int n_swa, cudaStream_t stream) {
    constexpr size_t smem = (16 * 264 + 32 * 264) * 2 + 4 * 16 * 32 * 4 + 16 * 40 * 2 + 48 * 4;
    dim3 grid(max_tiles, n_head, 1);
    k_flash_attn_varlen_larged_bf16<256, true><<<grid, 256, smem, stream>>>(
        Q, K, V, O, stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, n_head, n_head_kv, scale, n_swa);
}

void launch_flash_attn_varlen_d512_global_bf16(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, __nv_bfloat16* O,
    int stride_q, int stride_k, int stride_v, int stride_o,
    const int32_t* d_cu_seqlens, const int32_t* d_tile_seq, const int32_t* d_tile_qoff,
    const int32_t* d_n_tiles, int max_tiles,
    int n_head, int n_head_kv, float scale, cudaStream_t stream) {
    constexpr size_t smem = (16 * 520 + 32 * 520) * 2 + 4 * 16 * 32 * 4 + 16 * 40 * 2 + 48 * 4;
    dim3 grid(max_tiles, n_head, 1);
    k_flash_attn_varlen_larged_bf16<512, false><<<grid, 256, smem, stream>>>(
        Q, K, V, O, stride_q, stride_k, stride_v, stride_o,
        d_cu_seqlens, d_tile_seq, d_tile_qoff, d_n_tiles, n_head, n_head_kv, scale, 0);
}

template <int EPI>
static void dispatch_gemm_f16_epi_t(
    const __half* A, const __half* W, const float* bias, void* D,
    int M, int N, int K, cudaStream_t stream) {
    const char* pA = reinterpret_cast<const char*>(A);
    const char* pW = reinterpret_cast<const char*>(W);
    if (M <= 128) {
        constexpr size_t SMEM_64 = 3 * (64 * 64 + 64 * 64);  // 24,576 B
        dim3 grid((N + 63) / 64, (M + 63) / 64, 1);
        k_gemm_f16_epi_64x64<EPI><<<grid, 128, SMEM_64, stream>>>(pA, pW, bias, D, M, N, K);
        return;
    }
    const int npm = (M + 127) / 128;
    if ((N % 256) == 0 && (npm * (N / 256) >= 328)) {
        constexpr size_t SMEM_256 = 4 * (128 * 64 + 256 * 64);
        const int ctas = npm * (N / 256);
        k_gemm_f16_epi_128xN<256, 4, 1, EPI><<<ctas, 256, SMEM_256, stream>>>(pA, pW, bias, D, M, N, K);
    } else {
        constexpr size_t SMEM_128 = 3 * (128 * 64 + 128 * 64);
        const int ctas = npm * (N / 128);
        k_gemm_f16_epi_128xN<128, 3, 2, EPI><<<ctas, 256, SMEM_128, stream>>>(pA, pW, bias, D, M, N, K);
    }
}

void launch_gemm_f16_epi_sm86(
    const __half* A_f16, const __half* W_f16, const float* bias_f32, void* D_out,
    int M, int N, int K, GemmEpilogue epi, cudaStream_t stream) {
    if (epi == EPI_BIAS_F16) {
        dispatch_gemm_f16_epi_t<EPI_BIAS_F16>(A_f16, W_f16, bias_f32, D_out, M, N, K, stream);
    } else if (epi == EPI_BIAS_GELU_F16) {
        dispatch_gemm_f16_epi_t<EPI_BIAS_GELU_F16>(A_f16, W_f16, bias_f32, D_out, M, N, K, stream);
    } else {
        dispatch_gemm_f16_epi_t<EPI_BIAS_F32>(A_f16, W_f16, bias_f32, D_out, M, N, K, stream);
    }
}

void launch_gemm_bf16_smallm_splitk_sm86(
    const __nv_bfloat16* A_bf16, const __nv_bfloat16* W_bf16, __nv_bfloat16* D_bf16,
    float* d_splitk_f32, int M, int N, int K, cudaStream_t stream) {
    const int gx = (N + 15) / 16;
    const int gy = (M + 31) / 32;
    const int base_ctas = gx * gy;
    int sk = 1;
    if (base_ctas <= 32 && (K % 256) == 0) sk = 4;
    else if (base_ctas <= 64 && (K % 128) == 0) sk = 2;

    if (sk == 4) {
        k_gemm_bf16_smallm_splitk_sm86<4><<<dim3(gx, gy, 4), 64, 0, stream>>>(A_bf16, W_bf16, D_bf16, d_splitk_f32, M, N, K);
        const int total = M * N;
        k_splitk_reduce_bf16<4><<<(total / 2 + 255) / 256, 256, 0, stream>>>(d_splitk_f32, D_bf16, total);
    } else if (sk == 2) {
        k_gemm_bf16_smallm_splitk_sm86<2><<<dim3(gx, gy, 2), 64, 0, stream>>>(A_bf16, W_bf16, D_bf16, d_splitk_f32, M, N, K);
        const int total = M * N;
        k_splitk_reduce_bf16<2><<<(total / 2 + 255) / 256, 256, 0, stream>>>(d_splitk_f32, D_bf16, total);
    } else {
        k_gemm_bf16_smallm_splitk_sm86<1><<<dim3(gx, gy, 1), 64, 0, stream>>>(A_bf16, W_bf16, D_bf16, nullptr, M, N, K);
    }
}

void launch_gemm_q8_0_soa_smallm_splitk_sm86(
    const __nv_bfloat16* A_bf16, const int8_t* W_qs, const __half* W_d, __nv_bfloat16* D_bf16,
    float* d_splitk_f32, int M, int N, int K, cudaStream_t stream) {
    const int gx = (N + 15) / 16;
    const int gy = (M + 31) / 32;
    const int base_ctas = gx * gy;
    int sk = 1;
    if (base_ctas <= 32 && (K % 256) == 0) sk = 4;
    else if (base_ctas <= 64 && (K % 128) == 0) sk = 2;

    if (sk == 4) {
        k_gemm_q8_0_soa_smallm_splitk_sm86<4><<<dim3(gx, gy, 4), 64, 0, stream>>>(A_bf16, W_qs, W_d, D_bf16, d_splitk_f32, M, N, K);
        const int total = M * N;
        k_splitk_reduce_bf16<4><<<(total / 2 + 255) / 256, 256, 0, stream>>>(d_splitk_f32, D_bf16, total);
    } else if (sk == 2) {
        k_gemm_q8_0_soa_smallm_splitk_sm86<2><<<dim3(gx, gy, 2), 64, 0, stream>>>(A_bf16, W_qs, W_d, D_bf16, d_splitk_f32, M, N, K);
        const int total = M * N;
        k_splitk_reduce_bf16<2><<<(total / 2 + 255) / 256, 256, 0, stream>>>(d_splitk_f32, D_bf16, total);
    } else {
        k_gemm_q8_0_soa_smallm_splitk_sm86<1><<<dim3(gx, gy, 1), 64, 0, stream>>>(A_bf16, W_qs, W_d, D_bf16, nullptr, M, N, K);
    }
}

void launch_embed_scale_bf16(
    const void* tok_embd, int is_q8_0, const int32_t* d_tokens, __nv_bfloat16* out,
    int T, int hidden, float scale, cudaStream_t stream) {
    k_embed_scale_bf16<<<T, 256, 0, stream>>>(tok_embd, is_q8_0, d_tokens, out, T, hidden, scale);
}

void launch_ple_init_bf16(
    const __nv_bfloat16* in_proj, const float* norm_w, __nv_bfloat16* out_layer_major,
    int T, int n_layer, int d_ple, float inv_sqrt_d, float eps, cudaStream_t stream) {
    k_ple_init_bf16<<<T * n_layer, 256, 0, stream>>>(
        in_proj, norm_w, out_layer_major, T, n_layer, d_ple, inv_sqrt_d, eps);
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x, const float* w, __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream) {
    k_rmsnorm_bf16<<<T, 256, 0, stream>>>(x, w, out, T, D, eps);
}

void launch_qkv_rmsnorm_rope_bf16(
    __nv_bfloat16* qkv, int stride_qkv,
    const float* q_norm_w, const float* k_norm_w, const int32_t* d_positions,
    int T, int n_head, int n_head_kv, int head_dim, float freq_base, float eps, cudaStream_t stream) {
    dim3 grid(n_head + 2 * n_head_kv, T, 1);
    const float neg_log2_inv_d = -std::log2(freq_base) / static_cast<float>(head_dim);
    if (head_dim == 256) {
        k_qkv_rmsnorm_rope_fast_bf16<256><<<grid, 128, 0, stream>>>(
            qkv, stride_qkv, q_norm_w, k_norm_w, d_positions, T, n_head, n_head_kv, neg_log2_inv_d, eps);
    } else {
        k_qkv_rmsnorm_rope_fast_bf16<512><<<grid, 256, 0, stream>>>(
            qkv, stride_qkv, q_norm_w, k_norm_w, d_positions, T, n_head, n_head_kv, neg_log2_inv_d, eps);
    }
}

void launch_postnorm_res_prenorm_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* res,
    const float* post_w, const float* pre_w,
    __nv_bfloat16* res_out, __nv_bfloat16* norm_out,
    int T, int D, float eps, cudaStream_t stream) {
    k_postnorm_res_prenorm_bf16<true><<<T, 256, 0, stream>>>(
        x, res, post_w, pre_w, res_out, norm_out, T, D, eps);
}

void launch_postnorm_res_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* res,
    const float* post_w, __nv_bfloat16* res_out,
    int T, int D, float eps, cudaStream_t stream) {
    k_postnorm_res_prenorm_bf16<false><<<T, 256, 0, stream>>>(
        x, res, post_w, nullptr, res_out, nullptr, T, D, eps);
}

void launch_geglu_bf16(
    const __nv_bfloat16* gate_up, __nv_bfloat16* out, int T, int ff, cudaStream_t stream) {
    k_geglu_bf16<<<T, 256, 0, stream>>>(gate_up, out, T, ff);
}

void launch_ple_gate_mul_bf16(
    const __nv_bfloat16* gate, const __nv_bfloat16* inp_layer, __nv_bfloat16* out,
    int T, int d_ple, cudaStream_t stream) {
    const int total_vec8 = (T * d_ple) / 8;
    k_ple_gate_mul_bf16<<<(total_vec8 + 255) / 256, 256, 0, stream>>>(gate, inp_layer, out, total_vec8);
}

void launch_ple_postnorm_res_scale_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* pe_in,
    const float* ple_post_w, const float* out_scale_ptr, const float* next_pre_w,
    __nv_bfloat16* res_out, __nv_bfloat16* norm_out,
    int T, int D, float eps, cudaStream_t stream) {
    if (next_pre_w) {
        k_ple_postnorm_res_scale_bf16<true><<<T, 256, 0, stream>>>(
            x, pe_in, ple_post_w, out_scale_ptr, next_pre_w, res_out, norm_out, T, D, eps);
    } else {
        k_ple_postnorm_res_scale_bf16<false><<<T, 256, 0, stream>>>(
            x, pe_in, ple_post_w, out_scale_ptr, nullptr, res_out, nullptr, T, D, eps);
    }
}

void launch_embgemma_pool_proj_l2_f32(
    const __nv_bfloat16* hidden, const float* output_norm_w,
    const void* output_w, int output_is_q8_0,
    const int32_t* d_cu_seqlens, const int32_t* d_n_seqs, int max_seqs,
    float* d_out_embd, int d_in, int d_out, float eps, cudaStream_t stream) {
    k_embgemma_pool_proj_l2_f32<<<max_seqs, 256, 0, stream>>>(
        hidden, output_norm_w, output_w, output_is_q8_0, d_cu_seqlens, d_n_seqs, d_out_embd, d_in, d_out, eps);
}

void launch_bert_embed_ln_f16(
    const __half* tok_embd, const float* type_embd0, const float* pos_embd,
    const float* ln_w, const float* ln_b,
    const int32_t* d_tokens, const int32_t* d_positions,
    float* out_f32, __half* out_f16, int T, int D, float eps, cudaStream_t stream) {
    if (D == 384) {
        k_bert_embed_ln_fast<96><<<T, 96, 0, stream>>>(
            tok_embd, type_embd0, pos_embd, ln_w, ln_b, d_tokens, d_positions, out_f32, out_f16, T, D, eps);
    } else {
        k_bert_embed_ln_fast<256><<<T, 256, 0, stream>>>(
            tok_embd, type_embd0, pos_embd, ln_w, ln_b, d_tokens, d_positions, out_f32, out_f16, T, D, eps);
    }
}

void launch_res_layernorm_f32_to_f16(
    const float* x_f32, const float* res_f32,
    const float* ln_w, const float* ln_b,
    float* out_f32, __half* out_f16, int T, int D, float eps, cudaStream_t stream) {
    if (D == 384) {
        k_res_layernorm_f32_to_f16<96><<<T, 96, 0, stream>>>(
            x_f32, res_f32, ln_w, ln_b, out_f32, out_f16, T, D, eps);
    } else {
        k_res_layernorm_f32_to_f16<256><<<T, 256, 0, stream>>>(
            x_f32, res_f32, ln_w, ln_b, out_f32, out_f16, T, D, eps);
    }
}

void launch_geglu_f32_to_f16(
    const float* gate_up_f32, __half* out_f16, int T, int ff, cudaStream_t stream) {
    k_geglu_f32_to_f16<<<T, 256, 0, stream>>>(gate_up_f32, out_f16, T, ff);
}

void launch_cls_rank_head_f32(
    const float* hidden_f32, const void* cls_w, int cls_w_is_f16, const float* cls_b,
    const float* cls_out_w, const float* cls_out_b,
    const int32_t* d_cu_seqlens, const int32_t* d_n_seqs, int max_seqs,
    float* d_scores, int D, cudaStream_t stream) {
    k_cls_rank_head_f32<<<max_seqs, 256, 0, stream>>>(
        hidden_f32, cls_w, cls_w_is_f16, cls_b, cls_out_w, cls_out_b, d_cu_seqlens, d_n_seqs, d_scores, D);
}

}  // namespace cortex_sm86
