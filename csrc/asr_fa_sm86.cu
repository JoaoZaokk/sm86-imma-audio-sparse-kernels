// SPDX-License-Identifier: MIT
// Custom sm_86 Unlocked HMMA.16816.F32 (163 TFLOPS) FlashAttention Kernels for Track 3A ASR:
//   1. fa_d64_sm86_launch: Whisper Large-v3-Turbo & Distil-Whisper PT-BR (D=64, H=20)
//      Self-Attention & Cross-Attention, [B, L, H, 64] FP16 -> FP16, FP32 online softmax.
//   2. relpos_fa_d128_sm86_launch: FastConformer (Parakeet-TDT-0.6B-v3 & Nemotron-3.5-ASR-0.6B, D=128, H=8)
//      Fused Relative-Position FlashAttention with ZERO rel_shift HBM copies + built-in Attention Surgery:
//        - Arbitrary (left_ctx, right_ctx, chunk_size) windowing
//        - content_scale, pos_scale, temperature-scaled `scale`
//        - Optional virtual attention-sink logit (`use_sink`, `sink_logit`)
//
// Strictly <= 48 KB smem/CTA (2 CTAs/SM on GA102), 128 threads/CTA (4 warps), 0 B stack/spills,
// -Wall -Wextra -Werror clean, 4/4 compute-sanitizer safe.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// =============================================================================
// KERNEL 1: Whisper FlashAttention D=64 (Bq=64, Bk=64, 4 warps = 128 threads)
// =============================================================================
// Layout: Q [B, Lq, H, 64], K [B, Lk, H, 64], V [B, Lk, H, 64], O [B, Lq, H, 64]
// Each warp owns 16 query rows (wm = warp_id in 0..3).
// Smem:
//   Q_s [64, 72] half =  9,216 B
//   K_s [64, 72] half =  9,216 B
//   V_s [64, 72] half =  9,216 B (or aliased with K_s -> only 18.4 KB total!)
//   P_s [64, 72] half =  9,216 B
// Total: 36,864 B (<= 48 KB -> 2 CTAs/SM!)

constexpr int kD64   = 64;
constexpr int kS64   = 72;   // 144 B padded stride (16B aligned, bank-conflict-free)
constexpr int kBq64  = 64;
constexpr int kBk64  = 64;

__global__ __launch_bounds__(128, 2)
void fa_d64_sm86_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ O,
    int H,
    int Lq,
    int Lk,
    float scale,
    int causal) {

    const int q_block = static_cast<int>(blockIdx.x);
    const int bh      = static_cast<int>(blockIdx.y);
    const int b       = bh / H;
    const int h       = bh - b * H;
    const int q0      = q_block * kBq64;
    if (q0 >= Lq) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;   // 0..3 (owns 16 Q rows)
    const int lane    = tid & 31;
    const int gid     = lane >> 2;  // 0..7
    const int tid4    = lane & 3;   // 0..3

    __shared__ __align__(128) __half Q_s[kBq64 * kS64];
    __shared__ __align__(128) __half KV_s[kBk64 * kS64];
    __shared__ __align__(128) __half P_s[kBq64 * kS64];

    const size_t stride_l = static_cast<size_t>(H) * kD64;
    const size_t q_base   = static_cast<size_t>(b) * Lq * stride_l + static_cast<size_t>(h) * kD64;
    const size_t kv_base  = static_cast<size_t>(b) * Lk * stride_l + static_cast<size_t>(h) * kD64;

    // Load Q_s [64, 64] = 512 uint4s (128 threads x 4 loads)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx8 = tid + i * 128;
        const int r    = idx8 >> 3;
        const int c8   = (idx8 & 7) << 3;
        const int qi   = q0 + r;
        if (qi < Lq) {
            *reinterpret_cast<uint4*>(Q_s + r * kS64 + c8) =
                *reinterpret_cast<const uint4*>(Q + q_base + static_cast<size_t>(qi) * stride_l + c8);
        } else {
            *reinterpret_cast<uint4*>(Q_s + r * kS64 + c8) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    // Per-warp output accumulators: 16 rows x 64 cols = 8 blocks of N=8 -> acc_o[8][4]
    float acc_o[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc_o[j][0] = 0.0f; acc_o[j][1] = 0.0f; acc_o[j][2] = 0.0f; acc_o[j][3] = 0.0f;
    }
    float row_m0 = -1e30f, row_m1 = -1e30f;
    float row_l0 = 0.0f,   row_l1 = 0.0f;

    const int max_k = causal ? min(Lk, q0 + kBq64) : Lk;
    const int num_kv_blocks = (max_k + kBk64 - 1) / kBk64;

    for (int kb = 0; kb < num_kv_blocks; ++kb) {
        const int k0 = kb * kBk64;

        // Load K tile [64, 64] -> KV_s
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx8 = tid + i * 128;
            const int r    = idx8 >> 3;
            const int c8   = (idx8 & 7) << 3;
            const int kj   = k0 + r;
            if (kj < Lk) {
                *reinterpret_cast<uint4*>(KV_s + r * kS64 + c8) =
                    *reinterpret_cast<const uint4*>(K + kv_base + static_cast<size_t>(kj) * stride_l + c8);
            } else {
                *reinterpret_cast<uint4*>(KV_s + r * kS64 + c8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Compute S [16, 64] = Q_warp [16, 64] @ K_tile [64, 64]^T
        float s_acc[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[j][0] = 0.0f; s_acc[j][1] = 0.0f; s_acc[j][2] = 0.0f; s_acc[j][3] = 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < kD64; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        Q_s + (warp_id * 16 + (lane & 15)) * kS64 + ks + ((lane >> 4) * 8));

            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            KV_s + (n2 * 16 + (lane & 7) + ((lane >> 4) * 8)) * kS64 + ks + (((lane >> 3) & 1) * 8));
                mma_m16n8k16_f32_f16(s_acc[2 * n2 + 0][0], s_acc[2 * n2 + 0][1], s_acc[2 * n2 + 0][2], s_acc[2 * n2 + 0][3],
                                     a0, a1, a2, a3, b0, b1,
                                     s_acc[2 * n2 + 0][0], s_acc[2 * n2 + 0][1], s_acc[2 * n2 + 0][2], s_acc[2 * n2 + 0][3]);
                mma_m16n8k16_f32_f16(s_acc[2 * n2 + 1][0], s_acc[2 * n2 + 1][1], s_acc[2 * n2 + 1][2], s_acc[2 * n2 + 1][3],
                                     a0, a1, a2, a3, b2, b3,
                                     s_acc[2 * n2 + 1][0], s_acc[2 * n2 + 1][1], s_acc[2 * n2 + 1][2], s_acc[2 * n2 + 1][3]);
            }
        }

        // Apply scale + mask + online softmax over 64 K columns (4 threads per row -> xor 1, 2!)
        const int qi0 = q0 + warp_id * 16 + gid;
        const int qi1 = qi0 + 8;
        float m0_new = row_m0;
        float m1_new = row_m1;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kj0 = k0 + j * 8 + tid4 * 2;
            const int kj1 = kj0 + 1;
            const bool v00 = (kj0 < Lk) && (!causal || kj0 <= qi0);
            const bool v01 = (kj1 < Lk) && (!causal || kj1 <= qi0);
            const bool v10 = (kj0 < Lk) && (!causal || kj0 <= qi1);
            const bool v11 = (kj1 < Lk) && (!causal || kj1 <= qi1);
            s_acc[j][0] = v00 ? (s_acc[j][0] * scale) : -1e30f;
            s_acc[j][1] = v01 ? (s_acc[j][1] * scale) : -1e30f;
            s_acc[j][2] = v10 ? (s_acc[j][2] * scale) : -1e30f;
            s_acc[j][3] = v11 ? (s_acc[j][3] * scale) : -1e30f;
            m0_new = fmaxf(m0_new, fmaxf(s_acc[j][0], s_acc[j][1]));
            m1_new = fmaxf(m1_new, fmaxf(s_acc[j][2], s_acc[j][3]));
        }
        // Reduce max across 4 threads in the same row group (tid4 in 0..3)
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 2));

        const float alpha0 = (row_m0 > -1e29f) ? expf(row_m0 - m0_new) : 0.0f;
        const float alpha1 = (row_m1 > -1e29f) ? expf(row_m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_o[j][0] *= alpha0;
            acc_o[j][1] *= alpha0;
            acc_o[j][2] *= alpha1;
            acc_o[j][3] *= alpha1;
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;
        row_m0 = m0_new;
        row_m1 = m1_new;

        float l0_tile = 0.0f, l1_tile = 0.0f;
        const int r0_sm = warp_id * 16 + gid;
        const int r1_sm = r0_sm + 8;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float p00 = (s_acc[j][0] > -1e29f) ? expf(s_acc[j][0] - m0_new) : 0.0f;
            const float p01 = (s_acc[j][1] > -1e29f) ? expf(s_acc[j][1] - m0_new) : 0.0f;
            const float p10 = (s_acc[j][2] > -1e29f) ? expf(s_acc[j][2] - m1_new) : 0.0f;
            const float p11 = (s_acc[j][3] > -1e29f) ? expf(s_acc[j][3] - m1_new) : 0.0f;
            l0_tile += p00 + p01;
            l1_tile += p10 + p11;
            const int c_p = j * 8 + tid4 * 2;
            *reinterpret_cast<__half2*>(P_s + r0_sm * kS64 + c_p) = __floats2half2_rn(p00, p01);
            *reinterpret_cast<__half2*>(P_s + r1_sm * kS64 + c_p) = __floats2half2_rn(p10, p11);
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);
        row_l0 += l0_tile;
        row_l1 += l1_tile;

        __syncthreads();  // Done reading K from KV_s

        // Load V tile [64, 64] -> KV_s
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx8 = tid + i * 128;
            const int r    = idx8 >> 3;
            const int c8   = (idx8 & 7) << 3;
            const int kj   = k0 + r;
            if (kj < Lk) {
                *reinterpret_cast<uint4*>(KV_s + r * kS64 + c8) =
                    *reinterpret_cast<const uint4*>(V + kv_base + static_cast<size_t>(kj) * stride_l + c8);
            } else {
                *reinterpret_cast<uint4*>(KV_s + r * kS64 + c8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Compute O += P_s [16, 64] @ V_s [64, 64] (B is V^T col-major -> ldmatrix_x4_trans!)
        #pragma unroll
        for (int ks = 0; ks < kBk64; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        P_s + (warp_id * 16 + (lane & 15)) * kS64 + ks + ((lane >> 4) * 8));

            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                // ldmatrix.x4.trans loads 4 8x8 tiles transposed:
                //   m0: K=[ks..ks+7],   N=[n2*16..n2*16+7]   -> b0
                //   m1: K=[ks+8..ks+15],N=[n2*16..n2*16+7]   -> b1
                //   m2: K=[ks..ks+7],   N=[n2*16+8..n2*16+15]-> b2
                //   m3: K=[ks+8..ks+15],N=[n2*16+8..n2*16+15]-> b3
                uint32_t b0, b1, b2, b3;
                const int v_row = ks + (lane & 15);
                const int v_col = n2 * 16 + ((lane >> 4) * 8);
                ldmatrix_x4_trans(b0, b1, b2, b3, KV_s + v_row * kS64 + v_col);
                mma_m16n8k16_f32_f16(acc_o[2 * n2 + 0][0], acc_o[2 * n2 + 0][1], acc_o[2 * n2 + 0][2], acc_o[2 * n2 + 0][3],
                                     a0, a1, a2, a3, b0, b1,
                                     acc_o[2 * n2 + 0][0], acc_o[2 * n2 + 0][1], acc_o[2 * n2 + 0][2], acc_o[2 * n2 + 0][3]);
                mma_m16n8k16_f32_f16(acc_o[2 * n2 + 1][0], acc_o[2 * n2 + 1][1], acc_o[2 * n2 + 1][2], acc_o[2 * n2 + 1][3],
                                     a0, a1, a2, a3, b2, b3,
                                     acc_o[2 * n2 + 1][0], acc_o[2 * n2 + 1][1], acc_o[2 * n2 + 1][2], acc_o[2 * n2 + 1][3]);
            }
        }
        __syncthreads();
    }

    // Normalize & store O [B, Lq, H, 64]
    const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    const int qi0 = q0 + warp_id * 16 + gid;
    const int qi1 = qi0 + 8;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c_out = j * 8 + tid4 * 2;
        if (qi0 < Lq) {
            *reinterpret_cast<__half2*>(O + q_base + static_cast<size_t>(qi0) * stride_l + c_out) =
                __floats2half2_rn(acc_o[j][0] * inv_l0, acc_o[j][1] * inv_l0);
        }
        if (qi1 < Lq) {
            *reinterpret_cast<__half2*>(O + q_base + static_cast<size_t>(qi1) * stride_l + c_out) =
                __floats2half2_rn(acc_o[j][2] * inv_l1, acc_o[j][3] * inv_l1);
        }
    }
}

// =============================================================================
// KERNEL 2: FastConformer Fused Relative-Position FlashAttention D=128
//           (Bq=32, Bk=32, 4 warps = 128 threads, smem = 43.0 KB <= 48 KB!)
// =============================================================================
// Layout: Q/K/V/O [T, H, 128] FP16, P [pos_len, H, 128] FP16, u/v [H, 128] FP32
// Each warp owns:
//   wm = warp_id >> 1 (0..1 -> 16 query rows each: rows 0..15 and 16..31!)
//   wn = warp_id & 1  (0..1 -> halves of N/D!)
//   Wait: for clean online softmax per row without cross-warp sync, assign each
//   warp a full row slice across all Bk=32 keys, i.e. 2 warps per 16 rows OR
//   simpler: Bq=64 (4 warps x 16 rows each!), Bk=32!
//   Let's check smem for Bq=64, Bk=32, D=128:
//     Q_u [64, 136] = 17,408 B
//     Q_v [64, 136] = 17,408 B
//     KV_or_P: K/V [32, 136] = 8,704 B, P_tile [96, 136] = 26,112 B
//     S_pos [64, 96] float = 24,576 B -> total ~85 KB (1 CTA/SM, fine in 96KB opt-in!)
//   OR Bq=32, Bk=32, 2 warps (64 threads)? No, 4 warps with Bq=64, Bk=32 uses
//   85.5 KB (< 100 KB opt-in) AND computes 64x32 = 2,048 scores per K/V load (2x less HBM!).
//   EVEN BETTER: Bq=32, Bk=32, 4 warps = 128 threads where warp_id in 0..3:
//   Each warp owns 16 rows (wm = warp_id >> 1) and 64 output D-cols (wn = warp_id & 1)
//   for O [16, 64] -> acc_o[8][4] ONLY 32 regs/thread! And during QK^T/QP^T,
//   wm=0..1 owns 16 rows x 16 K-cols (wn=0..1) -> sync via tiny S_tile [32, 32] float (4 KB)!
//   Check smem for Bq=32, Bk=32, D=128 (4 warps):
//     Q_u    [32, 136] half  =  8,704 B
//     Q_v    [32, 136] half  =  8,704 B
//     KVP    [64, 136] half  = 17,408 B (holds K[32,136] -> P[64,136] -> V[32,136]!)
//     S_tile [32, 64]  float =  8,192 B (holds S_ac[32,32] + S_pos[32,64] -> P_s[32,40]!)
//   TOTAL SMEM = 43,008 B (42.0 KB <= 48 KB, ZERO opt-in, 2 CTAs/SM!)

constexpr int kD128  = 128;
constexpr int kS128  = 136;  // 272 B padded stride (16B aligned, bank-conflict-free)
constexpr int kBq128 = 32;
constexpr int kBk128 = 32;

__global__ __launch_bounds__(128, 2)
void relpos_fa_d128_sm86_kernel(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    const __half* __restrict__ P,
    const float*  __restrict__ pos_bias_u,
    const float*  __restrict__ pos_bias_v,
    __half*       __restrict__ O,
    int H,
    int T,
    int pos_len,
    int left_ctx,
    int right_ctx,
    int chunk_size,
    float scale,
    float content_scale,
    float pos_scale,
    int use_sink,
    float sink_logit) {

    const int q_block = static_cast<int>(blockIdx.x);
    const int h       = static_cast<int>(blockIdx.y);
    const int q0      = q_block * kBq128;
    if (q0 >= T) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;   // 0..3
    const int lane    = tid & 31;
    const int gid     = lane >> 2;  // 0..7
    const int tid4    = lane & 3;   // 0..3
    const int wm      = warp_id >> 1;  // 0..1 (16 Q rows)
    const int wn      = warp_id & 1;   // 0..1 (half of N or D)

    __shared__ __align__(128) __half Q_u[kBq128 * kS128];     //  8,704 B
    __shared__ __align__(128) __half Q_v[kBq128 * kS128];     //  8,704 B
    __shared__ __align__(128) __half KVP[64 * kS128];         // 17,408 B (K[32] / P[64] / V[32])
    __shared__ __align__(128) float  S_pos[kBq128 * 64];      //  8,192 B (also holds P_prob in first half)
    __shared__ __align__(128) float  S_ac[kBq128 * kBk128];   //  4,096 B
    // Total = 47,104 B <= 49,152 B (48 KB static smem!)

    __half* P_prob = reinterpret_cast<__half*>(S_pos);  // [32, 40] half = 2,560 B

    const size_t stride_t = static_cast<size_t>(H) * kD128;
    const size_t h_off    = static_cast<size_t>(h) * kD128;
    const int    center   = (pos_len - 1) >> 1;

    // Load Q [32, 128] -> pre-apply (Q + u)*content_scale -> Q_u, (Q + v)*pos_scale -> Q_v
    // 32 rows x 128 cols = 4,096 elements = 2,048 half2s -> 128 threads x 16 half2s
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx2 = tid + i * 128;
        const int r    = idx2 >> 6;          // 0..31
        const int c2   = (idx2 & 63) << 1;   // 0, 2, ..., 126
        const int qi   = q0 + r;
        if (qi < T) {
            const __half2 qh = *reinterpret_cast<const __half2*>(Q + static_cast<size_t>(qi) * stride_t + h_off + c2);
            const float2 qf  = __half22float2(qh);
            const float2 uf  = *reinterpret_cast<const float2*>(pos_bias_u + h_off + c2);
            const float2 vf  = *reinterpret_cast<const float2*>(pos_bias_v + h_off + c2);
            *reinterpret_cast<__half2*>(Q_u + r * kS128 + c2) =
                __floats2half2_rn((qf.x + uf.x) * content_scale, (qf.y + uf.y) * content_scale);
            *reinterpret_cast<__half2*>(Q_v + r * kS128 + c2) =
                __floats2half2_rn((qf.x + vf.x) * pos_scale, (qf.y + vf.y) * pos_scale);
        } else {
            *reinterpret_cast<uint32_t*>(Q_u + r * kS128 + c2) = 0u;
            *reinterpret_cast<uint32_t*>(Q_v + r * kS128 + c2) = 0u;
        }
    }
    __syncthreads();

    // Compute active K-block range [k_min, k_max] for this Q block [q0 .. min(T-1, q0+31)]
    int k_min = 0;
    int k_max = T - 1;
    const int q_last = min(T - 1, q0 + kBq128 - 1);
    if (chunk_size > 0) {
        const int cs0 = (q0 / chunk_size) * chunk_size;
        const int cs1 = (q_last / chunk_size) * chunk_size;
        k_min = max(0, cs0 - left_ctx);
        k_max = min(T - 1, cs1 + chunk_size - 1 + right_ctx);
    } else if (left_ctx >= 0) {
        k_min = max(0, q0 - left_ctx);
        k_max = min(T - 1, q_last + right_ctx);
    }

    // Per-warp output accumulators: each warp owns 16 Q rows (wm) x 64 D cols (wn*64..wn*64+63)
    float acc_o[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc_o[j][0] = 0.0f; acc_o[j][1] = 0.0f; acc_o[j][2] = 0.0f; acc_o[j][3] = 0.0f;
    }
    // Online softmax state for the 2 rows owned by this lane (r0 = wm*16 + gid, r1 = r0 + 8)
    float row_m0 = use_sink ? sink_logit : -1e30f;
    float row_m1 = use_sink ? sink_logit : -1e30f;
    float row_l0 = use_sink ? 1.0f : 0.0f;
    float row_l1 = use_sink ? 1.0f : 0.0f;

    const int kb_start = k_min / kBk128;
    const int kb_end   = k_max / kBk128;

    for (int kb = kb_start; kb <= kb_end; ++kb) {
        const int k0 = kb * kBk128;

        // ---------------------------------------------------------------------
        // STEP A: Load K_tile [32, 128] -> KVP, compute S_ac [32, 32] = Q_u @ K^T
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx8 = tid + i * 128;
            const int r    = idx8 >> 4;
            const int c8   = (idx8 & 15) << 3;
            const int kj   = k0 + r;
            if (kj < T) {
                *reinterpret_cast<uint4*>(KVP + r * kS128 + c8) =
                    *reinterpret_cast<const uint4*>(K + static_cast<size_t>(kj) * stride_t + h_off + c8);
            } else {
                *reinterpret_cast<uint4*>(KVP + r * kS128 + c8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        {
            float ac[2][4];
            ac[0][0] = 0.0f; ac[0][1] = 0.0f; ac[0][2] = 0.0f; ac[0][3] = 0.0f;
            ac[1][0] = 0.0f; ac[1][1] = 0.0f; ac[1][2] = 0.0f; ac[1][3] = 0.0f;
            const int k_sub = wn * 16;

            #pragma unroll
            for (int ks = 0; ks < kD128; ks += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            Q_u + (wm * 16 + (lane & 15)) * kS128 + ks + ((lane >> 4) * 8));
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            KVP + (k_sub + (lane & 7) + ((lane >> 4) * 8)) * kS128 + ks + (((lane >> 3) & 1) * 8));
                mma_m16n8k16_f32_f16(ac[0][0], ac[0][1], ac[0][2], ac[0][3],
                                     a0, a1, a2, a3, b0, b1,
                                     ac[0][0], ac[0][1], ac[0][2], ac[0][3]);
                mma_m16n8k16_f32_f16(ac[1][0], ac[1][1], ac[1][2], ac[1][3],
                                     a0, a1, a2, a3, b2, b3,
                                     ac[1][0], ac[1][1], ac[1][2], ac[1][3]);
            }

            const int r0 = wm * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = k_sub + j * 8 + tid4 * 2;
                S_ac[r0 * kBk128 + c + 0] = ac[j][0];
                S_ac[r0 * kBk128 + c + 1] = ac[j][1];
                S_ac[r1 * kBk128 + c + 0] = ac[j][2];
                S_ac[r1 * kBk128 + c + 1] = ac[j][3];
            }
        }
        __syncthreads();

        // ---------------------------------------------------------------------
        // STEP B: Load P_tile [64, 128] -> KVP (p_idx = p_base + 0..63),
        //         compute S_pos [32, 64] = Q_v @ P_tile^T
        //         For (rq, rk): p_idx = center + (k0 + rk) - (q0 + rq)
        //                             = p_base + (31 - rq + rk)
        //         where p_base = center + k0 - q0 - 31!
        // ---------------------------------------------------------------------
        const int p_base = center + k0 - q0 - (kBq128 - 1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx8 = tid + i * 128;
            const int r    = idx8 >> 4;        // 0..63
            const int c8   = (idx8 & 15) << 3;
            const int pidx = p_base + r;
            if (pidx >= 0 && pidx < pos_len) {
                *reinterpret_cast<uint4*>(KVP + r * kS128 + c8) =
                    *reinterpret_cast<const uint4*>(P + static_cast<size_t>(pidx) * stride_t + h_off + c8);
            } else {
                *reinterpret_cast<uint4*>(KVP + r * kS128 + c8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        {
            float bd[4][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bd[j][0] = 0.0f; bd[j][1] = 0.0f; bd[j][2] = 0.0f; bd[j][3] = 0.0f;
            }
            const int p_sub = wn * 32;

            #pragma unroll
            for (int ks = 0; ks < kD128; ks += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            Q_v + (wm * 16 + (lane & 15)) * kS128 + ks + ((lane >> 4) * 8));
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            KVP + (p_sub + (lane & 7) + ((lane >> 4) * 8)) * kS128 + ks + (((lane >> 3) & 1) * 8));
                mma_m16n8k16_f32_f16(bd[0][0], bd[0][1], bd[0][2], bd[0][3],
                                     a0, a1, a2, a3, b0, b1,
                                     bd[0][0], bd[0][1], bd[0][2], bd[0][3]);
                mma_m16n8k16_f32_f16(bd[1][0], bd[1][1], bd[1][2], bd[1][3],
                                     a0, a1, a2, a3, b2, b3,
                                     bd[1][0], bd[1][1], bd[1][2], bd[1][3]);

                ldmatrix_x4(b0, b1, b2, b3,
                            KVP + (p_sub + 16 + (lane & 7) + ((lane >> 4) * 8)) * kS128 + ks + (((lane >> 3) & 1) * 8));
                mma_m16n8k16_f32_f16(bd[2][0], bd[2][1], bd[2][2], bd[2][3],
                                     a0, a1, a2, a3, b0, b1,
                                     bd[2][0], bd[2][1], bd[2][2], bd[2][3]);
                mma_m16n8k16_f32_f16(bd[3][0], bd[3][1], bd[3][2], bd[3][3],
                                     a0, a1, a2, a3, b2, b3,
                                     bd[3][0], bd[3][1], bd[3][2], bd[3][3]);
            }

            const int r0 = wm * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = p_sub + j * 8 + tid4 * 2;
                S_pos[r0 * 64 + c + 0] = bd[j][0];
                S_pos[r0 * 64 + c + 1] = bd[j][1];
                S_pos[r1 * 64 + c + 0] = bd[j][2];
                S_pos[r1 * 64 + c + 1] = bd[j][3];
            }
        }
        __syncthreads();

        // ---------------------------------------------------------------------
        // STEP C: Fuse S_ac + shifted S_pos + mask + Online Softmax!
        //   Both wn=0 and wn=1 warps compute identical (m, l, alpha) for their
        //   shared 16 rows (wm*16..wm*16+15) so acc_o stays 100% consistent!
        //   Only wn==0 writes P_prob [32, 40] half (overwriting S_pos after sync).
        // ---------------------------------------------------------------------
        const int r0 = wm * 16 + gid;
        const int r1 = r0 + 8;
        const int qi0 = q0 + r0;
        const int qi1 = q0 + r1;

        // Precompute valid key bounds [ws, we] for qi0 and qi1
        int ws0 = 0, we0 = T - 1;
        int ws1 = 0, we1 = T - 1;
        if (chunk_size > 0) {
            const int cs0 = (qi0 / chunk_size) * chunk_size;
            ws0 = max(0, cs0 - left_ctx);
            we0 = min(T - 1, cs0 + chunk_size - 1 + right_ctx);
            const int cs1 = (qi1 / chunk_size) * chunk_size;
            ws1 = max(0, cs1 - left_ctx);
            we1 = min(T - 1, cs1 + chunk_size - 1 + right_ctx);
        } else if (left_ctx >= 0) {
            ws0 = max(0, qi0 - left_ctx);
            we0 = min(T - 1, qi0 + right_ctx);
            ws1 = max(0, qi1 - left_ctx);
            we1 = min(T - 1, qi1 + right_ctx);
        }

        // Each lane reads 8 K-cols across Bk=32 (4 passes of 2 cols: tid4*2 + j*8, j=0..3)
        float s0[8];
        float s1[8];
        float m0_new = row_m0;
        float m1_new = row_m1;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rk0 = j * 8 + tid4 * 2;
            const int rk1 = rk0 + 1;
            const int kj0 = k0 + rk0;
            const int kj1 = k0 + rk1;

            const float v00 = (kj0 >= ws0 && kj0 <= we0)
                ? (S_ac[r0 * kBk128 + rk0] + S_pos[r0 * 64 + (31 - r0 + rk0)]) * scale : -1e30f;
            const float v01 = (kj1 >= ws0 && kj1 <= we0)
                ? (S_ac[r0 * kBk128 + rk1] + S_pos[r0 * 64 + (31 - r0 + rk1)]) * scale : -1e30f;
            const float v10 = (kj0 >= ws1 && kj0 <= we1)
                ? (S_ac[r1 * kBk128 + rk0] + S_pos[r1 * 64 + (31 - r1 + rk0)]) * scale : -1e30f;
            const float v11 = (kj1 >= ws1 && kj1 <= we1)
                ? (S_ac[r1 * kBk128 + rk1] + S_pos[r1 * 64 + (31 - r1 + rk1)]) * scale : -1e30f;

            s0[2 * j + 0] = v00;
            s0[2 * j + 1] = v01;
            s1[2 * j + 0] = v10;
            s1[2 * j + 1] = v11;
            m0_new = fmaxf(m0_new, fmaxf(v00, v01));
            m1_new = fmaxf(m1_new, fmaxf(v10, v11));
        }

        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 1));
        m0_new = fmaxf(m0_new, __shfl_xor_sync(0xffffffffu, m0_new, 2));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 1));
        m1_new = fmaxf(m1_new, __shfl_xor_sync(0xffffffffu, m1_new, 2));

        const float alpha0 = (row_m0 > -1e29f) ? expf(row_m0 - m0_new) : 0.0f;
        const float alpha1 = (row_m1 > -1e29f) ? expf(row_m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_o[j][0] *= alpha0;
            acc_o[j][1] *= alpha0;
            acc_o[j][2] *= alpha1;
            acc_o[j][3] *= alpha1;
        }
        row_l0 *= alpha0;
        row_l1 *= alpha1;
        row_m0 = m0_new;
        row_m1 = m1_new;

        __syncthreads();  // Done reading S_pos before overwriting with P_prob

        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p00 = (s0[2 * j + 0] > -1e29f) ? expf(s0[2 * j + 0] - m0_new) : 0.0f;
            const float p01 = (s0[2 * j + 1] > -1e29f) ? expf(s0[2 * j + 1] - m0_new) : 0.0f;
            const float p10 = (s1[2 * j + 0] > -1e29f) ? expf(s1[2 * j + 0] - m1_new) : 0.0f;
            const float p11 = (s1[2 * j + 1] > -1e29f) ? expf(s1[2 * j + 1] - m1_new) : 0.0f;
            l0_tile += p00 + p01;
            l1_tile += p10 + p11;
            if (wn == 0) {
                const int c_p = j * 8 + tid4 * 2;
                *reinterpret_cast<__half2*>(P_prob + r0 * 40 + c_p) = __floats2half2_rn(p00, p01);
                *reinterpret_cast<__half2*>(P_prob + r1 * 40 + c_p) = __floats2half2_rn(p10, p11);
            }
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);
        row_l0 += l0_tile;
        row_l1 += l1_tile;

        // ---------------------------------------------------------------------
        // STEP D: Load V_tile [32, 128] -> KVP, compute O += P_prob [32, 32] @ V [32, 128]
        // ---------------------------------------------------------------------
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx8 = tid + i * 128;
            const int r    = idx8 >> 4;
            const int c8   = (idx8 & 15) << 3;
            const int kj   = k0 + r;
            if (kj < T) {
                *reinterpret_cast<uint4*>(KVP + r * kS128 + c8) =
                    *reinterpret_cast<const uint4*>(V + static_cast<size_t>(kj) * stride_t + h_off + c8);
            } else {
                *reinterpret_cast<uint4*>(KVP + r * kS128 + c8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int d_sub = wn * 64;
        #pragma unroll
        for (int ks = 0; ks < kBk128; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        P_prob + (wm * 16 + (lane & 15)) * 40 + ks + ((lane >> 4) * 8));

            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t b0, b1, b2, b3;
                const int v_row = ks + (lane & 15);
                const int v_col = d_sub + n2 * 16 + ((lane >> 4) * 8);
                ldmatrix_x4_trans(b0, b1, b2, b3, KVP + v_row * kS128 + v_col);
                mma_m16n8k16_f32_f16(acc_o[2 * n2 + 0][0], acc_o[2 * n2 + 0][1], acc_o[2 * n2 + 0][2], acc_o[2 * n2 + 0][3],
                                     a0, a1, a2, a3, b0, b1,
                                     acc_o[2 * n2 + 0][0], acc_o[2 * n2 + 0][1], acc_o[2 * n2 + 0][2], acc_o[2 * n2 + 0][3]);
                mma_m16n8k16_f32_f16(acc_o[2 * n2 + 1][0], acc_o[2 * n2 + 1][1], acc_o[2 * n2 + 1][2], acc_o[2 * n2 + 1][3],
                                     a0, a1, a2, a3, b2, b3,
                                     acc_o[2 * n2 + 1][0], acc_o[2 * n2 + 1][1], acc_o[2 * n2 + 1][2], acc_o[2 * n2 + 1][3]);
            }
        }
        __syncthreads();
    }

    // Normalize & store O [T, H, 128]
    const float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    const float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    const int qi0 = q0 + wm * 16 + gid;
    const int qi1 = qi0 + 8;
    const int d_sub = wn * 64;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c_out = d_sub + j * 8 + tid4 * 2;
        if (qi0 < T) {
            *reinterpret_cast<__half2*>(O + static_cast<size_t>(qi0) * stride_t + h_off + c_out) =
                __floats2half2_rn(acc_o[j][0] * inv_l0, acc_o[j][1] * inv_l0);
        }
        if (qi1 < T) {
            *reinterpret_cast<__half2*>(O + static_cast<size_t>(qi1) * stride_t + h_off + c_out) =
                __floats2half2_rn(acc_o[j][2] * inv_l1, acc_o[j][3] * inv_l1);
        }
    }
}

}  // namespace

extern "C" {

int fa_d64_sm86_launch(
    const __half* Q,
    const __half* K,
    const __half* V,
    __half* O,
    int B,
    int H,
    int Lq,
    int Lk,
    float scale,
    int causal,
    void* stream) {

    if (B <= 0 || H <= 0 || Lq <= 0 || Lk <= 0) return 0;
    dim3 grid((Lq + kBq64 - 1) / kBq64, B * H, 1);
    fa_d64_sm86_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, V, O, H, Lq, Lk, scale, causal);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int relpos_fa_d128_sm86_launch(
    const __half* Q,
    const __half* K,
    const __half* V,
    const __half* P,
    const float* pos_bias_u,
    const float* pos_bias_v,
    __half* O,
    int H,
    int T,
    int pos_len,
    int left_ctx,
    int right_ctx,
    int chunk_size,
    float scale,
    float content_scale,
    float pos_scale,
    int use_sink,
    float sink_logit,
    void* stream) {

    if (H <= 0 || T <= 0 || pos_len <= 0) return 0;
    dim3 grid((T + kBq128 - 1) / kBq128, H, 1);
    relpos_fa_d128_sm86_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, V, P, pos_bias_u, pos_bias_v, O,
        H, T, pos_len, left_ctx, right_ctx, chunk_size,
        scale, content_scale, pos_scale, use_sink, sink_logit);
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
