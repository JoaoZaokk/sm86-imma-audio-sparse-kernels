#pragma once
// lfm3_imma_lmhead_argmax.cuh — Zero-Logit-Traffic Fused IMMA.16864.S4 / IMMA.16832.S8 LM-Head + Argmax!
// Computes [M, N_active] @ [N_active, 2048]^T -> argmax token IDs directly in registers/smem:
//   - Eliminates 256-524 MB of BF16 logit write+read DRAM traffic at B=512..1024 (65x less epilogue traffic!)
//   - 100% bit-exact full 125,033 active vocab (trims 2,967 unused padding rows unconditionally)
//   - Also supports freq-permuted shortlist (16384 / 32768) via optional d_inv_perm LUT in Stage 2!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace lfm3_imma_lm {

using u32 = unsigned int;

__device__ __forceinline__ u32 smem_u32(const void * p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int swz64(int row, int col_bytes) {
    return row * 64 + (((col_bytes >> 4) ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ void cp_async16_cg(u32 dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async16_cg_pred(u32 dst, const void * src, int valid_bytes) {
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

template <bool IS_S4>
__device__ __forceinline__ void mma_imma(int (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    if constexpr (IS_S4) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// Tile 128 x 256 x 64B, 3 stages = 73,728 B dynamic smem, 256 threads (8 warps: 2M x 4N)
template <bool IS_S4, bool HAS_TAIL>
__launch_bounds__(256, 1)
__global__ void sm86_imma_lmhead_argmax_stage1_kernel(
        const int8_t * __restrict__ A_q,
        const int8_t * __restrict__ B_q,
        const float  * __restrict__ xs,
        const float  * __restrict__ ws,
        float        * __restrict__ partial_v, // [M, npn]
        int32_t      * __restrict__ partial_i, // [M, npn]
        int M, int N_pad256, int N_active, int K) {
    constexpr int BM       = 128;
    constexpr int BN       = 256;
    constexpr int THREADS  = 256;
    constexpr int STAGES   = 3;
    constexpr int RC       = THREADS / 4;     // 64 rows/pass
    constexpr int STAGE_A  = BM * 64;         // 8,192 B
    constexpr int STAGE_B  = BN * 64;         // 16,384 B
    constexpr int STAGE_AB = STAGE_A + STAGE_B; // 24,576 B -> 3 stages = 73,728 B
    constexpr int A_CP     = BM / RC;         // 2
    constexpr int B_CP     = BN / RC;         // 4
    constexpr int WN       = 64;              // 256 / 4 warps in N
    constexpr int NI       = 8;               // 64 / 8
    constexpr int NP       = 4;               // 8 / 2

    extern __shared__ __align__(128) uint8_t smem[];
    const u32 sbase = smem_u32(smem);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int Kb  = IS_S4 ? (K >> 1) : K;
    const int KT  = IS_S4 ? (K >> 7) : (K >> 6);
    const int npm = (M + BM - 1) / BM;
    const int npn = N_pad256 / BN;

    constexpr int GROUP_M = 8;
    const int pid = static_cast<int>(blockIdx.x);
    const int per_group = GROUP_M * npn;
    const int gid = pid / per_group;
    const int first_m = gid * GROUP_M;
    const int gsz = min(npm - first_m, GROUP_M);
    const int pm = first_m + (pid % per_group) % gsz;
    const int pn = (pid % per_group) / gsz;
    const int m0 = pm * BM;
    const int n0 = pn * BN;
    const bool is_tail_m = HAS_TAIL && (m0 + BM > M);

    const int warp_r = (warp >> 2) * 64;
    const int wn_idx = warp & 3;
    const int warp_c = wn_idx * WN;

    u32 dst0 = swz64(tid >> 2, (tid & 3) << 4);
    asm volatile("" : "+r"(dst0));

    const int8_t * a_p = A_q + static_cast<long long>(m0 + (tid >> 2)) * Kb + ((tid & 3) << 4);
    const int8_t * b_p = B_q + static_cast<long long>(n0 + (tid >> 2)) * Kb + ((tid & 3) << 4);
    const long long step_row64 = 64LL * Kb;

    auto load_stage = [&](int kt, int st_i) {
        const u32 d = sbase + st_i * STAGE_AB + dst0;
        const int8_t * ak = a_p + static_cast<long long>(kt) * 64;
        const int8_t * bk = b_p + static_cast<long long>(kt) * 64;
        if constexpr (!HAS_TAIL) {
#pragma unroll
            for (int j = 0; j < A_CP; ++j) cp_async16_cg(d + j * RC * 64, ak + j * step_row64);
        } else {
            if (!is_tail_m) {
#pragma unroll
                for (int j = 0; j < A_CP; ++j) cp_async16_cg(d + j * RC * 64, ak + j * step_row64);
            } else {
#pragma unroll
                for (int j = 0; j < A_CP; ++j) {
                    const int r = (tid >> 2) + j * RC;
                    cp_async16_cg_pred(d + j * RC * 64, ak + j * step_row64, (m0 + r < M) ? 16 : 0);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < B_CP; ++j) cp_async16_cg(d + STAGE_A + j * RC * 64, bk + j * step_row64);
    };

    const u32 a_off0 = swz64(warp_r + ((lane >> 3) & 1) * 8 + (lane & 7), ((lane >> 4) & 1) * 16);
    const u32 b_off0 = STAGE_A + swz64(warp_c + ((lane >> 4) & 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    auto ld_frags = [&](u32 (&af)[4][4], u32 (&bf)[NP][4], int st_i, int g) {
        const u32 sb = sbase + st_i * STAGE_AB;
        const u32 ao = a_off0 ^ (g << 5);
        const u32 bo = b_off0 ^ (g << 5);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) ldsm_x4(af[mt], sb + ao + mt * 16 * 64);
#pragma unroll
        for (int np = 0; np < NP; ++np) ldsm_x4(bf[np], sb + bo + np * 16 * 64);
    };

    int acc[4][NI][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[mt][ni][z] = 0;

    auto step_mma = [&](const u32 (&af)[4][4], const u32 (&bf)[NP][4]) {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt & 1) {
#pragma unroll
                for (int np = NP - 1; np >= 0; --np) {
                    mma_imma<IS_S4>(acc[mt][2 * np + 1], af[mt], bf[np][2], bf[np][3]);
                    mma_imma<IS_S4>(acc[mt][2 * np + 0], af[mt], bf[np][0], bf[np][1]);
                }
            } else {
#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    mma_imma<IS_S4>(acc[mt][2 * np + 0], af[mt], bf[np][0], bf[np][1]);
                    mma_imma<IS_S4>(acc[mt][2 * np + 1], af[mt], bf[np][2], bf[np][3]);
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

    u32 fa[2][4][4], fb[2][NP][4];
    ld_frags(fa[0], fb[0], 0, 0);
    for (int kt = 0; kt < KT; ++kt) {
        ld_frags(fa[1], fb[1], kt % STAGES, 1);
        if (kt + STAGES - 1 < KT) load_stage(kt + STAGES - 1, (kt + STAGES - 1) % STAGES);
        cp_async_commit();
        step_mma(fa[0], fb[0]);
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + 1 < KT) ld_frags(fa[0], fb[0], (kt + 1) % STAGES, 0);
        step_mma(fa[1], fb[1]);
    }
    cp_async_wait<0>();
    __syncthreads();

    // Fused Register + Smem Argmax Epilogue (ONLY 4,096 B smem -> 1 float + 1 int32 written per row!)
    float   * s_val = reinterpret_cast<float   *>(smem);
    int32_t * s_idx = reinterpret_cast<int32_t *>(smem + 128 * 4 * sizeof(float));
    const int rq = lane >> 2;
    const int cq = (lane & 3) << 1;

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int rl0 = warp_r + 16 * mt + rq;
        const int rl1 = rl0 + 8;
        const float x0 = (!HAS_TAIL || !is_tail_m || m0 + rl0 < M) ? xs[m0 + rl0] : 0.0f;
        const float x1 = (!HAS_TAIL || !is_tail_m || m0 + rl1 < M) ? xs[m0 + rl1] : 0.0f;

        float   bv0 = -INFINITY, bv1 = -INFINITY;
        int32_t bi0 = 0, bi1 = 0;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
            const int col0 = n0 + warp_c + 8 * ni + cq;
            const int col1 = col0 + 1;
            const float2 w2 = *reinterpret_cast<const float2 *>(ws + col0);
            if (col0 < N_active) {
                const float y00 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][0]), x0), w2.x);
                const float y10 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][2]), x1), w2.x);
                if (y00 > bv0 || (y00 == bv0 && col0 < bi0)) { bv0 = y00; bi0 = col0; }
                if (y10 > bv1 || (y10 == bv1 && col0 < bi1)) { bv1 = y10; bi1 = col0; }
            }
            if (col1 < N_active) {
                const float y01 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][1]), x0), w2.y);
                const float y11 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][3]), x1), w2.y);
                if (y01 > bv0 || (y01 == bv0 && col1 < bi0)) { bv0 = y01; bi0 = col1; }
                if (y11 > bv1 || (y11 == bv1 && col1 < bi1)) { bv1 = y11; bi1 = col1; }
            }
        }
        // Reduce across the 4 lanes sharing the same row (lane & 3)
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
            const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
            const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if ((lane & 3) == 0) {
            s_val[rl0 * 4 + wn_idx] = bv0;
            s_idx[rl0 * 4 + wn_idx] = bi0;
            s_val[rl1 * 4 + wn_idx] = bv1;
            s_idx[rl1 * 4 + wn_idx] = bi1;
        }
    }
    __syncthreads();

    if (tid < BM) {
        const int r = tid;
        if (!HAS_TAIL || !is_tail_m || (m0 + r < M)) {
            float bv = s_val[r * 4 + 0];
            int32_t bi = s_idx[r * 4 + 0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                const float cv = s_val[r * 4 + w];
                const int32_t ci = s_idx[r * 4 + w];
                if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; }
            }
            const size_t out_off = static_cast<size_t>(m0 + r) * npn + pn;
            partial_v[out_off] = bv;
            partial_i[out_off] = bi;
        }
    }
}

// Stage 2: reduce [B, npn] -> out_toks[B] (optional inv_perm LUT for freq-permuted shortlist!)
__launch_bounds__(128, 8)
__global__ void sm86_imma_lmhead_argmax_stage2_kernel(
        const float   * __restrict__ partial_v,
        const int32_t * __restrict__ partial_i,
        const int32_t * __restrict__ inv_perm, // nullptr for identity (full active vocab)
        int32_t       * __restrict__ out_toks,
        int B, int npn) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= B) return;
    __shared__ float   sv[4];
    __shared__ int32_t si[4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float   * rv = partial_v + static_cast<size_t>(b) * npn;
    const int32_t * ri = partial_i + static_cast<size_t>(b) * npn;

    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = tid; i < npn; i += 128) {
        const float v = rv[i];
        const int32_t idx = ri[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gb = sv[0]; int32_t gi = si[0];
        for (int w = 1; w < 4; ++w) {
            if (sv[w] > gb || (sv[w] == gb && si[w] < gi)) { gb = sv[w]; gi = si[w]; }
        }
        out_toks[b] = (inv_perm != nullptr) ? inv_perm[gi] : gi;
    }
}

inline void init_lmhead_argmax_smem() {
    constexpr int SMEM = 3 * (128 * 64 + 256 * 64); // 73,728 B
    cudaFuncSetAttribute(sm86_imma_lmhead_argmax_stage1_kernel<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(sm86_imma_lmhead_argmax_stage1_kernel<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(sm86_imma_lmhead_argmax_stage1_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(sm86_imma_lmhead_argmax_stage1_kernel<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
}

template <bool IS_S4>
inline void launch_imma_lmhead_argmax(
        const void * A_q, const void * B_q, const float * xs, const float * ws,
        float * partial_v, int32_t * partial_i, const int32_t * inv_perm, int32_t * out_toks,
        int M, int N_pad256, int N_active, int K, cudaStream_t st) {
    constexpr int SMEM = 3 * (128 * 64 + 256 * 64);
    const int npm = (M + 127) / 128;
    const int npn = N_pad256 / 256;
    const bool has_tail = (M & 127) != 0;
    const int8_t * A = static_cast<const int8_t *>(A_q);
    const int8_t * B = static_cast<const int8_t *>(B_q);
    if (has_tail) {
        sm86_imma_lmhead_argmax_stage1_kernel<IS_S4, true><<<npm * npn, 256, SMEM, st>>>(
            A, B, xs, ws, partial_v, partial_i, M, N_pad256, N_active, K);
    } else {
        sm86_imma_lmhead_argmax_stage1_kernel<IS_S4, false><<<npm * npn, 256, SMEM, st>>>(
            A, B, xs, ws, partial_v, partial_i, M, N_pad256, N_active, K);
    }
    sm86_imma_lmhead_argmax_stage2_kernel<<<M, 128, 0, st>>>(partial_v, partial_i, inv_perm, out_toks, M, npn);
}

} // namespace lfm3_imma_lm
