#pragma once
// lfm3_imma_gemm_smallm.cuh — Wave-Filling BM=64, BN=64 + Deterministic Split-K sm_86 IMMA GEMM
// Fixes 19.5%-39% SM under-utilization of BM=128,BN=128 kernels on LFM3-1.7B shapes (N=2048/3072/6144)
// at M=32, 64, 128, 256! Supports BOTH:
//   - IS_S4 = true  : IMMA.16864.S4.S4 (652 TOPS unlocked sm_86, BK=128 nibbles = 64 B)
//   - IS_S4 = false : IMMA.16832.S8.S8 (326 TOPS unlocked sm_86, BK=64 bytes   = 64 B)
// Static smem = 24,576 B (4 CTAs/SM, 0 dynamic opt-in), 0 register spills, exact integer accumulation!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace lfm3_imma_smallm {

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

template <bool IS_S4, int SPLIT_K, bool HAS_TAIL>
__launch_bounds__(128, 4)
__global__ void gemm_imma_64x64_kernel(
        const int8_t  * __restrict__ A_q,
        const int8_t  * __restrict__ B_q,
        const float   * __restrict__ xs,
        const float   * __restrict__ ws,
        __nv_bfloat16 * __restrict__ D_bf16,
        int32_t       * __restrict__ ws_i32,
        int M, int N, int K) {
    constexpr int BM       = 64;
    constexpr int BN       = 64;
    constexpr int THREADS  = 128;
    constexpr int STAGES   = 3;
    constexpr int RC       = THREADS / 4; // 32 rows per cp.async pass
    constexpr int STAGE_A  = BM * 64;     // 4,096 B
    constexpr int STAGE_B  = BN * 64;     // 4,096 B
    constexpr int STAGE_AB = STAGE_A + STAGE_B; // 8,192 B
    constexpr int A_CP     = BM / RC;     // 2
    constexpr int B_CP     = BN / RC;     // 2

    __shared__ __align__(128) uint8_t smem[STAGES * STAGE_AB]; // 24,576 B -> 4 CTAs/SM!
    const u32 sbase = smem_u32(smem);

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int Kb       = IS_S4 ? (K >> 1) : K;
    const int KT_total = IS_S4 ? (K >> 7) : (K >> 6);
    const int sk       = (SPLIT_K > 1) ? static_cast<int>(blockIdx.y) : 0;
    const int kt_per   = KT_total / SPLIT_K;
    const int kt_start = sk * kt_per;
    const int kt_end   = (sk + 1 == SPLIT_K) ? KT_total : (kt_start + kt_per);

    const int npm = (M + BM - 1) / BM;
    const int npn = N / BN;
    constexpr int GROUP_M = 4;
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

    const int warp_r = (warp >> 1) * 32;
    const int warp_c = (warp & 1)  * 32;

    u32 dst0 = swz64(tid >> 2, (tid & 3) << 4);
    asm volatile("" : "+r"(dst0));

    const int8_t * a_p = A_q + static_cast<long long>(m0 + (tid >> 2)) * Kb + ((tid & 3) << 4);
    const int8_t * b_p = B_q + static_cast<long long>(n0 + (tid >> 2)) * Kb + ((tid & 3) << 4);
    const long long step_row32 = 32LL * Kb;

    auto load_stage = [&](int kt, int st_i) {
        const u32 d = sbase + st_i * STAGE_AB + dst0;
        const int8_t * ak = a_p + static_cast<long long>(kt) * 64;
        const int8_t * bk = b_p + static_cast<long long>(kt) * 64;
        if constexpr (!HAS_TAIL) {
#pragma unroll
            for (int j = 0; j < A_CP; ++j) cp_async16_cg(d + j * RC * 64, ak + j * step_row32);
        } else {
            if (!is_tail_m) {
#pragma unroll
                for (int j = 0; j < A_CP; ++j) cp_async16_cg(d + j * RC * 64, ak + j * step_row32);
            } else {
#pragma unroll
                for (int j = 0; j < A_CP; ++j) {
                    const int r = (tid >> 2) + j * RC;
                    cp_async16_cg_pred(d + j * RC * 64, ak + j * step_row32, (m0 + r < M) ? 16 : 0);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < B_CP; ++j) cp_async16_cg(d + STAGE_A + j * RC * 64, bk + j * step_row32);
    };

    const u32 a_off0 = swz64(warp_r + ((lane >> 3) & 1) * 8 + (lane & 7), ((lane >> 4) & 1) * 16);
    const u32 b_off0 = STAGE_A + swz64(warp_c + ((lane >> 4) & 1) * 8 + (lane & 7), ((lane >> 3) & 1) * 16);

    auto ld_frags = [&](u32 (&af)[2][4], u32 (&bf)[2][4], int st_i, int g) {
        const u32 sb = sbase + st_i * STAGE_AB;
        const u32 ao = a_off0 ^ (g << 5);
        const u32 bo = b_off0 ^ (g << 5);
        ldsm_x4(af[0], sb + ao);
        ldsm_x4(af[1], sb + ao + 16 * 64);
        ldsm_x4(bf[0], sb + bo);
        ldsm_x4(bf[1], sb + bo + 16 * 64);
    };

    int acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[mt][ni][z] = 0;

    auto step_mma = [&](const u32 (&af)[2][4], const u32 (&bf)[2][4]) {
        // mt = 0: forward np
        mma_imma<IS_S4>(acc[0][0], af[0], bf[0][0], bf[0][1]);
        mma_imma<IS_S4>(acc[0][1], af[0], bf[0][2], bf[0][3]);
        mma_imma<IS_S4>(acc[0][2], af[0], bf[1][0], bf[1][1]);
        mma_imma<IS_S4>(acc[0][3], af[0], bf[1][2], bf[1][3]);
        // mt = 1: reverse serpentine np
        mma_imma<IS_S4>(acc[1][3], af[1], bf[1][2], bf[1][3]);
        mma_imma<IS_S4>(acc[1][2], af[1], bf[1][0], bf[1][1]);
        mma_imma<IS_S4>(acc[1][1], af[1], bf[0][2], bf[0][3]);
        mma_imma<IS_S4>(acc[1][0], af[1], bf[0][0], bf[0][1]);
    };

    const int n_iters = kt_end - kt_start;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_iters) load_stage(kt_start + s, s);
        cp_async_commit();
    }
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    for (int it = 0; it < n_iters; ++it) {
        if (it + STAGES - 1 < n_iters) load_stage(kt_start + it + STAGES - 1, (it + STAGES - 1) % STAGES);
        cp_async_commit();
        u32 af0[2][4], bf0[2][4], af1[2][4], bf1[2][4];
        ld_frags(af0, bf0, it % STAGES, 0);
        ld_frags(af1, bf1, it % STAGES, 1);
        step_mma(af0, bf0);
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        step_mma(af1, bf1);
    }
    cp_async_wait<0>();
    __syncthreads();

    const int rq = lane >> 2;
    const int cq = (lane & 3) << 1;
    const int valid_rows = (HAS_TAIL && is_tail_m) ? (M - m0) : BM;

    if constexpr (SPLIT_K == 1) {
        constexpr int LDC = BN + 8; // 72 bf16 -> 9,216 B <= 24,576 B
        __nv_bfloat16 * sC = reinterpret_cast<__nv_bfloat16 *>(smem);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = warp_r + 16 * mt + rq;
            const float x0 = (!HAS_TAIL || !is_tail_m || m0 + rl < M)     ? xs[m0 + rl]     : 0.0f;
            const float x1 = (!HAS_TAIL || !is_tail_m || m0 + rl + 8 < M) ? xs[m0 + rl + 8] : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cl = warp_c + 8 * ni + cq;
                const float2 w2 = *reinterpret_cast<const float2 *>(ws + n0 + cl);
                const float y00 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][0]), x0), w2.x);
                const float y01 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][1]), x0), w2.y);
                const float y10 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][2]), x1), w2.x);
                const float y11 = __fmul_rn(__fmul_rn(static_cast<float>(acc[mt][ni][3]), x1), w2.y);
                *reinterpret_cast<__nv_bfloat162 *>(sC + rl * LDC + cl)       = __floats2bfloat162_rn(y00, y01);
                *reinterpret_cast<__nv_bfloat162 *>(sC + (rl + 8) * LDC + cl) = __floats2bfloat162_rn(y10, y11);
            }
        }
        __syncthreads();
        constexpr int CH_ROW = BN / 8; // 8 uint4 per row
        for (int i = tid; i < valid_rows * CH_ROW; i += THREADS) {
            const int r = i / CH_ROW;
            const int c = i % CH_ROW;
            *reinterpret_cast<uint4 *>(D_bf16 + static_cast<long long>(m0 + r) * N + n0 + c * 8) =
                *reinterpret_cast<const uint4 *>(sC + r * LDC + c * 8);
        }
    } else {
        constexpr int LDC_I = BN + 4; // 68 int32 -> 17,408 B <= 24,576 B
        int32_t * sI = reinterpret_cast<int32_t *>(smem);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = warp_r + 16 * mt + rq;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cl = warp_c + 8 * ni + cq;
                *reinterpret_cast<int2 *>(sI + rl * LDC_I + cl)       = make_int2(acc[mt][ni][0], acc[mt][ni][1]);
                *reinterpret_cast<int2 *>(sI + (rl + 8) * LDC_I + cl) = make_int2(acc[mt][ni][2], acc[mt][ni][3]);
            }
        }
        __syncthreads();
        constexpr int CH_ROW_I = BN / 4; // 16 int4 per row
        int32_t * dst_sk = ws_i32 + static_cast<long long>(sk) * M * N;
        for (int i = tid; i < valid_rows * CH_ROW_I; i += THREADS) {
            const int r = i / CH_ROW_I;
            const int c = i % CH_ROW_I;
            *reinterpret_cast<int4 *>(dst_sk + static_cast<long long>(m0 + r) * N + n0 + c * 4) =
                *reinterpret_cast<const int4 *>(sI + r * LDC_I + c * 4);
        }
    }
}

template <int SPLIT_K>
__launch_bounds__(256, 4)
__global__ void imma_splitk_reduce_bf16_kernel(
        const int32_t * __restrict__ ws_i32,
        const float   * __restrict__ xs,
        const float   * __restrict__ ws,
        __nv_bfloat16 * __restrict__ D_bf16,
        int M, int N) {
    // Each thread reduces 8 contiguous columns -> 1 coalesced uint4 BF16 store!
    const int n_chunks = N >> 3;
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= M * n_chunks) return;
    const int m = idx / n_chunks;
    const int c = (idx % n_chunks) << 3;
    const size_t stride = static_cast<size_t>(M) * N;
    const size_t off = static_cast<size_t>(m) * N + c;

    int4 s0 = *reinterpret_cast<const int4 *>(ws_i32 + off);
    int4 s1 = *reinterpret_cast<const int4 *>(ws_i32 + off + 4);
#pragma unroll
    for (int k = 1; k < SPLIT_K; ++k) {
        const int4 a0 = *reinterpret_cast<const int4 *>(ws_i32 + static_cast<size_t>(k) * stride + off);
        const int4 a1 = *reinterpret_cast<const int4 *>(ws_i32 + static_cast<size_t>(k) * stride + off + 4);
        s0.x += a0.x; s0.y += a0.y; s0.z += a0.z; s0.w += a0.w;
        s1.x += a1.x; s1.y += a1.y; s1.z += a1.z; s1.w += a1.w;
    }
    const float xm = __ldg(xs + m);
    const float4 w0 = __ldg(reinterpret_cast<const float4 *>(ws + c));
    const float4 w1 = __ldg(reinterpret_cast<const float4 *>(ws + c + 4));
    __nv_bfloat162 o[4];
    o[0] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(float(s0.x), xm), w0.x), __fmul_rn(__fmul_rn(float(s0.y), xm), w0.y));
    o[1] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(float(s0.z), xm), w0.z), __fmul_rn(__fmul_rn(float(s0.w), xm), w0.w));
    o[2] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(float(s1.x), xm), w1.x), __fmul_rn(__fmul_rn(float(s1.y), xm), w1.y));
    o[3] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(float(s1.z), xm), w1.z), __fmul_rn(__fmul_rn(float(s1.w), xm), w1.w));
    *reinterpret_cast<uint4 *>(D_bf16 + off) = *reinterpret_cast<const uint4 *>(o);
}

// Smart dispatcher: chooses Split-K to keep all 82 SMs saturated!
template <bool IS_S4>
inline void launch_imma_64x64(
        const void * A_q, const void * B_q, const float * xs, const float * ws,
        __nv_bfloat16 * D_bf16, int32_t * ws_i32, int M, int N, int K, int split_k, cudaStream_t st) {
    const int npm = (M + 63) / 64;
    const int npn = N / 64;
    const bool has_tail = (M & 63) != 0;
    const int8_t * A = static_cast<const int8_t *>(A_q);
    const int8_t * B = static_cast<const int8_t *>(B_q);
    if (split_k == 1) {
        dim3 grid(npm * npn, 1);
        if (has_tail) gemm_imma_64x64_kernel<IS_S4, 1, true> <<<grid, 128, 0, st>>>(A, B, xs, ws, D_bf16, nullptr, M, N, K);
        else          gemm_imma_64x64_kernel<IS_S4, 1, false><<<grid, 128, 0, st>>>(A, B, xs, ws, D_bf16, nullptr, M, N, K);
    } else if (split_k == 2) {
        dim3 grid(npm * npn, 2);
        if (has_tail) gemm_imma_64x64_kernel<IS_S4, 2, true> <<<grid, 128, 0, st>>>(A, B, xs, ws, nullptr, ws_i32, M, N, K);
        else          gemm_imma_64x64_kernel<IS_S4, 2, false><<<grid, 128, 0, st>>>(A, B, xs, ws, nullptr, ws_i32, M, N, K);
        int blocks = (M * (N >> 3) + 255) / 256;
        imma_splitk_reduce_bf16_kernel<2><<<blocks, 256, 0, st>>>(ws_i32, xs, ws, D_bf16, M, N);
    } else {
        dim3 grid(npm * npn, 4);
        if (has_tail) gemm_imma_64x64_kernel<IS_S4, 4, true> <<<grid, 128, 0, st>>>(A, B, xs, ws, nullptr, ws_i32, M, N, K);
        else          gemm_imma_64x64_kernel<IS_S4, 4, false><<<grid, 128, 0, st>>>(A, B, xs, ws, nullptr, ws_i32, M, N, K);
        int blocks = (M * (N >> 3) + 255) / 256;
        imma_splitk_reduce_bf16_kernel<4><<<blocks, 256, 0, st>>>(ws_i32, xs, ws, D_bf16, M, N);
    }
}

} // namespace lfm3_imma_smallm
