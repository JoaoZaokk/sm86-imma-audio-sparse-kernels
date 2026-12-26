// SPDX-License-Identifier: Apache-2.0
// Standalone W4A16 group-128 packer and zero-splitK GEMV (M = 1, 2, 4) with optional fused residual add.
// Extracted from Track 3B TTS Fish sm_86 engine with zero external header dependencies.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

using u32 = uint32_t;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

__device__ __forceinline__ bf162 unpack_bf162_q4(u32 pk_shifted, bf162 scale2) {
    u32 raw;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(raw) : "r"(pk_shifted), "n"(0x000F000Fu), "n"(0x43004300u));
    const u32 k136_bits = 0x43084308u;
    const bf162 v = *reinterpret_cast<const bf162*>(&raw);
    const bf162 bias136 = *reinterpret_cast<const bf162*>(&k136_bits);
    return __hmul2(__hsub2(v, bias136), scale2);
}

__device__ __forceinline__ float dot_bf162(bf162 a, bf162 b) {
    const float2 af = __bfloat1622float2(a);
    const float2 bf = __bfloat1622float2(b);
    return af.x * bf.x + af.y * bf.y;
}

__device__ __forceinline__ u32 quant_nibble_bias8(float w, float inv_s) {
    int q = __float2int_rn(w * inv_s) + 8;
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return static_cast<u32>(q);
}

// Packs BF16 [N, K] into the exact interleaved 32-lane W4A16 group-128 layout consumed by
// gemv_w4a16_g128_kernel:
//   - W_q4: [N/8, K/32, 32] uint32_t
//   - scales: [K/128, N] bf16
// Requires N % 8 == 0 and K % 128 == 0.
__global__ void __launch_bounds__(128) pack_w4a16_g128_kernel(
    const bf16* __restrict__ W_bf16,
    u32* __restrict__ W_q4,
    bf16* __restrict__ scales,
    int N, int K) {
    const int nb = static_cast<int>(blockIdx.x);
    const int kg = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub32 = static_cast<int>(threadIdx.x) >> 5;  // 0..3
    const int r = lane >> 2;  // 0..7 output row within nb
    const int t = lane & 3;   // 0..3 k-lane
    const int col = nb * 8 + r;
    const int k_sub32_stride = K >> 5;

    const bf16* row_ptr = W_bf16 + static_cast<long long>(col) * K + kg * 128;

    // One shared-memory reduction per output row r in nb (8 rows x 4 sub32 x 4 t = 128 threads)
    __shared__ float s_abs[8][16];
    float amax = 0.0f;
    const int thread_in_row = sub32 * 4 + t;  // 0..15, each reads 8 floats = 128 total
    const int k_off_local = sub32 * 32 + 2 * t;
    float w_vals[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w_vals[2 * i + 0] = __bfloat162float(row_ptr[k_off_local + i * 8 + 0]);
        w_vals[2 * i + 1] = __bfloat162float(row_ptr[k_off_local + i * 8 + 1]);
        amax = fmaxf(amax, fmaxf(fabsf(w_vals[2 * i + 0]), fabsf(w_vals[2 * i + 1])));
    }
    s_abs[r][thread_in_row] = amax;
    __syncthreads();

    float gmax = s_abs[r][0];
#pragma unroll
    for (int i = 1; i < 16; ++i) gmax = fmaxf(gmax, s_abs[r][i]);

    const float sc_f = (gmax > 0.0f) ? (gmax / 7.0f) : 1.0f;
    const bf16 sc_bf = __float2bfloat16_rn(sc_f);
    const float sc_q = __bfloat162float(sc_bf);
    const float inv_s = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;

    if (thread_in_row == 0) {
        scales[static_cast<long long>(kg) * N + col] = sc_bf;
    }

    u32 pk = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 q_lo = quant_nibble_bias8(w_vals[2 * i + 0], inv_s);
        const u32 q_hi = quant_nibble_bias8(w_vals[2 * i + 1], inv_s);
        pk |= (q_lo << (4 * i)) | (q_hi << (16 + 4 * i));
    }

    W_q4[(static_cast<long long>(nb) * k_sub32_stride + kg * 4 + sub32) * 32 + lane] = pk;
}

template <int M_VAL, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_w4a16_g128_kernel(
    const bf16* __restrict__ A,
    const u32* __restrict__ W_q4,
    const bf16* __restrict__ scales,
    const bf16* __restrict__ residual,
    bf16* __restrict__ D,
    int N, int K) {
    const int nb = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int t = lane & 3;
    const int col = nb * 8 + r;
    const int k_groups = K >> 7;
    const int k_sub32_stride = K >> 5;

    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    const u32* w_nb_base = W_q4 + static_cast<long long>(nb) * k_sub32_stride * 32 + lane;

    for (int kg = warp; kg < k_groups; kg += NW) {
        const bf16 s = scales[static_cast<long long>(kg) * N + col];
        const bf162 s2{s, s};
        const int k_base = kg * 128 + 2 * t;
        const u32* w_kg = w_nb_base + kg * 4 * 32;

#pragma unroll
        for (int sub32 = 0; sub32 < 4; ++sub32) {
            const u32 pk = __ldg(w_kg + sub32 * 32);
            const bf162 w0 = unpack_bf162_q4(pk, s2);
            const bf162 w1 = unpack_bf162_q4(pk >> 4, s2);
            const bf162 w2 = unpack_bf162_q4(pk >> 8, s2);
            const bf162 w3 = unpack_bf162_q4(pk >> 12, s2);

            const int k0 = k_base + sub32 * 32;
#pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                const bf16* Am = A + static_cast<long long>(m) * K + k0;
                const bf162 a0 = *reinterpret_cast<const bf162*>(Am + 0);
                const bf162 a1 = *reinterpret_cast<const bf162*>(Am + 8);
                const bf162 a2 = *reinterpret_cast<const bf162*>(Am + 16);
                const bf162 a3 = *reinterpret_cast<const bf162*>(Am + 24);
                acc[m] += dot_bf162(a0, w0) + dot_bf162(a1, w1) + dot_bf162(a2, w2) + dot_bf162(a3, w3);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
    }

    __shared__ float smem[NW][M_VAL][8];
    if (t == 0) {
#pragma unroll
        for (int m = 0; m < M_VAL; ++m) smem[warp][m][r] = acc[m];
    }
    __syncthreads();

    if (tid < M_VAL * 8) {
        const int m = tid >> 3;
        const int rr = tid & 7;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) sum += smem[w][m][rr];
        const long long out_idx = static_cast<long long>(m) * N + nb * 8 + rr;
        if (residual) sum += __bfloat162float(residual[out_idx]);
        D[out_idx] = __float2bfloat16_rn(sum);
    }
}

template <int M_VAL>
static inline void launch_gemv(
    const bf16* A, const u32* Wq, const bf16* S, const bf16* res, bf16* D,
    int N, int K, cudaStream_t st) {
    const int nb = N >> 3;
    const int kg = K >> 7;
    if (nb <= 768 && kg >= 8) {
        gemv_w4a16_g128_kernel<M_VAL, 8><<<nb, 256, 0, st>>>(A, Wq, S, res, D, N, K);
    } else if (kg >= 4) {
        gemv_w4a16_g128_kernel<M_VAL, 4><<<nb, 128, 0, st>>>(A, Wq, S, res, D, N, K);
    } else {
        gemv_w4a16_g128_kernel<M_VAL, 2><<<nb, 64, 0, st>>>(A, Wq, S, res, D, N, K);
    }
}

}  // namespace

extern "C" {

int fish_pack_w4a16_g128_bf16(
    const void* W_bf16, void* W_q4, void* scales_bf16, int N, int K, void* stream) {
    if (N <= 0 || K <= 0) return 0;
    if ((N & 7) != 0 || (K & 127) != 0) return -2;
    dim3 grid(N >> 3, K >> 7);
    pack_w4a16_g128_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const bf16*>(W_bf16),
        static_cast<u32*>(W_q4),
        static_cast<bf16*>(scales_bf16), N, K);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fish_w4a16_g128_gemv_bf16(
    const void* A_bf16, const void* W_q4, const void* scales_bf16,
    const void* residual_bf16, void* D_bf16, int M, int N, int K, void* stream) {
    if (N <= 0 || K <= 0 || M <= 0) return 0;
    if ((N & 7) != 0 || (K & 127) != 0) return -2;
    auto st = static_cast<cudaStream_t>(stream);
    const auto* A = static_cast<const bf16*>(A_bf16);
    const auto* Wq = static_cast<const u32*>(W_q4);
    const auto* S = static_cast<const bf16*>(scales_bf16);
    const auto* res = static_cast<const bf16*>(residual_bf16);
    auto* D = static_cast<bf16*>(D_bf16);
    switch (M) {
        case 1: launch_gemv<1>(A, Wq, S, res, D, N, K, st); break;
        case 2: launch_gemv<2>(A, Wq, S, res, D, N, K, st); break;
        case 4: launch_gemv<4>(A, Wq, S, res, D, N, K, st); break;
        default: return -3;
    }
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

}  // extern "C"
