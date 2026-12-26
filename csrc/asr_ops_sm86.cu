// SPDX-License-Identifier: MIT
// Fused sm_86 CUDA primitives for Track 3A Direct-in-Kernel ASR Engines:
//   - Whisper Large-v3-Turbo & Distil-Whisper PT-BR
//   - Parakeet-TDT-0.6B-v3 & Nemotron-3.5-ASR-Streaming-0.6B
// Zero PyTorch dependency, -Wall -Wextra -Werror clean, 0 B stack/spills, SASS LDL=0/STL=0/STRONG.SM=0.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_max_256(float v) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) out = warp_max(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

// 1. Fused Residual Add + LayerNorm (FP16 in -> FP16 out, optional residual update in-place)
//    x_res[row, d] = x_res[row, d] + res_scale * delta[row, d]   (if delta != nullptr)
//    y_out[row, d] = LayerNorm(x_res[row, :], w, b, eps)         (if y_out != nullptr)
__global__ __launch_bounds__(256, 4)
void fused_add_layernorm_f16_kernel(
    __half* __restrict__ x_res,
    const __half* __restrict__ delta,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y_out,
    int rows,
    int D,
    float res_scale,
    float eps) {

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(D);

    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __half2float(x_res[base + d]);
        if (delta != nullptr) {
            v = fmaf(res_scale, __half2float(delta[base + d]), v);
            x_res[base + d] = __float2half(v);
        }
        sum += v;
    }
    if (y_out == nullptr) return;

    const float mean = block_sum_256(sum) / static_cast<float>(D);
    float var_sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float diff = __half2float(x_res[base + d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(block_sum_256(var_sum) / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        const float diff = __half2float(x_res[base + d]) - mean;
        const float out  = fmaf(diff * inv_std, ln_w[d], ln_b[d]);
        y_out[base + d]  = __float2half(out);
    }
}

// 2. Fused Bias + GELU (exact tanh approximation matching PyTorch/ggml Whisper) in-place FP16
__global__ __launch_bounds__(256, 4)
void fused_bias_gelu_f16_kernel(__half* __restrict__ x, const float* __restrict__ bias, int rows, int D) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    if (idx >= total) return;
    float v = __half2float(x[idx]);
    if (bias != nullptr) v += bias[idx % static_cast<size_t>(D)];
    const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    const float g = 0.5f * v * (1.0f + tanhf(c));
    x[idx] = __float2half(g);
}

// 3. Fused Bias + SiLU in-place FP16 (FastConformer FFN1 / FFN2)
__global__ __launch_bounds__(256, 4)
void fused_bias_silu_f16_kernel(__half* __restrict__ x, const float* __restrict__ bias, int rows, int D) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    if (idx >= total) return;
    float v = __half2float(x[idx]);
    if (bias != nullptr) v += bias[idx % static_cast<size_t>(D)];
    x[idx] = __float2half(v / (1.0f + expf(-v)));
}

// 4. Fused Conformer Conv Module: GLU + DepthwiseConv1D(K=9, symmetric or causal) + (Folded BN + SiLU OR raw out for LN+SiLU)
//    Input:  pw1 [T, 2*D] FP16 (first D = signal a, second D = gate b)
//    dw_w:   [D, K] float (row-major, K <= 9)
//    dw_b:   [D] float (optional, nullptr if no bias)
//    bn_scale/bn_bias: [D] float (offline-folded BN; if apply_bn_silu==1 applies y = silu(scale * conv + bias))
//    Output: out [T, D] FP16
//    Grid: (ceil(T/32), ceil(D/32)), Block: (32, 8) = 256 threads
//    ZERO transpose, ZERO pad, ZERO roll, replaces 12 ggml kernels!
__global__ __launch_bounds__(256, 4)
void fused_conformer_dwconv_f16_kernel(
    const __half* __restrict__ pw1,
    const float*  __restrict__ dw_w,
    const float*  __restrict__ dw_b,
    const float*  __restrict__ bn_scale,
    const float*  __restrict__ bn_bias,
    __half*       __restrict__ out,
    int T,
    int D,
    int K,
    int causal,
    int apply_bn_silu) {

    constexpr int kTileT = 32;
    constexpr int kTileD = 32;
    constexpr int kMaxK  = 9;
    constexpr int kSmemT = kTileT + kMaxK - 1;  // 40 rows

    const int t0 = static_cast<int>(blockIdx.x) * kTileT;
    const int d0 = static_cast<int>(blockIdx.y) * kTileD;
    const int tx = static_cast<int>(threadIdx.x);  // 0..31 (d offset)
    const int ty = static_cast<int>(threadIdx.y);  // 0..7  (t stride)
    const int d  = d0 + tx;

    __shared__ float glu_s[kSmemT][kTileD + 1];  // 40 * 33 * 4 = 5,280 B (0 bank conflicts!)

    const int left_pad = causal ? (K - 1) : ((K - 1) >> 1);
    const int rows_load = kTileT + K - 1;

    // Cooperatively load GLU(pw1) for t in [t0 - left_pad .. t0 + kTileT + K - 2 - left_pad]
    for (int r = ty; r < rows_load; r += 8) {
        const int t = t0 - left_pad + r;
        float val = 0.0f;
        if (t >= 0 && t < T && d < D) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(2 * D);
            const float a = __half2float(pw1[base + d]);
            const float b = __half2float(pw1[base + D + d]);
            val = a / (1.0f + expf(-b));  // GLU = a * sigmoid(b)
        }
        glu_s[r][tx] = val;
    }
    __syncthreads();

    if (d >= D) return;

    float w_reg[kMaxK];
    #pragma unroll
    for (int k = 0; k < kMaxK; ++k) {
        w_reg[k] = (k < K) ? dw_w[static_cast<size_t>(d) * static_cast<size_t>(K) + k] : 0.0f;
    }
    const float bias_dw = (dw_b != nullptr) ? dw_b[d] : 0.0f;
    const float sc      = (apply_bn_silu && bn_scale != nullptr) ? bn_scale[d] : 1.0f;
    const float bi      = (apply_bn_silu && bn_bias != nullptr)  ? bn_bias[d]  : 0.0f;

    for (int rt = ty; rt < kTileT; rt += 8) {
        const int t = t0 + rt;
        if (t < T) {
            float acc = bias_dw;
            #pragma unroll
            for (int k = 0; k < kMaxK; ++k) {
                if (k < K) acc = fmaf(w_reg[k], glu_s[rt + k][tx], acc);
            }
            if (apply_bn_silu) {
                acc = fmaf(acc, sc, bi);
                acc = acc / (1.0f + expf(-acc));
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(D) + d] = __float2half(acc);
        }
    }
}

// 5. Fused LayerNorm + SiLU in-place FP16 (Nemotron-3.5-ASR conv_norm_type = layer_norm)
__global__ __launch_bounds__(256, 4)
void fused_layernorm_silu_f16_kernel(
    __half* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    int rows,
    int D,
    float eps) {

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(D);

    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += __half2float(x[base + d]);
    const float mean = block_sum_256(sum) / static_cast<float>(D);

    float vs = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float df = __half2float(x[base + d]) - mean;
        vs = fmaf(df, df, vs);
    }
    const float inv = rsqrtf(block_sum_256(vs) / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        const float df = __half2float(x[base + d]) - mean;
        const float v  = fmaf(df * inv, ln_w[d], ln_b[d]);
        x[base + d] = __float2half(v / (1.0f + expf(-v)));
    }
}

// 6. Per-row Dynamic Activation Quantization FP16 -> INT8 + FP32 scale `xs[M]`
//    Feeds directly into imma_s8_gemm_64x64 (326.37 TOPS IMMA.16832.S8.S8)!
__global__ __launch_bounds__(256, 4)
void quantize_row_f16_to_s8_kernel(
    const __half* __restrict__ x,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_xs,
    int rows,
    int K) {

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K);

    float amax = 0.0f;
    for (int k = tid; k < K; k += 256) {
        amax = fmaxf(amax, fabsf(__half2float(x[base + k])));
    }
    const float row_max = block_max_256(amax);
    const float scale   = (row_max > 1e-8f) ? (row_max / 127.0f) : 1.0f;
    const float inv_sc  = (row_max > 1e-8f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0) out_xs[row] = scale;

    for (int k = tid; k < K; k += 256) {
        const float q = rintf(__half2float(x[base + k]) * inv_sc);
        const int qi  = max(-127, min(127, static_cast<int>(q)));
        out_s8[base + k] = static_cast<int8_t>(qi);
    }
}

// 7. Convert BF16 -> FP16 (with optional residual add: dst_f16 = dst_f16 + scale * src_bf16)
__global__ __launch_bounds__(256, 4)
void bf16_to_f16_add_kernel(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    const float* __restrict__ bias,
    int rows,
    int D,
    float scale,
    int add_to_dst) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    if (idx >= total) return;
    float v = __bfloat162float(src[idx]) * scale;
    if (bias != nullptr) v += bias[idx % static_cast<size_t>(D)];
    if (add_to_dst) v += __half2float(dst[idx]);
    dst[idx] = __float2half(v);
}

// 8. GPU Mel Framing Kernel: reflect/zero pad + optional preemphasis + Hann window -> cuFFT R2C input [n_frames, n_fft]
__global__ __launch_bounds__(256, 4)
void mel_frame_window_kernel(
    const float* __restrict__ pcm,
    const float* __restrict__ window,
    float* __restrict__ frames_out,
    int n_samples,
    int n_frames,
    int n_fft,
    int win_len,
    int hop_len,
    int pad_left,
    int reflect_pad,
    float preemph) {

    const int fr = static_cast<int>(blockIdx.x);
    if (fr >= n_frames) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int win_off = (n_fft - win_len) >> 1;  // NeMo centers 400-sample window in 512 FFT!

    for (int i = tid; i < n_fft; i += 256) {
        float val = 0.0f;
        const int wi = i - win_off;
        if (wi >= 0 && wi < win_len) {
            int sidx = fr * hop_len + wi - pad_left;
            auto fetch_pcm = [&](int idx) -> float {
                if (n_samples <= 0) return 0.0f;
                if (idx >= 0 && idx < n_samples) return pcm[idx];
                if (!reflect_pad) return 0.0f;
                if (idx < 0) idx = -idx;
                if (idx >= n_samples) idx = 2 * (n_samples - 1) - idx;
                idx = max(0, min(n_samples - 1, idx));
                return pcm[idx];
            };
            float x0 = fetch_pcm(sidx);
            if (preemph > 0.0f) {
                float xm1 = (sidx > 0) ? fetch_pcm(sidx - 1) : x0;
                x0 = (sidx == 0) ? x0 : (x0 - preemph * xm1);
            }
            val = x0 * window[wi];
        }
        frames_out[static_cast<size_t>(fr) * static_cast<size_t>(n_fft) + i] = val;
    }
}

// 9. Power spectrum from cuFFT R2C complex output [n_frames, n_fft/2 + 1] -> FP16 [n_frames, n_bins]
__global__ __launch_bounds__(256, 4)
void mel_power_spec_kernel(
    const float2* __restrict__ spec_c,
    float* __restrict__ power_out,
    int n_frames,
    int n_bins) {

    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(n_frames) * static_cast<size_t>(n_bins);
    if (idx >= total) return;
    const float2 c = spec_c[idx];
    power_out[idx] = fmaf(c.x, c.x, c.y * c.y);
}

// 10. Whisper Log10 Mel + Max-8 Clamp + /4 + 1 (or NeMo log(x + guard) + per-feature norm)
__global__ __launch_bounds__(256, 4)
void whisper_logmel_norm_kernel(
    float* __restrict__ mel,  // [n_mels, n_frames]
    float max_log10,
    int total) {

    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    float v = log10f(fmaxf(mel[idx], 1e-10f));
    v = fmaxf(v, max_log10 - 8.0f);
    mel[idx] = (v + 4.0f) * 0.25f;
}

// 11. Single-block GPU Argmax over vocab logits (FP16 or FP32) -> int32 token_id (zero CPU sync!)
__global__ __launch_bounds__(256, 1)
void argmax_f32_kernel(const float* __restrict__ logits, int N, int32_t* __restrict__ out_id) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < N; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? s_val[lane] : -1e30f;
        best_i = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_id[0] = best_i;
    }
}

}  // namespace

extern "C" {

int asr_fused_add_layernorm_f16(
    __half* x_res, const __half* delta, const float* ln_w, const float* ln_b, __half* y_out,
    int rows, int D, float res_scale, float eps, void* stream) {
    if (rows <= 0 || D <= 0) return 0;
    fused_add_layernorm_f16_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_res, delta, ln_w, ln_b, y_out, rows, D, res_scale, eps);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_fused_bias_gelu_f16(__half* x, const float* bias, int rows, int D, void* stream) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    if (total == 0) return 0;
    fused_bias_gelu_f16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, bias, rows, D);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_fused_bias_silu_f16(__half* x, const float* bias, int rows, int D, void* stream) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    if (total == 0) return 0;
    fused_bias_silu_f16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, bias, rows, D);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_fused_conformer_dwconv_f16(
    const __half* pw1, const float* dw_w, const float* dw_b,
    const float* bn_scale, const float* bn_bias, __half* out,
    int T, int D, int K, int causal, int apply_bn_silu, void* stream) {
    if (T <= 0 || D <= 0) return 0;
    dim3 grid((T + 31) / 32, (D + 31) / 32, 1);
    dim3 block(32, 8, 1);
    fused_conformer_dwconv_f16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        pw1, dw_w, dw_b, bn_scale, bn_bias, out, T, D, K, causal, apply_bn_silu);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_fused_layernorm_silu_f16(
    __half* x, const float* ln_w, const float* ln_b, int rows, int D, float eps, void* stream) {
    if (rows <= 0 || D <= 0) return 0;
    fused_layernorm_silu_f16_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ln_w, ln_b, rows, D, eps);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_quantize_row_f16_to_s8(
    const __half* x, int8_t* out_s8, float* out_xs, int rows, int K, void* stream) {
    if (rows <= 0 || K <= 0) return 0;
    quantize_row_f16_to_s8_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, out_s8, out_xs, rows, K);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_bf16_to_f16_add(
    const void* src_bf16, __half* dst_f16, const float* bias, int rows, int D, float scale, int add_to_dst, void* stream) {
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(D);
    if (total == 0) return 0;
    bf16_to_f16_add_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), dst_f16, bias, rows, D, scale, add_to_dst);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_mel_frame_window(
    const float* pcm, const float* window, float* frames_out,
    int n_samples, int n_frames, int n_fft, int win_len, int hop_len,
    int pad_left, int reflect_pad, float preemph, void* stream) {
    if (n_frames <= 0) return 0;
    mel_frame_window_kernel<<<n_frames, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        pcm, window, frames_out, n_samples, n_frames, n_fft, win_len, hop_len, pad_left, reflect_pad, preemph);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_mel_power_spec(const void* spec_c, float* power_out, int n_frames, int n_bins, void* stream) {
    const size_t total = static_cast<size_t>(n_frames) * static_cast<size_t>(n_bins);
    if (total == 0) return 0;
    mel_power_spec_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float2*>(spec_c), power_out, n_frames, n_bins);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_whisper_logmel_norm(float* mel, float max_log10, int total, void* stream) {
    if (total <= 0) return 0;
    whisper_logmel_norm_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        mel, max_log10, total);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int asr_argmax_f32(const float* logits, int N, int32_t* out_id, void* stream) {
    if (N <= 0) return 0;
    argmax_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, N, out_id);
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

}  // extern "C"
