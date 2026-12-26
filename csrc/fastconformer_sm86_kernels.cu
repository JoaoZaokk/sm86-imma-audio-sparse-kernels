// SPDX-License-Identifier: MIT
// Custom sm_86 kernels for Unified Direct-in-Kernel FastConformer + TDT/RNN-T Engine
// Supports BOTH Parakeet-TDT-0.6B-v3 (.bin) AND Nemotron-3.5-ASR-Streaming-0.6B (.gguf):
//   - NeMo GPU Log-Mel + per-feature mean/std normalization (Parakeet) or raw log (Nemotron)
//   - 3-stage 8x Conv2d Subsampling (Stage 0 Conv2d 1->256 k3s2 + ReLU, Stage 1/2 DWConv2d k3s2 + PWConv2d + ReLU)
//     supporting BOTH symmetric (Parakeet) AND causal (Nemotron, pad l=2, r=1) + exact trailing-frame mask
//   - Sinusoidal Relative Positional Encoding generation directly on GPU ([pos_len, D])
//   - FastConformer QKV unpack + Prompt Kernel (Nemotron) + Pre-enc flatten [T, C, F] -> [T, C*F]
//   - GPU-Resident 2-layer LSTM (H=640, gate order [i,f,o,c] for Parakeet OR [i,f,g,o] for Nemotron)
//   - GPU-Resident Joint MLP (ReLU(enc_proj[t] + pred_proj) -> vocab logits + top-k/argmax, ZERO CPU FP32 matvec!)
// Zero spills, 0 B stack, SASS LDL=0/STL=0/STRONG.SM=0, -Wall -Wextra -Werror clean.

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

// 1. NeMo Log-Mel + Optional per-feature mean/std normalization over valid_frames
//    mel_in_out: [T, n_mels] row-major float (in-place!)
//    1 CTA (256 threads) per mel bin j in 0..n_mels-1
__global__ __launch_bounds__(256, 4)
void nemo_logmel_norm_kernel(
    float* __restrict__ mel,
    int T,
    int valid_frames,
    int n_mels,
    float log_guard,
    int do_norm) {

    const int m = static_cast<int>(blockIdx.x);
    if (m >= n_mels) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float sm[8];
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    // Step 1: log(x + guard) for all T frames, accumulate sum over valid_frames
    float sum = 0.0f;
    for (int t = tid; t < T; t += 256) {
        const float v = logf(fmaxf(mel[static_cast<size_t>(t) * n_mels + m], 0.0f) + log_guard);
        mel[static_cast<size_t>(t) * n_mels + m] = v;
        if (t < valid_frames) sum += v;
    }
    if (!do_norm || valid_frames <= 1) return;

    sum = warp_sum(sum);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = s / static_cast<float>(valid_frames);
    }
    __syncthreads();
    const float mean = sm[0];
    __syncthreads();

    float sq = 0.0f;
    for (int t = tid; t < valid_frames; t += 256) {
        const float d = mel[static_cast<size_t>(t) * n_mels + m] - mean;
        sq = fmaf(d, d, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sm[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = 1.0f / (sqrtf(s / static_cast<float>(valid_frames - 1)) + 1e-5f);
    }
    __syncthreads();
    const float inv_std = sm[0];

    for (int t = tid; t < T; t += 256) {
        mel[static_cast<size_t>(t) * n_mels + m] = (mel[static_cast<size_t>(t) * n_mels + m] - mean) * inv_std;
    }
}

// 2. Stage-0 Subsampling Conv2d: input [H=T, W=F] float -> output [OH, OW, C=256] FP16 + ReLU
//    Weight layout (ggml [KW=3, KH=3, IC=1, OC=256]): w[oc * 9 + kh * 3 + kw]
//    Symmetric pad: pad_l=1, pad_r=1 (OH=(H+2-3)/2+1, OW=(W+2-3)/2+1)
//    Causal pad:    pad_l=2, pad_r=1 (OH=(H+3-3)/2+1, OW=(W+3-3)/2+1)
__global__ __launch_bounds__(256, 4)
void sub_conv0_k3s2_relu_kernel(
    const float* __restrict__ in,       // [H, W]
    const float* __restrict__ w,        // [OC, 3, 3]
    const float* __restrict__ b,        // [OC]
    __half*      __restrict__ out,      // [OH, OW, OC]
    int H, int W, int valid_H,
    int OH, int OW, int OC,
    int pad_l) {

    const size_t total = static_cast<size_t>(OH) * static_cast<size_t>(OW) * static_cast<size_t>(OC);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx % static_cast<size_t>(OC));
    const size_t hw = idx / static_cast<size_t>(OC);
    const int ow = static_cast<int>(hw % static_cast<size_t>(OW));
    const int oh = static_cast<int>(hw / static_cast<size_t>(OW));

    const float* wp = w + static_cast<size_t>(oc) * 9;
    float acc = b[oc];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = oh * 2 + kh - pad_l;
        if (ih >= 0 && ih < valid_H && ih < H) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = ow * 2 + kw - pad_l;
                if (iw >= 0 && iw < W) {
                    acc = fmaf(in[static_cast<size_t>(ih) * W + iw], wp[kh * 3 + kw], acc);
                }
            }
        }
    }
    out[idx] = __float2half(fmaxf(acc, 0.0f));
}

// 3. Stage-1/2 Depthwise Conv2d (k=3, s=2, groups=C=256): [H, W, C] FP16 -> [OH, OW, C] FP16
//    Weight layout (ggml [KW=3, KH=3, 1, C]): w[c * 9 + kh * 3 + kw]
__global__ __launch_bounds__(256, 4)
void sub_dwconv_k3s2_kernel(
    const __half* __restrict__ in,      // [H, W, C]
    const float*  __restrict__ w,       // [C, 3, 3]
    const float*  __restrict__ b,       // [C]
    __half*       __restrict__ out,     // [OH, OW, C]
    int H, int W, int valid_H,
    int OH, int OW, int C,
    int pad_l) {

    const size_t total = static_cast<size_t>(OH) * static_cast<size_t>(OW) * static_cast<size_t>(C);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int c  = static_cast<int>(idx % static_cast<size_t>(C));
    const size_t hw = idx / static_cast<size_t>(C);
    const int ow = static_cast<int>(hw % static_cast<size_t>(OW));
    const int oh = static_cast<int>(hw / static_cast<size_t>(OW));

    const float* wp = w + static_cast<size_t>(c) * 9;
    float acc = b[c];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        const int ih = oh * 2 + kh - pad_l;
        if (ih >= 0 && ih < valid_H && ih < H) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = ow * 2 + kw - pad_l;
                if (iw >= 0 && iw < W) {
                    acc = fmaf(__half2float(in[(static_cast<size_t>(ih) * W + iw) * C + c]), wp[kh * 3 + kw], acc);
                }
            }
        }
    }
    out[idx] = __float2half(acc);
}

// 4. In-place ReLU on FP16 tensor
__global__ __launch_bounds__(256, 4)
void relu_f16_kernel(__half* __restrict__ x, size_t total) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx < total) {
        const float v = __half2float(x[idx]);
        x[idx] = __float2half(fmaxf(v, 0.0f));
    }
}

// 5. Subsampling flatten transpose: [OH=T, OW=F, C=256] FP16 -> [T, C*F] FP16 (channel-major [c, f] = ggml [f, c]!)
//    Verify ggml flatten order (whisper.cpp/src/parakeet.cpp line 1590):
//      cur is [freq=F, time=T, chan=C] -> permute(0, 2, 1) -> [freq=F, chan=C, time=T] -> reshape(F*C, T)!
//      So within frame t, element index is `c * F + f` (freq fastest, chan slower)!
__global__ __launch_bounds__(256, 4)
void sub_flatten_cf_kernel(
    const __half* __restrict__ in_hwc,   // [T, F, C]
    __half*       __restrict__ out_tcf,  // [T, C, F] -> [T, C*F]
    int T, int F, int C) {

    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(F) * static_cast<size_t>(C);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int f  = static_cast<int>(idx % static_cast<size_t>(F));
    const size_t tc = idx / static_cast<size_t>(F);
    const int c  = static_cast<int>(tc % static_cast<size_t>(C));
    const int t  = static_cast<int>(tc / static_cast<size_t>(C));
    out_tcf[idx] = in_hwc[(static_cast<size_t>(t) * F + f) * C + c];
}

// 6. Generate Sinusoidal Relative Positional Encoding [pos_len, D] FP16 directly on GPU!
//    Matches NeMo / Parakeet / Nemotron exact formula:
//      pos = (center - p) where center = (pos_len - 1) / 2
//      div_term[i] = exp(-log(10000.0) * (2*i) / D)
//      pe[p, 2*i]   = sin(pos * div_term[i])
//      pe[p, 2*i+1] = cos(pos * div_term[i])
__global__ __launch_bounds__(256, 4)
void gen_rel_pos_enc_f16_kernel(__half* __restrict__ pe, int pos_len, int D) {
    const int half_d = D >> 1;
    const size_t total = static_cast<size_t>(pos_len) * static_cast<size_t>(half_d);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int p = static_cast<int>(idx / static_cast<size_t>(half_d));
    const int i = static_cast<int>(idx - static_cast<size_t>(p) * static_cast<size_t>(half_d));
    const float center = static_cast<float>((pos_len - 1) >> 1);
    const float pos    = center - static_cast<float>(p);
    const float freq   = expf(-9.210340371976184f * static_cast<float>(2 * i) / static_cast<float>(D));
    const float angle  = pos * freq;
    float s, c;
    __sincosf(angle, &s, &c);
    *reinterpret_cast<__half2*>(pe + static_cast<size_t>(p) * D + 2 * i) = __floats2half2_rn(s, c);
}

// 7. Nemotron Prompt Kernel Input Builder: concat [enc_out(T, D), one_hot(T, P)] -> [T, D+P] FP16
__global__ __launch_bounds__(256, 4)
void build_prompt_input_f16_kernel(
    const __half* __restrict__ enc_out,
    __half*       __restrict__ out,
    int T, int D, int P, int prompt_idx) {

    const int IN = D + P;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(IN);
    const size_t idx   = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<size_t>(IN));
    const int c = static_cast<int>(idx - static_cast<size_t>(t) * static_cast<size_t>(IN));
    if (c < D) {
        out[idx] = enc_out[static_cast<size_t>(t) * D + c];
    } else {
        out[idx] = __float2half((c - D == prompt_idx) ? 1.0f : 0.0f);
    }
}

// 8. GPU-Resident LSTM Single-Layer Step (H=640, 4*H=2560 gates -> 1 launch for BOTH W_ih*x + W_hh*h + bias + gates + state update!)
//    gate_mode == 0: Parakeet .bin order [i, f, o, c]
//    gate_mode == 1: PyTorch / Nemotron .gguf order [i, f, g, o]
//    Uses 1 CTA per 4 gate rows for matvec -> 2 tiny kernels: (a) fused dual GEMV [W_ih, W_hh] -> gates[4H], (b) LSTM gate update -> h_new, c_new!
__global__ __launch_bounds__(128, 8)
void lstm_dual_gemv_f16_kernel(
    const __half* __restrict__ x,      // [H]
    const __half* __restrict__ h_in,   // [H]
    const __half* __restrict__ W_ih,   // [4H, H]
    const __half* __restrict__ W_hh,   // [4H, H]
    const float*  __restrict__ bias,   // [4H] (folded b_ih + b_hh)
    float*        __restrict__ gates,  // [4H]
    int H) {

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    if (row >= 4 * H) return;

    const int H8 = H >> 3;
    const uint4* x8   = reinterpret_cast<const uint4*>(x);
    const uint4* h8   = reinterpret_cast<const uint4*>(h_in);
    const uint4* wih8 = reinterpret_cast<const uint4*>(W_ih + static_cast<size_t>(row) * H);
    const uint4* whh8 = reinterpret_cast<const uint4*>(W_hh + static_cast<size_t>(row) * H);

    float acc = 0.0f;
    for (int i = lane; i < H8; i += 32) {
        const uint4 xv = x8[i], hv = h8[i], wiv = wih8[i], whv = whh8[i];
        const __half2* xh  = reinterpret_cast<const __half2*>(&xv);
        const __half2* hh  = reinterpret_cast<const __half2*>(&hv);
        const __half2* wih = reinterpret_cast<const __half2*>(&wiv);
        const __half2* whh = reinterpret_cast<const __half2*>(&whv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf  = __half22float2(xh[j]);
            const float2 hf  = __half22float2(hh[j]);
            const float2 wif = __half22float2(wih[j]);
            const float2 whf = __half22float2(whh[j]);
            acc = fmaf(xf.x, wif.x, acc);
            acc = fmaf(xf.y, wif.y, acc);
            acc = fmaf(hf.x, whf.x, acc);
            acc = fmaf(hf.y, whf.y, acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) gates[row] = acc + bias[row];
}

__global__ __launch_bounds__(256, 4)
void lstm_gate_update_kernel(
    const float* __restrict__ gates,   // [4H]
    const float* __restrict__ c_in,    // [H]
    float*       __restrict__ c_out,   // [H]
    __half*      __restrict__ h_out,   // [H]
    int H,
    int gate_mode) {

    const int d = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (d >= H) return;
    const float gi = 1.0f / (1.0f + expf(-gates[0 * H + d]));
    const float gf = 1.0f / (1.0f + expf(-gates[1 * H + d]));
    float go, gc;
    if (gate_mode == 0) {
        // Parakeet .bin: [i, f, o, c]
        go = 1.0f / (1.0f + expf(-gates[2 * H + d]));
        gc = tanhf(gates[3 * H + d]);
    } else {
        // PyTorch / Nemotron .gguf: [i, f, g, o]
        gc = tanhf(gates[2 * H + d]);
        go = 1.0f / (1.0f + expf(-gates[3 * H + d]));
    }
    const float cn = fmaf(gf, c_in[d], gi * gc);
    c_out[d] = cn;
    h_out[d] = __float2half(go * tanhf(cn));
}

// 9. Fused Joint ReLU(enc_proj[t] + pred_proj) -> joint_in [H] FP16
__global__ __launch_bounds__(256, 4)
void joint_add_relu_f16_kernel(
    const __half* __restrict__ enc_proj_t,
    const __half* __restrict__ pred_proj,
    __half*       __restrict__ out,
    int H) {

    const int d = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (d >= H) return;
    const float v = __half2float(enc_proj_t[d]) + __half2float(pred_proj[d]);
    out[d] = __float2half(fmaxf(v, 0.0f));
}

// 10. GPU Joint Output GEMV + Split Argmax for TDT (token_count = V+1, num_dur = 5) or RNN-T (num_dur = 0)
//     Supports optional blank_penalty (subtracted from blank_id logit) for WER calibration!
__global__ __launch_bounds__(256, 1)
void tdt_rnnt_argmax_kernel(
    const float* __restrict__ logits,
    int token_count,
    int num_dur,
    int blank_id,
    float blank_penalty,
    int32_t* __restrict__ out_pair) {  // [0]=best_tok, [1]=best_dur_idx

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float best_v = -1e30f;
    int32_t best_i = blank_id;
    for (int i = tid; i < token_count; i += 256) {
        float v = logits[i];
        if (i == blank_id) v -= blank_penalty;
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
        best_i = (lane < 8) ? s_idx[lane] : blank_id;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            out_pair[0] = best_i;
            int32_t best_d = 0;
            if (num_dur > 0) {
                float bd = logits[token_count];
                for (int d = 1; d < num_dur; ++d) {
                    if (logits[token_count + d] > bd) { bd = logits[token_count + d]; best_d = d; }
                }
            }
            out_pair[1] = best_d;
        }
    }
}

// 11. GPU Log-Softmax + Top-K (K <= 8) for GPU-Resident TDT/RNN-T Beam Search!
//     Computes exact log_softmax over [0..token_count-1], extracts top-8 (tok_id, logp) + blank_logp + dur_logps[5]
//     -> copies ONLY 88 bytes D2H instead of 52,352 bytes (600x smaller D2H!!)!
__global__ __launch_bounds__(256, 1)
void tdt_rnnt_logsoftmax_topk_kernel(
    const float* __restrict__ logits,
    int token_count,
    int num_dur,
    int blank_id,
    float blank_penalty,
    float*   __restrict__ out_top_logp,   // [8]
    int32_t* __restrict__ out_top_id,     // [8]
    float*   __restrict__ out_blank_logp, // [1]
    float*   __restrict__ out_dur_logp) { // [5]

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    // 1. Max over token logits
    float lmax = -1e30f;
    for (int i = tid; i < token_count; i += 256) {
        float v = logits[i];
        if (i == blank_id) v -= blank_penalty;
        lmax = fmaxf(lmax, v);
    }
    lmax = warp_max(lmax);
    if (lane == 0) s_val[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float gm = (lane < 8) ? s_val[lane] : -1e30f;
        gm = warp_max(gm);
        if (lane == 0) s_val[0] = gm;
    }
    __syncthreads();
    const float gmax = s_val[0];
    __syncthreads();

    // 2. Log-sum-exp
    float lsum = 0.0f;
    for (int i = tid; i < token_count; i += 256) {
        float v = logits[i];
        if (i == blank_id) v -= blank_penalty;
        lsum += expf(v - gmax);
    }
    lsum = warp_sum(lsum);
    if (lane == 0) s_val[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float gs = (lane < 8) ? s_val[lane] : 0.0f;
        gs = warp_sum(gs);
        if (lane == 0) {
            const float lse = gmax + logf(fmaxf(gs, 1e-20f));
            s_val[0] = lse;
            out_blank_logp[0] = (logits[blank_id] - blank_penalty) - lse;
            if (num_dur > 0) {
                float dm = logits[token_count];
                for (int d = 1; d < num_dur; ++d) dm = fmaxf(dm, logits[token_count + d]);
                float ds = 0.0f;
                for (int d = 0; d < num_dur; ++d) ds += expf(logits[token_count + d] - dm);
                const float dlse = dm + logf(fmaxf(ds, 1e-20f));
                for (int d = 0; d < num_dur; ++d) out_dur_logp[d] = logits[token_count + d] - dlse;
            }
        }
    }
    __syncthreads();
    const float lse = s_val[0];
    __syncthreads();

    // 3. Extract top-8 NON-BLANK tokens cleanly (8 quick passes, ~2 us!)
    __shared__ int32_t picked[8];
    for (int k = 0; k < 8; ++k) {
        float bv = -1e30f;
        int32_t bi = -1;
        for (int i = tid; i < token_count; i += 256) {
            if (i == blank_id) continue;
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (i == picked[p]) { skip = true; break; }
            }
            if (!skip) {
                const float v = logits[i];
                if (v > bv) { bv = v; bi = i; }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? s_val[lane] : -1e30f;
            bi = (lane < 8) ? s_idx[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                picked[k]       = bi;
                out_top_id[k]   = bi;
                out_top_logp[k] = bv - lse;
            }
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" {

int fc_nemo_logmel_norm(float* mel, int T, int valid_frames, int n_mels, float log_guard, int do_norm, void* stream) {
    nemo_logmel_norm_kernel<<<n_mels, 256, 0, static_cast<cudaStream_t>(stream)>>>(mel, T, valid_frames, n_mels, log_guard, do_norm);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_sub_conv0_k3s2_relu(const float* in, const float* w, const float* b, __half* out,
                           int H, int W, int valid_H, int OH, int OW, int OC, int pad_l, void* stream) {
    size_t tot = static_cast<size_t>(OH) * OW * OC;
    sub_conv0_k3s2_relu_kernel<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        in, w, b, out, H, W, valid_H, OH, OW, OC, pad_l);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_sub_dwconv_k3s2(const __half* in, const float* w, const float* b, __half* out,
                       int H, int W, int valid_H, int OH, int OW, int C, int pad_l, void* stream) {
    size_t tot = static_cast<size_t>(OH) * OW * C;
    sub_dwconv_k3s2_kernel<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        in, w, b, out, H, W, valid_H, OH, OW, C, pad_l);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_relu_f16(__half* x, size_t total, void* stream) {
    if (total == 0) return 0;
    relu_f16_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, total);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_sub_flatten_cf(const __half* in_hwc, __half* out_tcf, int T, int F, int C, void* stream) {
    size_t tot = static_cast<size_t>(T) * F * C;
    sub_flatten_cf_kernel<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        in_hwc, out_tcf, T, F, C);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_gen_rel_pos_enc_f16(__half* pe, int pos_len, int D, void* stream) {
    size_t tot = static_cast<size_t>(pos_len) * (D >> 1);
    gen_rel_pos_enc_f16_kernel<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(pe, pos_len, D);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_build_prompt_input_f16(const __half* enc_out, __half* out, int T, int D, int P, int prompt_idx, void* stream) {
    size_t tot = static_cast<size_t>(T) * (D + P);
    build_prompt_input_f16_kernel<<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        enc_out, out, T, D, P, prompt_idx);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_lstm_step_f16(const __half* x, const __half* h_in, const float* c_in,
                     const __half* W_ih, const __half* W_hh, const float* bias,
                     float* tmp_gates, float* c_out, __half* h_out, int H, int gate_mode, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    lstm_dual_gemv_f16_kernel<<<(4 * H + 3) / 4, 128, 0, s>>>(x, h_in, W_ih, W_hh, bias, tmp_gates, H);
    lstm_gate_update_kernel<<<(H + 255) / 256, 256, 0, s>>>(tmp_gates, c_in, c_out, h_out, H, gate_mode);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_joint_add_relu_f16(const __half* enc_proj_t, const __half* pred_proj, __half* out, int H, void* stream) {
    joint_add_relu_f16_kernel<<<(H + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(enc_proj_t, pred_proj, out, H);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_tdt_rnnt_argmax(const float* logits, int token_count, int num_dur, int blank_id, float blank_penalty, int32_t* out_pair, void* stream) {
    tdt_rnnt_argmax_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, token_count, num_dur, blank_id, blank_penalty, out_pair);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

int fc_tdt_rnnt_logsoftmax_topk(const float* logits, int token_count, int num_dur, int blank_id, float blank_penalty,
                                float* out_top_logp, int32_t* out_top_id, float* out_blank_logp, float* out_dur_logp, void* stream) {
    tdt_rnnt_logsoftmax_topk_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, token_count, num_dur, blank_id, blank_penalty, out_top_logp, out_top_id, out_blank_logp, out_dur_logp);
    cudaError_t e = cudaGetLastError(); return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

}  // extern "C"
