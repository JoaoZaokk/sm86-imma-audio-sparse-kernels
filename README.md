---
license: apache-2.0
library_name: kernels
tags:
  - fused-kernels
  - pytorch
  - cuda
  - kernels
  - sm86
  - ampere
  - imma
  - int4
  - int8
  - sparse-2-4
  - cutlass
  - flash-attention
  - audio
  - whisper
  - fastconformer
  - tts
---

# sm86-imma-audio-sparse-kernels

Standalone, zero-PyTorch-C++-ABI CUDA kernel suite (`build/torch-cuda/` noarch `ctypes` backend) combining five verified kernel families built and benchmarked on **NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs)**:

1. **IMMA INT4/INT8 + Fused LM-Head Argmax + R-FWHT + ShortConv-7** (`mma.sync.aligned.m16n8k64.s4.s4`, `mma.sync.aligned.m16n8k32.s8.s8`, wave-filling `64x64` + Split-K `1/2/4`, zero-logit-traffic fused LM-head argmax with active-vocab trim & optional `inv_perm` LUT, orthogonal Rademacher FWHT-256/2048 packers, tiled ShortConv-7 prefill & ring decode)
2. **Cortex Varlen FlashAttention + FP32-Epilogue HMMA GEMM + Fused Norms/Activations** (varlen `cu_seqlens` FlashAttention for `D=32` exact FP32 ALiBi, `D=64` FP16, `D=256` SWA GQA BF16, `D=512` Global GQA BF16; FP16 HMMA GEMM with fused FP32 epilogues `bias_f16`/`bias_gelu_f16`/`bias_f32`; Small-M Split-K BF16 & SoA-`Q8_0` HMMA GEMMs; fused RMSNorm, GeGLU, PostNorm+Res+PreNorm, Res+LayerNorm)
3. **Fish TTS Audio Kernels** (DAC Vocoder `Snake1d` in vectorized `bf16x2`, scalar `bf16`, `fp16`, `fp32`; standalone W4A16 group-128 packer + zero-splitK GEMV for `M=1,2,4` with optional fused residual add)
4. **ASR / Speech Kernels** (`fa_d64_sm86_launch` non-causal/causal BLHD FlashAttention, `relpos_fa_d128_sm86_launch`, Conformer/Whisper/FastConformer fused LayerNorm/GELU/SiLU/DWConv/QKV-unpack/quantize/GEMV/TDT-RNNT argmax/Whisper argmax ops)
5. **2:4 Structured Sparse Tensor Core GEMMs** (CUTLASS `SparseGemm` pure C ABI in `libsp24_sm86.so`: BF16 `m16n8k32`, INT8 `m16n8k64`, and pair-wise INT4 `m16n8k128` at **2.5 bits/weight** — with compiler-computed `sizeof(SharedStorage)` query showing why `256x128x64 s4` exceeds `sm_86`'s 101,376 B dynamic shared-memory cap)

## Installation & Usage

```python
import torch
from kernels import get_kernel

k = get_kernel(
    "JoaoZaokk/sm86-imma-audio-sparse-kernels",
    revision="v1",
    trust_remote_code=True,
)

# Example: DAC Snake1d (BF16 vectorized bf16x2)
x = torch.randn((2, 256, 4096), dtype=torch.bfloat16, device="cuda")
alpha = torch.rand((256,), dtype=torch.float32, device="cuda") + 0.1
inv_a = 1.0 / (alpha + 1e-9)
y = torch.empty_like(x)
k.fish_dac_snake1d_bf16(x, alpha, inv_a, y, 2, 256, 4096)
```

Note: `libsm86_imma_audio_sparse.so` (12 MB) and `libsp24_sm86.so` (3.8 MB) link only against `libstdc++`, `libm`, `libgcc_s`, and `libc` (no `libtorch` or `libcudart.so` dependency).

## Build & Architecture Support

Compiled from `csrc/` with **`nvcc 13.5` (V13.5.79)**:

| Architecture | `libsm86_imma_audio_sparse.so` | `libsp24_sm86.so` | Verification Level |
|---|---|---|---|
| `sm_80` | Compiled (`EXIT=0`) | Compiled (`EXIT=0`) | Compile-verified |
| **`sm_86`** | **Compiled (`EXIT=0`)** | **Compiled (`EXIT=0`)** | **Hardware-verified (RTX 3090, 51/51 runnable checks PASS)** |
| `sm_89` | Compiled (`EXIT=0`) | Compiled (`EXIT=0`) | Compile-verified |
| `sm_90` | Compiled (`EXIT=0`) | Compiled (`EXIT=0`) | Compile-verified |
| `sm_120` (+ `compute_120` PTX) | Compiled (`EXIT=0`) | Compiled (`EXIT=0`) | Compile-verified |

## Measured Parity & Micro-Benchmarks (RTX 3090, `sm_86`)

Measured on `NVIDIA GeForce RTX 3090` (`sm_86`, 82 SMs, `shared_memory_per_block_optin = 101,376 B`), PyTorch `2.15.0+cu132`, CUDA runtime `13.2`, peak VRAM allocated `215.36 MiB`. Full JSON: [`benchmarks/bench_sm86.json`](benchmarks/bench_sm86.json).

| Family | Kernel | Shape | Status | Error / Parity | Latency (ms) | Throughput |
|---|---|---|---|---|---|---|
| IMMA | `imma_s8_gemm_64x64_sk1_rfwht2048` | `M=128,N=2048,K=2048` | PASS | `exact_max=0.0`, `cos=0.99993` | `0.02501` | `42.94 TOPS` |
| IMMA | `imma_s4_gemm_64x64_sk1_rfwht2048` | `M=128,N=2048,K=2048` | PASS | `exact_max=0.0`, `cos=0.977811` | `0.01573` | `68.27 TOPS` |
| IMMA | `imma_s8_gemm_64x64_tail_sk2` | `M=73,N=1024,K=512` | PASS | `exact_max=0.0` | — | — |
| IMMA | `imma_s4_gemm_64x64_tail_sk2` | `M=73,N=1024,K=512` | PASS | `exact_max=0.0` | — | — |
| IMMA | `imma_lmhead_argmax_s8` | `M=135,N_act=16111/16384,K=2048` | PASS | `0 mismatches` | `0.68561` | `13.21 TOPS` |
| IMMA | `imma_lmhead_argmax_s4` | `M=135,N_act=16111/16384,K=2048` | PASS | `0 mismatches` | `0.43186` | `20.98 TOPS` |
| IMMA | `imma_shortconv7_prefill_2048` | `L=128,D=2048,K=7` | PASS | `max_abs=0.00195` | `0.01763` | — |
| IMMA | `imma_shortconv7_decode_ring_2048_bf16` | `B=8,D=2048,K=7` | PASS | `max_abs=0.00391` | — | — |
| Cortex | `cortex_flash_attn_varlen_d32_alibi_f32` | `cu=[0,37,110,174],H=12,D=32` | PASS | `max_abs=0.00024` | `0.06408` | — |
| Cortex | `cortex_flash_attn_varlen_d64_f16` | `cu=[0,37,110,174],H=16,D=64` | PASS | `max_abs=0.00014` | `0.02202` | — |
| Cortex | `cortex_flash_attn_varlen_d256_swa_bf16` | `cu=[0,37,110,174],Hq=4,Hkv=2,D=256,swa=64` | PASS | `max_abs=0.00055` | `0.02527` | — |
| Cortex | `cortex_flash_attn_varlen_d512_global_bf16` | `cu=[0,37,110,174],Hq=4,Hkv=1,D=512` | PASS | `max_abs=0.00060` | `0.03316` | — |
| Cortex | `cortex_gemm_f16_epi_bias_f16` | `M=256,N=1024,K=1024` | PASS | `max_abs=0.003801` | `0.05241` | `10.24 TFLOPS` |
| Cortex | `cortex_gemm_f16_epi_bias_gelu_f16` | `M=256,N=1024,K=1024` | PASS | `max_abs=0.002534` | `0.05593` | `9.60 TFLOPS` |
| Cortex | `cortex_gemm_f16_epi_bias_f32` | `M=256,N=1024,K=1024` | PASS | `max_abs=0.000027` | `0.04819` | `11.14 TFLOPS` |
| Cortex | `cortex_gemm_bf16_smallm_splitk_sm86` | `M=32,N=512,K=1024` | PASS | `max_abs=0.01562` | `0.14475` | — |
| Cortex | `cortex_gemm_q8_0_soa_smallm_splitk_sm86` | `M=32,N=512,K=1024` | PASS | `max_abs=0.02532` | `0.01018` | — |
| Fish TTS | `fish_dac_snake1d_bf16x2` | `B=2,C=256,T=4096` | PASS | `max_abs=0.015619` | `0.02167` | `387.1 GB/s` |
| Fish TTS | `fish_dac_snake1d_bf16_scalar` | `B=2,C=256,T=4095` | PASS | `max_abs=0.015621` | `0.07639` | `109.8 GB/s` |
| Fish TTS | `fish_dac_snake1d_fp16` | `B=2,C=256,T=4096` | PASS | `max_abs=0.001952` | `0.02904` | `288.9 GB/s` |
| Fish TTS | `fish_dac_snake1d_fp32` | `B=2,C=256,T=4096` | PASS | `max_abs=0.000002` | `0.04295` | `390.7 GB/s` |
| Fish TTS | `fish_w4a16_g128_gemv_m1` | `M=1,N=2560,K=4096` | PASS | `max_abs=0.03906` | `0.01206` | `449.3 GB/s` |
| Fish TTS | `fish_w4a16_g128_gemv_m2` | `M=2,N=2560,K=4096` | PASS | `max_abs=0.04102` | `0.01507` | `360.5 GB/s` |
| Fish TTS | `fish_w4a16_g128_gemv_m4` | `M=4,N=2560,K=4096` | PASS | `max_abs=0.05469` | `0.02251` | `242.6 GB/s` |
| ASR | `fa_d64_sm86_causal0` | `B=2,H=8,L=128,D=64` (BLHD) | PASS | `max_abs=0.00004` | `0.01397` | — |
| ASR | `fa_d64_sm86_causal1` | `B=2,H=8,L=128,D=64` (BLHD) | PASS | `max_abs=0.00027` | `0.01661` | — |
| ASR | `sm86_gemv_f16_f32acc` | `N=512,K=1024` | PASS | `max_abs=0.000001` | — | — |
| Sparse 2:4 | `sp24_bf16_256x128x64_s4` | `M=1024,N=1024,K=1024` | SKIPPED | `139,264 B > 101,376 B sm_86 limit` | — | — |
| Sparse 2:4 | `sp24_bf16_256x128x64_s2` | `M=1024,N=1024,K=1024` | PASS | `max_abs=0.01562` | `0.05534` | `38.81 dense-equiv TFLOPS` |
| Sparse 2:4 | `sp24_bf16_128x128x64_s3` | `M=1024,N=1024,K=1024` | PASS | `max_abs=0.01562` | `0.02931` | `73.28 dense-equiv TFLOPS` |
| Sparse 2:4 | `sp24_bf16_128x128x64_s2` | `M=1024,N=1024,K=1024` | PASS | `max_abs=0.01562` | `0.03676` | `58.42 dense-equiv TFLOPS` |
| Sparse 2:4 | `sp24_int8_128x128x128_s3` | `M=1024,N=1024,K=1024` | PASS | `exact_max=0` | `0.01942` | `110.61 dense-equiv TOPS` |
| Sparse 2:4 | `sp24_int8_128x128x128_s2` | `M=1024,N=1024,K=1024` | PASS | `exact_max=0` | `0.02470` | `86.95 dense-equiv TOPS` |
| Sparse 2:4 | `sp24_int4_128x128x256_s3` | `M=1024,N=1024,K=1024` | PASS | `exact_max=0` | `0.01386` | `154.89 dense-equiv TOPS` |
| Sparse 2:4 | `sp24_int4_128x128x256_s2` | `M=1024,N=1024,K=1024` | PASS | `exact_max=0` | `0.01829` | `117.42 dense-equiv TOPS` |

Additional unit-tested kernels passing in `tests/test_and_bench.py`: `cortex_rmsnorm_bf16` (`D=512`, `max_abs=0.0`), `cortex_geglu_bf16`, `cortex_geglu_f32_to_f16`, `cortex_res_layernorm_f32_to_f16` (`D=384` and `D=1024`), `cortex_postnorm_res_prenorm_bf16` (`D=512`), `asr_fused_add_layernorm_f16`, `asr_fused_bias_gelu_f16`, `asr_fused_bias_silu_f16`, `asr_fused_layernorm_silu_f16`, `asr_quantize_row_f16_to_s8` (`cos=0.999973`), `asr_argmax_f32`, `fc_relu_f16`, `fc_joint_add_relu_f16`, `fc_tdt_rnnt_argmax`, `whisper_unpack_qkv_f16`, and `whisper_argmax_step`.

### Important Shape Contracts
- `cortex_rmsnorm_bf16` & `cortex_postnorm_res_prenorm_bf16`: fixed `D=512`.
- `cortex_res_layernorm_f32_to_f16`: `D=384` or `D=1024`.
- `cortex_flash_attn_varlen_d32_alibi_f32`: tile size `bq=4`.
- `cortex_flash_attn_varlen_d256_swa_bf16` / `d512_global_bf16`: tile size `bq=16`.
- `cortex_flash_attn_varlen_d64_f16`: tile size `bq=64`.
- `fa_d64_sm86_launch`: `[B, L, H, D]` (BLHD) layout.
- `sp24_int4_*`: pair-wise 2:4 structured sparsity (4 values / 2 kept pairs per group of 8, `kElementsPerElementE=32`, `sizeof(ElementE)=4`, **2.5 bits/weight**).

## Excluded Kernels (Honest Disclosure)

- **`squad1_lmhead_quant/lfm3_v3_quant.cuh`**: excluded — tightly coupled to model-specific persistent engine layouts (`N_LAYERS=24`, `D_MODEL=2048`, `D_FF=7680`, `VOCAB_SIZE=128000`) and `<cooperative_groups.h>` graph state.
- **`squad2_sparse_ffn/lfm3_sparse_ffn_sm86.cuh` & `lfm3_sparse_ffn_m8_hmma.cuh`**: excluded — depend on engine-specific `W4Matrix`/`PredLayerI8` structs and fixed model FFN dimensions.
- **Full `fish_engine_sm86.cu` autoregressive loop**: excluded — depends on an external engine header; only its standalone W4A16 group-128 GEMV kernel (paired with a standalone packer) and `fish_dac_sm86.cu` are included.
- **`sp24_bf16_256x128x64_s4` execution on `sm_86`**: compiler reports `139,264 B` `SharedStorage`, exceeding RTX 3090's `101,376 B` opt-in limit. Symbol remains queryable via `sp24_bf16_smem_bytes(0)`.
- **Legacy `lfm3_imma_kernels.cuh` (v1) & `lfm3_imma_kernels_v2.cuh` (v2)**: superseded by `lfm3_imma_kernels_v3.cuh`.
- **Internal `test_*.cu` / `bench_*.cu` harnesses** with external engine header dependencies.

## Licenses

- Original kernel code and Python bindings in this repository are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).
- `libsp24_sm86.so` (`csrc/sp24_sm86_capi.cu`) was compiled against upstream NVIDIA CUTLASS 4.8.0-dev headers (**BSD-3-Clause**). CUTLASS headers are not vendored in this repository; to rebuild `libsp24_sm86.so`, pass `-I<cutlass>/include`.

## Mirrors & Installation

- **GitHub (source + prebuilt `.so` Release `v1.0.0`):** https://github.com/JoaoZaokk/sm86-imma-audio-sparse-kernels
- **Hugging Face (`library_name: kernels`):** https://huggingface.co/JoaoZaokk/sm86-imma-audio-sparse-kernels

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

local_dir = snapshot_download("JoaoZaokk/sm86-imma-audio-sparse-kernels", revision="v1")
k = get_local_kernel(Path(local_dir))
```

> Note: published as a public `model` repository with `library_name: kernels` and `tags: [kernels]` because `repo_type="kernel"` repository creation is currently restricted on this HF account.
