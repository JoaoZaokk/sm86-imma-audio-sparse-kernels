// SPDX-License-Identifier: Apache-2.0
// Pure C ABI CUTLASS 2:4 Structured Sparse Tensor Core GEMM wrappers for sm_80/sm_86.
// Zero PyTorch C++ ABI dependency (uses CUTLASS BSD-3-Clause headers only).
// Includes BF16 (mma.m16n8k32), INT8 (mma.m16n8k64), and pair-wise INT4 (mma.m16n8k128).
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_sparse.h>

namespace {

template <typename TBShape, typename WarpShape, int kStages>
struct Bf16Sp24Cfg {
    using Element = cutlass::bfloat16_t;
    using ElementAcc = float;
    using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        Element, 128 / cutlass::sizeof_bits<Element>::value, ElementAcc, ElementAcc>;
    using Gemm = cutlass::gemm::device::SparseGemm<
        Element, cutlass::layout::RowMajor,
        Element, cutlass::layout::RowMajor,
        Element, cutlass::layout::RowMajor,
        ElementAcc,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        TBShape, WarpShape, InstructionShape,
        EpilogueOp,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<3>,
        kStages>;

    static int64_t smem() { return static_cast<int64_t>(sizeof(typename Gemm::GemmKernel::SharedStorage)); }

    static int run(
        const void* a, const void* b, const void* meta, void* d, void* workspace,
        size_t ws_bytes, int m, int n, int k, cudaStream_t st) {
        using G = Gemm;
        using ElementE = typename G::ElementE;
        using LayoutE = typename G::LayoutE;
        const int meta_ncols = k / G::kSparse / G::kElementsPerElementE;

        cutlass::gemm::GemmCoord problem(m, n, k);
        auto ref_a = cutlass::TensorRef<Element, cutlass::layout::RowMajor>(
            const_cast<Element*>(static_cast<const Element*>(a)), cutlass::layout::RowMajor(k / G::kSparse));
        auto ref_b = cutlass::TensorRef<Element, cutlass::layout::RowMajor>(
            const_cast<Element*>(static_cast<const Element*>(b)), cutlass::layout::RowMajor(n));
        auto ref_d = cutlass::TensorRef<Element, cutlass::layout::RowMajor>(
            static_cast<Element*>(d), cutlass::layout::RowMajor(n));
        auto ref_e = cutlass::TensorRef<ElementE, LayoutE>(
            const_cast<ElementE*>(static_cast<const ElementE*>(meta)), LayoutE::packed({m, meta_ncols}));

        typename G::Arguments args{problem, ref_a, ref_b, ref_d, ref_d, ref_e, {ElementAcc(1), ElementAcc(0)}, 1};
        G op;
        if (op.can_implement(args) != cutlass::Status::kSuccess) return -10;
        if (G::get_workspace_size(args) > ws_bytes) return -11;
        if (op.initialize(args, workspace, st) != cutlass::Status::kSuccess) return -12;
        if (op.run(st) != cutlass::Status::kSuccess) return -13;
        return (cudaGetLastError() == cudaSuccess) ? 0 : -14;
    }

    static size_t query_ws(int m, int n, int k) {
        using G = Gemm;
        cutlass::gemm::GemmCoord problem(m, n, k);
        typename G::Arguments args{problem, {}, {}, {}, {}, {}, {ElementAcc(1), ElementAcc(0)}, 1};
        return G::get_workspace_size(args);
    }
};

template <typename Elem, typename ElemAcc, typename TBShape, typename WarpShape,
          typename InstShape, int kStages>
struct IntSp24Cfg {
    using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
        ElemAcc, 128 / cutlass::sizeof_bits<ElemAcc>::value, ElemAcc, float>;
    using Gemm = cutlass::gemm::device::SparseGemm<
        Elem, cutlass::layout::RowMajor,
        Elem, cutlass::layout::ColumnMajor,
        ElemAcc, cutlass::layout::RowMajor,
        ElemAcc,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        TBShape, WarpShape, InstShape,
        EpilogueOp,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<3>,
        kStages>;

    static int64_t smem() { return static_cast<int64_t>(sizeof(typename Gemm::GemmKernel::SharedStorage)); }

    static void fill_params(int64_t* out4) {
        out4[0] = static_cast<int64_t>(Gemm::kSparse);
        out4[1] = static_cast<int64_t>(Gemm::kElementsPerElementE);
        out4[2] = static_cast<int64_t>(sizeof(typename Gemm::ElementE));
        out4[3] = static_cast<int64_t>(cutlass::sizeof_bits<Elem>::value);
    }

    static int run(
        const void* a, const void* b, const void* meta, void* d, void* workspace,
        size_t ws_bytes, int m, int n, int k, cudaStream_t st) {
        using G = Gemm;
        using ElementE = typename G::ElementE;
        using LayoutE = typename G::LayoutE;
        const int meta_ncols = k / G::kSparse / G::kElementsPerElementE;

        cutlass::gemm::GemmCoord problem(m, n, k);
        auto ref_a = cutlass::TensorRef<Elem, cutlass::layout::RowMajor>(
            const_cast<Elem*>(static_cast<const Elem*>(a)), cutlass::layout::RowMajor(k / G::kSparse));
        auto ref_b = cutlass::TensorRef<Elem, cutlass::layout::ColumnMajor>(
            const_cast<Elem*>(static_cast<const Elem*>(b)), cutlass::layout::ColumnMajor(k));
        auto ref_d = cutlass::TensorRef<ElemAcc, cutlass::layout::RowMajor>(
            static_cast<ElemAcc*>(d), cutlass::layout::RowMajor(n));
        auto ref_e = cutlass::TensorRef<ElementE, LayoutE>(
            const_cast<ElementE*>(static_cast<const ElementE*>(meta)), LayoutE::packed({m, meta_ncols}));

        typename G::Arguments args{problem, ref_a, ref_b, ref_d, ref_d, ref_e, {1, 0}, 1};
        G op;
        if (op.can_implement(args) != cutlass::Status::kSuccess) return -10;
        if (G::get_workspace_size(args) > ws_bytes) return -11;
        if (op.initialize(args, workspace, st) != cutlass::Status::kSuccess) return -12;
        if (op.run(st) != cutlass::Status::kSuccess) return -13;
        return (cudaGetLastError() == cudaSuccess) ? 0 : -14;
    }

    static size_t query_ws(int m, int n, int k) {
        using G = Gemm;
        cutlass::gemm::GemmCoord problem(m, n, k);
        typename G::Arguments args{problem, {}, {}, {}, {}, {}, {1, 0}, 1};
        return G::get_workspace_size(args);
    }
};

using BF16_256x128s4 = Bf16Sp24Cfg<cutlass::gemm::GemmShape<256, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 4>;
using BF16_256x128s2 = Bf16Sp24Cfg<cutlass::gemm::GemmShape<256, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 2>;
using BF16_128x128s3 = Bf16Sp24Cfg<cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using BF16_128x128s2 = Bf16Sp24Cfg<cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 2>;

using S8_128x128s3 = IntSp24Cfg<int8_t, int32_t, cutlass::gemm::GemmShape<128, 128, 128>,
                                cutlass::gemm::GemmShape<64, 64, 128>, cutlass::gemm::GemmShape<16, 8, 64>, 3>;
using S8_128x128s2 = IntSp24Cfg<int8_t, int32_t, cutlass::gemm::GemmShape<128, 128, 128>,
                                cutlass::gemm::GemmShape<64, 64, 128>, cutlass::gemm::GemmShape<16, 8, 64>, 2>;
using S4_128x128s3 = IntSp24Cfg<cutlass::int4b_t, int32_t, cutlass::gemm::GemmShape<128, 128, 256>,
                                cutlass::gemm::GemmShape<64, 64, 256>, cutlass::gemm::GemmShape<16, 8, 128>, 3>;
using S4_128x128s2 = IntSp24Cfg<cutlass::int4b_t, int32_t, cutlass::gemm::GemmShape<128, 128, 256>,
                                cutlass::gemm::GemmShape<64, 64, 256>, cutlass::gemm::GemmShape<16, 8, 128>, 2>;

}  // namespace

extern "C" {

int64_t sp24_bf16_smem_bytes(int cfg) {
    switch (cfg) {
        case 0: return BF16_256x128s4::smem();
        case 1: return BF16_256x128s2::smem();
        case 2: return BF16_128x128s3::smem();
        case 3: return BF16_128x128s2::smem();
        default: return -1;
    }
}

int64_t sp24_int_smem_bytes(int cfg) {
    switch (cfg) {
        case 0: return S8_128x128s3::smem();
        case 1: return S8_128x128s2::smem();
        case 2: return S4_128x128s3::smem();
        case 3: return S4_128x128s2::smem();
        default: return -1;
    }
}

int sp24_int_params(int cfg, int64_t* out4) {
    if (!out4) return -1;
    switch (cfg) {
        case 0: S8_128x128s3::fill_params(out4); return 0;
        case 1: S8_128x128s2::fill_params(out4); return 0;
        case 2: S4_128x128s3::fill_params(out4); return 0;
        case 3: S4_128x128s2::fill_params(out4); return 0;
        default: return -2;
    }
}

size_t sp24_bf16_workspace_size(int cfg, int m, int n, int k) {
    switch (cfg) {
        case 0: return BF16_256x128s4::query_ws(m, n, k);
        case 1: return BF16_256x128s2::query_ws(m, n, k);
        case 2: return BF16_128x128s3::query_ws(m, n, k);
        case 3: return BF16_128x128s2::query_ws(m, n, k);
        default: return 0;
    }
}

size_t sp24_int_workspace_size(int cfg, int m, int n, int k) {
    switch (cfg) {
        case 0: return S8_128x128s3::query_ws(m, n, k);
        case 1: return S8_128x128s2::query_ws(m, n, k);
        case 2: return S4_128x128s3::query_ws(m, n, k);
        case 3: return S4_128x128s2::query_ws(m, n, k);
        default: return 0;
    }
}

int sp24_bf16_mm(
    const void* a, const void* b, const void* meta, void* d,
    void* workspace, size_t ws_bytes, int m, int n, int k, int cfg, void* stream) {
    auto st = static_cast<cudaStream_t>(stream);
    switch (cfg) {
        case 0: return BF16_256x128s4::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        case 1: return BF16_256x128s2::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        case 2: return BF16_128x128s3::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        case 3: return BF16_128x128s2::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        default: return -2;
    }
}

int sp24_int_mm(
    const void* a, const void* b, const void* meta, void* d,
    void* workspace, size_t ws_bytes, int m, int n, int k, int cfg, void* stream) {
    auto st = static_cast<cudaStream_t>(stream);
    switch (cfg) {
        case 0: return S8_128x128s3::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        case 1: return S8_128x128s2::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        case 2: return S4_128x128s3::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        case 3: return S4_128x128s2::run(a, b, meta, d, workspace, ws_bytes, m, n, k, st);
        default: return -2;
    }
}

}  // extern "C"
