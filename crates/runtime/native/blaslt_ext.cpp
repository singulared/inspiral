// hipBLASLt's C++ extension (hipblaslt_ext) behind a C ABI for src/blaslt.rs: every algorithm the library has
// for a GEMM type, not only the heuristic's few, and an algorithm's stable index (the tuning's on-disk cache). Built by
// build.rs without linking hipBLASLt: src/blaslt.rs opens the library first (RTLD_GLOBAL, from the HIP runtime's
// directory), so these calls resolve to that one instance.
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <algorithm>
#include <cstring>
#include <vector>

extern "C" {

// Every algorithm for (opA, opB, A, B, C, D types, compute type): the first `cap` into `out`; returns how many exist,
// or -(status + 1) on failure.
int inspiral_lt_all_algos(hipblasLtHandle_t handle, int op_a, int op_b, int type_a, int type_b, int type_c, int type_d,
                          int compute, hipblasLtMatmulHeuristicResult_t* out, int cap) {
    std::vector<hipblasLtMatmulHeuristicResult_t> v;
    hipblasStatus_t s = hipblaslt_ext::getAllAlgos(
        handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, (hipblasOperation_t)op_a, (hipblasOperation_t)op_b,
        (hipDataType)type_a, (hipDataType)type_b, (hipDataType)type_c, (hipDataType)type_d,
        (hipblasComputeType_t)compute, v);
    if (s != HIPBLAS_STATUS_SUCCESS) return -(int)s - 1;
    int n = (int)std::min<size_t>(v.size(), (size_t)std::max(cap, 0));
    if (n > 0) std::memcpy(out, v.data(), (size_t)n * sizeof(*out));
    return (int)v.size();
}

// The algorithm's index (stable for a library version), or -1.
int inspiral_lt_index(hipblasLtMatmulAlgo_t* algo) { return hipblaslt_ext::getIndexFromAlgo(*algo); }

// The algorithm of index `index` into `out`: 0, or 1 if the library has none.
int inspiral_lt_from_index(hipblasLtHandle_t handle, int index, hipblasLtMatmulHeuristicResult_t* out) {
    std::vector<int> idx{index};
    std::vector<hipblasLtMatmulHeuristicResult_t> v;
    if (hipblaslt_ext::getAlgosFromIndex(handle, idx, v) != HIPBLAS_STATUS_SUCCESS || v.empty()) return 1;
    *out = v[0];
    return 0;
}

// Whether `algo` runs this problem (binding the problem into it, as the library requires before a matmul with an algo
// from getAllAlgos); its workspace into *workspace. Returns the status.
int inspiral_lt_supported(hipblasLtHandle_t handle, hipblasLtMatmulDesc_t desc, const void* alpha, hipblasLtMatrixLayout_t a,
                          hipblasLtMatrixLayout_t b, const void* beta, hipblasLtMatrixLayout_t c, hipblasLtMatrixLayout_t d,
                          hipblasLtMatmulAlgo_t* algo, size_t* workspace) {
    return (int)hipblaslt_ext::matmulIsAlgoSupported(handle, desc, alpha, a, b, beta, c, d, *algo, *workspace);
}

}
