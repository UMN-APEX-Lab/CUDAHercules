/**
 * Groth16 Zero-Knowledge Prover (BN254) — Hand-Written CUDA Placeholder
 *
 * Implement all custom BN254 scalar/base/extension-field arithmetic,
 * NTT / coset-NTT, and G1 / G2 Pippenger MSM kernels in this file and expose
 * the C ABI declared in groth16_api.h.
 */

#include <cstdio>
#include <cuda_runtime.h>

#include "groth16_api.h"

namespace {

char g_groth16_error[256] = "groth16 prover not initialized";

__global__ void groth16_placeholder_warmup_kernel() {}

void set_groth16_error(const char* msg) {
    std::snprintf(g_groth16_error, sizeof(g_groth16_error), "%s", msg ? msg : "unknown error");
}

}  // namespace

extern "C" int kh_groth16_init() {
    groth16_placeholder_warmup_kernel<<<1, 1>>>();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        set_groth16_error(cudaGetErrorString(err));
        return 1;
    }
    set_groth16_error("ok");
    return 0;
}

extern "C" void kh_groth16_shutdown() {}

extern "C" const char* kh_groth16_last_error() {
    return g_groth16_error;
}

extern "C" int kh_groth16_prove(
    const KhGroth16CircuitInput* input,
    KhGroth16ProofOutput* output) {
    (void)input;
    (void)output;
    set_groth16_error("kh_groth16_prove is not implemented in placeholder solution.cu");
    return 1;
}
