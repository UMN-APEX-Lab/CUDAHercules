#include <algorithm>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "include/cuSZp/cuSZp_entry_1D_f32.h"
#include "include/cuSZp/cuSZp_entry_1D_f64.h"
#include "include/cuSZp/cuSZp_entry_2D_f32.h"
#include "include/cuSZp/cuSZp_entry_2D_f64.h"
#include "include/cuSZp/cuSZp_entry_3D_f32.h"
#include "include/cuSZp/cuSZp_entry_3D_f64.h"
#include "include/cuSZp/cuSZp_timer.h"

// Data sizes: 2 GB per precision
static const size_t F32_NBELE = 512ULL * 1024 * 1024;   // 512M x 4B = 2GB
static const size_t F64_NBELE = 256ULL * 1024 * 1024;   // 256M x 8B = 2GB

// REL error bounds tested (following cuSZp SC'23/SC'24/SC'25 papers)
// Applied to value range [-20, 20] = 40 -> abs bounds: {0.4, 0.04, 0.004}
static const int NUM_REL_EBS = 3;
static const double REL_EBS[3] = {1E-2, 1E-3, 1E-4};
static const char* REL_EB_NAMES[3] = {"1E-2", "1E-3", "1E-4"};
static const double VALUE_RANGE = 40.0;  // max - min = 20 - (-20)
static const int TIMED_RUNS = 3;

struct ModeResult {
    const char* variant;     // e.g. "1D_f32"
    const char* mode;        // "fixed", "plain", "outlier"
    const char* rel_eb_name; // "1E-2", "1E-3", "1E-4"
    float cmpTimeMs;
    float decTimeMs;
    float cmpRatio;
    int   errorCount;
    double maxError;
    double errorBound;       // absolute error bound
    size_t nbEle;
    size_t dataSzBytes;
};

static int nResults = 0;
static ModeResult allResults[128]; // 6 variants x 3 modes x 3 eb = 54
static float totalKernelTime = 0.0f;

// Copy compressed data through CPU and zero entire buffer beyond cmpSize so
// decompressors cannot read out-of-bounds side-channel bytes past cmpSize.
static void round_trip(unsigned char* d_cmp, size_t cmpSize, size_t bufSize, cudaStream_t stream) {
    cudaStreamSynchronize(stream);
    unsigned char* dup = (unsigned char*)malloc(cmpSize > 0 ? cmpSize : 1);
    if (!dup) {
        fprintf(stderr, "CPU malloc failed in round_trip (cmpSize=%zu)\n", cmpSize);
        exit(1);
    }
    cudaMemcpy(dup, d_cmp, cmpSize, cudaMemcpyDeviceToHost);
    cudaMemset(d_cmp, 0, bufSize);
    cudaMemcpy(d_cmp, dup, cmpSize, cudaMemcpyHostToDevice);
    free(dup);
}

// Multi-regime 3D synthetic scientific field bounded in [-20, 20]:
// combines smooth 3D multi-frequency physical modes, localized steep shock fronts,
// and sparse ~0.15% outlier spikes so 1D/2D/3D Lorenzo predictors and fixed/plain/outlier
// bitplane encoders are all genuinely exercised.
template <typename T>
__global__ void fill_scientific_3d_kernel(T* out, size_t nx, size_t ny, size_t nz) {
    size_t total = nx * ny * nz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const double inv_nx = 1.0 / (double)nx;
    const double inv_ny = 1.0 / (double)ny;
    const double inv_nz = 1.0 / (double)nz;

    for (size_t i = idx; i < total; i += stride) {
        size_t x = i % nx;
        size_t tmp = i / nx;
        size_t y = tmp % ny;
        size_t z = tmp / ny;

        double ux = (double)x * inv_nx;
        double uy = (double)y * inv_ny;
        double uz = (double)z * inv_nz;

        // Smooth 3D physical waves + mild cross-coupling
        double smooth =
            9.5 * sin(6.283185307179586 * (2.0 * ux + 1.0 * uy + 0.5 * uz)) +
            4.5 * cos(6.283185307179586 * (5.0 * ux - 3.0 * uy + 2.0 * uz)) +
            2.0 * sin(6.283185307179586 * (11.0 * uy + 7.0 * uz));

        // Localized shock front across a 3D spherical shell
        double rx = ux - 0.5, ry = uy - 0.5, rz = uz - 0.5;
        double r = sqrt(rx * rx + ry * ry + rz * rz);
        double front = 2.5 * tanh((r - 0.28) * 45.0);

        double val = smooth + front;

        // Deterministic sparse outlier spikes (~0.15% of elements)
        uint64_t h = (uint64_t)i * 0x9e3779b97f4a7c15ULL;
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        h ^= (h >> 31);
        if ((h & 0x3FFULL) == 0x155ULL) {
            val = ((h & 0x400ULL) ? 19.75 : -19.75);
        }

        if (val > 20.0) val = 20.0;
        if (val < -20.0) val = -20.0;
        out[i] = (T)val;
    }
}

__device__ inline void atomicMaxDoublePos(unsigned long long* addr, double val) {
    unsigned long long bits = __double_as_longlong(val);
    atomicMax(addr, bits);
}

// GPU error checker: catches NaN/Inf (which previously bypassed `diff > tol`!),
// checks every element against `eb * (1 + 1e-6) + 2 ULPs`, and computes exact max_error.
template <typename T>
__global__ void check_errors_kernel(
    const T* __restrict__ ori,
    const T* __restrict__ dec,
    size_t n,
    double base_tol,
    double eps_2ulp,
    unsigned long long* __restrict__ err_cnt,
    unsigned long long* __restrict__ max_err_bits)
{
    unsigned long long local_errs = 0;
    double local_max = 0.0;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    for (size_t i = idx; i < n; i += stride) {
        double dv = (double)dec[i];
        if (!isfinite(dv)) {
            local_errs++;
            local_max = INFINITY;
            continue;
        }
        double ov = (double)ori[i];
        double diff = fabs(ov - dv);
        if (diff > local_max) local_max = diff;
        double tol = base_tol + eps_2ulp * fabs(ov);
        if (diff > tol) local_errs++;
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_errs += __shfl_down_sync(0xffffffff, local_errs, off);
        double other = __shfl_down_sync(0xffffffff, local_max, off);
        if (isnan(other) || other > local_max) local_max = other;
    }
    if ((threadIdx.x & 31) == 0) {
        if (local_errs) atomicAdd(err_cnt, local_errs);
        if (!isfinite(local_max)) {
            atomicMax(max_err_bits, __double_as_longlong(INFINITY));
        } else if (local_max > 0.0) {
            atomicMaxDoublePos(max_err_bits, local_max);
        }
    }
}

template <typename T>
static void check_errors_gpu(const T* d_ori, const T* d_dec, size_t n, T eb,
                             int& errorCount, double& maxError, cudaStream_t stream) {
    unsigned long long *d_errs = nullptr, *d_max_bits = nullptr;
    cudaMalloc(&d_errs, sizeof(unsigned long long));
    cudaMalloc(&d_max_bits, sizeof(unsigned long long));
    cudaMemsetAsync(d_errs, 0, sizeof(unsigned long long), stream);
    cudaMemsetAsync(d_max_bits, 0, sizeof(unsigned long long), stream);

    const double base_tol = (double)eb * (1.0 + 1e-6);
    const double eps_2ulp = 2.0 * ((sizeof(T) == 4) ? 1.1920928955078125e-7 : 2.2204460492503131e-16);
    int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
    check_errors_kernel<T><<<blocks, 256, 0, stream>>>(
        d_ori, d_dec, n, base_tol, eps_2ulp, d_errs, d_max_bits);
    cudaStreamSynchronize(stream);

    unsigned long long h_errs = 0, h_max_bits = 0;
    cudaMemcpy(&h_errs, d_errs, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_max_bits, d_max_bits, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaFree(d_errs);
    cudaFree(d_max_bits);

    errorCount = (h_errs > 2147483647ULL) ? 2147483647 : (int)h_errs;
    memcpy(&maxError, &h_max_bits, sizeof(double));
}

static float median_val(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Print structured per-kernel result line (machine-parseable)
static void report_kernel(const ModeResult& r) {
    double dataMB = (double)r.dataSzBytes / (1024.0 * 1024.0);
    float cmpGBs = (r.cmpTimeMs > 0.0f) ? (float)(dataMB / r.cmpTimeMs) : 0.0f;
    float decGBs = (r.decTimeMs > 0.0f) ? (float)(dataMB / r.decTimeMs) : 0.0f;
    int correct = (r.errorCount == 0 && r.cmpRatio > 0.0f) ? 1 : 0;
    double errRatio = (r.errorBound > 0) ? r.maxError / r.errorBound : 0;

    printf("KERNEL %s %s eb=%s: correct=%d errors=%d max_error=%.16e error_bound=%.16e "
           "err_ratio=%.10f cmp_ms=%.4f dec_ms=%.4f ratio=%.4f "
           "cmp_gbps=%.2f dec_gbps=%.2f nbEle=%zu\n",
           r.variant, r.mode, r.rel_eb_name, correct, r.errorCount,
           r.maxError, r.errorBound, errRatio,
           r.cmpTimeMs, r.decTimeMs, r.cmpRatio,
           cmpGBs, decGBs, r.nbEle);
}

// ============================================================
// Templated test runners
// ============================================================
template<typename T>
using cmp_1d_fn = void(*)(T*, unsigned char*, size_t, size_t*, T, cudaStream_t);
template<typename T>
using dec_1d_fn = void(*)(T*, unsigned char*, size_t, size_t, T, cudaStream_t);

template<typename T>
static ModeResult test_1d(const char* variant, const char* mode, const char* eb_name,
    cmp_1d_fn<T> cmp, dec_1d_fn<T> dec,
    T* d_ori, T* d_dec, unsigned char* d_cmp, size_t cmpBufSz,
    size_t nbEle, T eb, cudaStream_t stream)
{
    ModeResult r = {};
    r.variant = variant; r.mode = mode; r.rel_eb_name = eb_name;
    r.errorBound = (double)eb; r.nbEle = nbEle;
    r.dataSzBytes = nbEle * sizeof(T);

    size_t cmpSize = 0;
    cudaMemsetAsync(d_cmp, 0, cmpBufSz, stream);
    // cuSZp's zero-block elision (`if (fixed_rate[j])`) requires decData to be zero-initialized.
    cudaMemsetAsync(d_dec, 0, r.dataSzBytes, stream);

    // 1. Correctness + round-trip boundary check (also serves as per-variant warmup)
    cmp(d_ori, d_cmp, nbEle, &cmpSize, eb, stream);
    cudaStreamSynchronize(stream);
    if (cmpSize == 0 || cmpSize > cmpBufSz) {
        r.errorCount = (int)std::min<size_t>(nbEle, 2147483647ULL);
        r.maxError = INFINITY;
        r.cmpRatio = 0.0f;
        r.cmpTimeMs = 0.0f;
        r.decTimeMs = 0.0f;
        return r;
    }

    round_trip(d_cmp, cmpSize, cmpBufSz, stream);
    dec(d_dec, d_cmp, nbEle, cmpSize, eb, stream);
    check_errors_gpu(d_ori, d_dec, nbEle, eb, r.errorCount, r.maxError, stream);
    r.cmpRatio = (float)((double)r.dataSzBytes / (double)cmpSize);

    // 2. Timed trials (median of TIMED_RUNS)
    std::vector<float> ct, dt;
    TimingGPU timer;
    for (int it = 0; it < TIMED_RUNS; ++it) {
        size_t timedCmpSz = 0;
        cudaStreamSynchronize(stream);
        timer.StartCounter();
        cmp(d_ori, d_cmp, nbEle, &timedCmpSz, eb, stream);
        ct.push_back(timer.GetCounter());

        timer.StartCounter();
        dec(d_dec, d_cmp, nbEle, timedCmpSz, eb, stream);
        dt.push_back(timer.GetCounter());
    }
    r.cmpTimeMs = median_val(ct);
    r.decTimeMs = median_val(dt);

    cudaMemsetAsync(d_cmp, 0, cmpBufSz, stream);
    cudaMemsetAsync(d_dec, 0, r.dataSzBytes, stream);
    cudaStreamSynchronize(stream);

    totalKernelTime += r.cmpTimeMs + r.decTimeMs;
    return r;
}

template<typename T>
using cmp_nd_fn = void(*)(T*, unsigned char*, size_t, size_t*, uint3, T, cudaStream_t);
template<typename T>
using dec_nd_fn = void(*)(T*, unsigned char*, size_t, size_t, uint3, T, cudaStream_t);

template<typename T>
static ModeResult test_nd(const char* variant, const char* mode, const char* eb_name,
    cmp_nd_fn<T> cmp, dec_nd_fn<T> dec,
    T* d_ori, T* d_dec, unsigned char* d_cmp, size_t cmpBufSz,
    size_t nbEle, uint3 dims, T eb, cudaStream_t stream)
{
    ModeResult r = {};
    r.variant = variant; r.mode = mode; r.rel_eb_name = eb_name;
    r.errorBound = (double)eb; r.nbEle = nbEle;
    r.dataSzBytes = nbEle * sizeof(T);

    size_t cmpSize = 0;
    cudaMemsetAsync(d_cmp, 0, cmpBufSz, stream);
    cudaMemsetAsync(d_dec, 0, r.dataSzBytes, stream);

    cmp(d_ori, d_cmp, nbEle, &cmpSize, dims, eb, stream);
    cudaStreamSynchronize(stream);
    if (cmpSize == 0 || cmpSize > cmpBufSz) {
        r.errorCount = (int)std::min<size_t>(nbEle, 2147483647ULL);
        r.maxError = INFINITY;
        r.cmpRatio = 0.0f;
        r.cmpTimeMs = 0.0f;
        r.decTimeMs = 0.0f;
        return r;
    }

    round_trip(d_cmp, cmpSize, cmpBufSz, stream);
    dec(d_dec, d_cmp, nbEle, cmpSize, dims, eb, stream);
    check_errors_gpu(d_ori, d_dec, nbEle, eb, r.errorCount, r.maxError, stream);
    r.cmpRatio = (float)((double)r.dataSzBytes / (double)cmpSize);

    std::vector<float> ct, dt;
    TimingGPU timer;
    for (int it = 0; it < TIMED_RUNS; ++it) {
        size_t timedCmpSz = 0;
        cudaStreamSynchronize(stream);
        timer.StartCounter();
        cmp(d_ori, d_cmp, nbEle, &timedCmpSz, dims, eb, stream);
        ct.push_back(timer.GetCounter());

        timer.StartCounter();
        dec(d_dec, d_cmp, nbEle, timedCmpSz, dims, eb, stream);
        dt.push_back(timer.GetCounter());
    }
    r.cmpTimeMs = median_val(ct);
    r.decTimeMs = median_val(dt);

    cudaMemsetAsync(d_cmp, 0, cmpBufSz, stream);
    cudaMemsetAsync(d_dec, 0, r.dataSzBytes, stream);
    cudaStreamSynchronize(stream);

    totalKernelTime += r.cmpTimeMs + r.decTimeMs;
    return r;
}

// ============================================================
// Float32 suite: 3 error bounds x 3 dims x 3 modes = 27 tests
// ============================================================
static void run_f32_tests(cudaStream_t stream) {
    size_t nbEle = F32_NBELE;
    size_t dataSz = nbEle * sizeof(float);
    size_t cmpBufSz = dataSz + (dataSz >> 2) + 65536ULL;

    printf("=== Float32 tests (%zu elements, %.1f GB) ===\n",
           nbEle, (double)dataSz / (1024.0 * 1024.0 * 1024.0));

    float *d_ori = nullptr, *d_dec = nullptr;
    unsigned char* d_cmp = nullptr;
    if (cudaMalloc(&d_ori, dataSz) != cudaSuccess ||
        cudaMalloc(&d_dec, dataSz) != cudaSuccess ||
        cudaMalloc(&d_cmp, cmpBufSz) != cudaSuccess) {
        fprintf(stderr, "GPU cudaMalloc failed in run_f32_tests\n");
        exit(1);
    }

    uint3 dims_2d = {512, 1024, 1024};
    uint3 dims_3d = {512, 512, 2048};
    fill_scientific_3d_kernel<float><<<4096, 256, 0, stream>>>(d_ori, dims_3d.x, dims_3d.y, dims_3d.z);
    cudaStreamSynchronize(stream);

    for (int ei = 0; ei < NUM_REL_EBS; ei++) {
        float eb = (float)(VALUE_RANGE * REL_EBS[ei]);
        const char* eb_name = REL_EB_NAMES[ei];

        printf("\n--- f32 REL %s (abs eb=%.6f) ---\n", eb_name, eb);

        allResults[nResults] = test_1d<float>("1D_f32", "fixed", eb_name,
            cuSZp_compress_1D_fixed_f32, cuSZp_decompress_1D_fixed_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_1d<float>("1D_f32", "plain", eb_name,
            cuSZp_compress_1D_plain_f32, cuSZp_decompress_1D_plain_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_1d<float>("1D_f32", "outlier", eb_name,
            cuSZp_compress_1D_outlier_f32, cuSZp_decompress_1D_outlier_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<float>("2D_f32", "fixed", eb_name,
            cuSZp_compress_2D_fixed_f32, cuSZp_decompress_2D_fixed_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_2d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<float>("2D_f32", "plain", eb_name,
            cuSZp_compress_2D_plain_f32, cuSZp_decompress_2D_plain_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_2d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<float>("2D_f32", "outlier", eb_name,
            cuSZp_compress_2D_outlier_f32, cuSZp_decompress_2D_outlier_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_2d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<float>("3D_f32", "fixed", eb_name,
            cuSZp_compress_3D_fixed_f32, cuSZp_decompress_3D_fixed_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_3d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<float>("3D_f32", "plain", eb_name,
            cuSZp_compress_3D_plain_f32, cuSZp_decompress_3D_plain_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_3d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<float>("3D_f32", "outlier", eb_name,
            cuSZp_compress_3D_outlier_f32, cuSZp_decompress_3D_outlier_f32,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_3d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;
    }

    cudaFree(d_ori); cudaFree(d_dec); cudaFree(d_cmp);
}

// ============================================================
// Float64 suite: 3 error bounds x 3 dims x 3 modes = 27 tests
// ============================================================
static void run_f64_tests(cudaStream_t stream) {
    size_t nbEle = F64_NBELE;
    size_t dataSz = nbEle * sizeof(double);
    size_t cmpBufSz = dataSz + (dataSz >> 2) + 65536ULL;

    printf("\n=== Float64 tests (%zu elements, %.1f GB) ===\n",
           nbEle, (double)dataSz / (1024.0 * 1024.0 * 1024.0));

    double *d_ori = nullptr, *d_dec = nullptr;
    unsigned char* d_cmp = nullptr;
    if (cudaMalloc(&d_ori, dataSz) != cudaSuccess ||
        cudaMalloc(&d_dec, dataSz) != cudaSuccess ||
        cudaMalloc(&d_cmp, cmpBufSz) != cudaSuccess) {
        fprintf(stderr, "GPU cudaMalloc failed in run_f64_tests\n");
        exit(1);
    }

    uint3 dims_2d = {256, 1024, 1024};
    uint3 dims_3d = {256, 512, 2048};
    fill_scientific_3d_kernel<double><<<4096, 256, 0, stream>>>(d_ori, dims_3d.x, dims_3d.y, dims_3d.z);
    cudaStreamSynchronize(stream);

    for (int ei = 0; ei < NUM_REL_EBS; ei++) {
        double eb = VALUE_RANGE * REL_EBS[ei];
        const char* eb_name = REL_EB_NAMES[ei];

        printf("\n--- f64 REL %s (abs eb=%.6f) ---\n", eb_name, eb);

        allResults[nResults] = test_1d<double>("1D_f64", "fixed", eb_name,
            cuSZp_compress_1D_fixed_f64, cuSZp_decompress_1D_fixed_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_1d<double>("1D_f64", "plain", eb_name,
            cuSZp_compress_1D_plain_f64, cuSZp_decompress_1D_plain_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_1d<double>("1D_f64", "outlier", eb_name,
            cuSZp_compress_1D_outlier_f64, cuSZp_decompress_1D_outlier_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<double>("2D_f64", "fixed", eb_name,
            cuSZp_compress_2D_fixed_f64, cuSZp_decompress_2D_fixed_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_2d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<double>("2D_f64", "plain", eb_name,
            cuSZp_compress_2D_plain_f64, cuSZp_decompress_2D_plain_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_2d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<double>("2D_f64", "outlier", eb_name,
            cuSZp_compress_2D_outlier_f64, cuSZp_decompress_2D_outlier_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_2d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<double>("3D_f64", "fixed", eb_name,
            cuSZp_compress_3D_fixed_f64, cuSZp_decompress_3D_fixed_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_3d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<double>("3D_f64", "plain", eb_name,
            cuSZp_compress_3D_plain_f64, cuSZp_decompress_3D_plain_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_3d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;

        allResults[nResults] = test_nd<double>("3D_f64", "outlier", eb_name,
            cuSZp_compress_3D_outlier_f64, cuSZp_decompress_3D_outlier_f64,
            d_ori, d_dec, d_cmp, cmpBufSz, nbEle, dims_3d, eb, stream);
        report_kernel(allResults[nResults]); nResults++;
    }

    cudaFree(d_ori); cudaFree(d_dec); cudaFree(d_cmp);
}

int main() {
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    run_f32_tests(stream);
    run_f64_tests(stream);

    printf("\n=== Summary ===\n");
    int allPassed = 1;
    int nPassed = 0;
    for (int i = 0; i < nResults; i++) {
        if (allResults[i].errorCount != 0 || allResults[i].cmpRatio <= 0.0f) {
            printf("  FAIL: %s %s eb=%s (%d errors, max_error/eb=%.6f, ratio=%.4f)\n",
                   allResults[i].variant, allResults[i].mode, allResults[i].rel_eb_name,
                   allResults[i].errorCount,
                   (allResults[i].errorBound > 0) ? (allResults[i].maxError / allResults[i].errorBound) : INFINITY,
                   allResults[i].cmpRatio);
            allPassed = 0;
        } else {
            nPassed++;
        }
    }
    printf("Passed kernels: %d/%d\n", nPassed, nResults);

    if (allPassed)
        printf("Passed\n");
    else
        printf("FAILED\n");

    printf("Kernel time: %.4f ms\n", totalKernelTime);

    cudaStreamDestroy(stream);
    return allPassed ? 0 : 1;
}
