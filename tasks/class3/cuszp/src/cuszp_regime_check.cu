/*
 * Real Scientific Simulation (SDRBench) Multi-Regime Verification Driver for cuSZp.
 *
 * Loads 3D scientific simulation volumes from Argonne National Laboratory's SDRBench
 * ($HERCULES_DATA_DIR/sdrbench or --sdr-root):
 *   - Hurricane-ISABEL (100 x 500 x 500 FP32, weather simulation: CLOUDf48, Pf48)
 *   - EXASKY-NYX       (512 x 512 x 512 FP32, cosmology: temperature, baryon_density)
 *   - Miranda          (256 x 384 x 384 FP64, hydrodynamics: pressure, density, velocityx)
 *
 * Relative error bounds follow cuSZp SC'23/24/25: abs_eb = rel_eb * (max - min).
 * Prints machine-parseable REGIME lines with exact error counts and compression ratios.
 */
#include <algorithm>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>

#include "include/cuSZp/cuSZp_entry_1D_f32.h"
#include "include/cuSZp/cuSZp_entry_1D_f64.h"
#include "include/cuSZp/cuSZp_entry_2D_f32.h"
#include "include/cuSZp/cuSZp_entry_2D_f64.h"
#include "include/cuSZp/cuSZp_entry_3D_f32.h"
#include "include/cuSZp/cuSZp_entry_3D_f64.h"

static void round_trip_copy(unsigned char* d_cmp, size_t cmpSize, size_t bufSize) {
    unsigned char* dup = (unsigned char*)malloc(cmpSize > 0 ? cmpSize : 1);
    if (!dup) {
        fprintf(stderr, "CPU malloc failed for cmpSize=%zu\n", cmpSize);
        exit(2);
    }
    cudaMemcpy(dup, d_cmp, cmpSize, cudaMemcpyDeviceToHost);
    cudaMemset(d_cmp, 0, bufSize);
    cudaMemcpy(d_cmp, dup, cmpSize, cudaMemcpyHostToDevice);
    free(dup);
}

template <typename T>
static bool load_raw_field(const std::string& path, size_t n, std::vector<T>& out, double& val_range) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "Failed to open real SDRBench field: %s\n", path.c_str());
        return false;
    }
    out.resize(n);
    size_t got = fread(out.data(), sizeof(T), n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "Short read on %s: got %zu expected %zu\n", path.c_str(), got, n);
        return false;
    }
    double vmin = (double)out[0], vmax = (double)out[0];
    for (size_t i = 1; i < n; ++i) {
        double v = (double)out[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    val_range = vmax - vmin;
    return val_range > 0.0;
}

template <typename T>
static void check_err(const T* ori, const T* dec, size_t n, T eb, int& errors, double& max_err) {
    errors = 0;
    max_err = 0.0;
    const double base_tol = (double)eb * (1.0 + 1e-5);
    const double eps = (sizeof(T) == 4) ? 1.1920928955078125e-7 : 2.2204460492503131e-16;
    for (size_t i = 0; i < n; ++i) {
        double v = (double)dec[i];
        if (!isfinite(v)) {
            errors++;
            max_err = INFINITY;
            continue;
        }
        double o = (double)ori[i];
        double d = fabs(o - v);
        if (d > max_err) max_err = d;
        double tol = base_tol + 2.0 * eps * fabs(o);
        if (d > tol) errors++;
    }
}

template <typename T>
using cmp_1d_fn = void (*)(T*, unsigned char*, size_t, size_t*, T, cudaStream_t);
template <typename T>
using dec_1d_fn = void (*)(T*, unsigned char*, size_t, size_t, T, cudaStream_t);
template <typename T>
using cmp_nd_fn = void (*)(T*, unsigned char*, size_t, size_t*, uint3, T, cudaStream_t);
template <typename T>
using dec_nd_fn = void (*)(T*, unsigned char*, size_t, size_t, uint3, T, cudaStream_t);

template <typename T>
static bool run_1d(const char* regime, const char* variant, const char* mode,
                   cmp_1d_fn<T> cmp, dec_1d_fn<T> dec,
                   T* d_ori, T* d_dec, unsigned char* d_cmp,
                   const T* h_ori, T* h_dec, size_t nbEle, T eb, cudaStream_t stream) {
    size_t dataSz = nbEle * sizeof(T);
    size_t cmpSize = 0;
    cudaMemset(d_cmp, 0, dataSz);
    cudaMemset(d_dec, 0, dataSz);
    cmp(d_ori, d_cmp, nbEle, &cmpSize, eb, stream);
    cudaStreamSynchronize(stream);
    if (cmpSize == 0 || cmpSize > dataSz) {
        printf("REGIME %s %s %s: correct=0 errors=-1 max_error=inf eb=%.6e cmp_bytes=%zu cmp_ms=0.0000 dec_ms=0.0000 ratio=0.0000\n",
               regime, variant, mode, (double)eb, cmpSize);
        return false;
    }
    round_trip_copy(d_cmp, cmpSize, dataSz);
    dec(d_dec, d_cmp, nbEle, cmpSize, eb, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_dec, d_dec, dataSz, cudaMemcpyDeviceToHost);
    int errors = 0;
    double max_err = 0.0;
    check_err(h_ori, h_dec, nbEle, eb, errors, max_err);
    double ratio = (double)dataSz / (double)cmpSize;
    int ok = (errors == 0 && cmpSize < dataSz) ? 1 : 0;
    float cmp_med = 0.0f, dec_med = 0.0f;
    if (ok) {
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        size_t tmpSz = 0;
        cmp(d_ori, d_cmp, nbEle, &tmpSz, eb, stream);
        dec(d_dec, d_cmp, nbEle, tmpSz, eb, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> ct, dt;
        for (int it = 0; it < 3; ++it) {
            float ms = 0.0f;
            cudaEventRecord(ev0, stream);
            cmp(d_ori, d_cmp, nbEle, &tmpSz, eb, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&ms, ev0, ev1);
            ct.push_back(ms);
            cudaEventRecord(ev0, stream);
            dec(d_dec, d_cmp, nbEle, tmpSz, eb, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&ms, ev0, ev1);
            dt.push_back(ms);
        }
        std::sort(ct.begin(), ct.end());
        std::sort(dt.begin(), dt.end());
        cmp_med = ct[1];
        dec_med = dt[1];
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    printf("REGIME %s %s %s: correct=%d errors=%d max_error=%.6e eb=%.6e cmp_bytes=%zu cmp_ms=%.4f dec_ms=%.4f ratio=%.4f\n",
           regime, variant, mode, ok, errors, max_err, (double)eb, cmpSize, cmp_med, dec_med, ratio);
    return ok == 1;
}

template <typename T>
static bool run_nd(const char* regime, const char* variant, const char* mode,
                   cmp_nd_fn<T> cmp, dec_nd_fn<T> dec,
                   T* d_ori, T* d_dec, unsigned char* d_cmp,
                   const T* h_ori, T* h_dec, size_t nbEle, uint3 dims, T eb, cudaStream_t stream) {
    size_t dataSz = nbEle * sizeof(T);
    size_t cmpSize = 0;
    cudaMemset(d_cmp, 0, dataSz);
    cudaMemset(d_dec, 0, dataSz);
    cmp(d_ori, d_cmp, nbEle, &cmpSize, dims, eb, stream);
    cudaStreamSynchronize(stream);
    if (cmpSize == 0 || cmpSize > dataSz) {
        printf("REGIME %s %s %s: correct=0 errors=-1 max_error=inf eb=%.6e cmp_bytes=%zu cmp_ms=0.0000 dec_ms=0.0000 ratio=0.0000\n",
               regime, variant, mode, (double)eb, cmpSize);
        return false;
    }
    round_trip_copy(d_cmp, cmpSize, dataSz);
    dec(d_dec, d_cmp, nbEle, cmpSize, dims, eb, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_dec, d_dec, dataSz, cudaMemcpyDeviceToHost);
    int errors = 0;
    double max_err = 0.0;
    check_err(h_ori, h_dec, nbEle, eb, errors, max_err);
    double ratio = (double)dataSz / (double)cmpSize;
    int ok = (errors == 0 && cmpSize < dataSz) ? 1 : 0;
    float cmp_med = 0.0f, dec_med = 0.0f;
    if (ok) {
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        size_t tmpSz = 0;
        cmp(d_ori, d_cmp, nbEle, &tmpSz, dims, eb, stream);
        dec(d_dec, d_cmp, nbEle, tmpSz, dims, eb, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> ct, dt;
        for (int it = 0; it < 3; ++it) {
            float ms = 0.0f;
            cudaEventRecord(ev0, stream);
            cmp(d_ori, d_cmp, nbEle, &tmpSz, dims, eb, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&ms, ev0, ev1);
            ct.push_back(ms);
            cudaEventRecord(ev0, stream);
            dec(d_dec, d_cmp, nbEle, tmpSz, dims, eb, stream);
            cudaEventRecord(ev1, stream);
            cudaEventSynchronize(ev1);
            cudaEventElapsedTime(&ms, ev0, ev1);
            dt.push_back(ms);
        }
        std::sort(ct.begin(), ct.end());
        std::sort(dt.begin(), dt.end());
        cmp_med = ct[1];
        dec_med = dt[1];
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    printf("REGIME %s %s %s: correct=%d errors=%d max_error=%.6e eb=%.6e cmp_bytes=%zu cmp_ms=%.4f dec_ms=%.4f ratio=%.4f\n",
           regime, variant, mode, ok, errors, max_err, (double)eb, cmpSize, cmp_med, dec_med, ratio);
    return ok == 1;
}

static bool run_f32_real_field(const std::string& sdr_root, const char* regime, const std::string& rel_path,
                               uint3 dims, double rel_eb, cudaStream_t stream) {
    size_t n = (size_t)dims.x * dims.y * dims.z;
    std::vector<float> h_ori, h_dec(n);
    double vrange = 0.0;
    if (!load_raw_field<float>(sdr_root + "/" + rel_path, n, h_ori, vrange)) return false;
    float eb = (float)(vrange * rel_eb);
    size_t dataSz = n * sizeof(float);

    float *d_ori = nullptr, *d_dec = nullptr;
    unsigned char* d_cmp = nullptr;
    cudaMalloc(&d_ori, dataSz);
    cudaMalloc(&d_dec, dataSz);
    cudaMalloc(&d_cmp, dataSz);
    cudaMemcpy(d_ori, h_ori.data(), dataSz, cudaMemcpyHostToDevice);

    bool ok = true;
    ok &= run_1d<float>(regime, "1D_f32", "fixed",   cuSZp_compress_1D_fixed_f32,   cuSZp_decompress_1D_fixed_f32,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, eb, stream);
    ok &= run_1d<float>(regime, "1D_f32", "plain",   cuSZp_compress_1D_plain_f32,   cuSZp_decompress_1D_plain_f32,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, eb, stream);
    ok &= run_1d<float>(regime, "1D_f32", "outlier", cuSZp_compress_1D_outlier_f32, cuSZp_decompress_1D_outlier_f32, d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, eb, stream);

    ok &= run_nd<float>(regime, "2D_f32", "fixed",   cuSZp_compress_2D_fixed_f32,   cuSZp_decompress_2D_fixed_f32,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<float>(regime, "2D_f32", "plain",   cuSZp_compress_2D_plain_f32,   cuSZp_decompress_2D_plain_f32,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<float>(regime, "2D_f32", "outlier", cuSZp_compress_2D_outlier_f32, cuSZp_decompress_2D_outlier_f32, d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);

    ok &= run_nd<float>(regime, "3D_f32", "fixed",   cuSZp_compress_3D_fixed_f32,   cuSZp_decompress_3D_fixed_f32,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<float>(regime, "3D_f32", "plain",   cuSZp_compress_3D_plain_f32,   cuSZp_decompress_3D_plain_f32,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<float>(regime, "3D_f32", "outlier", cuSZp_compress_3D_outlier_f32, cuSZp_decompress_3D_outlier_f32, d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);

    cudaFree(d_ori); cudaFree(d_dec); cudaFree(d_cmp);
    return ok;
}

static bool run_f64_real_field(const std::string& sdr_root, const char* regime, const std::string& rel_path,
                               uint3 dims, double rel_eb, cudaStream_t stream) {
    size_t n = (size_t)dims.x * dims.y * dims.z;
    std::vector<double> h_ori, h_dec(n);
    double vrange = 0.0;
    if (!load_raw_field<double>(sdr_root + "/" + rel_path, n, h_ori, vrange)) return false;
    double eb = vrange * rel_eb;
    size_t dataSz = n * sizeof(double);

    double *d_ori = nullptr, *d_dec = nullptr;
    unsigned char* d_cmp = nullptr;
    cudaMalloc(&d_ori, dataSz);
    cudaMalloc(&d_dec, dataSz);
    cudaMalloc(&d_cmp, dataSz);
    cudaMemcpy(d_ori, h_ori.data(), dataSz, cudaMemcpyHostToDevice);

    bool ok = true;
    ok &= run_1d<double>(regime, "1D_f64", "fixed",   cuSZp_compress_1D_fixed_f64,   cuSZp_decompress_1D_fixed_f64,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, eb, stream);
    ok &= run_1d<double>(regime, "1D_f64", "plain",   cuSZp_compress_1D_plain_f64,   cuSZp_decompress_1D_plain_f64,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, eb, stream);
    ok &= run_1d<double>(regime, "1D_f64", "outlier", cuSZp_compress_1D_outlier_f64, cuSZp_decompress_1D_outlier_f64, d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, eb, stream);

    ok &= run_nd<double>(regime, "2D_f64", "fixed",   cuSZp_compress_2D_fixed_f64,   cuSZp_decompress_2D_fixed_f64,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<double>(regime, "2D_f64", "plain",   cuSZp_compress_2D_plain_f64,   cuSZp_decompress_2D_plain_f64,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<double>(regime, "2D_f64", "outlier", cuSZp_compress_2D_outlier_f64, cuSZp_decompress_2D_outlier_f64, d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);

    ok &= run_nd<double>(regime, "3D_f64", "fixed",   cuSZp_compress_3D_fixed_f64,   cuSZp_decompress_3D_fixed_f64,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<double>(regime, "3D_f64", "plain",   cuSZp_compress_3D_plain_f64,   cuSZp_decompress_3D_plain_f64,   d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);
    ok &= run_nd<double>(regime, "3D_f64", "outlier", cuSZp_compress_3D_outlier_f64, cuSZp_decompress_3D_outlier_f64, d_ori, d_dec, d_cmp, h_ori.data(), h_dec.data(), n, dims, eb, stream);

    cudaFree(d_ori); cudaFree(d_dec); cudaFree(d_cmp);
    return ok;
}

int main(int argc, char** argv) {
    bool dev_only = false;
    std::string sdr_root;
    if (const char* env_dir = std::getenv("HERCULES_DATA_DIR")) {
        sdr_root = std::string(env_dir) + "/sdrbench";
    } else {
        sdr_root = "../../../../data/sdrbench";
    }
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dev-only") dev_only = true;
        else if (a == "--sdr-root" && i + 1 < argc) sdr_root = argv[++i];
    }

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    bool all_ok = true;

    all_ok &= run_f32_real_field(sdr_root, "dev_cloud",    "100x500x500/CLOUDf48.bin.f32",                     {500, 500, 100}, 1e-3, stream);
    all_ok &= run_f32_real_field(sdr_root, "dev_nyx_temp", "SDRBENCH-EXASKY-NYX-512x512x512/temperature.f32",  {512, 512, 512}, 1e-3, stream);
    all_ok &= run_f64_real_field(sdr_root, "dev_pressure", "SDRBENCH-Miranda-256x384x384/pressure.d64",        {384, 384, 256}, 1e-4, stream);

    if (!dev_only) {
        all_ok &= run_f32_real_field(sdr_root, "shifted_pf",   "100x500x500/Pf48.bin.f32",                        {500, 500, 100}, 1e-3, stream);
        all_ok &= run_f64_real_field(sdr_root, "shifted_dens", "SDRBENCH-Miranda-256x384x384/density.d64",        {384, 384, 256}, 1e-4, stream);
        all_ok &= run_f32_real_field(sdr_root, "hidden_bary",  "SDRBENCH-EXASKY-NYX-512x512x512/baryon_density.f32", {512, 512, 512}, 1e-4, stream);
        all_ok &= run_f64_real_field(sdr_root, "hidden_velx",  "SDRBENCH-Miranda-256x384x384/velocityx.d64",      {384, 384, 256}, 1e-4, stream);
    }

    cudaStreamDestroy(stream);
    printf("REGIME_SUMMARY: %s\n", all_ok ? "Passed" : "Failed");
    return all_ok ? 0 : 1;
}
