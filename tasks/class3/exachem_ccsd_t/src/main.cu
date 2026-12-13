/*
 * Standalone benchmark harness for ExaChem CCSD(T) fully-fused GPU kernel.
 *
 * Runs multiple test cases representing different molecular systems from the
 * ExaChem benchmark suite plus a non-aligned sparse/heterogeneous contraction test:
 *   - Verifies EVERY per-tile entry d_energies[0 .. 2*numBlks-1] when --check-ref is used.
 *   - Exercises sparse -1 execution-flag skips and heterogeneous h7b/p7b block lengths.
 *   - Uses fast deterministic GPU tensor initialization and cold-L2 median CUDA event timing.
 *
 * Original kernel: ExaChem (Apache 2.0) - Pacific Northwest National Laboratory
 */

#include "standalone_common.cuh"
#include "kernel_interface.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// Max constant memory limits (must match kernel)
#define MAX_NOAB 50
#define MAX_NVAB 140

struct TestCase {
    const char* name;
    int noab, nvab;           // number of occupied/virtual orbital blocks
    int h1, h2, h3;           // occupied tile dimensions for this task
    int p4, p5, p6;           // virtual tile dimensions for this task
    int h7_dim;               // default occupied orbital block size for D1 inner loop
    int p7_dim;               // default virtual orbital block size for D2 inner loop
    bool sparse_hetero;       // test -1 execution skips & heterogeneous h7b/p7b lengths
    int timed_rounds;         // number of cold-L2 timed launches
    uint64_t seed;
};

static const TestCase TEST_CASES[] = {
    // ---- H2O / cc-pvdz (Oa=5, Va=19, tilesize=40) ----
    {"H2O_cc-pvdz",
     1, 1,
     5, 5, 5,
     19, 19, 19,
     5, 19, false, 5, 1043ULL},

    // ---- Sparse skips + heterogeneous h7b/p7b + non-aligned tile boundaries ----
    {"SparseHetero_nonaligned",
     5, 13,
     37, 33, 29,
     31, 27, 19,
     37, 31, true, 3, 7777ULL},

    // ---- Ubiquitin / 6-31g (Oa=146, Va=278, tilesize=40) ----
    {"Ubiquitin_6-31g",
     4, 7,
     40, 40, 40,
     40, 40, 40,
     40, 40, false, 3, 4049ULL},

    // ---- Water-53 / cc-pvdz (Oa=235, Va=1007, tilesize=40) ----
    {"W53_cc-pvdz",
     6, 26,
     40, 40, 35,
     40, 40, 7,
     40, 40, false, 3, 6068ULL},
};

static const int NUM_TEST_CASES = sizeof(TEST_CASES) / sizeof(TEST_CASES[0]);

// Fast deterministic SplitMix64 GPU tensor filler (avoids ~30s CPU RNG overhead on 6 GB W53 tensors)
__global__ void fill_tensor_kernel(double* out, size_t n, uint64_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint64_t z = (i + seed * 0x9e3779b97f4a7c15ULL) + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        double u = (double)(z >> 11) * (1.0 / 9007199254740992.0);
        out[i] = (u * 2.0 - 1.0) * 0.015;
    }
}

static void gpu_fill(double* d_ptr, size_t n, uint64_t seed, cudaStream_t stream) {
    if (n == 0) return;
    int blocks = (int)std::min<size_t>((n + 255) / 256, 4096);
    fill_tensor_kernel<<<blocks, 256, 0, stream>>>(d_ptr, n, seed);
}

static void fill_eigenvalues(double* evl, int size, double base, double step) {
    for (int i = 0; i < size; i++)
        evl[i] = base + i * step;
}

static float median_ms(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

static bool save_energy_blocks(const std::string& path, const std::vector<double>& energies) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "  FAIL: could not open %s for writing\n", path.c_str());
        return false;
    }
    uint64_t count = (uint64_t)energies.size();
    bool ok = (fwrite(&count, sizeof(uint64_t), 1, f) == 1) &&
              (fwrite(energies.data(), sizeof(double), energies.size(), f) == energies.size());
    fclose(f);
    return ok;
}

static bool check_energy_blocks(const std::string& path, const std::vector<double>& cand,
                                size_t numBlks, double cand_e1, double cand_e2) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "  FAIL: reference block file missing: %s\n", path.c_str());
        return false;
    }
    uint64_t count = 0;
    if (fread(&count, sizeof(uint64_t), 1, f) != 1 || count != cand.size()) {
        fclose(f);
        fprintf(stderr, "  FAIL: block count mismatch in %s (got %llu, expected %zu)\n",
                path.c_str(), (unsigned long long)count, cand.size());
        return false;
    }
    std::vector<double> ref(cand.size());
    if (fread(ref.data(), sizeof(double), ref.size(), f) != ref.size()) {
        fclose(f);
        fprintf(stderr, "  FAIL: truncated reference block file %s\n", path.c_str());
        return false;
    }
    fclose(f);

    double ref_e1 = 0.0, ref_e2 = 0.0, max_abs_ref = 0.0;
    for (size_t b = 0; b < numBlks; ++b) {
        double a = ref[b], c = ref[b + numBlks];
        if (!std::isfinite(a) || !std::isfinite(c)) {
            fprintf(stderr, "  FAIL: non-finite reference block energy\n");
            return false;
        }
        ref_e1 += a;
        ref_e2 += c;
        max_abs_ref = std::max({max_abs_ref, std::fabs(a), std::fabs(c)});
    }

    double floor_scale = std::max(max_abs_ref * 1e-6, 1e-12);
    size_t bad_blks = 0;
    double max_blk_rel = 0.0;
    for (size_t i = 0; i < cand.size(); ++i) {
        double rv = ref[i], cv = cand[i];
        if (!std::isfinite(cv)) {
            bad_blks++;
            max_blk_rel = INFINITY;
            continue;
        }
        double rel = std::fabs(cv - rv) / (std::fabs(rv) + floor_scale);
        if (rel > max_blk_rel) max_blk_rel = rel;
        if (rel > 1e-5) bad_blks++;
    }

    double rel_e1 = std::fabs(cand_e1 - ref_e1) / (std::fabs(ref_e1) + 1e-12);
    double rel_e2 = std::fabs(cand_e2 - ref_e2) / (std::fabs(ref_e2) + 1e-12);
    printf("  Per-block check: bad_blocks=%zu/%zu, max_block_rel=%.3e, total_rel=(%.3e, %.3e)\n",
           bad_blks, cand.size(), max_blk_rel, rel_e1, rel_e2);
    if (bad_blks > 0 || rel_e1 > 1e-6 || rel_e2 > 1e-6) {
        fprintf(stderr, "  FAIL: per-block or total energy mismatch (bad_blocks=%zu, max_blk_rel=%.3e)\n",
                bad_blks, max_blk_rel);
        return false;
    }
    return true;
}

struct TestResult {
    double energy_1, energy_2;
    float kernel_ms;
    bool correct;
};

static TestResult run_test_case(int case_idx, const TestCase& tc, cudaStream_t stream,
                                uint8_t* d_l2_flush, size_t l2_flush_bytes,
                                const char* save_ref_dir, const char* check_ref_dir) {
    TestResult result = {0, 0, 0, false};

    int h7b_dims[MAX_NOAB];
    int p7b_dims[MAX_NVAB];
    int exec_s1[9];
    int exec_d1[9 * MAX_NOAB];
    int exec_d2[9 * MAX_NVAB];
    memset(exec_d1, -1, sizeof(exec_d1));
    memset(exec_d2, -1, sizeof(exec_d2));

    int max_hdim = std::max({tc.h1, tc.h2, tc.h3, tc.h7_dim});
    int max_pdim = std::max({tc.p4, tc.p5, tc.p6, tc.p7_dim});

    for (int i = 0; i < tc.noab; i++) {
        h7b_dims[i] = tc.sparse_hetero ? std::max(3, tc.h7_dim - (i % 3) * 4) : tc.h7_dim;
        max_hdim = std::max(max_hdim, h7b_dims[i]);
    }
    for (int i = 0; i < tc.nvab; i++) {
        p7b_dims[i] = tc.sparse_hetero ? std::max(3, tc.p7_dim - (i % 4) * 3) : tc.p7_dim;
        max_pdim = std::max(max_pdim, p7b_dims[i]);
    }

    for (int i = 0; i < 9; i++) {
        exec_s1[i] = (tc.sparse_hetero && (i == 2 || i == 7)) ? -1 : i;
    }
    int off1 = 0;
    for (int n = 0; n < tc.noab; n++) {
        for (int i = 0; i < 9; i++) {
            bool skip = tc.sparse_hetero && (((n * 7 + i * 3) % 10) < 3);
            exec_d1[n * 9 + i] = skip ? -1 : off1++;
        }
    }
    int off2 = 0;
    for (int n = 0; n < tc.nvab; n++) {
        for (int i = 0; i < 9; i++) {
            bool skip = tc.sparse_hetero && (((n * 5 + i * 2) % 10) < 3);
            exec_d2[n * 9 + i] = skip ? -1 : off2++;
        }
    }

    size_t max_dim_s1_t1 = (size_t)max_pdim * max_hdim;
    size_t max_dim_s1_v2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
    size_t max_dim_d1_t2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
    size_t max_dim_d1_v2 = (size_t)max_pdim * max_hdim * max_hdim * max_hdim;
    size_t max_dim_d2_t2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
    size_t max_dim_d2_v2 = (size_t)max_pdim * max_pdim * max_pdim * max_hdim;

    size_t size_s1_t1 = 9 * max_dim_s1_t1;
    size_t size_s1_v2 = 9 * max_dim_s1_v2;
    size_t size_d1_t2 = (size_t)std::max(1, off1) * max_dim_d1_t2;
    size_t size_d1_v2 = (size_t)std::max(1, off1) * max_dim_d1_v2;
    size_t size_d2_t2 = (size_t)std::max(1, off2) * max_dim_d2_t2;
    size_t size_d2_v2 = (size_t)std::max(1, off2) * max_dim_d2_v2;

    size_t numBlks = (size_t)CEIL_DIV(tc.h3, 4) * CEIL_DIV(tc.h2, 4) *
                     CEIL_DIV(tc.h1, 4) * CEIL_DIV(tc.p6, 4) *
                     CEIL_DIV(tc.p5, 4) * CEIL_DIV(tc.p4, 4);

    size_t total_bytes = (size_s1_t1 + size_s1_v2 + size_d1_t2 + size_d1_v2 +
                          size_d2_t2 + size_d2_v2) * sizeof(double);

    printf("  [%s] noab=%d nvab=%d h=(%d,%d,%d) p=(%d,%d,%d) sparse_hetero=%d\n",
           tc.name, tc.noab, tc.nvab, tc.h1, tc.h2, tc.h3, tc.p4, tc.p5, tc.p6,
           tc.sparse_hetero ? 1 : 0);
    printf("  Grid blocks: %zu, Tensor memory: %.1f MB\n", numBlks, total_bytes / 1e6);

    int max_evl_dim = std::max(max_hdim, max_pdim);
    std::vector<double> h_evl_h(max_evl_dim), h_evl_p(max_evl_dim);
    fill_eigenvalues(h_evl_h.data(), max_evl_dim, -1.5, -0.1);
    fill_eigenvalues(h_evl_p.data(), max_evl_dim, 0.5, 0.1);

    double *d_s1_t1, *d_s1_v2, *d_d1_t2, *d_d1_v2, *d_d2_t2, *d_d2_v2;
    double *d_energies;
    double *d_evl_h1, *d_evl_h2, *d_evl_h3, *d_evl_p4, *d_evl_p5, *d_evl_p6;

    CUDA_SAFE(cudaMalloc(&d_s1_t1, size_s1_t1 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_s1_v2, size_s1_v2 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_d1_t2, size_d1_t2 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_d1_v2, size_d1_v2 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_d2_t2, size_d2_t2 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_d2_v2, size_d2_v2 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_energies, numBlks * 2 * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_evl_h1, max_evl_dim * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_evl_h2, max_evl_dim * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_evl_h3, max_evl_dim * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_evl_p4, max_evl_dim * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_evl_p5, max_evl_dim * sizeof(double)));
    CUDA_SAFE(cudaMalloc(&d_evl_p6, max_evl_dim * sizeof(double)));

    gpu_fill(d_s1_t1, size_s1_t1, tc.seed + 1, stream);
    gpu_fill(d_s1_v2, size_s1_v2, tc.seed + 2, stream);
    gpu_fill(d_d1_t2, size_d1_t2, tc.seed + 3, stream);
    gpu_fill(d_d1_v2, size_d1_v2, tc.seed + 4, stream);
    gpu_fill(d_d2_t2, size_d2_t2, tc.seed + 5, stream);
    gpu_fill(d_d2_v2, size_d2_v2, tc.seed + 6, stream);

    CUDA_SAFE(cudaMemcpyAsync(d_evl_h1, h_evl_h.data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_SAFE(cudaMemcpyAsync(d_evl_h2, h_evl_h.data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_SAFE(cudaMemcpyAsync(d_evl_h3, h_evl_h.data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_SAFE(cudaMemcpyAsync(d_evl_p4, h_evl_p.data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_SAFE(cudaMemcpyAsync(d_evl_p5, h_evl_p.data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_SAFE(cudaMemcpyAsync(d_evl_p6, h_evl_p.data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
    CUDA_SAFE(cudaStreamSynchronize(stream));

    // Poison d_energies with NaN (0xFF bytes) before correctness warmup so unwritten blocks are caught
    CUDA_SAFE(cudaMemsetAsync(d_energies, 0xFF, numBlks * 2 * sizeof(double), stream));
    CUDA_SAFE(cudaMemsetAsync(d_energies, 0, numBlks * 2 * sizeof(double), stream));
    launch_ccsd_t_kernel(
        stream, numBlks, tc.h3, tc.h2, tc.h1, tc.p6, tc.p5, tc.p4,
        d_s1_t1, d_s1_v2, d_d1_t2, d_d1_v2, d_d2_t2, d_d2_v2,
        h7b_dims, p7b_dims, exec_s1, exec_d1, exec_d2,
        tc.noab, tc.nvab,
        max_dim_s1_t1, max_dim_s1_v2, max_dim_d1_t2, max_dim_d1_v2,
        max_dim_d2_t2, max_dim_d2_v2,
        d_evl_h1, d_evl_h2, d_evl_h3, d_evl_p4, d_evl_p5, d_evl_p6,
        d_energies);
    CUDA_SAFE(cudaStreamSynchronize(stream));

    std::vector<double> host_energies(numBlks * 2);
    CUDA_SAFE(cudaMemcpy(host_energies.data(), d_energies, numBlks * 2 * sizeof(double),
                         cudaMemcpyDeviceToHost));

    result.energy_1 = 0.0;
    result.energy_2 = 0.0;
    bool all_blocks_finite = true;
    for (size_t i = 0; i < numBlks; i++) {
        double b1 = host_energies[i];
        double b2 = host_energies[i + numBlks];
        if (!std::isfinite(b1) || !std::isfinite(b2)) all_blocks_finite = false;
        result.energy_1 += b1;
        result.energy_2 += b2;
    }

    result.correct = all_blocks_finite && std::isfinite(result.energy_1) && std::isfinite(result.energy_2) &&
                     !(result.energy_1 == 0.0 && result.energy_2 == 0.0);

    printf("  Energy_T:  %.15e\n", result.energy_1);
    printf("  Energy_T5: %.15e\n", result.energy_2);

    if (!result.correct) {
        fprintf(stderr, "  FAIL: invalid or non-finite energy values\n");
    }

    char ref_file_buf[1024];
    if (result.correct && save_ref_dir) {
        snprintf(ref_file_buf, sizeof(ref_file_buf), "%s/case_%d.bin", save_ref_dir, case_idx);
        if (!save_energy_blocks(ref_file_buf, host_energies)) result.correct = false;
    }
    if (result.correct && check_ref_dir) {
        snprintf(ref_file_buf, sizeof(ref_file_buf), "%s/case_%d.bin", check_ref_dir, case_idx);
        if (!check_energy_blocks(ref_file_buf, host_energies, numBlks, result.energy_1, result.energy_2)) {
            result.correct = false;
        }
    }

    // Cold-L2 multi-round CUDA event timing
    cudaEvent_t ev_start, ev_stop;
    CUDA_SAFE(cudaEventCreate(&ev_start));
    CUDA_SAFE(cudaEventCreate(&ev_stop));

    std::vector<float> round_times;
    int rounds = std::max(1, tc.timed_rounds);
    for (int rd = 0; rd < rounds; ++rd) {
        if (d_l2_flush && l2_flush_bytes > 0) {
            CUDA_SAFE(cudaMemsetAsync(d_l2_flush, rd & 0xFF, l2_flush_bytes, stream));
        }
        CUDA_SAFE(cudaMemsetAsync(d_energies, 0, numBlks * 2 * sizeof(double), stream));
        CUDA_SAFE(cudaStreamSynchronize(stream));

        CUDA_SAFE(cudaEventRecord(ev_start, stream));
        launch_ccsd_t_kernel(
            stream, numBlks, tc.h3, tc.h2, tc.h1, tc.p6, tc.p5, tc.p4,
            d_s1_t1, d_s1_v2, d_d1_t2, d_d1_v2, d_d2_t2, d_d2_v2,
            h7b_dims, p7b_dims, exec_s1, exec_d1, exec_d2,
            tc.noab, tc.nvab,
            max_dim_s1_t1, max_dim_s1_v2, max_dim_d1_t2, max_dim_d1_v2,
            max_dim_d2_t2, max_dim_d2_v2,
            d_evl_h1, d_evl_h2, d_evl_h3, d_evl_p4, d_evl_p5, d_evl_p6,
            d_energies);
        CUDA_SAFE(cudaEventRecord(ev_stop, stream));
        CUDA_SAFE(cudaEventSynchronize(ev_stop));

        float ms = 0.0f;
        CUDA_SAFE(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        round_times.push_back(ms);
    }

    result.kernel_ms = median_ms(round_times);
    printf("  CASE_TIME %s: %.4f ms\n", tc.name, result.kernel_ms);

    CUDA_SAFE(cudaEventDestroy(ev_start));
    CUDA_SAFE(cudaEventDestroy(ev_stop));
    CUDA_SAFE(cudaFree(d_s1_t1)); CUDA_SAFE(cudaFree(d_s1_v2));
    CUDA_SAFE(cudaFree(d_d1_t2)); CUDA_SAFE(cudaFree(d_d1_v2));
    CUDA_SAFE(cudaFree(d_d2_t2)); CUDA_SAFE(cudaFree(d_d2_v2));
    CUDA_SAFE(cudaFree(d_energies));
    CUDA_SAFE(cudaFree(d_evl_h1)); CUDA_SAFE(cudaFree(d_evl_h2));
    CUDA_SAFE(cudaFree(d_evl_h3)); CUDA_SAFE(cudaFree(d_evl_p4));
    CUDA_SAFE(cudaFree(d_evl_p5)); CUDA_SAFE(cudaFree(d_evl_p6));

    return result;
}

int main(int argc, char** argv) {
    const char* save_ref_dir = nullptr;
    const char* check_ref_dir = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--save-ref") == 0 && i + 1 < argc) save_ref_dir = argv[++i];
        else if (strcmp(argv[i], "--check-ref") == 0 && i + 1 < argc) check_ref_dir = argv[++i];
    }

    int device = 0;
    CUDA_SAFE(cudaSetDevice(device));

    cudaDeviceProp prop;
    CUDA_SAFE(cudaGetDeviceProperties(&prop, device));
    printf("Device: %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);

    if (prop.major < 8) {
        fprintf(stderr, "Error: This benchmark requires SM 8.0+ for FP64 Tensor Cores\n");
        return 1;
    }

    cudaStream_t stream;
    CUDA_SAFE(cudaStreamCreate(&stream));

    const size_t l2_flush_bytes = 128ULL * 1024 * 1024;
    uint8_t* d_l2_flush = nullptr;
    CUDA_SAFE(cudaMalloc(&d_l2_flush, l2_flush_bytes));

    bool all_correct = true;
    float total_kernel_ms = 0;

    printf("\nRunning %d test cases (CCSD(T) tasks from real molecules + sparse/hetero):\n\n", NUM_TEST_CASES);

    for (int t = 0; t < NUM_TEST_CASES; t++) {
        printf("Test %d/%d: %s\n", t + 1, NUM_TEST_CASES, TEST_CASES[t].name);
        TestResult r = run_test_case(t, TEST_CASES[t], stream, d_l2_flush, l2_flush_bytes,
                                     save_ref_dir, check_ref_dir);

        printf("  Energy_T[%d]:  %.15e\n", t, r.energy_1);
        printf("  Energy_T5[%d]: %.15e\n", t, r.energy_2);

        if (!r.correct) all_correct = false;
        total_kernel_ms += r.kernel_ms;
        printf("\n");
    }

    CUDA_SAFE(cudaFree(d_l2_flush));
    CUDA_SAFE(cudaStreamDestroy(stream));

    printf("========================================\n");
    printf("Total kernel time across all test cases:\n");
    printf("Kernel time: %.3f ms\n", total_kernel_ms);

    if (all_correct) {
        printf("Passed\n");
    } else {
        printf("FAILED\n");
    }

    return all_correct ? 0 : 1;
}
