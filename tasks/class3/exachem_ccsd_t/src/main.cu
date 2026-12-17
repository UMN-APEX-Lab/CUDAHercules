/*
 * Standalone benchmark harness for ExaChem CCSD(T) fully-fused GPU kernel.
 *
 * Loads authentic converged PySCF RHF-CCSD spin-orbital molecular tensors
 * (T1, T2, anti-symmetrized 2-electron MO integrals <pq||rs>, Hartree-Fock
 * orbital energies, Sz spin-conservation -1 execution masks, and heterogeneous
 * spin-tile dimensions) across seven real molecular and PubChem 3D pharmaceutical
 * systems:
 *   1. H2O / aug-cc-pVDZ
 *   2. CH3OH (Methanol) / cc-pVDZ
 *   3. PubChem Caffeine (CID 2519) / 6-31G       (1,000,000 grid blocks)
 *   4. C6H6 (Benzene) / 6-31G
 *   5. PubChem Ibuprofen (CID 3672) / 6-31G      (700,000 non-aligned grid blocks)
 *   6. HCONH2 (Formamide) / cc-pVDZ
 *   7. PubChem Aspirin (CID 2244) / 6-31G        (729,000 grid blocks)
 *
 * Verifies EVERY per-tile entry d_energies[0 .. 2*numBlks-1] with NaN output
 * poisoning when --check-ref is used, and reports cold-L2 median CUDA event timing.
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
    const char* exabin_file;
    int noab, nvab;           // fallback number of occupied/virtual orbital blocks
    int h1, h2, h3;           // fallback occupied tile dimensions
    int p4, p5, p6;           // fallback virtual tile dimensions
    int h7_dim;               // fallback occupied inner-loop block size
    int p7_dim;               // fallback virtual inner-loop block size
    bool sparse_hetero;       // fallback -1 execution skips & heterogeneous h7b/p7b lengths
    int timed_rounds;         // number of cold-L2 timed launches
    uint64_t seed;
};

static const TestCase TEST_CASES[] = {
    {"H2O_aug_cc_pvdz",
     "H2O_aug_cc_pvdz.exabin",
     2, 4,
     4, 4, 4,
     18, 18, 18,
     4, 18, true, 5, 1043ULL},

    {"CH3OH_cc_pvdz",
     "CH3OH_cc_pvdz.exabin",
     4, 4,
     4, 3, 4,
     20, 19, 20,
     4, 20, true, 5, 2089ULL},

    {"PubChem_Caffeine_6_31g",
     "PubChem_Caffeine_6_31g.exabin",
     2, 6,
     37, 37, 37,
     40, 40, 40,
     37, 40, true, 4, 3519ULL},

    {"C6H6_6_31g",
     "C6H6_6_31g.exabin",
     4, 4,
     8, 7, 8,
     23, 22, 23,
     8, 23, true, 5, 4211ULL},

    {"PubChem_Ibuprofen_6_31g",
     "PubChem_Ibuprofen_6_31g.exabin",
     2, 8,
     40, 40, 40,
     40, 40, 27,
     40, 40, true, 4, 5672ULL},

    {"HCONH2_cc_pvdz",
     "HCONH2_cc_pvdz.exabin",
     4, 4,
     5, 4, 5,
     23, 22, 23,
     5, 23, true, 5, 6777ULL},

    {"PubChem_Aspirin_6_31g",
     "PubChem_Aspirin_6_31g.exabin",
     2, 6,
     34, 34, 34,
     40, 40, 40,
     34, 40, true, 4, 7244ULL},
};

static const int NUM_TEST_CASES = sizeof(TEST_CASES) / sizeof(TEST_CASES[0]);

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

static bool fread_exact(void* dst, size_t elem_sz, size_t cnt, FILE* f) {
    return std::fread(dst, elem_sz, cnt, f) == cnt;
}

static std::string resolve_exabin_path(const char* fname) {
    if (!fname) return "";
    std::vector<std::string> candidates;
    if (const char* env_dir = std::getenv("HERCULES_DATA_DIR")) {
        candidates.push_back(std::string(env_dir) + "/exachem/" + fname);
    }
    candidates.push_back(std::string("data/") + fname);
    candidates.push_back(std::string("../data/") + fname);
    for (const auto& p : candidates) {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (f) {
            std::fclose(f);
            return p;
        }
    }
    return "";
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

static TestResult run_test_case(int case_idx, TestCase tc, cudaStream_t stream,
                                uint8_t* d_l2_flush, size_t l2_flush_bytes,
                                const char* save_ref_dir, const char* check_ref_dir) {
    TestResult result = {0, 0, 0, false};

    int h7b_dims[MAX_NOAB];
    int p7b_dims[MAX_NVAB];
    int exec_s1[9];
    int exec_d1[9 * MAX_NOAB];
    int exec_d2[9 * MAX_NVAB];
    memset(h7b_dims, 0, sizeof(h7b_dims));
    memset(p7b_dims, 0, sizeof(p7b_dims));
    memset(exec_s1, -1, sizeof(exec_s1));
    memset(exec_d1, -1, sizeof(exec_d1));
    memset(exec_d2, -1, sizeof(exec_d2));

    int n_s1_blks = 9, n_d1_blks = 0, n_d2_blks = 0;
    int max_hdim = 0, max_pdim = 0;
    std::vector<double> h_evl[6];
    std::vector<double> h_s1_t1, h_s1_v2, h_d1_t2, h_d1_v2, h_d2_t2, h_d2_v2;

    std::string exabin_path = resolve_exabin_path(tc.exabin_file);
    bool loaded_real = false;
    if (!exabin_path.empty()) {
        FILE* f = std::fopen(exabin_path.c_str(), "rb");
        if (f) {
            char magic[4];
            int32_t hdr[11];
            double et_pyscf = 0.0;
            if (fread_exact(magic, 1, 4, f) && std::memcmp(magic, "EXA1", 4) == 0 &&
                fread_exact(hdr, sizeof(int32_t), 11, f) &&
                fread_exact(&et_pyscf, sizeof(double), 1, f)) {
                tc.noab = hdr[0]; tc.nvab = hdr[1];
                tc.h1 = hdr[2]; tc.h2 = hdr[3]; tc.h3 = hdr[4];
                tc.p4 = hdr[5]; tc.p5 = hdr[6]; tc.p6 = hdr[7];
                n_s1_blks = hdr[8]; n_d1_blks = hdr[9]; n_d2_blks = hdr[10];

                if (tc.noab > 0 && tc.noab <= MAX_NOAB && tc.nvab > 0 && tc.nvab <= MAX_NVAB &&
                    fread_exact(h7b_dims, sizeof(int32_t), tc.noab, f) &&
                    fread_exact(p7b_dims, sizeof(int32_t), tc.nvab, f) &&
                    fread_exact(exec_s1, sizeof(int32_t), 9, f) &&
                    fread_exact(exec_d1, sizeof(int32_t), 9 * tc.noab, f) &&
                    fread_exact(exec_d2, sizeof(int32_t), 9 * tc.nvab, f)) {
                    max_hdim = std::max({tc.h1, tc.h2, tc.h3});
                    for (int i = 0; i < tc.noab; ++i) max_hdim = std::max(max_hdim, h7b_dims[i]);
                    max_pdim = std::max({tc.p4, tc.p5, tc.p6});
                    for (int i = 0; i < tc.nvab; ++i) max_pdim = std::max(max_pdim, p7b_dims[i]);
                    int max_evl = std::max(max_hdim, max_pdim);

                    bool evl_ok = true;
                    for (int k = 0; k < 6; ++k) {
                        h_evl[k].resize(max_evl);
                        if (!fread_exact(h_evl[k].data(), sizeof(double), max_evl, f)) {
                            evl_ok = false;
                            break;
                        }
                    }
                    if (evl_ok) {
                        size_t md_s1_t1 = (size_t)max_pdim * max_hdim;
                        size_t md_s1_v2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
                        size_t md_d1_t2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
                        size_t md_d1_v2 = (size_t)max_pdim * max_hdim * max_hdim * max_hdim;
                        size_t md_d2_t2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
                        size_t md_d2_v2 = (size_t)max_pdim * max_pdim * max_pdim * max_hdim;

                        h_s1_t1.resize((size_t)n_s1_blks * md_s1_t1);
                        h_s1_v2.resize((size_t)n_s1_blks * md_s1_v2);
                        h_d1_t2.resize((size_t)n_d1_blks * md_d1_t2);
                        h_d1_v2.resize((size_t)n_d1_blks * md_d1_v2);
                        h_d2_t2.resize((size_t)n_d2_blks * md_d2_t2);
                        h_d2_v2.resize((size_t)n_d2_blks * md_d2_v2);

                        loaded_real =
                            fread_exact(h_s1_t1.data(), sizeof(double), h_s1_t1.size(), f) &&
                            fread_exact(h_s1_v2.data(), sizeof(double), h_s1_v2.size(), f) &&
                            fread_exact(h_d1_t2.data(), sizeof(double), h_d1_t2.size(), f) &&
                            fread_exact(h_d1_v2.data(), sizeof(double), h_d1_v2.size(), f) &&
                            fread_exact(h_d2_t2.data(), sizeof(double), h_d2_t2.size(), f) &&
                            fread_exact(h_d2_v2.data(), sizeof(double), h_d2_v2.size(), f);
                    }
                }
            }
            std::fclose(f);
        }
    }

    if (!loaded_real) {
        n_s1_blks = 9;
        n_d1_blks = 0;
        n_d2_blks = 0;
        max_hdim = std::max({tc.h1, tc.h2, tc.h3, tc.h7_dim});
        max_pdim = std::max({tc.p4, tc.p5, tc.p6, tc.p7_dim});
        for (int i = 0; i < tc.noab; i++) {
            h7b_dims[i] = tc.sparse_hetero ? std::max(3, tc.h7_dim - (i % 2) * 1) : tc.h7_dim;
            max_hdim = std::max(max_hdim, h7b_dims[i]);
        }
        for (int i = 0; i < tc.nvab; i++) {
            p7b_dims[i] = tc.sparse_hetero ? std::max(6, tc.p7_dim - (i % 3) * 7) : tc.p7_dim;
            max_pdim = std::max(max_pdim, p7b_dims[i]);
        }
        for (int i = 0; i < 9; i++) {
            exec_s1[i] = (tc.sparse_hetero && (i == 2 || i == 7)) ? -1 : i;
        }
        for (int n = 0; n < tc.noab; n++) {
            for (int i = 0; i < 9; i++) {
                bool skip = tc.sparse_hetero && (((n * 7 + i * 3) % 10) < 4);
                exec_d1[n * 9 + i] = skip ? -1 : n_d1_blks++;
            }
        }
        for (int n = 0; n < tc.nvab; n++) {
            for (int i = 0; i < 9; i++) {
                bool skip = tc.sparse_hetero && (((n * 5 + i * 2) % 10) < 4);
                exec_d2[n * 9 + i] = skip ? -1 : n_d2_blks++;
            }
        }
    }

    size_t max_dim_s1_t1 = (size_t)max_pdim * max_hdim;
    size_t max_dim_s1_v2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
    size_t max_dim_d1_t2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
    size_t max_dim_d1_v2 = (size_t)max_pdim * max_hdim * max_hdim * max_hdim;
    size_t max_dim_d2_t2 = (size_t)max_pdim * max_pdim * max_hdim * max_hdim;
    size_t max_dim_d2_v2 = (size_t)max_pdim * max_pdim * max_pdim * max_hdim;

    size_t size_s1_t1 = (size_t)std::max(1, n_s1_blks) * max_dim_s1_t1;
    size_t size_s1_v2 = (size_t)std::max(1, n_s1_blks) * max_dim_s1_v2;
    size_t size_d1_t2 = (size_t)std::max(1, n_d1_blks) * max_dim_d1_t2;
    size_t size_d1_v2 = (size_t)std::max(1, n_d1_blks) * max_dim_d1_v2;
    size_t size_d2_t2 = (size_t)std::max(1, n_d2_blks) * max_dim_d2_t2;
    size_t size_d2_v2 = (size_t)std::max(1, n_d2_blks) * max_dim_d2_v2;

    size_t numBlks = (size_t)CEIL_DIV(tc.h3, 4) * CEIL_DIV(tc.h2, 4) *
                     CEIL_DIV(tc.h1, 4) * CEIL_DIV(tc.p6, 4) *
                     CEIL_DIV(tc.p5, 4) * CEIL_DIV(tc.p4, 4);

    size_t total_bytes = (size_s1_t1 + size_s1_v2 + size_d1_t2 + size_d1_v2 +
                          size_d2_t2 + size_d2_v2) * sizeof(double);

    printf("  [%s] source=%s noab=%d nvab=%d h=(%d,%d,%d) p=(%d,%d,%d)\n",
           tc.name, loaded_real ? "PySCF_EXA1" : "offline_fallback",
           tc.noab, tc.nvab, tc.h1, tc.h2, tc.h3, tc.p4, tc.p5, tc.p6);
    printf("  Grid blocks: %zu, Tensor memory: %.1f MB\n", numBlks, total_bytes / 1e6);

    int max_evl_dim = std::max(max_hdim, max_pdim);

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

    if (loaded_real) {
        CUDA_SAFE(cudaMemcpyAsync(d_s1_t1, h_s1_t1.data(), h_s1_t1.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_SAFE(cudaMemcpyAsync(d_s1_v2, h_s1_v2.data(), h_s1_v2.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_SAFE(cudaMemcpyAsync(d_d1_t2, h_d1_t2.data(), h_d1_t2.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_SAFE(cudaMemcpyAsync(d_d1_v2, h_d1_v2.data(), h_d1_v2.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_SAFE(cudaMemcpyAsync(d_d2_t2, h_d2_t2.data(), h_d2_t2.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        CUDA_SAFE(cudaMemcpyAsync(d_d2_v2, h_d2_v2.data(), h_d2_v2.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
        double* d_evls[6] = {d_evl_h1, d_evl_h2, d_evl_h3, d_evl_p4, d_evl_p5, d_evl_p6};
        for (int k = 0; k < 6; ++k) {
            CUDA_SAFE(cudaMemcpyAsync(d_evls[k], h_evl[k].data(), max_evl_dim * sizeof(double), cudaMemcpyHostToDevice, stream));
        }
    } else {
        std::vector<double> h_evl_h(max_evl_dim), h_evl_p(max_evl_dim);
        fill_eigenvalues(h_evl_h.data(), max_evl_dim, -1.5, -0.1);
        fill_eigenvalues(h_evl_p.data(), max_evl_dim, 0.5, 0.1);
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
    }
    CUDA_SAFE(cudaStreamSynchronize(stream));

    // Poison d_energies with NaN (0xFF bytes) before correctness launch so unwritten blocks fail finiteness
    CUDA_SAFE(cudaMemsetAsync(d_energies, 0xFF, numBlks * 2 * sizeof(double), stream));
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
        CUDA_SAFE(cudaMemsetAsync(d_energies, 0xFF, numBlks * 2 * sizeof(double), stream));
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

    printf("\nRunning %d test cases (PySCF converged RHF-CCSD molecular & PubChem pharmaceutical systems):\n\n", NUM_TEST_CASES);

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
