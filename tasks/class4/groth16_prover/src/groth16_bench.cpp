/**
 * Groth16 ZK Prover Benchmark — CUDA-Hercules Class 4
 *
 * Constructs a mathematically satisfiable R1CS instance over BN254
 * (C(x) == A(x) * B(x) on the n-th roots of unity so Z_D(x) = x^n - 1
 * divides A(x)*B(x) - C(x) exactly), computes the full blinded Groth16 proof
 * (pi_A in G1, pi_B in G2, pi_C in G1) via Icicle as the cryptographic oracle,
 * and verifies candidate `solution.cu` shared libraries (`--custom-so`)
 * bit-for-bit on H(x) and affine (pi_A, pi_B, pi_C).
 */
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "icicle/backend/ntt_config.h"
#include "icicle/curves/params/bn254.h"
#include "icicle/msm.h"
#include "icicle/ntt.h"
#include "icicle/runtime.h"
#include "icicle/vec_ops.h"

#include "groth16_api.h"

using namespace bn254;
using Clock = std::chrono::high_resolution_clock;
using FpMs = std::chrono::duration<float, std::chrono::milliseconds::period>;

struct CircuitConfig {
    int log_n;
    const char* name;
};

static const std::vector<CircuitConfig> CONFIGS = {
    {18, "2^18 (256K constraints)"},
    {20, "2^20 (1M constraints)"},
    {22, "2^22 (4M constraints)"},
};

struct CustomGroth16Lib {
    void* handle = nullptr;
    int (*init)() = nullptr;
    void (*shutdown)() = nullptr;
    const char* (*last_error)() = nullptr;
    int (*prove)(const KhGroth16CircuitInput*, KhGroth16ProofOutput*) = nullptr;
    std::string load_error;
};

template <typename Fn>
static bool load_sym(void* handle, const char* name, Fn& out, std::string& err) {
    dlerror();
    void* sym = dlsym(handle, name);
    const char* derr = dlerror();
    if (derr != nullptr || sym == nullptr) {
        err = std::string("missing symbol: ") + name;
        return false;
    }
    out = reinterpret_cast<Fn>(sym);
    return true;
}

static bool load_custom_groth16(const char* so_path, CustomGroth16Lib& lib) {
    lib.handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib.handle) {
        lib.load_error = dlerror();
        return false;
    }
    if (!load_sym(lib.handle, "kh_groth16_init", lib.init, lib.load_error) ||
        !load_sym(lib.handle, "kh_groth16_shutdown", lib.shutdown, lib.load_error) ||
        !load_sym(lib.handle, "kh_groth16_last_error", lib.last_error, lib.load_error) ||
        !load_sym(lib.handle, "kh_groth16_prove", lib.prove, lib.load_error)) {
        dlclose(lib.handle);
        lib.handle = nullptr;
        return false;
    }
    return true;
}

static inline uint64_t splitmix64_next(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static scalar_t deterministic_scalar(uint64_t& st) {
    const scalar_t two16 = scalar_t::from(65536u);
    const scalar_t two32 = two16 * two16;
    const scalar_t two64 = two32 * two32;
    scalar_t acc = scalar_t::zero();
    for (int limb = 0; limb < 4; limb++) {
        uint64_t w = splitmix64_next(st);
        scalar_t hi = scalar_t::from(static_cast<uint32_t>(w >> 32));
        scalar_t lo = scalar_t::from(static_cast<uint32_t>(w & 0xFFFFFFFFULL));
        acc = acc * two64 + hi * two32 + lo;
    }
    return acc;
}

static void fill_deterministic_scalars(scalar_t* out, int n, uint64_t seed) {
    uint64_t st = seed;
    for (int i = 0; i < n; i++) {
        out[i] = deterministic_scalar(st);
    }
}

static scalar_t pow_u64(scalar_t base, uint64_t exp) {
    scalar_t res = scalar_t::one();
    while (exp > 0) {
        if (exp & 1ULL) res = res * base;
        base = base * base;
        exp >>= 1;
    }
    return res;
}

struct CircuitFixture {
    int log_n = 0;
    int n = 0;
    int m = 0;
    int m_priv = 0;
    scalar_t coset_gen;
    std::unique_ptr<scalar_t[]> a_evals;
    std::unique_ptr<scalar_t[]> b_evals;
    std::unique_ptr<scalar_t[]> c_evals;
    std::unique_ptr<scalar_t[]> witness;
    std::unique_ptr<scalar_t[]> w_priv;
    std::unique_ptr<affine_t[]> pk_A;
    std::unique_ptr<affine_t[]> pk_B1;
    std::unique_ptr<g2_affine_t[]> pk_B2;
    std::unique_ptr<affine_t[]> pk_H;
    std::unique_ptr<affine_t[]> pk_K;
    scalar_t r_blind;
    scalar_t s_blind;
    affine_t alpha_g1;
    affine_t beta_g1;
    g2_affine_t beta_g2;
    affine_t delta_g1;
    g2_affine_t delta_g2;
};

static CircuitFixture build_satisfiable_fixture(int log_n) {
    CircuitFixture fx;
    fx.log_n = log_n;
    fx.n = 1 << log_n;
    fx.m = fx.n;
    fx.m_priv = fx.n / 2;
    fx.coset_gen = scalar_t::omega(log_n + 2);

    fx.a_evals = std::make_unique<scalar_t[]>(fx.n);
    fx.b_evals = std::make_unique<scalar_t[]>(fx.n);
    fx.c_evals = std::make_unique<scalar_t[]>(fx.n);
    fx.witness = std::make_unique<scalar_t[]>(fx.m);
    fx.w_priv = std::make_unique<scalar_t[]>(fx.m_priv);
    fx.pk_A = std::make_unique<affine_t[]>(fx.m);
    fx.pk_B1 = std::make_unique<affine_t[]>(fx.m);
    fx.pk_B2 = std::make_unique<g2_affine_t[]>(fx.m);
    fx.pk_H = std::make_unique<affine_t[]>(fx.n);
    fx.pk_K = std::make_unique<affine_t[]>(fx.m_priv);

    // Satisfiable R1CS evaluations on the n-th roots of unity: c_evals[i] = a_evals[i] * b_evals[i].
    // Force highest degree coefficient (n - 1) to zero so deg(A), deg(B) <= n - 2 and deg(H) <= n - 3 < n.
    auto a_poly = std::make_unique<scalar_t[]>(fx.n);
    auto b_poly = std::make_unique<scalar_t[]>(fx.n);
    fill_deterministic_scalars(a_poly.get(), fx.n, 0xA11CE000ULL + static_cast<uint64_t>(log_n));
    fill_deterministic_scalars(b_poly.get(), fx.n, 0xB0B00000ULL + static_cast<uint64_t>(log_n));
    a_poly[fx.n - 1] = scalar_t::zero();
    b_poly[fx.n - 1] = scalar_t::zero();

    auto init_cfg = default_ntt_init_domain_config();
    ntt_init_domain(scalar_t::omega(log_n), init_cfg);
    NTTConfig<scalar_t> ntt_cfg = default_ntt_config<scalar_t>();
    ntt(a_poly.get(), fx.n, NTTDir::kForward, ntt_cfg, fx.a_evals.get());
    ntt(b_poly.get(), fx.n, NTTDir::kForward, ntt_cfg, fx.b_evals.get());
    ntt_release_domain<scalar_t>();

    for (int i = 0; i < fx.n; i++) {
        fx.c_evals[i] = fx.a_evals[i] * fx.b_evals[i];
    }

    fill_deterministic_scalars(fx.witness.get(), fx.m, 0xC0FFEE00ULL + static_cast<uint64_t>(log_n));
    std::memcpy(fx.w_priv.get(), fx.witness.get(), fx.m_priv * sizeof(scalar_t));

    projective_t::rand_host_many(fx.pk_A.get(), fx.m);
    projective_t::rand_host_many(fx.pk_B1.get(), fx.m);
    g2_projective_t::rand_host_many(fx.pk_B2.get(), fx.m);
    projective_t::rand_host_many(fx.pk_H.get(), fx.n);
    projective_t::rand_host_many(fx.pk_K.get(), fx.m_priv);

    uint64_t blind_seed = 0xD15EA5E0ULL + static_cast<uint64_t>(log_n);
    fx.r_blind = deterministic_scalar(blind_seed);
    fx.s_blind = deterministic_scalar(blind_seed);

    affine_t g1_setup[3];
    g2_affine_t g2_setup[2];
    projective_t::rand_host_many(g1_setup, 3);
    g2_projective_t::rand_host_many(g2_setup, 2);
    fx.alpha_g1 = g1_setup[0];
    fx.beta_g1 = g1_setup[1];
    fx.delta_g1 = g1_setup[2];
    fx.beta_g2 = g2_setup[0];
    fx.delta_g2 = g2_setup[1];
    return fx;
}

struct IcicleProveBreakdown {
    float phase1_ms = 0.0f;
    float ifft_ms = 0.0f;
    float fft_ms = 0.0f;
    float elem_ms = 0.0f;
    float ifft2_ms = 0.0f;
    float phase2_ms = 0.0f;
    float msm_A_ms = 0.0f;
    float msm_B1_ms = 0.0f;
    float msm_B2_ms = 0.0f;
    float msm_H_ms = 0.0f;
    float msm_C_ms = 0.0f;
    bool divisible_ok = false;
};

static IcicleProveBreakdown run_icicle_prover(
    const CircuitFixture& fx,
    KhGroth16ProofOutput& out
) {
    IcicleProveBreakdown br;
    const int n = fx.n;
    const int n2 = 2 * n;

    auto a_coeff = std::make_unique<scalar_t[]>(n);
    auto b_coeff = std::make_unique<scalar_t[]>(n);
    auto c_coeff = std::make_unique<scalar_t[]>(n);
    auto a_ext = std::make_unique<scalar_t[]>(n2);
    auto b_ext = std::make_unique<scalar_t[]>(n2);
    auto c_ext = std::make_unique<scalar_t[]>(n2);
    auto ab_ext = std::make_unique<scalar_t[]>(n2);
    auto num_ext = std::make_unique<scalar_t[]>(n2);
    auto h_ext = std::make_unique<scalar_t[]>(n2);
    auto inv_z = std::make_unique<scalar_t[]>(n2);

    // On coset g * omega_{2n}^k with g = omega_{4n}, (g * omega_{2n}^k)^n - 1 = g^n * (-1)^k - 1.
    const scalar_t g_pow_n = pow_u64(fx.coset_gen, static_cast<uint64_t>(n));
    const scalar_t one = scalar_t::one();
    const scalar_t inv_z_even = (g_pow_n - one).inverse();
    const scalar_t inv_z_odd = ((scalar_t::zero() - g_pow_n) - one).inverse();
    for (int k = 0; k < n2; k++) {
        inv_z[k] = (k & 1) ? inv_z_odd : inv_z_even;
    }

    auto init_cfg = default_ntt_init_domain_config();
    ntt_init_domain(scalar_t::omega(fx.log_n), init_cfg);
    NTTConfig<scalar_t> cfg_n = default_ntt_config<scalar_t>();
    ntt(fx.a_evals.get(), n, NTTDir::kInverse, cfg_n, a_coeff.get()); // warmup

    auto t_p1_start = Clock::now();
    auto t0 = Clock::now();
    ntt(fx.a_evals.get(), n, NTTDir::kInverse, cfg_n, a_coeff.get());
    ntt(fx.b_evals.get(), n, NTTDir::kInverse, cfg_n, b_coeff.get());
    ntt(fx.c_evals.get(), n, NTTDir::kInverse, cfg_n, c_coeff.get());
    auto t1 = Clock::now();
    br.ifft_ms = FpMs(t1 - t0).count();
    ntt_release_domain<scalar_t>();

    std::memset(a_ext.get(), 0, n2 * sizeof(scalar_t));
    std::memset(b_ext.get(), 0, n2 * sizeof(scalar_t));
    std::memset(c_ext.get(), 0, n2 * sizeof(scalar_t));
    std::memcpy(a_ext.get(), a_coeff.get(), n * sizeof(scalar_t));
    std::memcpy(b_ext.get(), b_coeff.get(), n * sizeof(scalar_t));
    std::memcpy(c_ext.get(), c_coeff.get(), n * sizeof(scalar_t));

    ntt_init_domain(scalar_t::omega(fx.log_n + 1), init_cfg);
    NTTConfig<scalar_t> cfg_2n = default_ntt_config<scalar_t>();
    cfg_2n.coset_gen = fx.coset_gen;

    t0 = Clock::now();
    ntt(a_ext.get(), n2, NTTDir::kForward, cfg_2n, a_ext.get());
    ntt(b_ext.get(), n2, NTTDir::kForward, cfg_2n, b_ext.get());
    ntt(c_ext.get(), n2, NTTDir::kForward, cfg_2n, c_ext.get());
    t1 = Clock::now();
    br.fft_ms = FpMs(t1 - t0).count();

    t0 = Clock::now();
    VecOpsConfig vec_cfg = default_vec_ops_config();
    vector_mul(a_ext.get(), b_ext.get(), n2, vec_cfg, ab_ext.get());
    vector_sub(ab_ext.get(), c_ext.get(), n2, vec_cfg, num_ext.get());
    vector_mul(num_ext.get(), inv_z.get(), n2, vec_cfg, h_ext.get());
    t1 = Clock::now();
    br.elem_ms = FpMs(t1 - t0).count();

    t0 = Clock::now();
    ntt(h_ext.get(), n2, NTTDir::kInverse, cfg_2n, h_ext.get());
    t1 = Clock::now();
    br.ifft2_ms = FpMs(t1 - t0).count();

    auto t_p1_end = Clock::now();
    br.phase1_ms = FpMs(t_p1_end - t_p1_start).count();
    ntt_release_domain<scalar_t>();

    // Exact polynomial division check: deg(H) < n so coefficients [n .. 2n-1] must vanish.
    br.divisible_ok = true;
    for (int k = n; k < n2; k++) {
        if (h_ext[k] != scalar_t::zero()) {
            br.divisible_ok = false;
            break;
        }
    }
    std::memcpy(out.h_coeff, h_ext.get(), n * sizeof(scalar_t));

    // Phase 2: 5 MSMs + Groth16 blinding assembly
    projective_t msm_a, msm_b1, msm_h, msm_k;
    g2_projective_t msm_b2;
    auto msm_cfg = default_msm_config();
    msm(fx.witness.get(), fx.pk_A.get(), fx.m, msm_cfg, &msm_a); // warmup

    auto t_p2_start = Clock::now();
    t0 = Clock::now();
    msm(fx.witness.get(), fx.pk_A.get(), fx.m, msm_cfg, &msm_a);
    t1 = Clock::now();
    br.msm_A_ms = FpMs(t1 - t0).count();

    t0 = Clock::now();
    msm(fx.witness.get(), fx.pk_B1.get(), fx.m, msm_cfg, &msm_b1);
    t1 = Clock::now();
    br.msm_B1_ms = FpMs(t1 - t0).count();

    t0 = Clock::now();
    msm(fx.witness.get(), fx.pk_B2.get(), fx.m, msm_cfg, &msm_b2);
    t1 = Clock::now();
    br.msm_B2_ms = FpMs(t1 - t0).count();

    t0 = Clock::now();
    msm(out.h_coeff, fx.pk_H.get(), fx.n, msm_cfg, &msm_h);
    t1 = Clock::now();
    br.msm_H_ms = FpMs(t1 - t0).count();

    t0 = Clock::now();
    msm(fx.w_priv.get(), fx.pk_K.get(), fx.m_priv, msm_cfg, &msm_k);
    t1 = Clock::now();
    br.msm_C_ms = FpMs(t1 - t0).count();

    const projective_t alpha_p = projective_t::from_affine(fx.alpha_g1);
    const projective_t beta1_p = projective_t::from_affine(fx.beta_g1);
    const projective_t delta1_p = projective_t::from_affine(fx.delta_g1);
    const g2_projective_t beta2_p = g2_projective_t::from_affine(fx.beta_g2);
    const g2_projective_t delta2_p = g2_projective_t::from_affine(fx.delta_g2);

    out.pi_A = alpha_p + msm_a + fx.r_blind * delta1_p;
    const projective_t pi_B1 = beta1_p + msm_b1 + fx.s_blind * delta1_p;
    out.pi_B = beta2_p + msm_b2 + fx.s_blind * delta2_p;
    const scalar_t rs = fx.r_blind * fx.s_blind;
    out.pi_C = msm_k + msm_h + fx.s_blind * out.pi_A + fx.r_blind * pi_B1 - rs * delta1_p;

    auto t_p2_end = Clock::now();
    br.phase2_ms = FpMs(t_p2_end - t_p2_start).count();
    return br;
}

static bool verify_proof_equal(
    int n,
    const KhGroth16ProofOutput& ref_out,
    const KhGroth16ProofOutput& sol_out,
    std::string& reason
) {
    for (int i = 0; i < n; i++) {
        if (ref_out.h_coeff[i] != sol_out.h_coeff[i]) {
            reason = "h_coeff mismatch at index " + std::to_string(i);
            return false;
        }
    }
    projective_t ref_a = ref_out.pi_A, sol_a = sol_out.pi_A;
    if (!(ref_a.to_affine() == sol_a.to_affine())) {
        reason = "proof element pi_A (G1) mismatch vs cryptographic reference";
        return false;
    }
    g2_projective_t ref_b = ref_out.pi_B, sol_b = sol_out.pi_B;
    if (!(ref_b.to_affine() == sol_b.to_affine())) {
        reason = "proof element pi_B (G2) mismatch vs cryptographic reference";
        return false;
    }
    projective_t ref_c = ref_out.pi_C, sol_c = sol_out.pi_C;
    if (!(ref_c.to_affine() == sol_c.to_affine())) {
        reason = "proof element pi_C (G1) mismatch vs cryptographic reference";
        return false;
    }
    return true;
}

int main(int argc, char* argv[]) {
    const char* device = "CPU";
    const char* backend_dir = nullptr;
    const char* custom_so = nullptr;
    int max_log_n = 22;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = argv[++i];
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend_dir = argv[++i];
        else if (strcmp(argv[i], "--custom-so") == 0 && i + 1 < argc) custom_so = argv[++i];
        else if (strcmp(argv[i], "--max-log-n") == 0 && i + 1 < argc) max_log_n = std::atoi(argv[++i]);
    }

    if (backend_dir) {
        icicle_load_backend(backend_dir, true);
    }
    if (strcmp(device, "CPU") != 0) {
        if (icicle_is_device_available(device) != eIcicleError::SUCCESS) {
            std::cerr << "Device " << device << " not available!" << std::endl;
            return 1;
        }
        icicle_set_device(device);
    }

    CustomGroth16Lib custom_lib;
    if (custom_so) {
        int dev_count = 0;
        cudaError_t cerr = cudaGetDeviceCount(&dev_count);
        if (cerr != cudaSuccess || dev_count <= 0) {
            std::cerr << "CUDA device unavailable for custom solution: "
                      << cudaGetErrorString(cerr) << std::endl;
            return 1;
        }
        cudaSetDevice(0);
        if (!load_custom_groth16(custom_so, custom_lib)) {
            std::cerr << "Failed to load custom Groth16 solution: " << custom_lib.load_error << std::endl;
            return 1;
        }
        if (custom_lib.init() != 0) {
            const char* msg = custom_lib.last_error ? custom_lib.last_error() : "init failed";
            std::cerr << "Custom Groth16 init failed: " << (msg ? msg : "init failed") << std::endl;
            dlclose(custom_lib.handle);
            return 1;
        }
    }

    std::cout << "Reference Device: " << device << std::endl;
    if (custom_so) {
        std::cout << "Custom Solution:  " << custom_so << std::endl;
    }
    std::cout << "\n=== Groth16 Prover Benchmark (BN254) ===" << std::endl;

    float ref_grand_total = 0.0f;
    float sol_grand_total = 0.0f;
    bool all_passed = true;

    for (const auto& cfg : CONFIGS) {
        if (cfg.log_n > max_log_n) continue;
        const int n = 1 << cfg.log_n;
        std::cout << "\n--- Circuit: " << cfg.name << " ---" << std::endl;

        CircuitFixture fx = build_satisfiable_fixture(cfg.log_n);
        auto h_ref = std::make_unique<scalar_t[]>(n);
        KhGroth16ProofOutput ref_out{};
        ref_out.h_coeff = h_ref.get();

        IcicleProveBreakdown br = run_icicle_prover(fx, ref_out);
        if (!br.divisible_ok) {
            std::cerr << "  INTERNAL ERROR: R1CS polynomial not divisible by Z_D!" << std::endl;
            all_passed = false;
            break;
        }
        float ref_circuit_ms = br.phase1_ms + br.phase2_ms;
        ref_grand_total += ref_circuit_ms;
        std::printf("  Reference E2E: %.2f ms (Phase1: %.2f ms, Phase2: %.2f ms)\n",
                    ref_circuit_ms, br.phase1_ms, br.phase2_ms);

        if (custom_so) {
            KhGroth16CircuitInput c_in{};
            c_in.log_n = fx.log_n;
            c_in.witness_len = fx.m;
            c_in.priv_witness_len = fx.m_priv;
            c_in.a_evals = fx.a_evals.get();
            c_in.b_evals = fx.b_evals.get();
            c_in.c_evals = fx.c_evals.get();
            c_in.coset_gen = fx.coset_gen;
            c_in.witness = fx.witness.get();
            c_in.w_priv = fx.w_priv.get();
            c_in.pk_A = fx.pk_A.get();
            c_in.pk_B1 = fx.pk_B1.get();
            c_in.pk_B2 = fx.pk_B2.get();
            c_in.pk_H = fx.pk_H.get();
            c_in.pk_K = fx.pk_K.get();
            c_in.r_blind = fx.r_blind;
            c_in.s_blind = fx.s_blind;
            c_in.alpha_g1 = fx.alpha_g1;
            c_in.beta_g1 = fx.beta_g1;
            c_in.beta_g2 = fx.beta_g2;
            c_in.delta_g1 = fx.delta_g1;
            c_in.delta_g2 = fx.delta_g2;

            auto h_sol = std::make_unique<scalar_t[]>(n);
            KhGroth16ProofOutput sol_out{};
            sol_out.h_coeff = h_sol.get();

            int w_rc = custom_lib.prove(&c_in, &sol_out);
            cudaError_t w_cerr = cudaDeviceSynchronize();
            std::memset(h_sol.get(), 0xA5, static_cast<size_t>(n) * sizeof(scalar_t));
            sol_out.pi_A = projective_t::zero();
            sol_out.pi_B = g2_projective_t::zero();
            sol_out.pi_C = projective_t::zero();

            auto t0 = Clock::now();
            int rc = custom_lib.prove(&c_in, &sol_out);
            cudaError_t cerr = cudaDeviceSynchronize();
            auto t1 = Clock::now();
            float sol_ms = FpMs(t1 - t0).count();

            std::string verify_err;
            bool ok = (w_rc == 0) && (rc == 0) && (w_cerr == cudaSuccess) && (cerr == cudaSuccess);
            if (!ok) {
                const char* msg = custom_lib.last_error ? custom_lib.last_error() : "";
                verify_err = (msg && msg[0]) ? msg : "kh_groth16_prove returned non-zero or CUDA error";
            } else {
                ok = verify_proof_equal(n, ref_out, sol_out, verify_err);
            }
            std::printf("  Solution E2E:  %.2f ms [%s]\n", sol_ms, ok ? "PASS" : "FAIL");
            if (!ok) {
                std::cout << "    error: " << verify_err << std::endl;
                all_passed = false;
            }
            sol_grand_total += sol_ms;
        }
    }

    if (custom_lib.handle) {
        custom_lib.shutdown();
        dlclose(custom_lib.handle);
    }

    const float primary_ms = custom_so ? sol_grand_total : ref_grand_total;
    std::cout << "\n=== Summary ===" << std::endl;
    std::cout << (all_passed ? "Passed" : "FAILED") << std::endl;
    std::printf("Reference time: %.4f ms\n", ref_grand_total);
    std::printf("Kernel time: %.4f ms\n", all_passed ? primary_ms : -1.0f);
    if (custom_so && all_passed && sol_grand_total > 0.0f && ref_grand_total > 0.0f) {
        std::printf("Speedup: %.4fx\n", ref_grand_total / sol_grand_total);
    }
    return all_passed ? 0 : 1;
}
