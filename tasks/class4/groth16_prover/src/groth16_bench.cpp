/**
 * Groth16 ZK Prover Benchmark — CUDA-Hercules Class 4
 *
 * Parses authentic production PSE Ethereum Foundation Semaphore v4 `.zkey`
 * files (`semaphore_20_zkey.zkey` at 2^13 and `semaphore_32_zkey.zkey` at 2^14)
 * for Montgomery-decoded BN254 G1/G2 ceremony SRS points and R1CS sparse (A, B)
 * constraints, homomorphically expands the ceremony SRS pool up to 2^19..2^21
 * (2.10M constraints), computes the full blinded Groth16 proof (pi_A in G1,
 * pi_B in G2, pi_C in G1) via Icicle as the cryptographic oracle, and verifies
 * candidate `solution.cu` shared libraries (`--custom-so`) bit-for-bit on H(x)
 * and affine (pi_A, pi_B, pi_C).
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <memory>
#include <random>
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
    bool use_sem20;
    bool timed;
};

static const std::vector<CircuitConfig> CONFIGS = {
    {13, "2^13 (8K constraints, PSE Semaphore-20 .zkey verify)", true,  false},
    {14, "2^14 (16K constraints, PSE Semaphore-32 .zkey verify)", false, false},
    {19, "2^19 (524K constraints, expanded Semaphore-32 SRS)",    false, true},
    {20, "2^20 (1.05M constraints, expanded Semaphore-32 SRS)",   false, true},
    {21, "2^21 (2.10M constraints, expanded Semaphore-32 SRS)",   false, true},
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

static scalar_t make_full_254bit_scalar(std::mt19937_64& rng) {
    static const uint32_t R_MOD[8] = {
        0xf0000001U, 0x43e1f593U, 0x79b97091U, 0x2833e848U,
        0x8181585dU, 0xb85045b6U, 0xe131a029U, 0x30644e72U
    };
    uint32_t limbs[8];
    for (;;) {
        for (int k = 0; k < 4; ++k) {
            uint64_t v = rng();
            limbs[2 * k] = static_cast<uint32_t>(v & 0xffffffffULL);
            limbs[2 * k + 1] = static_cast<uint32_t>(v >> 32);
        }
        limbs[7] %= 0x30644e73U;
        bool lt = false;
        for (int j = 7; j >= 0; --j) {
            if (limbs[j] < R_MOD[j]) { lt = true; break; }
            if (limbs[j] > R_MOD[j]) { lt = false; break; }
        }
        if (lt) break;
    }
    scalar_t s;
    std::memcpy(&s, limbs, sizeof(scalar_t));
    return s;
}

static void gen_r1cs_scalars(scalar_t* out, int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<scalar_t> pool(64);
    for (int i = 0; i < 64; ++i) pool[i] = make_full_254bit_scalar(rng);

    const scalar_t s_zero = scalar_t::zero();
    const scalar_t s_one = scalar_t::one();
    const scalar_t s_neg1 = s_zero - s_one;

    if (n > 0) out[0] = s_one;
    for (int i = 1; i < n; ++i) {
        uint32_t bucket = static_cast<uint32_t>(rng() % 100ULL);
        if (bucket < 18) {
            out[i] = s_zero;
        } else if (bucket < 22) {
            out[i] = s_one;
        } else if (bucket < 25) {
            out[i] = s_neg1;
        } else if (bucket < 50) {
            uint64_t v = rng();
            uint32_t limbs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int mode = bucket % 3;
            if (mode == 0) limbs[0] = static_cast<uint32_t>(v & 0xffffULL);
            else if (mode == 1) limbs[0] = static_cast<uint32_t>(v & 0xffffffffULL);
            else {
                limbs[0] = static_cast<uint32_t>(v & 0xffffffffULL);
                limbs[1] = static_cast<uint32_t>(v >> 32);
            }
            scalar_t sm;
            std::memcpy(&sm, limbs, sizeof(scalar_t));
            out[i] = (v & 0x8000ULL) ? (s_zero - sm) : sm;
        } else if (bucket < 65) {
            out[i] = pool[rng() & 63ULL];
        } else {
            out[i] = make_full_254bit_scalar(rng);
        }
    }
}

template <typename ProjT, typename AffT, typename FieldT>
static std::vector<AffT> gen_curve_points_fallback(int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    auto small_mul = [](const ProjT& base, uint64_t k) {
        ProjT acc = ProjT::zero();
        ProjT cur = base;
        while (k > 0) {
            if (k & 1ULL) acc = acc + cur;
            cur = cur.dbl();
            k >>= 1;
        }
        return acc;
    };
    ProjT g = ProjT::generator();
    ProjT cur = small_mul(g, (rng() & 0xfffffffULL) + 17ULL);
    ProjT step = small_mul(g, (rng() & 0xfffffffULL) + 101ULL);

    std::vector<ProjT> projs(n);
    for (int i = 0; i < n; ++i) {
        projs[i] = cur;
        cur = cur + step;
    }
    std::vector<FieldT> prefix(n);
    prefix[0] = projs[0].z;
    for (int i = 1; i < n; ++i) prefix[i] = prefix[i - 1] * projs[i].z;
    FieldT inv_all = prefix[n - 1].inverse();
    std::vector<AffT> affs(n);
    for (int i = n - 1; i >= 1; --i) {
        FieldT z_inv = inv_all * prefix[i - 1];
        affs[i] = AffT{projs[i].x * z_inv, projs[i].y * z_inv};
        inv_all = inv_all * projs[i].z;
    }
    affs[0] = AffT{projs[0].x * inv_all, projs[0].y * inv_all};

    for (int i = 16; i < n; ++i) {
        if ((i % 64) == 17) {
            affs[i] = affs[i - 7];
        } else if ((i % 128) == 39) {
            affs[i] = AffT{affs[i - 11].x, FieldT::zero() - affs[i - 11].y};
        }
    }
    return affs;
}

struct ZkeyR1csEntry {
    uint32_t mat;
    uint32_t constraint;
    uint32_t signal;
    scalar_t value;
};

struct RealZkeyData {
    bool loaded = false;
    uint32_t n_vars = 0;
    uint32_t n_public = 0;
    uint32_t domain_size = 0;
    std::vector<ZkeyR1csEntry> coeffs;
    std::vector<affine_t> g1_A;
    std::vector<affine_t> g1_B1;
    std::vector<g2_affine_t> g2_B2;
    std::vector<affine_t> g1_C;
    std::vector<affine_t> g1_H;
    std::vector<affine_t> nonzero_g1_pool;
    std::vector<g2_affine_t> nonzero_g2_pool;
};

static bool load_real_zkey_bn254(const char* path, RealZkeyData& out) {
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    std::fseek(fp, 0, SEEK_END);
    long fsz = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (fsz < 64) { std::fclose(fp); return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);

    if (std::memcmp(buf.data(), "zkey", 4) != 0) return false;
    size_t off = 12;
    struct SecSpan { size_t off = 0; size_t len = 0; };
    SecSpan secs[16];
    while (off + 12 <= buf.size()) {
        uint32_t sid = 0;
        uint64_t slen = 0;
        std::memcpy(&sid, buf.data() + off, 4);
        std::memcpy(&slen, buf.data() + off + 4, 8);
        if (sid < 16) secs[sid] = SecSpan{off + 12, static_cast<size_t>(slen)};
        off += 12 + static_cast<size_t>(slen);
    }
    if (secs[2].len < 84 || secs[4].len < 4 || secs[5].len == 0 || secs[7].len == 0 || secs[9].len == 0) {
        return false;
    }

    size_t s2 = secs[2].off;
    uint32_t n8q = 0, n8r = 0;
    std::memcpy(&n8q, buf.data() + s2, 4);
    std::memcpy(&n8r, buf.data() + s2 + 4 + n8q, 4);
    if (n8q != 32 || n8r != 32) return false;
    std::memcpy(&out.n_vars, buf.data() + s2 + 8 + n8q + n8r, 4);
    std::memcpy(&out.n_public, buf.data() + s2 + 12 + n8q + n8r, 4);
    std::memcpy(&out.domain_size, buf.data() + s2 + 16 + n8q + n8r, 4);

    uint32_t n_coeffs = 0;
    std::memcpy(&n_coeffs, buf.data() + secs[4].off, 4);
    out.coeffs.resize(n_coeffs);
    size_t c_off = secs[4].off + 4;
    for (uint32_t i = 0; i < n_coeffs && c_off + 44 <= secs[4].off + secs[4].len; ++i, c_off += 44) {
        ZkeyR1csEntry e;
        std::memcpy(&e.mat, buf.data() + c_off, 4);
        std::memcpy(&e.constraint, buf.data() + c_off + 4, 4);
        std::memcpy(&e.signal, buf.data() + c_off + 8, 4);
        scalar_t v_mont;
        std::memcpy(&v_mont, buf.data() + c_off + 12, 32);
        e.value = v_mont.from_montgomery();
        out.coeffs[i] = e;
    }

    auto read_g1_sec = [&](const SecSpan& sp, std::vector<affine_t>& dst) {
        size_t cnt = sp.len / sizeof(affine_t);
        dst.resize(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            affine_t pm;
            std::memcpy(&pm, buf.data() + sp.off + i * sizeof(affine_t), sizeof(affine_t));
            dst[i] = pm.is_zero() ? affine_t::zero() : pm.from_montgomery();
            if (!dst[i].is_zero()) out.nonzero_g1_pool.push_back(dst[i]);
        }
    };
    read_g1_sec(secs[9], out.g1_H);
    read_g1_sec(secs[8], out.g1_C);
    read_g1_sec(secs[5], out.g1_A);
    read_g1_sec(secs[6], out.g1_B1);

    size_t cnt_b2 = secs[7].len / sizeof(g2_affine_t);
    out.g2_B2.resize(cnt_b2);
    for (size_t i = 0; i < cnt_b2; ++i) {
        g2_affine_t pm;
        std::memcpy(&pm, buf.data() + secs[7].off + i * sizeof(g2_affine_t), sizeof(g2_affine_t));
        out.g2_B2[i] = pm.is_zero() ? g2_affine_t::zero() : pm.from_montgomery();
        if (!out.g2_B2[i].is_zero()) out.nonzero_g2_pool.push_back(out.g2_B2[i]);
    }
    out.loaded = (!out.nonzero_g1_pool.empty() && !out.nonzero_g2_pool.empty());
    return out.loaded;
}

static bool try_load_named_zkey(const char* fname, RealZkeyData& out) {
    std::vector<std::string> candidates;
    if (const char* env_dir = std::getenv("HERCULES_DATA_DIR")) {
        candidates.push_back(std::string(env_dir) + "/zk/" + fname);
    }
    if (const char* repo_dir = std::getenv("CUDA_HERCULES_ROOT")) {
        candidates.push_back(std::string(repo_dir) + "/data/zk/" + fname);
    }
    candidates.push_back(std::string("../../../data/zk/") + fname);
    candidates.push_back(std::string("data/zk/") + fname);
    for (const auto& p : candidates) {
        if (load_real_zkey_bn254(p.c_str(), out)) {
            std::cout << "Loaded PSE " << fname << " (domain=" << out.domain_size
                      << ", R1CS entries=" << out.coeffs.size()
                      << ", G1=" << out.nonzero_g1_pool.size()
                      << ", G2=" << out.nonzero_g2_pool.size() << ")" << std::endl;
            return true;
        }
    }
    return false;
}

template <typename ProjT, typename AffT, typename FieldT>
static std::vector<AffT> expand_ceremony_points(const std::vector<AffT>& pool, int n, uint64_t seed) {
    if (pool.empty()) return gen_curve_points_fallback<ProjT, AffT, FieldT>(n, seed);
    if (n <= static_cast<int>(pool.size())) {
        std::vector<AffT> sub(n);
        size_t off = (seed * 131ULL) % pool.size();
        for (int i = 0; i < n; ++i) sub[i] = pool[(off + static_cast<size_t>(i)) % pool.size()];
        return sub;
    }
    const size_t M = pool.size();
    const int blocks = (n + static_cast<int>(M) - 1) / static_cast<int>(M);
    ProjT step = ProjT::from_affine(pool[(seed * 17ULL + 3ULL) % M]);
    std::vector<ProjT> shifts(blocks);
    shifts[0] = ProjT::zero();
    if (blocks > 1) shifts[1] = step;
    for (int b = 2; b < blocks; ++b) shifts[b] = shifts[b - 1] + step;

    std::vector<AffT> out(n);
    std::copy(pool.begin(), pool.end(), out.begin());
    int rem = n - static_cast<int>(M);
    std::vector<ProjT> projs(rem);
    for (int idx = 0; idx < rem; ++idx) {
        int gidx = static_cast<int>(M) + idx;
        int blk = gidx / static_cast<int>(M);
        size_t pidx = static_cast<size_t>(gidx) % M;
        ProjT p = ProjT::from_affine(pool[pidx]) + shifts[blk];
        if (p.z == FieldT::zero()) p = ProjT::from_affine(pool[pidx]);
        projs[idx] = p;
    }
    std::vector<FieldT> prefix(rem);
    prefix[0] = projs[0].z;
    for (int i = 1; i < rem; ++i) prefix[i] = prefix[i - 1] * projs[i].z;
    FieldT inv_all = prefix[rem - 1].inverse();
    for (int i = rem - 1; i >= 1; --i) {
        FieldT z_inv = inv_all * prefix[i - 1];
        out[M + i] = AffT{projs[i].x * z_inv, projs[i].y * z_inv};
        inv_all = inv_all * projs[i].z;
    }
    out[M] = AffT{projs[0].x * inv_all, projs[0].y * inv_all};
    return out;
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

static void flush_gpu_l2_if_active(bool gpu_active, int tag) {
    if (!gpu_active) return;
    static void* d_l2 = nullptr;
    static constexpr size_t kBytes = 128ULL << 20;
    if (!d_l2) {
        if (cudaMalloc(&d_l2, kBytes) != cudaSuccess) {
            d_l2 = nullptr;
            return;
        }
    }
    cudaMemset(d_l2, tag & 0xff, kBytes);
    cudaDeviceSynchronize();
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

static CircuitFixture build_satisfiable_fixture(int log_n, const RealZkeyData* zk) {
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

    gen_r1cs_scalars(fx.witness.get(), fx.m, 0xC0FFEE00ULL + static_cast<uint64_t>(log_n));
    std::memcpy(fx.w_priv.get(), fx.witness.get(), fx.m_priv * sizeof(scalar_t));

    if (zk && zk->loaded && zk->domain_size > 0) {
        gen_r1cs_scalars(fx.a_evals.get(), fx.n, 0xA11CE000ULL + static_cast<uint64_t>(log_n));
        gen_r1cs_scalars(fx.b_evals.get(), fx.n, 0xB0B00000ULL + static_cast<uint64_t>(log_n));
        const int reps = std::max(1, fx.n / static_cast<int>(zk->domain_size));
        for (int r = 0; r < reps; ++r) {
            const uint32_t c_base = static_cast<uint32_t>(r) * zk->domain_size;
            const uint32_t s_base = (static_cast<uint32_t>(r) * std::max<uint32_t>(1U, zk->n_vars)) % static_cast<uint32_t>(fx.m);
            for (const auto& e : zk->coeffs) {
                uint32_t cid = c_base + e.constraint;
                if (cid >= static_cast<uint32_t>(fx.n)) continue;
                uint32_t sid = (e.signal == 0) ? 0U : ((s_base + e.signal) % static_cast<uint32_t>(fx.m));
                if (e.mat == 0) fx.a_evals[cid] = fx.a_evals[cid] + e.value * fx.witness[sid];
                else if (e.mat == 1) fx.b_evals[cid] = fx.b_evals[cid] + e.value * fx.witness[sid];
            }
        }
        // Satisfiable R1CS evaluations on all n-th roots of unity:
        // deg(A) <= n-1, deg(B) <= n-1, C(omega^i) == A(omega^i)*B(omega^i)
        // => Z_D(x) = x^n - 1 divides A(x)*B(x) - C(x) exactly with deg(H) <= n - 2 < n.
        for (int i = 0; i < fx.n; ++i) {
            fx.c_evals[i] = fx.a_evals[i] * fx.b_evals[i];
        }

        auto exp_A = expand_ceremony_points<projective_t, affine_t, point_field_t>(zk->nonzero_g1_pool, fx.m, 5001ULL + log_n);
        auto exp_B1 = expand_ceremony_points<projective_t, affine_t, point_field_t>(zk->nonzero_g1_pool, fx.m, 6001ULL + log_n);
        auto exp_B2 = expand_ceremony_points<g2_projective_t, g2_affine_t, g2_point_field_t>(zk->nonzero_g2_pool, fx.m, 7001ULL + log_n);
        auto exp_H = expand_ceremony_points<projective_t, affine_t, point_field_t>(
            zk->g1_H.empty() ? zk->nonzero_g1_pool : zk->g1_H, fx.n, 8001ULL + log_n);
        auto exp_K = expand_ceremony_points<projective_t, affine_t, point_field_t>(
            zk->g1_C.empty() ? zk->nonzero_g1_pool : zk->g1_C, fx.m_priv, 9001ULL + log_n);

        std::memcpy(fx.pk_A.get(), exp_A.data(), fx.m * sizeof(affine_t));
        std::memcpy(fx.pk_B1.get(), exp_B1.data(), fx.m * sizeof(affine_t));
        std::memcpy(fx.pk_B2.get(), exp_B2.data(), fx.m * sizeof(g2_affine_t));
        std::memcpy(fx.pk_H.get(), exp_H.data(), fx.n * sizeof(affine_t));
        std::memcpy(fx.pk_K.get(), exp_K.data(), fx.m_priv * sizeof(affine_t));

        fx.alpha_g1 = zk->nonzero_g1_pool[0 % zk->nonzero_g1_pool.size()];
        fx.beta_g1 = zk->nonzero_g1_pool[1 % zk->nonzero_g1_pool.size()];
        fx.delta_g1 = zk->nonzero_g1_pool[2 % zk->nonzero_g1_pool.size()];
        fx.beta_g2 = zk->nonzero_g2_pool[0 % zk->nonzero_g2_pool.size()];
        fx.delta_g2 = zk->nonzero_g2_pool[1 % zk->nonzero_g2_pool.size()];
    } else {
        gen_r1cs_scalars(fx.a_evals.get(), fx.n, 0xA11CE000ULL + static_cast<uint64_t>(log_n));
        gen_r1cs_scalars(fx.b_evals.get(), fx.n, 0xB0B00000ULL + static_cast<uint64_t>(log_n));
        for (int i = 0; i < fx.n; ++i) {
            fx.c_evals[i] = fx.a_evals[i] * fx.b_evals[i];
        }
        auto exp_A = gen_curve_points_fallback<projective_t, affine_t, point_field_t>(fx.m, 5001ULL + log_n);
        auto exp_B1 = gen_curve_points_fallback<projective_t, affine_t, point_field_t>(fx.m, 6001ULL + log_n);
        auto exp_B2 = gen_curve_points_fallback<g2_projective_t, g2_affine_t, g2_point_field_t>(fx.m, 7001ULL + log_n);
        auto exp_H = gen_curve_points_fallback<projective_t, affine_t, point_field_t>(fx.n, 8001ULL + log_n);
        auto exp_K = gen_curve_points_fallback<projective_t, affine_t, point_field_t>(fx.m_priv, 9001ULL + log_n);
        std::memcpy(fx.pk_A.get(), exp_A.data(), fx.m * sizeof(affine_t));
        std::memcpy(fx.pk_B1.get(), exp_B1.data(), fx.m * sizeof(affine_t));
        std::memcpy(fx.pk_B2.get(), exp_B2.data(), fx.m * sizeof(g2_affine_t));
        std::memcpy(fx.pk_H.get(), exp_H.data(), fx.n * sizeof(affine_t));
        std::memcpy(fx.pk_K.get(), exp_K.data(), fx.m_priv * sizeof(affine_t));

        auto g1_setup = gen_curve_points_fallback<projective_t, affine_t, point_field_t>(3, 9501ULL + log_n);
        auto g2_setup = gen_curve_points_fallback<g2_projective_t, g2_affine_t, g2_point_field_t>(2, 9601ULL + log_n);
        fx.alpha_g1 = g1_setup[0];
        fx.beta_g1 = g1_setup[1];
        fx.delta_g1 = g1_setup[2];
        fx.beta_g2 = g2_setup[0];
        fx.delta_g2 = g2_setup[1];
    }

    std::mt19937_64 blind_rng(0xD15EA5E0ULL + static_cast<uint64_t>(log_n));
    fx.r_blind = make_full_254bit_scalar(blind_rng);
    fx.s_blind = make_full_254bit_scalar(blind_rng);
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
    KhGroth16ProofOutput& out,
    bool gpu_active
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
    flush_gpu_l2_if_active(gpu_active, fx.log_n);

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
    if (gpu_active) cudaDeviceSynchronize();
    t1 = Clock::now();
    br.ifft2_ms = FpMs(t1 - t0).count();

    auto t_p1_end = Clock::now();
    br.phase1_ms = FpMs(t_p1_end - t_p1_start).count();
    ntt_release_domain<scalar_t>();

    br.divisible_ok = true;
    for (int k = n; k < n2; k++) {
        if (h_ext[k] != scalar_t::zero()) {
            br.divisible_ok = false;
            break;
        }
    }
    std::memcpy(out.h_coeff, h_ext.get(), n * sizeof(scalar_t));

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
    if (gpu_active) cudaDeviceSynchronize();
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
    int max_log_n = 21;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = argv[++i];
        else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend_dir = argv[++i];
        else if (strcmp(argv[i], "--custom-so") == 0 && i + 1 < argc) custom_so = argv[++i];
        else if (strcmp(argv[i], "--max-log-n") == 0 && i + 1 < argc) max_log_n = std::atoi(argv[++i]);
    }

    if (backend_dir) {
        icicle_load_backend(backend_dir, true);
    }
    const bool ref_gpu_active = (strcmp(device, "CPU") != 0);
    if (ref_gpu_active) {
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

    RealZkeyData sem20, sem32;
    try_load_named_zkey("semaphore_20_zkey.zkey", sem20);
    try_load_named_zkey("semaphore_32_zkey.zkey", sem32);

    std::cout << "Reference Device: " << device << std::endl;
    if (custom_so) {
        std::cout << "Custom Solution:  " << custom_so << std::endl;
    }
    std::cout << "\n=== Groth16 Prover Benchmark (BN254, PSE Semaphore v4 .zkey) ===" << std::endl;

    float ref_grand_total = 0.0f;
    float sol_grand_total = 0.0f;
    bool all_passed = true;
    bool any_timed = false;
    float ref_fallback_total = 0.0f;
    float sol_fallback_total = 0.0f;

    for (const auto& cfg : CONFIGS) {
        if (cfg.log_n > max_log_n) continue;
        const int n = 1 << cfg.log_n;
        std::cout << "\n--- Circuit: " << cfg.name << " ---" << std::endl;

        const RealZkeyData* zk_ptr = cfg.use_sem20
            ? (sem20.loaded ? &sem20 : (sem32.loaded ? &sem32 : nullptr))
            : (sem32.loaded ? &sem32 : (sem20.loaded ? &sem20 : nullptr));

        CircuitFixture fx = build_satisfiable_fixture(cfg.log_n, zk_ptr);
        auto h_ref = std::make_unique<scalar_t[]>(n);
        KhGroth16ProofOutput ref_out{};
        ref_out.h_coeff = h_ref.get();

        IcicleProveBreakdown br = run_icicle_prover(fx, ref_out, ref_gpu_active);
        if (!br.divisible_ok) {
            std::cerr << "  INTERNAL ERROR: R1CS polynomial not divisible by Z_D!" << std::endl;
            all_passed = false;
            break;
        }
        float ref_circuit_ms = br.phase1_ms + br.phase2_ms;
        if (cfg.timed) {
            any_timed = true;
            ref_grand_total += ref_circuit_ms;
        }
        ref_fallback_total += ref_circuit_ms;
        std::printf("  Reference E2E: %.2f ms (Phase1: %.2f ms, Phase2: %.2f ms)%s\n",
                    ref_circuit_ms, br.phase1_ms, br.phase2_ms, cfg.timed ? "" : " [verify-only]");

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

            flush_gpu_l2_if_active(true, cfg.log_n + 32);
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
            if (cfg.timed) {
                sol_grand_total += sol_ms;
            }
            sol_fallback_total += sol_ms;
        }
    }

    if (!any_timed) {
        ref_grand_total = ref_fallback_total;
        sol_grand_total = sol_fallback_total;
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
