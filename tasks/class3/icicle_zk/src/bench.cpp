/**
 * CUDA-Hercules Class 3: Icicle ZK Benchmark (BN254 NTT + MSM)
 *
 * Parses authentic production PSE Ethereum Foundation Semaphore v4 `.zkey`
 * artifacts (`semaphore_32_zkey.zkey`) for Montgomery-decoded BN254 G1/G2
 * ceremony SRS points, homomorphically expands the ceremony SRS pool for
 * large-scale GPU timing, and pairs them with realistic R1CS witness scalar
 * distributions (~18% zeros, {1, r-1} selectors, 16/32/64-bit range-proof
 * wires, repeated witness collisions, and full 254-bit elements).
 *
 * CPU and reference CUDA runs use Icicle's public APIs.
 * Custom solution runs load a fixed-ABI shared library directly via dlopen().
 */
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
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

#include "../custom_backend_api.h"

using namespace bn254;
using Clock = std::chrono::high_resolution_clock;
using FpMs = std::chrono::duration<float, std::chrono::milliseconds::period>;

static const std::vector<int> NTT_LOG_SIZES = {15, 17, 19, 21, 23};
static const std::vector<int> MSM_LOG_SIZES = {13, 15, 17, 19, 21};

struct OpResult {
  std::string name;
  int log_size;
  float time_ms;
  bool correct;
  std::string error;
};

struct CustomBackendApi {
  void* handle = nullptr;
  int (*init)() = nullptr;
  void (*shutdown)() = nullptr;
  const char* (*last_error)() = nullptr;
  int (*ntt_forward)(const scalar_t*, int, scalar_t*) = nullptr;
  int (*msm)(const scalar_t*, const affine_t*, int, projective_t*) = nullptr;
  std::string load_error;
};

// Realistic R1CS / Groth16 BN254 witness scalar distribution in Fr
static scalar_t make_full_254bit_scalar(std::mt19937_64& rng)
{
  static const uint32_t R_MOD[8] = {
    0xf0000001U, 0x43e1f593U, 0x79b97091U, 0x2833e848U,
    0x8181585dU, 0xb85045b6U, 0xe131a029U, 0x30644e72U};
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

static void gen_r1cs_scalars(scalar_t* out, int n, uint64_t seed)
{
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
static std::vector<AffT> gen_curve_points_fallback(int n, uint64_t seed)
{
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

struct RealZkeyData {
  bool loaded = false;
  uint32_t n_vars = 0;
  uint32_t n_public = 0;
  uint32_t domain_size = 0;
  std::vector<affine_t> nonzero_g1_pool;
  std::vector<g2_affine_t> nonzero_g2_pool;
};

static bool load_real_zkey_bn254(const char* path, RealZkeyData& out)
{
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
  if (secs[2].len < 84 || secs[5].len == 0 || secs[7].len == 0 || secs[9].len == 0) {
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

  auto append_g1_sec = [&](const SecSpan& sp) {
    size_t cnt = sp.len / sizeof(affine_t);
    for (size_t i = 0; i < cnt; ++i) {
      affine_t pm;
      std::memcpy(&pm, buf.data() + sp.off + i * sizeof(affine_t), sizeof(affine_t));
      if (!pm.is_zero()) out.nonzero_g1_pool.push_back(pm.from_montgomery());
    }
  };
  append_g1_sec(secs[9]);
  append_g1_sec(secs[8]);
  append_g1_sec(secs[5]);
  append_g1_sec(secs[6]);

  size_t cnt_b2 = secs[7].len / sizeof(g2_affine_t);
  for (size_t i = 0; i < cnt_b2; ++i) {
    g2_affine_t pm;
    std::memcpy(&pm, buf.data() + secs[7].off + i * sizeof(g2_affine_t), sizeof(g2_affine_t));
    if (!pm.is_zero()) out.nonzero_g2_pool.push_back(pm.from_montgomery());
  }
  out.loaded = (!out.nonzero_g1_pool.empty() && !out.nonzero_g2_pool.empty());
  return out.loaded;
}

static const RealZkeyData& get_semaphore32_zkey()
{
  static RealZkeyData z;
  static bool tried = false;
  if (!tried) {
    tried = true;
    std::vector<std::string> candidates;
    if (const char* env_dir = std::getenv("HERCULES_DATA_DIR")) {
      candidates.push_back(std::string(env_dir) + "/zk/semaphore_32_zkey.zkey");
    }
    candidates.push_back("../../../data/zk/semaphore_32_zkey.zkey");
    candidates.push_back("data/zk/semaphore_32_zkey.zkey");
    for (const auto& p : candidates) {
      if (load_real_zkey_bn254(p.c_str(), z)) {
        std::cout << "Loaded PSE Semaphore-32 .zkey SRS (" << z.nonzero_g1_pool.size()
                  << " G1, " << z.nonzero_g2_pool.size() << " G2 ceremony points)" << std::endl;
        break;
      }
    }
  }
  return z;
}

template <typename ProjT, typename AffT, typename FieldT>
static std::vector<AffT> expand_ceremony_points(const std::vector<AffT>& pool, int n, uint64_t seed)
{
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

static void flush_gpu_l2_if_active(bool gpu_active, int tag)
{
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

void save_field_elements(const char* path, const scalar_t* data, size_t n)
{
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data), n * sizeof(scalar_t));
}

bool load_and_compare_field(const char* ref_path, const scalar_t* data, size_t n)
{
  auto ref = std::make_unique<scalar_t[]>(n);
  std::ifstream f(ref_path, std::ios::binary);
  if (!f.good()) return false;
  const std::streamsize expected_bytes = static_cast<std::streamsize>(n * sizeof(scalar_t));
  f.read(reinterpret_cast<char*>(ref.get()), expected_bytes);
  if (f.gcount() != expected_bytes) return false;
  for (size_t i = 0; i < n; i++) {
    if (ref[i] != data[i]) return false;
  }
  return true;
}

void save_projective(const char* path, const projective_t* data, size_t n)
{
  auto affine = std::make_unique<affine_t[]>(n);
  for (size_t i = 0; i < n; i++) {
    projective_t tmp = data[i];
    affine[i] = tmp.to_affine();
  }
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(affine.get()), n * sizeof(affine_t));
}

bool load_and_compare_proj(const char* ref_path, const projective_t* data, size_t n)
{
  auto ref_affine = std::make_unique<affine_t[]>(n);
  std::ifstream f(ref_path, std::ios::binary);
  if (!f.good()) return false;
  const std::streamsize expected_bytes = static_cast<std::streamsize>(n * sizeof(affine_t));
  f.read(reinterpret_cast<char*>(ref_affine.get()), expected_bytes);
  if (f.gcount() != expected_bytes) return false;
  for (size_t i = 0; i < n; i++) {
    projective_t tmp = data[i];
    affine_t a = tmp.to_affine();
    if (!(ref_affine[i] == a)) return false;
  }
  return true;
}

std::string custom_last_error(const CustomBackendApi* backend)
{
  if (!backend || !backend->last_error) return "";
  const char* msg = backend->last_error();
  return msg ? std::string(msg) : std::string();
}

template <typename Fn>
bool load_symbol(void* handle, const char* name, Fn& out, std::string& error)
{
  dlerror();
  void* sym = dlsym(handle, name);
  const char* err = dlerror();
  if (err != nullptr || sym == nullptr) {
    error = std::string("missing symbol: ") + name;
    return false;
  }
  out = reinterpret_cast<Fn>(sym);
  return true;
}

bool load_custom_backend(const char* so_path, CustomBackendApi& backend)
{
  backend.handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!backend.handle) {
    backend.load_error = dlerror();
    return false;
  }

  if (!load_symbol(backend.handle, "kh_custom_backend_init", backend.init, backend.load_error) ||
      !load_symbol(backend.handle, "kh_custom_backend_shutdown", backend.shutdown, backend.load_error) ||
      !load_symbol(
        backend.handle, "kh_custom_backend_last_error", backend.last_error, backend.load_error) ||
      !load_symbol(
        backend.handle, "kh_custom_ntt_forward_bn254", backend.ntt_forward, backend.load_error) ||
      !load_symbol(backend.handle, "kh_custom_msm_bn254", backend.msm, backend.load_error)) {
    dlclose(backend.handle);
    backend.handle = nullptr;
    return false;
  }
  return true;
}

OpResult run_ntt_icicle(int log_n, const char* ref_dir, bool save_ref, bool gpu_active)
{
  const int n = 1 << log_n;
  auto input = std::make_unique<scalar_t[]>(n);
  auto output = std::make_unique<scalar_t[]>(n);

  gen_r1cs_scalars(input.get(), n, 0x494349434C45ULL + static_cast<uint64_t>(log_n));

  scalar_t root = scalar_t::omega(log_n);
  auto init_cfg = default_ntt_init_domain_config();
  ntt_init_domain(root, init_cfg);

  NTTConfig<scalar_t> config = default_ntt_config<scalar_t>();
  ntt(input.get(), n, NTTDir::kForward, config, output.get());

  flush_gpu_l2_if_active(gpu_active, log_n);
  auto t0 = Clock::now();
  auto err = ntt(input.get(), n, NTTDir::kForward, config, output.get());
  if (gpu_active) cudaDeviceSynchronize();
  auto t1 = Clock::now();
  float ms = FpMs(t1 - t0).count();

  bool correct = true;
  char path[512];
  snprintf(path, sizeof(path), "%s/ntt_%d.bin", ref_dir, log_n);
  if (save_ref) {
    save_field_elements(path, output.get(), n);
  } else {
    correct = load_and_compare_field(path, output.get(), n);
  }

  ntt_release_domain<scalar_t>();

  char name[64];
  snprintf(name, sizeof(name), "NTT 2^%d", log_n);
  return {name, log_n, ms, correct && (err == eIcicleError::SUCCESS), ""};
}

OpResult run_ntt_custom(const CustomBackendApi& backend, int log_n, const char* ref_dir)
{
  const int n = 1 << log_n;
  auto input = std::make_unique<scalar_t[]>(n);
  auto output = std::make_unique<scalar_t[]>(n);

  gen_r1cs_scalars(input.get(), n, 0x494349434C45ULL + static_cast<uint64_t>(log_n));

  int warmup_err = backend.ntt_forward(input.get(), log_n, output.get());
  cudaError_t warmup_cuda_err = cudaDeviceSynchronize();
  std::memset(output.get(), 0xA5, static_cast<size_t>(n) * sizeof(scalar_t));

  flush_gpu_l2_if_active(true, log_n + 32);
  auto t0 = Clock::now();
  int err = backend.ntt_forward(input.get(), log_n, output.get());
  cudaError_t cuda_err = cudaDeviceSynchronize();
  auto t1 = Clock::now();
  float ms = FpMs(t1 - t0).count();

  char path[512];
  snprintf(path, sizeof(path), "%s/ntt_%d.bin", ref_dir, log_n);
  bool correct = load_and_compare_field(path, output.get(), n);
  bool ok = (warmup_err == 0) && (err == 0) && (warmup_cuda_err == cudaSuccess) &&
            (cuda_err == cudaSuccess) && correct;

  char name[64];
  snprintf(name, sizeof(name), "NTT 2^%d", log_n);
  return {name, log_n, ms, ok, custom_last_error(&backend)};
}

static void build_msm_inputs(int log_n, std::unique_ptr<scalar_t[]>& scalars, std::vector<affine_t>& points)
{
  const int n = 1 << log_n;
  scalars = std::make_unique<scalar_t[]>(n);
  gen_r1cs_scalars(scalars.get(), n, 0x53454D415048ULL + static_cast<uint64_t>(log_n));
  const RealZkeyData& sem32 = get_semaphore32_zkey();
  points = expand_ceremony_points<projective_t, affine_t, point_field_t>(
    sem32.nonzero_g1_pool, n, 0x424E323534ULL + static_cast<uint64_t>(log_n));
}

OpResult run_msm_icicle(int log_n, const char* ref_dir, bool save_ref, bool gpu_active)
{
  const int n = 1 << log_n;
  std::unique_ptr<scalar_t[]> scalars;
  std::vector<affine_t> points;
  build_msm_inputs(log_n, scalars, points);
  projective_t result;

  auto config = default_msm_config();
  msm(scalars.get(), points.data(), n, config, &result);

  flush_gpu_l2_if_active(gpu_active, log_n + 64);
  auto t0 = Clock::now();
  auto err = msm(scalars.get(), points.data(), n, config, &result);
  if (gpu_active) cudaDeviceSynchronize();
  auto t1 = Clock::now();
  float ms = FpMs(t1 - t0).count();

  bool correct = true;
  char path[512];
  snprintf(path, sizeof(path), "%s/msm_%d.bin", ref_dir, log_n);
  if (save_ref) {
    save_projective(path, &result, 1);
  } else {
    correct = load_and_compare_proj(path, &result, 1);
  }

  char name[64];
  snprintf(name, sizeof(name), "MSM 2^%d", log_n);
  return {name, log_n, ms, correct && (err == eIcicleError::SUCCESS), ""};
}

OpResult run_msm_custom(const CustomBackendApi& backend, int log_n, const char* ref_dir)
{
  std::unique_ptr<scalar_t[]> scalars;
  std::vector<affine_t> points;
  build_msm_inputs(log_n, scalars, points);
  projective_t result;

  int warmup_err = backend.msm(scalars.get(), points.data(), log_n, &result);
  cudaError_t warmup_cuda_err = cudaDeviceSynchronize();
  result = projective_t::zero();

  flush_gpu_l2_if_active(true, log_n + 96);
  auto t0 = Clock::now();
  int err = backend.msm(scalars.get(), points.data(), log_n, &result);
  cudaError_t cuda_err = cudaDeviceSynchronize();
  auto t1 = Clock::now();
  float ms = FpMs(t1 - t0).count();

  char path[512];
  snprintf(path, sizeof(path), "%s/msm_%d.bin", ref_dir, log_n);
  bool correct = load_and_compare_proj(path, &result, 1);
  bool ok = (warmup_err == 0) && (err == 0) && (warmup_cuda_err == cudaSuccess) &&
            (cuda_err == cudaSuccess) && correct;

  char name[64];
  snprintf(name, sizeof(name), "MSM 2^%d", log_n);
  return {name, log_n, ms, ok, custom_last_error(&backend)};
}

int main(int argc, char* argv[])
{
  const char* device = "CPU";
  const char* backend_dir = nullptr;
  const char* custom_so = nullptr;
  const char* ref_dir = "/tmp/icicle_ref";
  bool save_ref = false;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = argv[++i];
    else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend_dir = argv[++i];
    else if (strcmp(argv[i], "--custom-so") == 0 && i + 1 < argc) custom_so = argv[++i];
    else if (strcmp(argv[i], "--ref-dir") == 0 && i + 1 < argc) ref_dir = argv[++i];
    else if (strcmp(argv[i], "--save-ref") == 0)
      save_ref = true;
  }

  if (backend_dir && custom_so) {
    std::cerr << "Use either --backend or --custom-so, not both." << std::endl;
    return 1;
  }

  CustomBackendApi custom_backend;
  if (custom_so) {
    int device_count = 0;
    cudaError_t cuda_err = cudaGetDeviceCount(&device_count);
    if (cuda_err != cudaSuccess || device_count <= 0) {
      std::cerr << "CUDA device not available for custom backend: "
                << cudaGetErrorString(cuda_err) << std::endl;
      return 1;
    }
    cudaSetDevice(0);
    cudaFree(0);

    if (!load_custom_backend(custom_so, custom_backend)) {
      std::cerr << "Failed to load custom backend: " << custom_backend.load_error << std::endl;
      return 1;
    }
    if (custom_backend.init() != 0) {
      std::cerr << "Custom backend init failed: " << custom_last_error(&custom_backend) << std::endl;
      dlclose(custom_backend.handle);
      return 1;
    }
  } else if (backend_dir) {
    icicle_load_backend(backend_dir, true);
  }

  const bool gpu_active = (strcmp(device, "CPU") != 0) || (custom_so != nullptr);
  if (strcmp(device, "CPU") != 0 && custom_so == nullptr) {
    if (icicle_is_device_available(device) != eIcicleError::SUCCESS) {
      std::cerr << "Device " << device << " not available!" << std::endl;
      return 1;
    }
    icicle_set_device(device);
  }

  std::cout << "Device: " << device << std::endl;
  (void)get_semaphore32_zkey();

  std::vector<OpResult> results;
  float ntt_total = 0, msm_total = 0;

  std::cout << "\n--- NTT ---" << std::endl;
  for (int log_n : NTT_LOG_SIZES) {
    OpResult r = custom_so
                   ? run_ntt_custom(custom_backend, log_n, ref_dir)
                   : run_ntt_icicle(log_n, ref_dir, save_ref, gpu_active);
    printf("  %s: %.2f ms [%s]\n", r.name.c_str(), r.time_ms, r.correct ? "PASS" : "FAIL");
    if (!r.correct && !r.error.empty()) {
      std::cout << "    error: " << r.error << std::endl;
    }
    ntt_total += r.time_ms;
    results.push_back(r);
  }

  std::cout << "\n--- MSM ---" << std::endl;
  for (int log_n : MSM_LOG_SIZES) {
    OpResult r = custom_so
                   ? run_msm_custom(custom_backend, log_n, ref_dir)
                   : run_msm_icicle(log_n, ref_dir, save_ref, gpu_active);
    printf("  %s: %.2f ms [%s]\n", r.name.c_str(), r.time_ms, r.correct ? "PASS" : "FAIL");
    if (!r.correct && !r.error.empty()) {
      std::cout << "    error: " << r.error << std::endl;
    }
    msm_total += r.time_ms;
    results.push_back(r);
  }

  bool all_passed = true;
  for (const auto& r : results) {
    if (!r.correct) all_passed = false;
  }

  float e2e_total = ntt_total + msm_total;
  std::cout << "\n=== Summary ===" << std::endl;
  std::cout << (all_passed ? "Passed" : "FAILED") << std::endl;
  printf("NTT total: %.2f ms\n", ntt_total);
  printf("MSM total: %.2f ms\n", msm_total);
  printf("Kernel time: %.4f ms\n", e2e_total);

  if (custom_backend.handle) {
    custom_backend.shutdown();
    dlclose(custom_backend.handle);
  }

  return all_passed ? 0 : 1;
}
