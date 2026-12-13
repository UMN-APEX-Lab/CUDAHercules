#pragma once

#include "icicle/curves/params/bn254.h"

extern "C" {

struct KhGroth16CircuitInput {
    int log_n;                          // n = 1 << log_n R1CS constraints
    int witness_len;                    // m = n full witness length
    int priv_witness_len;               // m_priv = n / 2 private witness length
    const bn254::scalar_t* a_evals;     // [n] A(z) evaluated at n-th roots of unity
    const bn254::scalar_t* b_evals;     // [n] B(z) evaluated at n-th roots of unity
    const bn254::scalar_t* c_evals;     // [n] C(z) = A(z) * B(z) at n-th roots of unity
    bn254::scalar_t coset_gen;          // coset shift g = omega(log_n + 2) for 2n coset domain
    const bn254::scalar_t* witness;     // [m] full witness vector z
    const bn254::scalar_t* w_priv;      // [m_priv] private witness slice
    const bn254::affine_t* pk_A;        // [m] G1 proving key points [A_k(tau)]_1
    const bn254::affine_t* pk_B1;       // [m] G1 proving key points [B_k(tau)]_1
    const bn254::g2_affine_t* pk_B2;    // [m] G2 proving key points [B_k(tau)]_2
    const bn254::affine_t* pk_H;        // [n] G1 quotient proving key points [tau^i Z_D(tau)/delta]_1
    const bn254::affine_t* pk_K;        // [m_priv] G1 private proving key points [K_i]_1
    bn254::scalar_t r_blind;            // blinding scalar r in F_r
    bn254::scalar_t s_blind;            // blinding scalar s in F_r
    bn254::affine_t alpha_g1;           // [alpha]_1
    bn254::affine_t beta_g1;            // [beta]_1
    bn254::g2_affine_t beta_g2;         // [beta]_2
    bn254::affine_t delta_g1;           // [delta]_1
    bn254::g2_affine_t delta_g2;        // [delta]_2
};

struct KhGroth16ProofOutput {
    bn254::scalar_t* h_coeff;           // [n] output quotient polynomial H(x) coefficients
    bn254::projective_t pi_A;           // output proof element pi_A in G1
    bn254::g2_projective_t pi_B;        // output proof element pi_B in G2
    bn254::projective_t pi_C;           // output proof element pi_C in G1
};

int kh_groth16_init();
void kh_groth16_shutdown();
const char* kh_groth16_last_error();

int kh_groth16_prove(
    const KhGroth16CircuitInput* input,
    KhGroth16ProofOutput* output);

}
