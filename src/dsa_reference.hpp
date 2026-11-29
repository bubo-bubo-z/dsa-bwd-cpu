#ifndef DSA_REFERENCE_HPP
#define DSA_REFERENCE_HPP

#include "dsa_interface.hpp"

/* ================================================================
 * Reference implementations for testing.
 *
 * dsa_fwd       – generates test data (out, lse, topk_idx).
 * dsa_bwd_ref   – ground-truth backward (used by test harness).
 * ================================================================ */

void dsa_bwd_ref(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* lse,
    const float* dout,
    const int*   topk_idx,
    int          num_sinks,
    size_t       seq_len_q,
    size_t       seq_len_kv,
    size_t       num_heads,
    size_t       head_dim,
    size_t       topk,
    float*       dq,
    float*       dk,
    float*       dv
);

#endif // DSA_REFERENCE_HPP
