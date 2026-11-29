#ifndef DSA_INTERFACE_HPP
#define DSA_INTERFACE_HPP

#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================================
 * DeepSeek Sparse Attention (DSA) - CPU Interface
 * ================================================================
 *
 * Memory layout (row-major):
 *   q:        [seq_len_q, num_heads, head_dim]
 *   k:        [seq_len_kv, head_dim]          (MQA: shared across heads)
 *   v:        [seq_len_kv, head_dim]          (MQA: shared across heads)
 *   out:      [seq_len_q, num_heads, head_dim]
 *   lse:      [seq_len_q, num_heads]          (log-sum-exp)
 *   topk_idx: [seq_len_q, topk]               (per-query top-k key indices)
 *   dq:       [seq_len_q, num_heads, head_dim]
 *   dk:       [seq_len_kv, head_dim]
 *   dv:       [seq_len_kv, head_dim]
 *
 * Indexing helpers:
 *   q[i, h, d]  = q[(i * num_heads + h) * head_dim + d]
 *   k[j, d]     = k[j * head_dim + d]
 *   topk_idx[i, t] = topk_idx[i * topk + t]
 * ================================================================ */

/**
 * Forward pass (reference implementation provided).
 * Used by the test harness to generate ground-truth outputs.
 */
void dsa_fwd(
    const float* q,
    const float* k,
    const float* v,
    int          num_sinks,
    size_t       seq_len_q,
    size_t       seq_len_kv,
    size_t       num_heads,
    size_t       head_dim,
    size_t       topk,
    float*       out,
    float*       lse,
    int*         topk_idx
);

/**
 * Backward pass — USER IMPLEMENTATION REQUIRED.
 *
 * Implement this function in src/dsa_bwd_impl.cpp (or your own file).
 * The test harness will compare your outputs against the reference.
 *
 * Important notes:
 *   1. K and V are shared across all heads (MQA).
 *   2. Sink tokens [0, num_sinks) are ALWAYS attended to.
 *   3. topk_idx entries may be -1 (invalid / padding).
 *   4. You MUST zero-initialize dq, dk, dv before accumulating.
 *   5. lse and out are provided from the forward pass; you may use
 *      them to avoid recomputing softmax if desired.
 */
void dsa_bwd(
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

#ifdef __cplusplus
}
#endif

#endif // DSA_INTERFACE_HPP
