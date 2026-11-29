#include "dsa_reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

/* ================================================================
 * Reference Forward Pass
 * ================================================================ */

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
    int*         topk_idx)
{
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (size_t h = 0; h < num_heads; ++h) {
        for (size_t i = 0; i < seq_len_q; ++i) {
            const float* q_ptr = q + (i * num_heads + h) * head_dim;

            /* 1. Compute scores with ALL kv positions */
            std::vector<float> scores(seq_len_kv);
            for (size_t j = 0; j < seq_len_kv; ++j) {
                const float* k_ptr = k + j * head_dim;
                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }
                scores[j] = dot * scale;
            }

            /* 2. Select top-k (excluding sinks) */
            std::vector<std::pair<float, int>> cand;
            for (size_t j = static_cast<size_t>(num_sinks); j < seq_len_kv; ++j) {
                cand.emplace_back(scores[j], static_cast<int>(j));
            }
            size_t k_select = std::min(topk, cand.size());
            std::partial_sort(cand.begin(), cand.begin() + k_select, cand.end(),
                              std::greater<std::pair<float, int>>());

            /* 3. Build active set: sinks + top-k */
            std::vector<int> active;
            for (int s = 0; s < num_sinks && s < static_cast<int>(seq_len_kv); ++s) {
                active.push_back(s);
            }
            for (size_t t = 0; t < k_select; ++t) {
                active.push_back(cand[t].second);
            }
            std::sort(active.begin(), active.end());
            active.erase(std::unique(active.begin(), active.end()), active.end());

            /* 4. Store topk_idx (pad with -1) */
            int* tptr = topk_idx + i * topk;
            for (size_t t = 0; t < topk; ++t) {
                tptr[t] = (t < k_select) ? cand[t].second : -1;
            }

            /* 5. Softmax over active set */
            float max_score = -std::numeric_limits<float>::infinity();
            for (int idx : active) {
                max_score = std::max(max_score, scores[idx]);
            }
            float sum_exp = 0.0f;
            for (int idx : active) {
                sum_exp += std::exp(scores[idx] - max_score);
            }
            lse[(i * num_heads + h)] = std::log(sum_exp) + max_score;

            /* 6. Compute output: out[i,h] = sum_j attn_j * v[j] */
            float* optr = out + (i * num_heads + h) * head_dim;
            for (size_t d = 0; d < head_dim; ++d) optr[d] = 0.0f;

            for (int idx : active) {
                float attn_w = std::exp(scores[idx] - max_score) / sum_exp;
                const float* vptr = v + idx * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    optr[d] += attn_w * vptr[d];
                }
            }
        }
    }
}

/* ================================================================
 * Reference Backward Pass (Ground Truth)
 * ================================================================ */

void dsa_bwd_ref(
    const float* q,
    const float* k,
    const float* v,
    const float* /*out*/,
    const float* /*lse*/,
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
    float*       dv)
{
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    /* Zero-initialize all gradients */
    for (size_t i = 0; i < seq_len_q * num_heads * head_dim; ++i) dq[i] = 0.0f;
    for (size_t i = 0; i < seq_len_kv * head_dim; ++i)         dk[i] = 0.0f;
    for (size_t i = 0; i < seq_len_kv * head_dim; ++i)         dv[i] = 0.0f;

    for (size_t h = 0; h < num_heads; ++h) {
        for (size_t i = 0; i < seq_len_q; ++i) {
            const float* q_ptr   = q   + (i * num_heads + h) * head_dim;
            const float* dout_ptr = dout + (i * num_heads + h) * head_dim;
            const int*   tptr    = topk_idx + i * topk;

            /* 1. Reconstruct active set */
            std::vector<int> active;
            for (int s = 0; s < num_sinks && s < static_cast<int>(seq_len_kv); ++s) {
                active.push_back(s);
            }
            for (size_t t = 0; t < topk; ++t) {
                int idx = tptr[t];
                if (idx >= 0 && idx < static_cast<int>(seq_len_kv)) {
                    active.push_back(idx);
                }
            }
            std::sort(active.begin(), active.end());
            active.erase(std::unique(active.begin(), active.end()), active.end());

            /* 2. Recompute scores for active set */
            std::vector<float> scores(active.size());
            for (size_t j = 0; j < active.size(); ++j) {
                const float* k_ptr = k + active[j] * head_dim;
                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }
                scores[j] = dot * scale;
            }

            /* 3. Softmax */
            float max_score = -std::numeric_limits<float>::infinity();
            for (float s : scores) max_score = std::max(max_score, s);
            float sum_exp = 0.0f;
            for (float s : scores) sum_exp += std::exp(s - max_score);

            std::vector<float> attn(active.size());
            for (size_t j = 0; j < active.size(); ++j) {
                attn[j] = std::exp(scores[j] - max_score) / sum_exp;
            }

            /* 4. dV_j += attn_j * dout_i */
            for (size_t j = 0; j < active.size(); ++j) {
                int kv_idx = active[j];
                float* dv_ptr = dv + kv_idx * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    dv_ptr[d] += attn[j] * dout_ptr[d];
                }
            }

            /* 5. d_attn_j = dot(dout_i, v_j) */
            std::vector<float> d_attn(active.size());
            for (size_t j = 0; j < active.size(); ++j) {
                int kv_idx = active[j];
                const float* v_ptr = v + kv_idx * head_dim;
                float dot = 0.0f;
                for (size_t d = 0; d < head_dim; ++d) {
                    dot += dout_ptr[d] * v_ptr[d];
                }
                d_attn[j] = dot;
            }

            /* 6. d_score_j = attn_j * (d_attn_j - sum_m(attn_m * d_attn_m)) */
            float sum_ad = 0.0f;
            for (size_t j = 0; j < active.size(); ++j) {
                sum_ad += attn[j] * d_attn[j];
            }
            std::vector<float> d_score(active.size());
            for (size_t j = 0; j < active.size(); ++j) {
                d_score[j] = attn[j] * (d_attn[j] - sum_ad);
            }

            /* 7. dQ_i += d_score_j * k_j * scale */
            float* dq_ptr = dq + (i * num_heads + h) * head_dim;
            for (size_t j = 0; j < active.size(); ++j) {
                int kv_idx = active[j];
                const float* k_ptr = k + kv_idx * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    dq_ptr[d] += d_score[j] * k_ptr[d] * scale;
                }
            }

            /* 8. dK_j += d_score_j * q_i * scale  (MQA: accumulate across heads) */
            for (size_t j = 0; j < active.size(); ++j) {
                int kv_idx = active[j];
                float* dk_ptr = dk + kv_idx * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    dk_ptr[d] += d_score[j] * q_ptr[d] * scale;
                }
            }
        }
    }
}
