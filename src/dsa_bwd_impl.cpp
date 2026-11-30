#include "dsa_interface.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

/* ================================================================
 * USER IMPLEMENTATION: DSA Backward Pass
 * ================================================================
 *
 * 请在这里实现 dsa_bwd 函数。
 * 函数签名必须与 dsa_interface.hpp 中声明的一致。
 *
 * 核心算法提示（标准 sparse-attention backward）：
 *   对每个 head h、每个 query i：
 *     1. 构建 active_set = sinks ∪ {topk_idx[i, :] 中有效的索引}
 *     2. 重新计算 score_j = dot(q[i,h], k[j]) / sqrt(head_dim)
 *     3. softmax 得到 attn_j
 *     4. dV_j  += attn_j * dout[i,h]
 *     5. dattn_j = dot(dout[i,h], v[j])
 *     6. dscore_j = attn_j * (dattn_j - sum_m(attn_m * dattn_m))
 *     7. dQ[i,h] += dscore_j * k[j] / sqrt(head_dim)
 *     8. dK[j]   += dscore_j * q[i,h] / sqrt(head_dim)   (MQA: 跨 head 累加)
 *
 * 也可以利用传入的 out / lse 来避免重算 softmax，这是你的自由。
 * ================================================================ */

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
)
{
    /* TODO: 在这里实现你的 DSA backward 逻辑。
     * 当前为占位实现，测试会因此失败，提醒你还没写。 */

    /* Initialize dq, dk, dv to 0.0f */
    std::fill_n(dq, seq_len_q*num_heads*head_dim, 0.0f);
    std::fill_n(dk, seq_len_kv*head_dim, 0.0f);
    std::fill_n(dv, seq_len_kv*head_dim, 0.0f);

    const float scale = 1.0f / std::sqrt(head_dim);
    for (size_t i = 0; i < seq_len_q; ++i) {
        /* top-k + sink */
        std::vector<size_t> active_keys;
        /* fill in sink indices for this query */
        for (int j = 0; j < num_sinks; ++j) {
            active_keys.push_back(static_cast<size_t>(j));
        }
        /* add the query's top-k indices to active_keys */
        for (size_t t = 0; t < topk; ++t) {
            int index = topk_idx[i * topk + t];
            if (index >= 0 && index < static_cast<int>(seq_len_kv)) {
                const size_t key_index = static_cast<size_t>(index);
                if (std::find(active_keys.begin(), active_keys.end(), key_index) == active_keys.end()) {
                    active_keys.push_back(key_index);
                }
            }
        }
        /* attention computation */
        for (size_t h = 0; h < num_heads; ++h) {
            std::vector<float> scores(active_keys.size());
            std::vector<float> attn(active_keys.size());
            /* score computation */
            for (size_t r = 0; r < active_keys.size(); ++r) {
                const size_t j = active_keys[r];
                float score = 0.0f;

                for (size_t d = 0; d < head_dim; ++d) {
                    score += q[(i * num_heads + h) * head_dim + d]
                             * k[j * head_dim + d];
                }

                scores[r] = score * scale;
            }
            /* softmax computation */
            const float max_score = *std::max_element(scores.begin(), scores.end());
            float exp_sum = 0.0f;

            for (size_t r = 0; r < scores.size(); ++r) {
                attn[r] = std::exp(scores[r] - max_score);
                exp_sum += attn[r];
            }
            for (size_t r = 0; r < attn.size(); ++r) {
                attn[r] /= exp_sum;
            }
            /* dv computation */
            for (size_t r = 0; r < active_keys.size(); ++r) {
                const size_t j = active_keys[r];

                for (size_t d = 0; d < head_dim; ++d) {
                    dv[j * head_dim + d] += attn[r] * dout[i * num_heads * head_dim + h * head_dim + d];
                }
            }
            /* dattn computation */
            std::vector<float> dattn(active_keys.size());

            for (size_t r = 0; r < active_keys.size(); r++) {
                const size_t j = active_keys[r];
                float value_dot = 0.0f;

                for (size_t d = 0; d < head_dim; ++d) {
                    value_dot += dout[i * num_heads * head_dim + h * head_dim +d] * v[j * head_dim + d];
                }

                dattn[r] = value_dot;
            }
            /* delta computation */
            float weighted_dattn = 0.0f;
            for (size_t r = 0; r < active_keys.size(); ++r) {
                weighted_dattn += attn[r] * dattn[r];
            }
            /* dscore computation */
            for (size_t r = 0; r < active_keys.size(); ++r) {
                const size_t j = active_keys[r];
                const float dscore = attn[r] * (dattn[r] - weighted_dattn);
                for (size_t d = 0; d < head_dim; ++d) {
                    const size_t q_offset = (i * num_heads + h) * head_dim + d;
                    const size_t k_offset = j * head_dim + d;
                    dq[q_offset] += dscore * k[k_offset] * scale;
                    dk[k_offset] += dscore * q[q_offset] * scale;
                }
            }
        }
    }
}
