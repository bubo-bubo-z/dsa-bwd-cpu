#include "dsa_interface.hpp"
#include <cmath>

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

    (void)q; (void)k; (void)v; (void)out; (void)lse; (void)dout;
    (void)topk_idx; (void)num_sinks;
    (void)seq_len_q; (void)seq_len_kv; (void)num_heads;
    (void)head_dim; (void)topk;
    (void)dq; (void)dk; (void)dv;
}
