# DSA-BWD-CPU

DeepSeek Sparse Attention (DSA) Backward Pass — CPU Reference & Test Harness

## 项目结构

```
.
├── include/
│   └── dsa_interface.hpp      # 前向/反向函数接口声明
├── src/
│   ├── dsa_reference.cpp      # 参考实现（前向 + 反向 ground truth）
│   ├── dsa_reference.hpp      # 参考反向声明
│   └── dsa_bwd_impl.cpp       # ← 你的实现写在这里
├── tests/
│   └── test_dsa_bwd.cpp       # 测试框架
├── build/                     # 编译输出
└── Makefile
```

## 快速开始

### 1. 编译

```bash
make
```

### 2. 运行测试（当前会全部失败，因为还没实现）

```bash
make test
```

### 3. 实现你的 DSA BWD

打开 `src/dsa_bwd_impl.cpp`，在 `dsa_bwd()` 函数中填入你的逻辑。

函数签名和详细说明见 `include/dsa_interface.hpp`。

### 4. 重新编译并测试

```bash
make
./build/test_dsa_bwd
```

测试框架会：
1. 用 **有限差分** 验证参考 backward 在 dense attention 下的数学正确性
2. 用参考前向生成测试数据（随机 Q, K, V → out, lse, topk_idx）
3. 调用参考 backward 得到 ground truth（dq, dk, dv）
4. 调用你的实现得到结果
5. 对比两者误差，报告 PASS / FAIL

## 接口说明

### 数据布局（row-major）

| Tensor | 维度 | 索引方式 |
|--------|------|----------|
| q | [seq_len_q, num_heads, head_dim] | `q[(i * H + h) * D + d]` |
| k | [seq_len_kv, head_dim] | `k[j * D + d]`（MQA，head 共享）|
| v | [seq_len_kv, head_dim] | `v[j * D + d]`（MQA，head 共享）|
| out | [seq_len_q, num_heads, head_dim] | `out[(i * H + h) * D + d]` |
| lse | [seq_len_q, num_heads] | `lse[i * H + h]` |
| topk_idx | [seq_len_q, topk] | `topk_idx[i * topk + t]` |
| dq | [seq_len_q, num_heads, head_dim] | 同 q |
| dk | [seq_len_kv, head_dim] | 同 k |
| dv | [seq_len_kv, head_dim] | 同 v |

### 关键逻辑要点

1. **MQA**：K 和 V 是所有 head 共享的，dK 和 dV 需要累加所有 head 的贡献
2. **Sink tokens**：`[0, num_sinks)` 位置的 key 总是被包含在 attention 中
3. **topk_idx**：每行 top-k 索引，无效值用 `-1` 表示，需要过滤
4. **输出清零**：dq, dk, dv 必须先清零再累加梯度

### Backward 算法提示（标准 sparse-attention backward）

对每个 head h、每个 query i：

1. 构建 `active_set = sinks ∪ {topk_idx[i, :] 中有效的索引}`
2. 重新计算 `score_j = dot(q[i,h], k[j]) / sqrt(head_dim)`
3. softmax 得到 `attn_j`
4. `dV_j += attn_j * dout[i,h]`
5. `dattn_j = dot(dout[i,h], v[j])`
6. `dscore_j = attn_j * (dattn_j - sum_m(attn_m * dattn_m))`
7. `dQ[i,h] += dscore_j * k[j] / sqrt(head_dim)`
8. `dK[j] += dscore_j * q[i,h] / sqrt(head_dim)`（MQA：跨 head 累加）

> 也可以利用传入的 `out` / `lse` 来避免重算 softmax，这是你的自由。
