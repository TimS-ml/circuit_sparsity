# GPT模型推理流程详解

本文档详细描述circuit_sparsity项目中GPT模型的完整推理流程。

## 概览

推理过程分为三个主要阶段:
1. **模型加载**: 从磁盘读取模型配置和权重
2. **前向传播**: 将输入token转换为预测logits
3. **生成(可选)**: 自回归生成新token

## 1. 模型加载阶段

### 入口函数: `load_model()`
位置: `circuit_sparsity/inference/gpt.py:load_model()`

```python
model = load_model(model_path, flash=True, cuda=True)
```

**流程**:
1. 读取配置文件 `beeg_config.json`
2. 处理配置兼容性(字段名转换、默认值)
3. 创建 `GPTConfig` 实例
4. 实例化 `GPT` 模型
5. 加载权重文件 `final_model.pt`
6. 移动到指定设备(CPU/GPU)
7. 设置为eval模式

**关键配置参数**:
- `vocab_size`: 词表大小
- `block_size`: 最大序列长度
- `n_layer`: Transformer层数
- `n_head`: 注意力头数
- `d_model`: 模型维度
- `d_mlp`: MLP隐藏层维度(通常为4 * d_model)
- `flash`: 是否使用Flash Attention
- `afrac`: 激活稀疏化比例(可选)

## 2. 前向传播阶段

### 主函数: `GPT.forward()`
位置: `circuit_sparsity/inference/gpt.py:GPT.forward()`

```python
logits, loss, hs = model(idx, targets=None)
```

### 2.1 嵌入层 (Embedding)

**输入**: Token索引 `idx`, shape=(batch_size, seq_len)

**步骤**:
1. **Token嵌入**: `tok_emb = self.transformer.wte(idx)`
   - 将每个token ID映射到d_model维向量
   - 输出shape: (batch_size, seq_len, d_model)

2. **位置嵌入**: `pos_emb = self.transformer.wpe.weight[:seq_len]`
   - 为每个位置添加位置信息
   - 输出shape: (1, seq_len, d_pos_emb)

3. **嵌入组合**:
   - 标准模式(相加): `x = tok_emb + pos_emb`
   - 拼接模式(cat_pos_emb): 位置嵌入稍后与激活值拼接

4. **Dropout**: `x = self.transformer.drop(x)`

### 2.2 Transformer层循环

对每一层 `i` (共 `n_layer` 层):

#### Block结构
每个Block包含两个子层:
1. **注意力子层** (`forward_attn_block`)
2. **MLP子层** (`forward_mlp_block`)

#### 2.2.1 注意力子层

**位置**: `Block.forward_attn_block()`

**流程**:
```
输入 x
  ↓
hook_save("resid_in")          # 保存残差输入
  ↓
LayerNorm (ln_1)               # Pre-LN归一化
  ↓
CausalSelfAttention            # 因果自注意力
  ├─ c_attn投影 → Q, K, V
  ├─ reshape到多头格式
  ├─ 计算attention scores
  ├─ apply causal mask
  ├─ softmax
  ├─ attention @ V
  └─ c_proj输出投影
  ↓
残差连接: x = x + attn_out
  ↓
可选激活稀疏化
  ↓
hook_save("resid_mid")
```

**CausalSelfAttention详细流程**:
1. **输入处理**:
   - 输入: x, shape=(B, T, C)
   - 可选激活稀疏化: `maybe_activation_sparsity(x, "attn_in")`

2. **QKV投影**:
   ```python
   qkv = self.c_attn(x)  # (B, T, 3*n_head*d_head)
   q, k, v = qkv.split(n_head * d_head, dim=2)
   ```
   - 一次性投影出Q, K, V,提高效率
   - 每个形状: (B, T, n_head*d_head)

3. **重塑为多头格式**:
   ```python
   q = q.view(B, T, n_head, d_head).transpose(1, 2)  # (B, n_head, T, d_head)
   k = k.view(B, T, n_head, d_head).transpose(1, 2)
   v = v.view(B, T, n_head, d_head).transpose(1, 2)
   ```

4. **计算注意力**:
   - **Flash Attention路径** (flash=True):
     ```python
     y = F.scaled_dot_product_attention(q, k, v,
                                        is_causal=True,
                                        scale=1/√d_head)
     ```
   - **手动实现路径** (flash=False):
     ```python
     att = (q @ k.transpose(-2, -1)) * (1/√d_head)    # (B, nh, T, T)
     att = att.masked_fill(causal_mask == 0, -inf)   # 因果mask
     att = softmax(att, dim=-1)
     att = dropout(att)
     y = att @ v                                       # (B, nh, T, d_head)
     ```

5. **输出投影**:
   ```python
   y = y.transpose(1, 2).contiguous().view(B, T, n_head*d_head)
   y = self.c_proj(y)       # (B, T, d_model)
   y = dropout(y)
   ```

#### 2.2.2 MLP子层

**位置**: `Block.forward_mlp_block()`

**流程**:
```
输入 x (来自注意力子层)
  ↓
LayerNorm (ln_2)               # Pre-LN归一化
  ↓
MLP
  ├─ c_fc: Linear(d_model → d_mlp)
  ├─ Activation (GELU/ReLU)
  ├─ 激活稀疏化("mlp_neuron")
  └─ c_proj: Linear(d_mlp → d_model)
  ↓
Dropout
  ↓
残差连接: x = x + mlp_out
  ↓
可选激活稀疏化
  ↓
输出到下一层
```

**MLP详细步骤**:
1. **第一层线性变换**: 扩展维度
   ```python
   x = self.c_fc(x)  # (B, T, d_model) → (B, T, d_mlp)
   ```

2. **非线性激活**:
   ```python
   x = GELU(x)  # 或 ReLU(x)
   ```

3. **激活稀疏化** (如果配置了afrac):
   ```python
   # 只保留绝对值最大的 afrac * d_mlp 个元素
   x = keep_abstopk(x, k=int(afrac * d_mlp))
   ```

4. **第二层线性变换**: 投影回原始维度
   ```python
   x = self.c_proj(x)  # (B, T, d_mlp) → (B, T, d_model)
   ```

### 2.3 最终输出层

经过所有Transformer层后:

```
x (最后一层的输出)
  ↓
hook_save("final_resid")       # 保存最终残差
  ↓
LayerNorm (ln_f)               # 最终归一化
  ↓
Language Model Head
  ├─ lm_head: Linear(d_model → vocab_size)
  ├─ + final_logits_bias
  └─ + bigram_table (可选)
  ↓
logits: (B, T, vocab_size)
  ↓
如果有targets:
  ├─ 计算交叉熵损失
  └─ loss
```

**输出**:
- `logits`: 每个位置对每个token的预测得分
- `loss`: 如果提供了targets,计算交叉熵损失
- `hs`: 隐藏状态列表(deprecated,推荐使用hook)

## 3. 生成阶段 (可选)

### 函数: `GPT.generate()`
位置: `circuit_sparsity/inference/gpt.py:GPT.generate()`

```python
generated = model.generate(idx, max_new_tokens=50, temperature=1.0, top_k=50)
```

**自回归生成循环**:
```python
for _ in range(max_new_tokens):
    # 1. 如果序列太长,截断到block_size
    idx_cond = idx if len(idx) <= block_size else idx[:, -block_size:]

    # 2. 前向传播获取logits
    logits, _, _ = model(idx_cond)

    # 3. 取最后一个位置的logits
    logits = logits[:, -1, :] / temperature

    # 4. 可选top-k过滤
    if top_k:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, -1:]] = -float('Inf')

    # 5. Softmax转概率
    probs = F.softmax(logits, dim=-1)

    # 6. 采样下一个token
    idx_next = torch.multinomial(probs, num_samples=1)

    # 7. 拼接到序列
    idx = torch.cat((idx, idx_next), dim=1)

return idx
```

## 4. Hook机制

### 激活值记录

使用hook机制可以捕获任何中间激活值:

```python
from circuit_sparsity.inference.hook_utils import hook_recorder

with hook_recorder() as activations:
    model(input_ids)

# activations包含所有保存的激活值:
# {
#   "0.attn.act_in": tensor(...),
#   "0.attn.q": tensor(...),
#   "0.mlp.post_act": tensor(...),
#   ...
# }
```

### 激活值命名规范

```
{layer_idx}.{sublayer}.{location}

例如:
- "0.attn.act_in"      : 第0层注意力子层的输入
- "0.attn.q"           : 第0层的query向量
- "0.attn.resid_delta" : 第0层注意力的残差增量
- "0.mlp.post_act"     : 第0层MLP激活函数后的值
- "0.mlp.resid_delta"  : 第0层MLP的残差增量
- "final_resid"        : 最后一层的残差输出
```

### 激活值干预

Hook机制还支持因果干预(修改激活值):

```python
interventions = {
    "0.mlp.post_act": lambda x: torch.zeros_like(x)  # 消融第0层MLP
}

with hook_recorder(interventions=interventions) as activations:
    model(input_ids)  # 第0层MLP被消融
```

## 5. 稀疏化机制

### 激活稀疏化 (Activation Sparsity)

如果配置了 `afrac` (activation fraction):

```python
config = GPTConfig(afrac=0.1, afrac_loctypes="mlp_neuron,attn_out")
```

在指定位置,只保留绝对值最大的 `afrac * dim` 个激活值:

```python
def maybe_activation_sparsity(x, loctype):
    if afrac and loctype in afrac_loctypes:
        k = int(afrac * x.shape[-1])
        # 保留top-k,其余置零
        x = keep_abstopk(x, k)
    return x
```

### 权重稀疏化 (Weight Sparsity)

通过稀疏张量表示,模型权重可以是结构化稀疏的,只存储非零元素。

## 6. 性能优化

### Flash Attention
- 使用融合的CUDA kernel
- 减少内存使用
- 加速attention计算
- 需要PyTorch >= 2.0

### 梯度检查点 (Gradient Checkpointing)
- 训练时节省内存
- 推理时通常关闭

### 数据类型
- 通常使用 `float16` 或 `bfloat16` 进行推理
- 可以显著减少内存占用和加速计算

## 7. 完整示例

```python
from circuit_sparsity.inference.gpt import load_model
from circuit_sparsity.inference.hook_utils import hook_recorder
import torch

# 1. 加载模型
model = load_model("path/to/model", flash=True, cuda=True)

# 2. 准备输入
input_ids = torch.tensor([[1, 2, 3, 4]]).cuda()

# 3. 推理(记录激活值)
with hook_recorder(regex="0\\..*") as acts:
    logits, loss, _ = model(input_ids)

# 4. 查看结果
print("Logits shape:", logits.shape)  # (1, 4, vocab_size)
print("Layer 0 activations:", acts.keys())

# 5. 生成
generated = model.generate(
    input_ids,
    max_new_tokens=50,
    temperature=0.8,
    top_k=50
)
```

## 总结

推理流程可以概括为:
```
Token IDs
  ↓
Embeddings (wte + wpe)
  ↓
Layer 0: Attention → MLP
  ↓
Layer 1: Attention → MLP
  ↓
  ...
  ↓
Layer N-1: Attention → MLP
  ↓
LayerNorm
  ↓
LM Head (Linear)
  ↓
Logits → Next Token
```

每层都使用Pre-LN架构和残差连接,支持稀疏化和hook机制进行分析。
