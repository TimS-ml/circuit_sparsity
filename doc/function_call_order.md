# 推理过程函数调用顺序

本文档详细列出GPT模型推理时的完整函数调用链。

## 调用顺序图

```
load_model()
├─ read_file_cached()                    # 读取配置文件
├─ json.loads()                           # 解析JSON
├─ GPTConfig.__init__()                   # 创建配置对象
├─ GPT.__init__()                         # 初始化模型
│  ├─ nn.Embedding() × 2                  # wte, wpe
│  ├─ Block.__init__() × n_layer          # 创建所有层
│  │  ├─ LayerNorm.__init__() × 2         # ln_1, ln_2
│  │  ├─ CausalSelfAttention.__init__()
│  │  │  ├─ nn.Linear() × 2               # c_attn, c_proj
│  │  │  └─ nn.Dropout() × 2
│  │  └─ MLP.__init__()
│  │     ├─ nn.Linear() × 2               # c_fc, c_proj
│  │     ├─ nn.GELU() / nn.ReLU()
│  │     └─ nn.Dropout()
│  ├─ nn.Linear()                         # lm_head
│  ├─ apply(_init_weights)                # 权重初始化
│  └─ register_buffer()                   # 注册buffers
├─ torch.load()                           # 加载权重
├─ model.load_state_dict()                # 加载到模型
├─ model.cuda() / model.cpu()             # 移动设备
└─ model.eval()                           # 设置eval模式

GPT.forward(idx)
├─ transformer.wte(idx)                   # Token嵌入
├─ transformer.wpe.weight[:t]             # 位置嵌入
├─ transformer.drop()                     # Dropout
├─ forward_tail()
│  └─ 对每一层 i in range(n_layer):
│     ├─ Block.forward() / (forward_attn_block + forward_mlp_block)
│     │
│     ├─ Block.forward_attn_block()
│     │  ├─ hook_save("resid_in", x)
│     │  ├─ hook_namespace("attn").__enter__()
│     │  ├─ ln_1.forward()
│     │  │  └─ F.layer_norm()
│     │  ├─ CausalSelfAttention.forward()
│     │  │  ├─ maybe_activation_sparsity(x, "attn_in")
│     │  │  ├─ hook_save("act_in", x)
│     │  │  ├─ c_attn.forward()           # 计算QKV
│     │  │  ├─ split() × 3                # 分离Q, K, V
│     │  │  ├─ maybe_activation_sparsity() × 3
│     │  │  ├─ hook_save() × 3            # 保存q, k, v
│     │  │  ├─ view() × 3                 # 重塑为多头
│     │  │  ├─ transpose() × 3
│     │  │  ├─ [Flash Attention路径]
│     │  │  │  └─ F.scaled_dot_product_attention()
│     │  │  ├─ [或手动Attention路径]
│     │  │  │  ├─ torch.matmul(q, k.T)    # 计算scores
│     │  │  │  ├─ masked_fill()           # Causal mask
│     │  │  │  ├─ F.softmax()
│     │  │  │  ├─ attn_dropout()
│     │  │  │  └─ torch.matmul(att, v)
│     │  │  ├─ transpose()
│     │  │  ├─ contiguous()
│     │  │  ├─ view()                     # 合并多头
│     │  │  ├─ hook_save("y", y)
│     │  │  ├─ c_proj.forward()           # 输出投影
│     │  │  ├─ resid_dropout()
│     │  │  └─ maybe_activation_sparsity(y, "attn_out")
│     │  ├─ hook_save("resid_delta", attn_out)
│     │  ├─ 残差连接: x = x + attn_out
│     │  ├─ hook_namespace("attn").__exit__()
│     │  └─ maybe_activation_sparsity(x, "resid_post_attn")
│     │
│     └─ Block.forward_mlp_block()
│        ├─ hook_save("resid_mid", x)
│        ├─ hook_namespace("mlp").__enter__()
│        ├─ ln_2.forward()
│        │  └─ F.layer_norm()
│        ├─ MLP.forward()
│        │  ├─ maybe_activation_sparsity(x, "mlp_in")
│        │  ├─ hook_save("act_in", x)
│        │  ├─ c_fc.forward()             # Linear扩展
│        │  ├─ act_fn()                   # GELU/ReLU
│        │  ├─ maybe_activation_sparsity(x, "mlp_neuron")
│        │  ├─ hook_save("post_act", x)
│        │  ├─ c_proj.forward()           # Linear投影
│        │  ├─ dropout()
│        │  └─ maybe_activation_sparsity(x, "mlp_out")
│        ├─ hook_save("resid_delta", mlp_out)
│        ├─ 残差连接: x = x + mlp_out
│        ├─ hook_namespace("mlp").__exit__()
│        └─ maybe_activation_sparsity(x, "resid_post_mlp")
│
├─ hook_save("final_resid", x)
├─ transformer.ln_f.forward()             # 最终LayerNorm
├─ lm_head.forward()                      # 输出投影
├─ 加上final_logits_bias
├─ [可选] 加上bigram_table
└─ 返回 (logits, loss, hs)
```

## 详细调用栈示例

以一个2层的小模型为例,展示单次forward的完整调用栈:

### 1. 模型加载阶段

```
load_model("model_path")
  ↓
read_file_cached("model_path/beeg_config.json")
  ↓
json.loads(config_bytes)
  ↓
GPTConfig(
    vocab_size=2048,
    block_size=1024,
    n_layer=2,
    n_head=8,
    d_model=512,
    d_mlp=2048,
    ...
)
  ↓
GPT(config)
  GPT.__init__()
    ├─ nn.Embedding(2048, 512)           → self.transformer.wte
    ├─ nn.Embedding(1024, 512)           → self.transformer.wpe
    ├─ nn.Dropout(0.1)                   → self.transformer.drop
    ├─ Block(config) × 2                 → self.transformer.h
    │  Block.__init__()
    │    ├─ LayerNorm(512, bias=True)    → self.ln_1
    │    ├─ CausalSelfAttention(config)  → self.attn
    │    │  CausalSelfAttention.__init__()
    │    │    ├─ nn.Linear(512, 1536)    → self.c_attn (3*n_head*d_head)
    │    │    ├─ nn.Linear(512, 512)     → self.c_proj
    │    │    ├─ nn.Dropout(0.1)         → self.attn_dropout
    │    │    └─ nn.Dropout(0.1)         → self.resid_dropout
    │    ├─ LayerNorm(512, bias=True)    → self.ln_2
    │    └─ MLP(config)                  → self.mlp
    │       MLP.__init__()
    │         ├─ nn.Linear(512, 2048)    → self.c_fc
    │         ├─ nn.GELU()               → self.act_fn
    │         ├─ nn.Linear(2048, 512)    → self.c_proj
    │         └─ nn.Dropout(0.1)         → self.dropout
    ├─ LayerNorm(512, bias=True)         → self.transformer.ln_f
    ├─ nn.Linear(512, 2048, bias=False)  → self.lm_head
    └─ apply(_init_weights)              # 初始化所有权重
  ↓
torch.load("model_path/final_model.pt")
  ↓
model.load_state_dict(state_dict)
  ↓
model.cuda()
  ↓
model.eval()
```

### 2. 前向传播阶段

```
input_ids = torch.tensor([[1, 2, 3, 4]])  # shape: (1, 4)

model(input_ids)
  ↓
GPT.forward(idx=input_ids)
  # B=1, T=4, C=512
  ↓
tok_emb = self.transformer.wte(idx)        # (1, 4, 512)
  nn.Embedding.forward()
  ↓
pos_emb = self.transformer.wpe.weight[:4]  # (1, 4, 512)
  ↓
x = self.transformer.drop(tok_emb + pos_emb)
  nn.Dropout.forward()
  ↓
self.forward_tail(x, n=0)
  ↓
  ├─ 层0开始 ────────────────────────────────────────
  │
  hook_namespace("0").__enter__()
    ↓
  Block[0].forward(x)
    ↓
    Block[0].forward_attn_block(x)
      ↓
      hook_save("resid_in", x)           # "0.resid_in"
        HookContext.hook_save()
          # 如果在hook_recorder中,保存到curcontext
      ↓
      hook_namespace("attn").__enter__()
        ↓
        x_norm = self.ln_1(x)            # LayerNorm
          LayerNorm.forward()
            F.layer_norm(x, ...)
        ↓
        attn_out = self.attn(x_norm)
          CausalSelfAttention.forward()
            ↓
            maybe_activation_sparsity(x, "attn_in")
              # 如果afrac不为None且"attn_in" in afrac_loctypes
            ↓
            hook_save("act_in", x)       # "0.attn.act_in"
            ↓
            qkv = self.c_attn(x)         # (1, 4, 1536)
              nn.Linear.forward()
            ↓
            q, k, v = qkv.split(512, dim=2)
            ↓
            maybe_activation_sparsity(q, "attn_q")
            maybe_activation_sparsity(k, "attn_k")
            maybe_activation_sparsity(v, "attn_v")
            ↓
            hook_save("q", q)            # "0.attn.q"
            hook_save("k", k)            # "0.attn.k"
            hook_save("v", v)            # "0.attn.v"
            ↓
            q = q.view(1, 4, 8, 64).transpose(1, 2)  # (1, 8, 4, 64)
            k = k.view(1, 4, 8, 64).transpose(1, 2)
            v = v.view(1, 4, 8, 64).transpose(1, 2)
            ↓
            [Flash Attention路径]
            y = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=0.0,
                is_causal=True,
                scale=0.125
            )
            ↓
            y = y.transpose(1, 2).contiguous().view(1, 4, 512)
            ↓
            hook_save("y", y)            # "0.attn.y"
            ↓
            y = self.c_proj(y)           # (1, 4, 512)
              nn.Linear.forward()
            ↓
            y = self.resid_dropout(y)
            ↓
            maybe_activation_sparsity(y, "attn_out")
            ↓
            return y
        ↓
        hook_save("resid_delta", attn_out)  # "0.attn.resid_delta"
      ↓
      hook_namespace("attn").__exit__()
      ↓
      x = x + attn_out                   # 残差连接
      ↓
      maybe_activation_sparsity(x, "resid_post_attn")
    ↓
    Block[0].forward_mlp_block(x)
      ↓
      hook_save("resid_mid", x)          # "0.resid_mid"
      ↓
      hook_namespace("mlp").__enter__()
        ↓
        x_norm = self.ln_2(x)
          LayerNorm.forward()
        ↓
        mlp_out = self.mlp(x_norm)
          MLP.forward()
            ↓
            maybe_activation_sparsity(x, "mlp_in")
            ↓
            hook_save("act_in", x)       # "0.mlp.act_in"
            ↓
            x = self.c_fc(x)             # (1, 4, 2048)
              nn.Linear.forward()
            ↓
            x = self.act_fn(x)           # GELU
              nn.GELU.forward()
            ↓
            maybe_activation_sparsity(x, "mlp_neuron")
            ↓
            hook_save("post_act", x)     # "0.mlp.post_act"
            ↓
            x = self.c_proj(x)           # (1, 4, 512)
              nn.Linear.forward()
            ↓
            x = self.dropout(x)
            ↓
            maybe_activation_sparsity(x, "mlp_out")
            ↓
            return x
        ↓
        hook_save("resid_delta", mlp_out)  # "0.mlp.resid_delta"
      ↓
      hook_namespace("mlp").__exit__()
      ↓
      x = x + mlp_out                    # 残差连接
      ↓
      maybe_activation_sparsity(x, "resid_post_mlp")
  ↓
  hook_namespace("0").__exit__()
  │
  ├─ 层1 (与层0相同结构) ────────────────────────────
  │  hook_namespace("1").__enter__()
  │  ...
  │  hook_namespace("1").__exit__()
  │
  ├─ 最终输出层 ─────────────────────────────────────
  │
  hook_save("final_resid", x)            # "final_resid"
  ↓
  x = self.transformer.ln_f(x)
    LayerNorm.forward()
  ↓
  logits = self.lm_head(x)               # (1, 4, 2048)
    nn.Linear.forward()
  ↓
  logits = logits + self.final_logits_bias
  ↓
  [如果有targets]
    loss = F.cross_entropy(
        logits.view(-1, 2048),
        targets.view(-1),
        ignore_index=-1
    )
  [否则]
    loss = torch.zeros(1)
  ↓
  return (logits, loss, hs)
```

## Hook机制调用流程

当使用hook_recorder时:

```python
from circuit_sparsity.inference.hook_utils import hook_recorder

with hook_recorder(regex="0\\.attn\\..*") as activations:
    logits, _, _ = model(input_ids)

# activations = {
#     "0.attn.act_in": tensor(...),
#     "0.attn.q": tensor(...),
#     "0.attn.k": tensor(...),
#     "0.attn.v": tensor(...),
#     "0.attn.y": tensor(...),
#     "0.attn.resid_delta": tensor(...),
# }
```

**调用序列**:

```
hook_recorder(regex="0\\.attn\\..*").__enter__()
  ↓
HookContext.hook_recorder().__enter__()
  ├─ self.curcontext = {}
  ├─ self.curregex = re.compile("0\\.attn\\..*")
  ├─ self.curname = ""
  └─ yield self.curcontext
  ↓
[模型前向传播过程中]
  每次调用hook_save(name, tensor):
    ↓
    HookContext.hook_save(name, tensor)
      ├─ 拼接完整名称: fullname = self.curname + name
      │  # 例如: curname="0.attn.", name="q" → "0.attn.q"
      ├─ 检查正则匹配: if self.curregex.match(fullname)
      ├─ 如果匹配: self.curcontext[fullname] = tensor
      └─ return tensor
  ↓
hook_recorder().__exit__()
  ↓
HookContext.hook_recorder().__exit__()
  └─ self._reset()  # 清理上下文
```

## 生成(Generate)调用流程

```python
generated = model.generate(
    idx=torch.tensor([[1]]),
    max_new_tokens=3,
    temperature=1.0,
    top_k=50
)
```

**调用序列**:

```
GPT.generate(idx, max_new_tokens=3)
  ↓
  for i in range(3):
    ↓
    # 截断序列(如果太长)
    idx_cond = idx[:, -block_size:] if idx.size(1) > block_size else idx
    ↓
    # 前向传播(完整的forward流程,如上所述)
    logits, _, _ = self(idx_cond)
    ↓
    # 取最后一个位置
    logits = logits[:, -1, :] / temperature  # (1, vocab_size)
    ↓
    # Top-k过滤
    if top_k:
      v, _ = torch.topk(logits, min(50, logits.size(-1)))
      logits[logits < v[:, -1:]] = -float('Inf')
    ↓
    # Softmax
    probs = F.softmax(logits, dim=-1)
    ↓
    # 采样
    idx_next = torch.multinomial(probs, num_samples=1)  # (1, 1)
    ↓
    # 拼接
    idx = torch.cat((idx, idx_next), dim=1)
  ↓
  return idx
```

## 关键函数位置索引

| 函数名 | 文件路径 | 行号(大约) |
|--------|----------|-----------|
| `load_model()` | `circuit_sparsity/inference/gpt.py` | 1018 |
| `GPT.__init__()` | `circuit_sparsity/inference/gpt.py` | 652 |
| `GPT.forward()` | `circuit_sparsity/inference/gpt.py` | 776 |
| `GPT.forward_tail()` | `circuit_sparsity/inference/gpt.py` | 819 |
| `GPT.generate()` | `circuit_sparsity/inference/gpt.py` | 883 |
| `Block.forward()` | `circuit_sparsity/inference/gpt.py` | 408 |
| `Block.forward_attn_block()` | `circuit_sparsity/inference/gpt.py` | 367 |
| `Block.forward_mlp_block()` | `circuit_sparsity/inference/gpt.py` | 390 |
| `CausalSelfAttention.forward()` | `circuit_sparsity/inference/gpt.py` | 123 |
| `MLP.forward()` | `circuit_sparsity/inference/gpt.py` | 233 |
| `LayerNorm.forward()` | `circuit_sparsity/inference/gpt.py` | 71 |
| `hook_recorder()` | `circuit_sparsity/inference/hook_utils.py` | 56 |
| `hook_save()` | `circuit_sparsity/inference/hook_utils.py` | 122 |
| `hook_namespace()` | `circuit_sparsity/inference/hook_utils.py` | 107 |

## 总结

推理过程的核心调用链可以简化为:

```
load_model() → 模型初始化
  ↓
forward() → 嵌入 → 多层Transformer → 输出投影
  │
  ├─ 每层: Attention + MLP (带残差连接)
  │  ├─ hook机制: 在关键点保存激活值
  │  └─ 稀疏化: 可选的激活值稀疏化
  │
  └─ 返回logits和loss
  ↓
generate() (可选) → 自回归生成新token
```

所有操作都通过hook机制暴露内部状态,便于分析和调试。
