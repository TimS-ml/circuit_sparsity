# Circuit Sparsity 架构概览

本文档提供circuit_sparsity项目的整体架构说明。

## 项目目录结构

```
circuit_sparsity/
├── circuit_sparsity/          # 主代码包
│   ├── inference/             # 推理相关代码
│   │   ├── __init__.py
│   │   ├── gpt.py            # GPT模型定义(核心)
│   │   ├── kernels.py        # 稀疏化核函数
│   │   └── hook_utils.py     # Hook机制工具
│   ├── examples/              # 示例代码
│   │   └── bracket_counting_example.py
│   ├── tiktoken_ext/          # Tokenizer扩展
│   │   ├── __init__.py
│   │   └── tinypython.py     # TinyPython tokenizer
│   ├── registries.py          # 模型和数据注册表
│   ├── viz.py                 # Streamlit可视化界面
│   ├── train.py               # 训练脚本
│   └── single_tensor_pt_load_slice.py
├── doc/                       # 文档(本目录)
│   ├── inference_flow.md      # 推理流程详解
│   ├── function_call_order.md # 函数调用顺序
│   └── architecture_overview.md # 本文档
├── tests/                     # 测试代码
│   ├── test_gpt.py
│   └── test_tinypython_install.py
├── per_token_viz_demo.py      # Per-token可视化演示
├── clear_cache.py
└── README.md
```

## 核心模块说明

### 1. inference模块 (`circuit_sparsity/inference/`)

**用途**: 独立的推理引擎,可以脱离训练代码使用

#### gpt.py
**核心类**:
- `GPTConfig`: 模型配置dataclass
- `GPT`: 主模型类
- `Block`: Transformer块
- `CausalSelfAttention`: 因果自注意力层
- `MLP`: 前馈神经网络层
- `LayerNorm`: 自定义LayerNorm
- `AbsTopK`: 激活稀疏化模块

**核心函数**:
- `load_model()`: 从磁盘加载模型
- `GPT.forward()`: 前向传播
- `GPT.generate()`: 自回归生成

**特性**:
- 支持Flash Attention优化
- 激活稀疏化(afrac)
- Hook机制用于分析
- 梯度检查点
- 多种位置嵌入方式

#### hook_utils.py
**核心类**:
- `HookContext`: Hook上下文管理器

**核心函数**:
- `hook_recorder()`: 记录激活值
- `hook_save()`: 保存单个激活值
- `hook_namespace()`: 命名空间管理
- `hook_intervention_transform()`: 激活值干预

**用途**:
- 捕获模型中间层激活值
- 实现因果干预(activation patching)
- 支持梯度检查点中的hook保持

#### kernels.py
**核心函数**:
- `sample_top_k()`: 采样top-k元素
- `dense_to_sparse_topk()`: 密集转稀疏
- `topk()`: Top-k选择
- `coo_dense_sparse_T_matmul()`: 稀疏矩阵乘法

**用途**:
- 提供稀疏化所需的核心算子
- 推理版本使用PyTorch实现
- 训练版本可能使用CUDA kernel优化

### 2. 可视化模块 (`viz.py`)

**功能**:
- Streamlit交互式界面
- 电路剪枝可视化
- 激活值热图
- 节点重要性分析
- 连接关系图

**主要组件**:
- `load_data()`: 加载可视化数据
- `jacob_viz()`: 主可视化函数
- `build_figure()`: 构建Plotly图表
- `display_code_heatmap()`: 代码热图显示

**数据来源**:
- 从`viz_data.pt`加载
- 包含剪枝后的电路mask
- 包含激活值样本
- 包含重要性得分

### 3. Tokenizer模块 (`tiktoken_ext/`)

**tinypython.py**:
- 定义TinyPython tokenizer
- 2048词表大小
- 专门为Python代码优化

**用途**:
- Token化Python代码
- 支持特殊token编码

### 4. 注册表模块 (`registries.py`)

**定义**:
- `MODEL_BASE_DIR`: 模型存储位置
- `CACHE_DIR`: 缓存目录
- `Datapoint`: 数据点类
- `Task`: 任务类
- `last_token_contrast_loss_fn`: 对比损失函数

**用途**:
- 统一模型和数据访问路径
- 定义数据格式
- 提供工具函数

### 5. 示例模块 (`examples/`)

**bracket_counting_example.py**:
- 展示如何加载模型
- 展示如何进行推理
- 展示如何使用可视化数据

**用途**:
- 快速入门示例
- 验证模型功能

## 数据流

### 训练数据流
```
TinyPython代码
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Datapoint
  ↓
Task
  ↓
训练循环
```

### 推理数据流
```
输入Token IDs
  ↓
GPT.forward()
  ├─ Embeddings
  ├─ Transformer Layers (with hooks)
  └─ LM Head
  ↓
Logits
  ↓
[可选] Generate
  ↓
输出Token IDs
  ↓
Tokenizer.decode()
  ↓
生成的代码
```

### 可视化数据流
```
训练后的模型
  ↓
剪枝算法
  ↓
电路mask + 重要性得分
  ↓
激活值采样
  ↓
viz_data.pt
  ↓
viz.py (Streamlit)
  ↓
交互式可视化
```

## 关键设计模式

### 1. Hook机制

**设计思想**:
- 在模型前向传播过程中插入钩子
- 非侵入式捕获中间激活值
- 支持激活值干预(因果分析)

**实现**:
```python
# 全局上下文
context = HookContext()

# 在模型中
x = hook_save("layer_name", x)

# 使用时
with hook_recorder() as activations:
    model(input)
    # activations包含所有保存的激活值
```

**优势**:
- 灵活: 可以选择性记录任意层
- 高效: 只在需要时记录
- 可扩展: 支持干预和转换

### 2. 配置驱动

**设计思想**:
- 所有模型超参数通过`GPTConfig`配置
- 支持运行时覆盖部分配置
- 配置序列化为JSON便于保存

**实现**:
```python
@dataclass
class GPTConfig:
    vocab_size: int = 50304
    block_size: int = 1024
    n_layer: int = 12
    # ... 更多配置
```

**优势**:
- 易于实验: 修改配置即可尝试不同架构
- 可复现: 保存配置即可重现模型
- 类型安全: 使用dataclass进行类型检查

### 3. 模块化设计

**设计思想**:
- Transformer组件高度模块化
- 每个模块职责单一
- 便于替换和扩展

**组件层次**:
```
GPT
├─ Embedding层
├─ Block × n_layer
│  ├─ LayerNorm
│  ├─ CausalSelfAttention
│  ├─ LayerNorm
│  └─ MLP
└─ Output层
```

**优势**:
- 易于理解: 每个组件独立
- 易于测试: 可以单独测试每个组件
- 易于扩展: 可以替换或添加新组件

### 4. 稀疏化抽象

**设计思想**:
- 激活稀疏化通过统一接口
- 权重稀疏化通过torch.sparse
- 位置无关的稀疏化策略

**实现**:
```python
def maybe_activation_sparsity(x, loctype):
    if afrac and loctype in afrac_loctypes:
        x = keep_abstopk(x, k=int(afrac * x.shape[-1]))
    return x
```

**优势**:
- 灵活: 可以选择性地在不同位置应用
- 可配置: 通过afrac和afrac_loctypes控制
- 透明: 不需要时完全透明

## 性能优化

### 1. Flash Attention
- 使用CUDA优化的attention kernel
- 减少内存使用和计算时间
- 自动处理causal mask

### 2. 梯度检查点
- 训练时节省显存
- 以计算换内存
- 与hook机制兼容

### 3. 稀疏表示
- COO格式稀疏张量
- 只存储非零元素
- 减少内存占用和计算量

### 4. 批量处理
- 支持batch推理
- 向量化操作
- GPU并行计算

## 扩展性

### 添加新的Transformer变体

1. 继承`Block`类
2. 实现自定义的attention或MLP
3. 在`GPT.__init__()`中选择使用

示例: `BlockCatPosEmb`添加位置嵌入拼接支持

### 添加新的Hook功能

1. 在模型中调用`hook_save()`
2. 使用`hook_recorder()`捕获
3. 可选: 添加自定义intervention

### 添加新的稀疏化策略

1. 修改`maybe_activation_sparsity()`
2. 添加新的loctype
3. 在config中配置

## 依赖关系

```
GPT模型
├─ PyTorch (核心深度学习框架)
├─ tiktoken (tokenization)
├─ blobfile (文件访问,支持云存储)
└─ (可选) Flash Attention

可视化
├─ Streamlit (Web界面)
├─ Plotly (交互式图表)
├─ Matplotlib/Seaborn (静态图表)
└─ Pandas (数据处理)
```

## 使用流程

### 推理
```python
# 1. 加载模型
model = load_model("path/to/model")

# 2. 准备输入
input_ids = tokenizer.encode("code...")

# 3. 推理
with hook_recorder() as acts:
    logits, _, _ = model(input_ids)

# 4. 分析
print(acts.keys())  # 查看所有激活值
```

### 可视化
```bash
# 启动Streamlit界面
streamlit run circuit_sparsity/viz.py

# 在浏览器中交互式探索:
# - 选择模型和任务
# - 查看电路结构
# - 分析激活模式
```

### 训练(简化)
```python
# 1. 加载数据
task = load_task("dataset")

# 2. 创建模型
config = GPTConfig(...)
model = GPT(config)

# 3. 训练循环
for batch in dataloader:
    logits, loss, _ = model(batch.inputs, batch.targets)
    loss.backward()
    optimizer.step()
```

## 总结

Circuit Sparsity项目的架构设计围绕以下核心理念:

1. **可解释性优先**: Hook机制使内部状态完全可见
2. **模块化**: 组件独立,易于理解和扩展
3. **性能**: 利用现代优化(Flash Attention, 稀疏化)
4. **可复现**: 配置驱动,完整记录模型定义
5. **交互式**: 强大的可视化工具辅助分析

这使得项目不仅能高效训练稀疏神经网络,还能深入理解其内部工作机制。
