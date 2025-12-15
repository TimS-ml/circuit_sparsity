"""
最小化核函数实现 - 用于推理模式

本模块提供:mod:`circuit_sparsity.inference.gpt`所需的核心算子

在完整的训练版本中,这些函数由定制的CUDA kernel实现以获得最佳性能
在独立推理版本中,我们提供轻量级的PyTorch fallback实现,
确保API兼容性,虽然性能较低但足以满足推理需求

主要功能:
- sample_top_k: 采样top-k元素
- dense_to_sparse_topk: 密集张量转稀疏表示(仅保留top-k)
- topk: 多种top-k实现
- coo_dense_sparse_T_matmul: COO稀疏矩阵与密集矩阵的转置乘法
"""

from __future__ import annotations

import math
import warnings
from functools import partial

import torch
import torch.nn as nn


def sample_top_k(n: int, k: int, shape: tuple[int, ...]) -> torch.Tensor:
    """
    从随机分布中采样top-k元素

    用于稀疏权重初始化,生成n个随机数,返回绝对值最大的k个

    Args:
        n: 总元素数
        k: 要保留的top-k数量
        shape: 输出形状(保留用于API兼容性,实际未使用)

    Returns:
        包含k个采样值的张量
    """
    del shape  # kept for API compatibility
    x = torch.randn(n)  # 生成n个标准正态分布随机数
    inds = torch.topk(x.abs(), k=k).indices  # 找到绝对值最大的k个索引
    vals = x[inds]  # 获取这k个值(保留符号)
    return vals


def dense_to_sparse_topk(x, k, scores=None, abs: bool = True, exact: bool = False):
    """
    将密集张量转换为稀疏COO格式,仅保留top-k元素

    Args:
        x: 输入密集张量
        k: 要保留的元素数量
        scores: 用于排序的得分张量(如None则使用x本身)
        abs: 是否按绝对值排序
        exact: 是否使用精确top-k(vs近似算法)

    Returns:
        COO格式的稀疏张量,仅包含top-k个元素

    用途: 将稠密权重矩阵转换为稀疏表示,实现结构化稀疏性
    """
    if scores is None:
        scores = x.detach()  # 使用x的值作为得分
    assert scores.shape == x.shape

    # 找到top-k元素的值和索引
    vals, inds = topk(scores, k, abs=abs, exact=exact)

    # 构建COO稀疏张量
    # 将一维索引转换为二维坐标 (row, col)
    ret = torch.sparse_coo_tensor(
        torch.stack([inds // x.shape[1], inds % x.shape[1]], dim=0),  # 坐标
        vals,  # 值
        x.shape  # 形状
    )
    assert ret._nnz() == k, f"{ret._nnz()} != {k}"  # 验证非零元素数
    return ret


def topk(x, k, abs: bool = False, exact: bool = True, dim=None):
    if k >= x.numel():
        k = x.numel()

    if exact:
        topk_fn = partial(torch.topk, sorted=False)
    else:
        raise NotImplementedError("approximate topk is not available in torn out build")

    if dim is None:
        x = x.flatten()
        topk_fn = partial(topk_fn, dim=0)
    else:
        assert dim in [0, 1]
        assert k % x.shape[1 - dim] == 0, f"{k} % {x.shape[1 - dim]} != 0"
        k //= x.shape[1 - dim]
        assert len(x.shape) == 2, "todo: generalize to higher dims"

        def _topk_fn(x, k, topk_fn):
            vals, inds = topk_fn(x, k, dim=dim)
            if dim == 0:
                inds = inds * x.shape[1] + torch.arange(
                    x.shape[1], device=x.device, dtype=inds.dtype
                ).unsqueeze(0)
            else:
                inds = (
                    inds
                    + torch.arange(x.shape[0], device=x.device, dtype=inds.dtype).unsqueeze(1)
                    * x.shape[1]
                )

            inds = inds.flatten()
            vals = vals.flatten()
            return vals, inds

        topk_fn = partial(_topk_fn, topk_fn=topk_fn)

    if abs:
        _, inds = topk_fn(x.abs(), k)
        vals = x.flatten()[inds]
    else:
        vals, inds = topk_fn(x, k)

    return vals, inds


def coo_dense_sparse_T_matmul(dense: torch.Tensor, sparse_T: torch.Tensor, impl: str):
    # mock implementation
    return naive_torch_coo_dense_sparse_T_matmul(dense, sparse_T)


def naive_torch_coo_dense_sparse_T_matmul(dense: torch.Tensor, sparse_T: torch.Tensor) -> torch.Tensor:
    dense = dense.contiguous()
    sparse_T = sparse_T.coalesce()
    result = (dense.float() @ sparse_T.T.float()).to(dense.dtype)
    return result
