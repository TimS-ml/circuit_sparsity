"""
Hook工具模块 - 用于推理时的激活值捕获和干预

这是:mod:`circuit_sparsity.hook_utils`的独立子集,专门用于推理
包含核心的hook功能,使代码在训练和推理配置中行为一致

主要功能:
- hook_recorder: 记录模型中间激活值
- hook_namespace: 为激活值添加命名空间
- hook_save: 保存特定位置的激活值
- hook_intervention_transform: 对激活值进行干预(用于因果分析)
- torch_recompute_preserving_hook_context: 在梯度检查点中保持hook上下文

这些工具对于理解模型内部工作机制、调试和可解释性研究至关重要
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from functools import partial

import torch
import torch.utils.checkpoint


class HookContext:
    """
    Hook上下文状态容器

    维护当前hook系统的状态,包括:
    - 正在记录的激活值字典
    - 当前的命名空间路径
    - 激活值过滤的正则表达式
    - 激活值干预函数
    """

    def __init__(self) -> None:
        self._reset()
        self.curintervtransformer = lambda x: x  # 默认不做转换

    def _reset(self) -> None:
        """重置hook上下文到初始状态"""
        self.curcontext = None  # 当前记录的激活值字典
        self.curname = ""  # 当前命名空间前缀
        self.curregex = None  # 用于过滤激活值名称的正则表达式
        self.curinterventions = None  # 激活值干预字典
        self.save_grads = None  # 是否保存梯度

    def _get_interventions(self):
        return self.curintervtransformer(
            self.curinterventions if self.curinterventions is not None else {}
        )

    @contextmanager
    def hook_recorder(self, regex: str = ".*", interventions=None, save_grads: bool = False):
        """
        Hook记录器上下文管理器

        记录所有通过hook且名称匹配regex的张量

        Args:
            regex: 正则表达式,用于过滤要记录的激活值名称
                   默认".*"匹配所有激活值
            interventions: 激活值干预字典 {name: function}
                          用于修改特定位置的激活值(因果干预)
            save_grads: 是否同时保存梯度信息

        Yields:
            字典,包含所有记录的激活值 {name: tensor}

        Example:
            with hook_recorder(regex="0\\..*") as activations:
                model(input)
            # activations现在包含第0层的所有激活值
        """

        assert self.curcontext is None, "reentrancy not allowed!"  # 不允许嵌套hook_recorder

        try:
            self.curcontext = {}  # 初始化激活值记录字典
            self.curregex = re.compile(regex)  # 编译正则表达式
            self.curname = ""  # 清空命名空间
            self.curinterventions = interventions  # 设置干预函数
            self.save_grads = save_grads

            yield self.curcontext  # 返回激活值字典供用户使用
        finally:
            # 清理上下文
            self._reset()
            get_context()._reset()

    @contextmanager
    def hook_intervention_transform(self, intervention_transformer):
        oldintervention_transformer = self.curintervtransformer

        def compose(f, g):
            return lambda x: f(g(x))

        self.curintervtransformer = compose(
            intervention_transformer,
            self.curintervtransformer,
        )

        try:
            yield
        finally:
            self.curintervtransformer = oldintervention_transformer

    @contextmanager
    def hook_namespace(self, name: str):
        """Temporarily push ``name`` onto the hook namespace stack."""

        oldname = self.curname
        self.curname = self.curname + name + "."

        try:
            yield
        finally:
            self.curname = oldname

    def hook_save(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """
        保存指定名称的激活值张量

        如果当前处于hook_recorder上下文中,且名称匹配正则表达式,
        则将张量保存到上下文字典中。同时应用任何注册的干预函数。

        Args:
            name: 激活值的名称(会与当前命名空间前缀拼接)
            tensor: 要保存的张量

        Returns:
            处理后的张量(可能被干预函数修改)

        Example:
            # 在模型代码中
            x = hook_save("attn_out", x)  # 保存注意力输出
        """

        # 应用激活值干预(如果有)
        curinterventions = self._get_interventions()
        if curinterventions is not None:
            key = self.curname + name
            if key in curinterventions:
                tensor = curinterventions[key](tensor)  # 用干预函数替换激活值

        # 如果处于记录上下文中且名称匹配,则保存张量
        if self.curcontext is not None and self.curregex.match(self.curname + name):
            self.curcontext[self.curname + name] = tensor

        if self.curcontext is not None and self.save_grads and tensor.requires_grad:

            class _Grad(torch.autograd.Function):
                @staticmethod
                def forward(ctx, input_tensor):
                    return input_tensor

                @staticmethod
                def backward(ctx, grad_output):
                    self.curcontext[self.curname + name + ".grad"] = grad_output
                    return grad_output

            if self.curregex.match(self.curname + name + ".grad"):
                tensor = _Grad.apply(tensor)

        return tensor


def set_context(new_context: HookContext) -> None:
    global context
    context = new_context


def get_context() -> HookContext:
    global context
    return context


def torch_recompute_preserving_hook_context(f, *xs, use_reentrant=None):
    """Wrapper around :func:`torch.utils.checkpoint` that propagates hooks."""

    oldcontext = get_context()
    curcontext = HookContext()
    curcontext.curcontext = (
        dict(oldcontext.curcontext) if oldcontext.curcontext is not None else None
    )
    curcontext.curregex = oldcontext.curregex
    curcontext.curname = oldcontext.curname
    curcontext.curinterventions = (
        dict(oldcontext.curinterventions) if oldcontext.curinterventions is not None else None
    )
    curcontext.save_grads = oldcontext.save_grads

    is_recompute = False

    def _f(curcontext: HookContext, *xs):
        initcontext = get_context()
        nonlocal is_recompute

        set_context(curcontext)
        try:
            res = f(*xs)

            if not is_recompute and oldcontext.curcontext is not None:
                oldcontext.curcontext |= curcontext.curcontext
        finally:
            set_context(initcontext)
            is_recompute = True
        return res

    res = torch.utils.checkpoint.checkpoint(
        partial(_f, curcontext), *xs, use_reentrant=use_reentrant
    )

    return res


context = HookContext()


def hook_recorder(*a, **k):
    return get_context().hook_recorder(*a, **k)


def hook_namespace(*a, **k):
    return get_context().hook_namespace(*a, **k)


def hook_save(*a, **k):
    return get_context().hook_save(*a, **k)


def hook_intervention_transform(*a, **k):
    return get_context().hook_intervention_transform(*a, **k)


