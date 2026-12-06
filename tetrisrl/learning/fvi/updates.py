"""小批量更新、编译损失与参数平均。"""

from __future__ import annotations

from contextlib import nullcontext

import torch
from tetrisrl.learning.runtime import synchronize


def make_loss(network, kind):
    """小批量损失：网络归一化输出与按当前刻度归一化的目标之差。"""
    def loss_of(planes, target):
        normalized_target = (target - network.target_mean) / network.target_scale
        prediction = network.normalized(planes)
        if kind == "mse":
            return (prediction - normalized_target).square().mean()
        return torch.nn.functional.smooth_l1_loss(prediction, normalized_target)
    return loss_of


def compile_loss(network, kind):
    """用 torch.compile 融合损失的前向与反向计算。"""
    return torch.compile(make_loss(network, kind), dynamic=False)


def compiled_loss_cache(settings):
    if not settings.compile or not settings.lr_batch_schedule:
        return nullcontext()
    heights = len(settings.heights()) or 1
    batch_sizes = [settings.batch_size, *(size for _, _, size in settings.lr_batch_schedule)]
    per_height_sizes = {size // heights + extra for size in batch_sizes
                        for extra in range(1 + int(size % heights != 0))}
    # 编译损失固定输入形状。为此计划的高度 × 每组样本数预留图，含轮流分配的余数。
    shape_count = heights * len(per_height_sizes)
    dynamo = torch._dynamo.config
    return dynamo.patch(recompile_limit=dynamo.recompile_limit + shape_count,
                        accumulated_recompile_limit=dynamo.accumulated_recompile_limit + shape_count)


def run_updates(network, optimizer, x, batches, batch_targets, settings, loss_fn=None):
    """按预先抽好的下标做 len(batches) 次小批量更新；返回平均损失，返回前同步设备。
    loss_fn 为编译后的损失时使用它，否则按原写法逐步计算（与提速前逐位一致）。"""
    network.train()
    device = x.device
    loss_sum = torch.zeros((), device=device)
    scale = network.target_scale
    for index, target in zip(batches, batch_targets):
        if loss_fn is not None:
            loss = loss_fn(x[index], target)
        else:
            normalized_target = (target - network.target_mean) / scale
            prediction = network.normalized(x[index])
            if settings.loss == "mse":
                loss = (prediction - normalized_target).square().mean()
            else:
                loss = torch.nn.functional.smooth_l1_loss(prediction, normalized_target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 10.0)
        optimizer.step()
        loss_sum += loss.detach()
    loss_value = float(loss_sum) / len(batches)
    synchronize(device)
    return loss_value


@torch.no_grad()
def ema_update(target, online, tau):
    """先把目标网络换到在线网络的输出刻度（输出不变），再按 tau 做参数插值。"""
    target.rescale(float(online.target_mean), float(online.target_scale))
    for t, o in zip(target.parameters(), online.parameters()):
        t.lerp_(o, tau)
