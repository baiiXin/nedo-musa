from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from ..state import History
from .musa_csr import load_musa_csr_ext, musa_csr_neighbor_mean

MIN_LOG_SCALE = -20.0


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    ), dim=-1)


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def packed_node_features(*, gradient, history, pinned, lengths, node_ids):
    if gradient.device.type == "musa" and gradient.dtype == torch.float32:
        ext = load_musa_csr_ext()
        g_c = gradient.detach().contiguous()
        lg_c = history.last_gradient.contiguous()
        lu_c = history.last_update.contiguous()
        ls_c = history.log_scale.contiguous()
        pin_c = pinned.contiguous()
        len_c = lengths.contiguous()
        features = torch.empty((g_c.size(0), 9), dtype=torch.float32, device=g_c.device)
        raw_gradient = torch.empty_like(g_c)
        sp = int(torch.musa.current_stream(g_c.device).musa_stream)
        ext.musa_packed_node_features(g_c, lg_c, lu_c, ls_c, pin_c, len_c, features, raw_gradient, sp)
        return features, raw_gradient
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    peak = torch.segment_reduce(raw_gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    scaled = raw_gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    free_count = torch.segment_reduce((~pinned).to(raw_gradient.dtype), "sum", lengths=lengths, unsafe=True)
    count = (free_count * 3).clamp_min(1)
    mean_square = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    gradient_rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)[node_ids, None]
    update_scale = history.log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def i32_csr(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.neighbors.dtype == torch.int32 and self.row_ptr.dtype == torch.int32:
            return self.neighbors, self.row_ptr
        nb = getattr(self, "_neighbors_i32", None)
        rp = getattr(self, "_row_ptr_i32", None)
        if nb is None or nb.device != self.neighbors.device:
            nb = self.neighbors.to(torch.int32).contiguous()
            rp = self.row_ptr.to(torch.int32).contiguous()
            object.__setattr__(self, "_neighbors_i32", nb)
            object.__setattr__(self, "_row_ptr_i32", rp)
        return nb, rp

    def neighbor_mean(self, values):
        if values.device.type == "musa":
            nb, rp = self.i32_csr()
            mean = musa_csr_neighbor_mean(values.flatten(1).float(), nb, rp)
            return mean.to(values.dtype).reshape_as(values)
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, lengths, node_ids):
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        if gradient.device.type == "musa" and gradient.dtype == torch.float32 and gradient.shape[-1] == 3:
            ext = load_musa_csr_ext()
            g_c = gradient.contiguous()
            out = torch.empty_like(g_c)
            sp = int(torch.musa.current_stream(g_c.device).musa_stream)
            ext.musa_normalize_packed_bwd(g_c, lengths.contiguous(), out, sp)
            return out, None, None
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None


class _SegmentMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, lengths, node_ids):
        denom = lengths.clamp_min(1).to(hidden.dtype)[:, None]
        ctx.save_for_backward(denom, node_ids)
        return torch.segment_reduce(hidden, "sum", lengths=lengths, axis=0, unsafe=True) / denom

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        denom, node_ids = ctx.saved_tensors
        return (grad_out / denom)[node_ids], None, None


class _BroadcastScaleMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale, direction, lengths, node_ids):
        expanded = scale[node_ids]
        ctx.save_for_backward(expanded, direction, lengths)
        return expanded * direction

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        expanded, direction, lengths = ctx.saved_tensors
        grad_scale = torch.segment_reduce(grad_out * direction, "sum", lengths=lengths, axis=0, unsafe=True)
        return grad_scale, grad_out * expanded, None, None


class _SplitKLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        y2d = torch.addmm(bias, x2d, weight.t()) if bias is not None else torch.mm(x2d, weight.t())
        ctx.save_for_backward(x2d, weight)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        return y2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x2d, weight = ctx.saved_tensors
        out_f, in_f = weight.shape
        g2d = grad_out.reshape(-1, out_f).contiguous()
        n = x2d.shape[0]
        grad_x = torch.mm(g2d, weight).reshape(ctx.orig_shape)
        splits = 64 if max(in_f, out_f) >= 256 else 128
        n_main = (n // splits) * splits
        g_s = g2d[:n_main].reshape(splits, n_main // splits, out_f)
        x_s = x2d[:n_main].reshape(splits, n_main // splits, in_f)
        grad_w = torch.bmm(g_s.transpose(1, 2), x_s).sum(0)
        grad_b = g_s.sum(dim=(0, 1)) if ctx.has_bias else None
        if n_main < n:
            grad_w = torch.addmm(grad_w, g2d[n_main:].t(), x2d[n_main:])
            if grad_b is not None:
                grad_b = grad_b + g2d[n_main:].sum(0)
        return grad_x, grad_w, grad_b


class _Linear(nn.Linear):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if input.device.type == "musa" and torch.is_grad_enabled() and (input.numel() // input.shape[-1]) >= 4096:
            return _SplitKLinearFn.apply(input, self.weight, self.bias)
        return super().forward(input)


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = _Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(_Linear(width, 4 * width), nn.GELU(), _Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.input_encoder = nn.Sequential(_Linear(9, width), nn.SiLU(), _Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(_Linear(width, width), nn.SiLU(), _Linear(width, 3))
        self.scale_head = nn.Sequential(_Linear(width, width), nn.SiLU(), _Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        hidden, direction = self.encode(features.flatten(0, 1), graph)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        controller = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = (history.log_scale + NormalizeBackward.apply(controller).to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction
        return update, History(raw_gradient, update, log_scale)

    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids):
        hidden, direction = self.encode(features, graph)
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids)
        pooled = _SegmentMean.apply(hidden, lengths, node_ids)
        controller = NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        return _BroadcastScaleMul.apply(log_scale.exp().squeeze(1), direction, lengths, node_ids), log_scale

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        return normalized, torch.tanh(self.direction_head(normalized))

    def initial_history(self, positions):
        return History.zeros(positions, self.initial_scale)

    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


def forward_packed(network: LearnedOptimizer, features, graph, previous_log_scale, lengths, node_ids):
    return network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)
