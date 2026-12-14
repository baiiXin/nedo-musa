from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from ..config import inference_weights, load_checkpoint, resolve_device, save_checkpoint
from ..nn.network import LearnedOptimizer
from ..warp_utils import gpu_current_stream, gpu_graph, gpu_graph_ctx, gpu_stream, is_gpu_device
from .batch import TrainingBatch
from .pool import EpisodePool


def learning_rate(config, step: int) -> float:
    nodes = config.lr_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def contact_scale(config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


def build_optimizers(network, config, device: torch.device | None = None):
    rate = learning_rate(config, 0)
    matrix = []
    other = []
    output_ids = {id(p) for head in (network.direction_head, network.scale_head)
                  for p in head[-1].parameters()}
    for parameter in network.parameters():
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            other.append(parameter)
    use_cuda_fused = device is not None and device.type == "cuda"
    use_gpu = device is not None and is_gpu_device(device)
    adamw_kwargs = {"lr": rate, "weight_decay": config.weight_decay}
    if use_cuda_fused:
        adamw_kwargs["capturable"] = True
        adamw_kwargs["fused"] = True
    elif use_gpu:
        adamw_kwargs["capturable"] = True
        adamw_kwargs["foreach"] = True
    optimizers = {"adamw": torch.optim.AdamW(other, **adamw_kwargs)}
    if matrix:
        optimizers["muon"] = torch.optim.Muon(matrix, lr=rate, weight_decay=config.weight_decay,
                                              adjust_lr_fn="match_rms_adamw")
    return optimizers


def _muon_lr_ratio(adjust_lr_fn: str | None, shape: torch.Size) -> float:
    rows, cols = shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return math.sqrt(max(1.0, rows / cols))
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(rows, cols))
    return 1.0


def _capturable_newton_schulz(grad: torch.Tensor, ns_coefficients: tuple[float, float, float],
                              ns_steps: int, eps: float) -> torch.Tensor:
    a, b, c = ns_coefficients
    ortho = grad.bfloat16()
    transposed = grad.size(0) > grad.size(1)
    if transposed:
        ortho = ortho.T
    ortho.div_(ortho.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = ortho @ ortho.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.addmm(ortho, gram_update, ortho, beta=a)
    if transposed:
        ortho = ortho.T
    return ortho


def _capturable_newton_schulz_batched(batch_grads: torch.Tensor, ns_coefficients: tuple[float, float, float],
                                      ns_steps: int, eps: float) -> torch.Tensor:
    a, b, c = ns_coefficients
    ortho = batch_grads.bfloat16()
    norms = ortho.flatten(1).norm(dim=1).clamp(min=eps)[:, None, None]
    ortho.div_(norms)
    for _ in range(ns_steps):
        gram = torch.bmm(ortho, ortho.transpose(1, 2))
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.baddbmm(ortho, gram_update, ortho, beta=a)
    return ortho


def _make_capturable_muon_step(optimizer: torch.optim.Muon):
    @torch.no_grad()
    def _step(closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in optimizer.param_groups:
            lr = group["lr"]
            wd = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coeffs = group["ns_coefficients"]
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            adjust_fn = group["adjust_lr_fn"]
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            bufs = []
            for p, g in zip(params, grads):
                state = optimizer.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g, memory_format=torch.preserve_format)
                bufs.append(state["momentum_buffer"])
            torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
            raw_updates = torch._foreach_lerp(grads, bufs, momentum) if nesterov else bufs

            buckets: dict[tuple[int, int], list[tuple[torch.Tensor, bool, torch.Tensor]]] = {}
            for p, u in zip(params, raw_updates):
                trans = u.size(0) > u.size(1)
                ut = u.T if trans else u
                buckets.setdefault((ut.size(0), ut.size(1)), []).append((p, trans, ut))

            if isinstance(lr, torch.Tensor) and wd != 0.0:
                decay = 1.0 - lr * wd
                for p in params:
                    p.mul_(decay)
            elif not isinstance(lr, torch.Tensor) and wd != 0.0:
                torch._foreach_mul_(params, 1.0 - float(lr) * wd)

            for entries in buckets.values():
                if len(entries) == 1:
                    p, _, u_orig = entries[0]
                    upd = _capturable_newton_schulz(
                        p.grad.lerp(optimizer.state[p]["momentum_buffer"], momentum)
                        if nesterov else optimizer.state[p]["momentum_buffer"],
                        ns_coeffs, ns_steps, eps).to(p.dtype)
                    ratio = _muon_lr_ratio(adjust_fn, p.shape)
                    if isinstance(lr, torch.Tensor):
                        p.addcmul_(upd, lr, value=-ratio)
                    else:
                        p.add_(upd, alpha=-float(lr) * ratio)
                else:
                    stacked = torch.stack([ut for _, _, ut in entries], dim=0)
                    orthos = _capturable_newton_schulz_batched(stacked, ns_coeffs, ns_steps, eps)
                    for idx, (p, trans, _) in enumerate(entries):
                        upd_i = (orthos[idx].T if trans else orthos[idx]).to(p.dtype)
                        ratio = _muon_lr_ratio(adjust_fn, p.shape)
                        if isinstance(lr, torch.Tensor):
                            p.addcmul_(upd_i, lr, value=-ratio)
                        else:
                            p.add_(upd_i, alpha=-float(lr) * ratio)
        return loss

    return _step


class GraphedOptimizers:
    """Wrap AdamW + Muon with a single CUDA/MUSA Graph once lazy optimizer states exist."""

    def __init__(self, optimizers, network, device, batch_size: int):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self._use_graph = is_gpu_device(device)
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        if self._use_graph:
            if "muon" in optimizers:
                optimizer = optimizers["muon"]
                for group in optimizer.param_groups:
                    group["lr"] = torch.tensor(float(group["lr"]), dtype=torch.float32, device=device)
                if device.type == "cuda":
                    optimizer.step = torch.compile(optimizer.step, mode="default", fullgraph=True)
                else:
                    optimizer.step = _make_capturable_muon_step(optimizer)
            if "adamw" in optimizers:
                adamw = optimizers["adamw"]
                for group in adamw.param_groups:
                    group["capturable"] = True
                    group["lr"] = torch.tensor(float(group["lr"]), dtype=torch.float32, device=device)
                for p_state in adamw.state.values():
                    step_t = p_state.get("step")
                    if isinstance(step_t, torch.Tensor) and step_t.device != device:
                        p_state["step"] = step_t.to(device=device, dtype=torch.float32)

    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    def step(self, gradients, divisor: int):
        if not self._use_graph or divisor != self.batch_size or not gradients:
            if gradients:
                torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            return

        if self._graph is not None and len(gradients) == len(self._captured_grads) and all(
            a is b for a, b in zip(gradients, self._captured_grads)
        ):
            self._graph.replay()
            return

        if self._warmup_calls < 2:
            # First two steps initialize lazy optimizer states and compile Muon before capture.
            torch._foreach_div_(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._warmup_calls += 1
            return

        # Capture the real step (stream capture records without executing) then replay once.
        self._captured_grads = list(gradients)
        self._stream = gpu_stream(self.device)
        self._stream.wait_stream(gpu_current_stream(self.device))
        self._graph = gpu_graph(self.device)
        with gpu_graph_ctx(self._graph, stream=self._stream, device=self.device):
            torch._foreach_div_(self._captured_grads, self.batch_size)
            for optimizer in self.optimizers.values():
                optimizer.step()
        gpu_current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()


def train(config, output, *, resume=None, steps=None):
    if config.solver.dat:
        raise ValueError("DAT is only supported for inference")
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    device = resolve_device()
    total_steps = config.train.steps if steps is None else steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    network = LearnedOptimizer(**asdict(config.network)).to(device).train()
    optimizers = build_optimizers(network, config.train, device=device)

    start = 0
    saved = None
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        network.load_state_dict(checkpoint["network"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])
    if start >= total_steps:
        raise ValueError(f"requested total steps ({total_steps}) must exceed checkpoint step ({start})")

    optim = GraphedOptimizers(optimizers, network, device, config.train.batch_size)

    pool = EpisodePool(config, network, device, generator, saved=saved, step=start)
    batch = TrainingBatch(network)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    start_event = {
        "event": "start",
        "device": str(device),
        "sequences": len(pool.dataset),
        "parameters": sum(p.numel() for p in network.parameters()),
        "step": start,
    }
    print(json.dumps(start_event), flush=True)

    for step in range(start + 1, total_steps + 1):
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        optim.set_lr(rate)

        selected = torch.randperm(len(pool.episodes), generator=generator)[:config.train.batch_size].tolist()
        completed, losses, finite = batch.iterate_and_backward(
            pool.episodes, selected,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
        accepted = {index for index, _ in completed}
        for index in selected:
            if index not in accepted:
                pool.reset(index, step)

        gradients = [p.grad for p in network.parameters() if p.grad is not None]
        if completed and finite:
            # Average after backward because NormalizeBackward cancels loss scaling.
            # Rejected samples contribute zero to this mean.
            optim.step(gradients, len(selected))
            pool.accept_many(completed, step)
        elif not finite:
            for index, _ in completed:
                pool.reset(index, step)
        pool.prepare_pending()

        if log_step:
            values = losses.detach().tolist() if losses is not None else []
            record = {
                "step": step,
                "loss": sum(values) / len(values) if values else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "seconds": time.monotonic() - started,
            }
            line = json.dumps(record)
            print(line, flush=True)
            with (output / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")

        if step % config.train.save_every == 0 or step == total_steps:
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": network.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": generator.get_state(),
            }
            save_checkpoint(output / "checkpoint.pt", payload)
            save_checkpoint(output / f"weights_{step:06d}.pt", inference_weights(payload))
    return output / "checkpoint.pt"
