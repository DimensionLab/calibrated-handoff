"""Training and rollout evaluation of world models (WP2).

Training modes (config ``mode``), on windows of K + 1 consecutive
frames:

- ``one_step``: K = 1, mean squared error of one dreamed step.
- ``pushforward``: K - 1 steps without gradient, then one step with
  gradient against the true frame K. The model sees its own drifted
  inputs at the cost of one backward step.
- ``unrolled``: K steps with gradient through the whole rollout.

The latent model always trains on the window with ``latent_losses``.
All losses are in normalised field units. Training is deterministic
given the seed on the CPU (tested). On Apple MPS it is about forty times
faster on a loaded M1 Max (14 ms against 0.55 s per FNO step, measured
11 Nov 2026) but bit-for-bit repeatability is not guaranteed there; a
run record names the device it used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from .latent import LatentModel, latent_losses


@dataclass
class TrainConfig:
    mode: str = "one_step"
    unroll: int = 1  # K
    steps: int = 2000
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "cpu"
    # latent loss weights
    w_predict: float = 1.0
    w_reconstruct: float = 1.0
    w_decoded: float = 1.0

    def as_dict(self) -> dict:
        return asdict(self)


def _window_loss(model, w: torch.Tensor, cond, cfg: TrainConfig) -> torch.Tensor:
    """w: (B, K + 1, C, *spatial) in physical units."""
    if isinstance(model, LatentModel):
        parts = latent_losses(model, w, cond)
        return cfg.w_predict * parts["predict"] + cfg.w_reconstruct * parts["reconstruct"] + cfg.w_decoded * parts["decoded"]
    K = w.shape[1] - 1
    z = model.encode(w[:, 0], cond)
    if cfg.mode == "pushforward":
        with torch.no_grad():
            for _ in range(K - 1):
                z = model.step(z, cond)
        return torch.mean((model.step(z, cond) - model.encode(w[:, K], cond)) ** 2)
    if cfg.mode in ("one_step", "unrolled"):
        loss = 0.0
        for k in range(1, K + 1):
            z = model.step(z, cond)
            loss = loss + torch.mean((z - model.encode(w[:, k], cond)) ** 2)
        return loss / K
    raise ValueError(f"unknown training mode {cfg.mode!r}")


def train(model, x: np.ndarray | torch.Tensor, cond: np.ndarray | torch.Tensor | None, cfg: TrainConfig) -> list[float]:
    """Train one member on episodes x (E, T + 1, C, *spatial).

    The field scale of the model is fitted on ``x`` (the training split)
    before the first step. Returns the loss every 50 steps.
    """
    K = 1 if cfg.mode == "one_step" and not isinstance(model, LatentModel) else int(cfg.unroll)
    if K < 1:
        raise ValueError("unroll must be at least 1")
    dev = torch.device(cfg.device)
    x = torch.as_tensor(x, dtype=torch.float32)
    cond = None if cond is None else torch.as_tensor(cond, dtype=torch.float32)
    E, T1 = x.shape[:2]
    if T1 < K + 1:
        raise ValueError("episodes are shorter than the training window")
    model.norm.fit(x)
    model.to(dev).train()
    x_dev = x.to(dev)
    cond_dev = None if cond is None else cond.to(dev)
    gen = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps)
    offsets = torch.arange(K + 1, device=dev)
    history = []
    for it in range(cfg.steps):
        e = torch.randint(0, E, (cfg.batch,), generator=gen).to(dev)
        t = torch.randint(0, T1 - K, (cfg.batch,), generator=gen).to(dev)
        w = x_dev[e[:, None], t[:, None] + offsets[None, :]]
        loss = _window_loss(model, w, None if cond_dev is None else cond_dev[e], cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 50 == 0 or it == cfg.steps - 1:
            history.append(float(loss.detach()))
    model.eval()
    return history


@torch.no_grad()
def rollout_rel_l2(model, x: np.ndarray | torch.Tensor, cond, n: int | None = None, device: str = "cpu", batch: int = 64) -> np.ndarray:
    """Relative L2 error of the decoded dream against the episodes,
    e(t) for t = 1..n, shape (E, n) -- or (M, E, n) for an ensemble,
    one row block per member. Frame 0 of each episode is the start."""
    x = torch.as_tensor(x, dtype=torch.float32)
    cond = None if cond is None else torch.as_tensor(cond, dtype=torch.float32)
    n = x.shape[1] - 1 if n is None else int(n)
    dev = torch.device(device)
    model.to(dev).eval()
    ensemble = hasattr(model, "models")
    out = []
    for a in range(0, x.shape[0], batch):
        xb = x[a : a + batch].to(dev)
        cb = None if cond is None else cond[a : a + batch].to(dev)
        d = model.decode(model.dream(model.encode(xb[:, 0], cb), n, cb))  # ([M,] n, B, C, ...)
        truth = xb[:, 1 : n + 1].transpose(0, 1)  # (n, B, C, ...)
        sum_axes = tuple(range(-(truth.ndim - 2), 0))
        err = torch.sqrt(((d - truth) ** 2).sum(dim=sum_axes) / (truth**2).sum(dim=sum_axes))
        out.append(err.transpose(-1, -2).cpu().numpy())  # ([M,] B, n)
    return np.concatenate(out, axis=1 if ensemble else 0)
