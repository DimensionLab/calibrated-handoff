"""Train one ensemble on the round-0 pool and evaluate it on the
selection split (WP2 acceptance run).

    python -m calibrated_handoff.models.fit --reality ks --model fno --seed 0

Reads the selection split only; the test split is never touched here.
Writes a run record and the checkpoint under out/icwm2027/ (git-ignored)
and prints the numbers the acceptance test asks for: the one-step error
on held-out episodes against the bound the protocol fixed beforehand,
and the flops per dreamed step.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import yaml

from .. import protocol, records
from ..data import load_or_generate
from ..reality import REALITIES
from . import MODELS, Ensemble
from .ensemble import member_seed
from .flops import flops_report
from .frozen_fourier import pretrain_codec
from .train import TrainConfig, rollout_rel_l2, train


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def one_step_rel_l2(model, x: np.ndarray, cond: np.ndarray, device: str = "cpu") -> np.ndarray:
    """One-step error over every consecutive pair of every episode:
    (M, E * T) for an ensemble."""
    E, T1 = x.shape[:2]
    pairs = np.stack([x[:, :-1], x[:, 1:]], axis=2).reshape(E * (T1 - 1), 2, *x.shape[2:])
    return rollout_rel_l2(model, pairs, np.repeat(cond, T1 - 1, axis=0), n=1, device=device, batch=1024)[..., 0]


def first_crossing(err: np.ndarray, eps: float) -> np.ndarray:
    """First dreamed step (1-based) with e > eps; H + 1 if never."""
    over = err > eps
    return np.where(over.any(axis=-1), over.argmax(axis=-1) + 1, err.shape[-1] + 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reality", choices=sorted(REALITIES), required=True)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default=default_device(), help="torch device; default mps if available, else cpu")
    ap.add_argument("--unit-gain-control", action="store_true", help="run only member 0 with a fixed Fourier projection")
    a = ap.parse_args(argv)
    frozen = a.model == "frozen-fourier"
    if a.unit_gain_control and not frozen:
        ap.error("--unit-gain-control requires --model frozen-fourier")
    if frozen and a.reality != "ks":
        ap.error("frozen-fourier has a configuration for KS only")
    torch.set_num_threads(a.threads)

    const = protocol.constants()
    wm = const["world_models"]
    bound = wm["one_step_bound"][a.reality]
    if bound is None:
        raise SystemExit(f"the protocol has no one-step bound for {a.reality}; write it there before evaluating a model")
    if a.seed not in const["loop"]["seeds"]:
        raise SystemExit(f"seed {a.seed} is not a protocol seed {const['loop']['seeds']}")
    cfg = yaml.safe_load((protocol.package_root() / "configs" / "models" / f"{a.model}.yaml").read_text())[a.reality]
    reality = REALITIES[a.reality]()
    H, eps = int(reality.config["horizon"]), float(reality.config["epsilon"])
    members = 1 if a.unit_gain_control else int(const["loop"]["ensemble_members"])
    device = f"torch-{torch.__version__}:{a.device}" + (f" ({a.threads} threads)" if a.device == "cpu" else "")
    full_cfg = {"model": cfg, "reality": reality.config, "world_models": wm, "members": members}
    exp_id = f"wp2-{a.model}"
    if frozen:
        full_cfg["codec"] = "unit-gain-control" if a.unit_gain_control else "synthetic-pretrained"
        if a.unit_gain_control:
            exp_id += "-unit-gain"
    rec = records.new_record(exp_id, a.reality, a.model, a.seed, full_cfg, device)

    tr = load_or_generate(a.reality, "train", wm["train_episodes_round0"], H, round_=0)
    sel = load_or_generate(a.reality, "selection", wm["selection_episodes"], H)
    rec["solver_steps"] = int(tr["solver_steps"]) + int(sel["solver_steps"])
    names = sorted(reality.param_ranges)
    ranges = [reality.param_ranges[k] for k in names]
    ndim, channels = reality.num_spatial_dims, reality.shape[0]

    ens = Ensemble(lambda: MODELS[a.model](ndim, channels, ranges, **cfg["arch"]), members=members, seed=a.seed)
    t0 = time.perf_counter()
    train_x = tr["x"]
    if frozen:
        codec = ens.models[0].codec.to(a.device)
        if a.unit_gain_control:
            codec.gain.fill_(1.0)
        else:
            pretrain_codec(codec, **cfg["pretrain"])
        with torch.no_grad():
            codec_state = codec.cpu().state_dict()
            for model in ens.models[1:]:
                model.codec.load_state_dict(codec_state)
            train_x = codec.encode(torch.from_numpy(tr["x"]))
            selection_fields = torch.from_numpy(sel["x"])
            recon = codec.decode(codec.encode(selection_fields))
            codec_error = (recon - selection_fields).norm(dim=-1) / selection_fields.norm(dim=-1)
        rec["metrics"]["codec_reconstruction_rel_l2_mean"] = float(codec_error.mean())
    final_losses = []
    for m, model in enumerate(ens.models):
        dynamics = model.dynamics if frozen else model
        hist = train(dynamics, train_x, tr["cond"], TrainConfig(seed=member_seed(a.seed, m), device=a.device, **cfg["train"]))
        final_losses.append(hist[-1])
    train_seconds = time.perf_counter() - t0

    one = one_step_rel_l2(ens, sel["x"], sel["cond"], a.device)  # (M, pairs)
    roll = rollout_rel_l2(ens, sel["x"], sel["cond"], n=H, device=a.device)  # (M, E, H)
    ens.to("cpu")
    cross = first_crossing(roll, eps)  # (M, E)
    per_member = one.mean(axis=1)
    metrics = {
        **rec["metrics"],
        "split": "selection",
        "one_step_rel_l2_mean_by_member": per_member.tolist(),
        "one_step_rel_l2_mean": float(per_member.mean()),
        "one_step_rel_l2_q90": float(np.quantile(one, 0.9)),
        "one_step_bound": bound,
        "one_step_bound_met_by_every_member": bool((per_member <= bound).all()),
        "rollout_first_crossing_frame_by_member": {
            "q10": np.quantile(cross, 0.1, axis=1).tolist(),
            "median": np.median(cross, axis=1).tolist(),
            "q90": np.quantile(cross, 0.9, axis=1).tolist(),
        },
        "rollout_never_crossed_fraction": float((cross > H).mean()),
        "rollout_rel_l2_median_by_frame": np.median(roll, axis=(0, 1)).tolist(),
        "final_train_loss_by_member": final_losses,
        "train_seconds_wall": train_seconds,
        "train_episodes": int(tr["x"].shape[0]),
        "selection_episodes": int(sel["x"].shape[0]),
        "flops": flops_report(ens.models[0], reality.shape[1:]),
    }
    rec["metrics"] = metrics
    if a.unit_gain_control:
        metrics["one_step_bound_met_by_every_member"] = None
    out_dir = records.repo_root() / "out" / "icwm2027" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{rec['run_id']}.pt"
    torch.save({"state_dict": ens.state_dict(), "config": full_cfg, "seed": a.seed}, ckpt)
    rec["artifacts"].append({"path": str(ckpt.relative_to(records.repo_root())), "sha256": records.sha256_file(ckpt)})
    path = records.write_record(records.finish(rec))
    show = {k: metrics[k] for k in ("one_step_rel_l2_mean_by_member", "one_step_rel_l2_mean", "one_step_rel_l2_q90", "one_step_bound", "one_step_bound_met_by_every_member", "rollout_first_crossing_frame_by_member", "rollout_never_crossed_fraction", "train_seconds_wall", "flops")}
    print(json.dumps({"record": str(path), "commit": rec["commit"], "protocol_sha256": rec["protocol_sha256"], "config_sha256": rec["config_sha256"], **show}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
