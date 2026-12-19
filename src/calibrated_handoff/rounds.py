"""Equal-budget KS grounded-experience rounds (frozen protocol §7.3)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import yaml
from scipy.stats import binomtest

from . import acquisition, crc, monitors as M, protocol, records
from .data import episode_seed, load_or_generate
from .models import MODELS, Ensemble
from .models.ensemble import member_seed
from .models.fit import default_device, first_crossing, one_step_rel_l2
from .models.train import TrainConfig, rollout_rel_l2, train
from .monitors_eval import dreams_and_scores, ks_m1_scale
from .reality import REALITIES, State


def _pairs(pool):
    """Use every adjacent pair once, without joining unrelated segments.

    The round-0 episodes and the acquired segments have different lengths;
    length-two windows keep each pair equally likely under train's sampler.
    """
    xs, cs = [], []
    for block in pool:
        x = block["x"]
        xs.append(np.stack((x[:, :-1], x[:, 1:]), axis=2).reshape(-1, 2, *x.shape[2:]))
        cs.append(np.repeat(block["cond"], x.shape[1] - 1, axis=0))
    return np.concatenate(xs), np.concatenate(cs)


def _pool_hash(pool):
    h = hashlib.sha256()
    for block in pool:
        for k in ("seeds", "x", "cond"):
            a = np.ascontiguousarray(block[k])
            h.update(f"{a.dtype}:{a.shape}:".encode())
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _ensemble(reality, config, seed):
    model = config["model"]
    ranges = [reality.param_ranges[k] for k in sorted(reality.param_ranges)]
    return Ensemble(lambda: MODELS["fno"](reality.num_spatial_dims, reality.shape[0], ranges, **model["arch"]),
                    members=config["members"], seed=seed)


def _save_checkpoint(path, ens, config, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers of the shared round-0 cache must never see a partial archive.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save({"state_dict": ens.cpu().state_dict(), "config": config, "seed": seed}, f)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@torch.no_grad()
def _fields(ens, starts, cond, horizon, device):
    return ens.dream_fields(torch.from_numpy(starts).to(device), horizon,
                            torch.from_numpy(cond).to(device)).cpu().numpy()


def acquire(reality, ens, pairs, cond, scale, calibration, strategy, round_, cfg, rng, device):
    """Run only the solver steps needed to reset candidates and label selected segments."""
    count, frames = cfg["segments_per_round"], cfg["segment_frames"]
    stride, horizon = reality.config["frame_stride"], reality.config["horizon"]
    names = sorted(reality.param_ranges)
    seeds = [episode_seed("train", i, round_) for i in range(cfg["candidate_pool"])]
    before = reality.steps_spent
    states = [reality.reset(reality.sample_params(np.random.default_rng(s)), s) for s in seeds]
    burn_in = reality.steps_spent - before
    candidate_cond = np.asarray([[s.params[k] for k in names] for s in states], dtype=np.float32)

    def dream(n, steps):
        # Batch to bound the intermediate FNO memory on the device.
        return np.concatenate([
            _fields(ens, np.stack([np.asarray(s.u) for s in states[a:min(a + 32, n)]]),
                    candidate_cond[a:min(a + 32, n)], steps, device)
            for a in range(0, n, 32)
        ], axis=2)

    fields = None
    if strategy == "grounded":
        if calibration.index == 0:
            ids, tau = acquisition.random(count)
        else:
            fields = dream(count, horizon)
            dreams = [M.Dream(fields[:, :, i], np.asarray(s.u), s.params.as_dict(),
                              stride * reality.dt, reality.domain_extent) for i, s in enumerate(states[:count])]
            ids, tau = acquisition.grounded(dreams, scale, calibration)
    elif strategy == "uniform_time":
        ids, tau = acquisition.uniform_time(count, frames, rng)
        if tau.max() > 0:
            fields = dream(count, int(tau.max()))
    elif strategy == "random":
        ids, tau = acquisition.random(count)
    elif strategy == "al_ensemble_variance":
        ids, tau = acquisition.al_ensemble_variance(dream(len(states), horizon), count)
    elif strategy == "difficulty_biased":
        errors = rollout_rel_l2(ens, pairs, cond, n=1, device=device).mean(axis=0)[:, 0]
        k = names.index("hyperviscosity")
        ids, tau = acquisition.difficulty_biased(candidate_cond[:, k], cond[:, k], errors,
                                                  reality.param_ranges["hyperviscosity"], count, rng)
    else:
        raise ValueError(f"unknown strategy: {strategy}")

    before = reality.steps_spent
    segments = []
    for i, t in zip(ids, tau):
        start = states[i]
        if t:
            start = State(fields[:, t - 1, i].mean(axis=0), int(t) * stride, start.params)
        if strategy in ("grounded", "uniform_time"):
            start = reality.restart(start)
        _, next_frames = reality.trajectory(start, frames, stride)
        segments.append(np.concatenate([np.asarray(start.u)[None], np.asarray(next_frames)]))
    steps = reality.steps_spent - before
    if steps != count * frames * stride:
        raise RuntimeError(f"round {round_}: charged {steps} solver steps, expected {count * frames * stride}")
    return {"x": np.stack(segments), "cond": candidate_cond[ids], "seeds": np.asarray(seeds)[ids],
            "param_names": np.asarray(names)}, steps, burn_in, tau.tolist()


def _metrics(ens, reality, pool, cal, evaluate, selection, config, device):
    H, eps = reality.config["horizon"], reality.config["epsilon"]
    alpha = config["crc"]["alpha"]
    start, stop, step = config["crc"]["lambda_grid"]
    grid = np.r_[-np.inf, np.round(np.arange(start, stop + step / 2, step), 10)]
    early = config["monitors"]["standardise_on_first_steps"]
    m1 = M.EnsembleSpread.name
    train_scores = [dreams_and_scores(ens, reality, b, early, None, device)[1][m1] for b in pool]
    scale = ks_m1_scale({m1: np.concatenate(train_scores)})
    cal_err, cal_scores = dreams_and_scores(ens, reality, cal, H, None, device)
    calibration = crc.calibrate_crc(scale.combine(cal_scores), cal_err, grid, alpha, eps, H)
    test_err, test_scores = dreams_and_scores(ens, reality, evaluate, H, None, device)
    tau = np.zeros(len(test_err), dtype=int) if calibration.index == 0 else np.asarray([
        crc.stopping_time(s, calibration.lam_hat, H) for s in scale.combine(test_scores)
    ])
    losses = sum(crc.episode_loss(e, t, eps) for e, t in zip(test_err, tau))
    n = len(tau)
    risk = losses / n
    risk_bound = alpha + 3 * np.sqrt(alpha * (1 - alpha) / n)
    ci = binomtest(losses, n).proportion_ci(method="exact")
    test_one = one_step_rel_l2(ens, evaluate["x"], evaluate["cond"], device).mean(axis=1)
    sel_one = test_one if selection is evaluate else one_step_rel_l2(ens, selection["x"], selection["cond"], device).mean(axis=1)
    bound = config["one_step_bound"]
    return scale, calibration, {
        "tau": tau.tolist(),
        "mean_tau": float(tau.mean()),
        "median_tau": float(np.median(tau)),
        "risk_test": risk,
        "risk_test_ci95": [ci.low, ci.high],
        "risk_test_bound": float(risk_bound),
        "cl1_supported": bool(risk <= risk_bound),
        "solver_call_fraction": float(1 - tau.mean() / H),
        "test_one_step_rel_l2_mean": float(test_one.mean()),
        "median_first_crossing": float(np.median(first_crossing(test_err, eps))),
        "selection_one_step_rel_l2_by_member": sel_one.tolist(),
        "one_step_bound_met": bool((sel_one <= bound).all()),
        "lambda_hat": calibration.lam_hat if calibration.index else None,
        "lambda_grid_index": calibration.index,
        "calibration_risk": calibration.risk_hat,
        "m1_scale": [scale.mu[m1], scale.sigma[m1]],
    }


def run(strategy, seed, device="cpu", threads=3, manifest=None, tiny=False, tiny_alpha=None):
    """Run a protocol seed, or an explicitly marked selection-only smoke run."""
    torch.set_num_threads(threads)
    const = protocol.constants()
    cfg = dict(const["rounds"])
    reality_name, model = cfg["reality"], cfg["model"]
    if strategy not in cfg["strategies"] or seed not in const["loop"]["seeds"]:
        raise ValueError("strategy and seed must be in the protocol")
    if tiny_alpha is not None and (not tiny or not 0 < tiny_alpha < 1):
        raise ValueError("tiny_alpha requires --tiny and must lie in (0, 1)")
    reality = REALITIES[reality_name]()
    model_cfg = yaml.safe_load((protocol.package_root() / "configs" / "models" / f"{model}.yaml").read_text())[reality_name]
    n_rounds, crc_cfg = const["loop"]["rounds"], dict(const["crc"])
    if tiny:
        n_rounds = 2
        cfg.update(candidate_pool=8, segments_per_round=4, segment_frames=8)
        model_cfg["train"]["steps"] = 50
        crc_cfg.update(n_calibration=8, n_test=8)
        if tiny_alpha is not None:
            crc_cfg["alpha"] = tiny_alpha
    split = "selection" if tiny else "test"
    n_selection = crc_cfg["n_test"] if tiny else const["world_models"]["selection_episodes"]
    H, stride = reality.config["horizon"], reality.config["frame_stride"]
    runtime = f"torch-{torch.__version__}:{device} ({threads} threads)"
    config = {"model": model_cfg, "members": const["loop"]["ensemble_members"], "reality": reality.config,
              "rounds": cfg, "n_rounds": n_rounds, "crc": crc_cfg, "monitors": const["monitors"],
              "one_step_bound": const["world_models"]["one_step_bound"][reality_name], "n_selection": n_selection,
              "tiny": tiny, "tiny_alpha": tiny_alpha, "evaluation_split": split, "runtime": runtime}
    rec = records.new_record(f"rounds-{strategy}", reality_name, model, seed, config, runtime)
    rec["metrics"] = {"rounds": [], "evaluation_split": split, "tiny": tiny, "tiny_alpha": tiny_alpha,
                      "test_seeds": [], "one_step_bound": config["one_step_bound"], "horizon": H}
    root = records.repo_root()
    out = root / "out" / "icwm2027"
    rng = np.random.default_rng(seed)
    try:
        tr = load_or_generate(reality_name, "train", cfg["round0_train_episodes"], H, round_=0)
        pool = [tr]
        burn_in = len(tr["seeds"]) * reality.burn_in_steps
        steps = int(tr["solver_steps"]) - burn_in
        if steps != len(tr["seeds"]) * H * stride:
            raise RuntimeError("round-0 data cache has an unexpected solver-step count")
        selection = load_or_generate(reality_name, "selection", n_selection, H)
        evaluate = selection if tiny else load_or_generate(reality_name, "test", crc_cfg["n_test"], H)
        rec["metrics"]["test_seeds"] = evaluate["seeds"].tolist()
        handoff_tau = [0] * len(tr["seeds"])
        for r in range(n_rounds):
            rec["solver_steps"] += steps  # training-data solver steps only; exclude all burn-in and evaluation
            pool_hash = _pool_hash(pool)
            if r == 0:
                path = out / "rounds-cache" / f"{seed}-{pool_hash}-{rec['config_sha256']}.pt"
            else:
                path = out / rec["exp_id"] / f"{rec['run_id']}-r{r}.pt"
            pairs, cond = _pairs(pool)
            ens = _ensemble(reality, config, seed)
            if r == 0 and path.is_file():
                ckpt = torch.load(path, weights_only=True, map_location="cpu")
                ens.load_state_dict(ckpt["state_dict"])
            else:
                for m, member in enumerate(ens.models):
                    train(member, pairs, cond, TrainConfig(seed=member_seed(seed, m), device=device, **model_cfg["train"]))
                _save_checkpoint(path, ens, config, seed)
            ens.to(device).eval()
            rec["artifacts"].append({"round": r, "path": str(path.relative_to(root)), "sha256": records.sha256_file(path)})
            cal = load_or_generate(reality_name, "calibration", crc_cfg["n_calibration"], H, round_=r)
            scale, calibration, metrics = _metrics(ens, reality, pool, cal, evaluate, selection, config, device)
            rec["metrics"]["rounds"].append({"round": r, "solver_steps": steps, "burn_in_steps": burn_in,
                                             "pool_sha256": pool_hash, "pool_pairs": len(pairs),
                                             "added_train_seeds": pool[-1]["seeds"].tolist(), "handoff_tau": handoff_tau,
                                             "calibration_seeds": cal["seeds"].tolist(), **metrics})
            if r + 1 < n_rounds:
                added, steps, burn_in, handoff_tau = acquire(reality, ens, pairs, cond, scale, calibration,
                                                            strategy, r + 1, cfg, rng, device)
                pool.append(added)
    except Exception:
        records.write_record(records.finish(rec, "failed"))
        if manifest is not None:
            records.append_manifest(rec, manifest)
        raise
    path = records.write_record(records.finish(rec))
    if manifest is not None:
        records.append_manifest(rec, manifest)
    return rec, path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategy", choices=protocol.constants()["rounds"]["strategies"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--tiny", action="store_true", help="selection-only development run, not claim evidence")
    ap.add_argument("--tiny-alpha", type=float, help="override alpha for a --tiny smoke test only")
    a = ap.parse_args(argv)
    if a.tiny_alpha is not None and (not a.tiny or not 0 < a.tiny_alpha < 1):
        ap.error("--tiny-alpha requires --tiny and must lie in (0, 1)")
    rec, path = run(**vars(a))
    show = {"record": str(path), "solver_steps": rec["solver_steps"],
            "evaluation_split": rec["metrics"]["evaluation_split"], "tiny_alpha": a.tiny_alpha,
            "rounds": [{k: v for k, v in r.items() if not isinstance(v, list)} for r in rec["metrics"]["rounds"]]}
    print(json.dumps(show, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
