"""Evaluate CL1 under the frozen protocol; use --dry-run to prove the pipeline.

The confirmatory invocation is once per reality and run seed. It loads
no test episodes until both arms have been calibrated and the selection
AUROCs computed. Re-splits are descriptive only, and never affect either
arm's frozen test threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta

from . import crc, monitors as M, protocol, records
from .data import load_or_generate
from .models import MODELS, Ensemble
from .models.fit import default_device
from .monitors_eval import dreams_and_scores
from .reality import REALITIES

RESPLIT_SEED = 2027
N_RESPLITS = 1000


def threshold_grid(crc_config: dict) -> np.ndarray:
    """The solver-only action plus the grid of protocol §7.1."""
    start, stop, step = crc_config["lambda_grid"]
    return np.r_[-np.inf, np.round(np.arange(start, stop + step / 2, step), 10)]


def risk_metrics(scores: np.ndarray, errors: np.ndarray, rule: crc.CRCResult,
                 eps: float, H: int) -> dict:
    """Protocol §7.2, with a two-sided exact Clopper–Pearson interval."""
    n = len(errors)
    taus = np.zeros(n, dtype=int) if rule.index == 0 else np.array([
        crc.stopping_time(s, rule.lam_hat, H) for s in scores
    ])
    k = sum(crc.episode_loss(e, t, eps) for e, t in zip(errors, taus, strict=True))
    lower = float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0
    upper = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    mean_tau = float(taus.mean())
    alpha = rule.alpha
    bound = float(alpha + 3 * np.sqrt(alpha * (1 - alpha) / n))
    return {
        "lambda_hat": rule.lam_hat if rule.index else None,
        "grid_index": rule.index,  # index 0 is solver-only; null encodes its -inf threshold
        "calibration_risk": rule.risk_hat,
        "risk_test": k / n,
        "test_losses": k,
        "risk_test_ci95": [lower, upper],
        "mean_tau": mean_tau,
        "median_tau": float(np.median(taus)),
        "solver_call_fraction": 1 - mean_tau / H,
        "risk_bound_alpha_plus_3se": bound,
        "supported": k / n <= bound,
    }


def resplit_risk(losses: np.ndarray, grid: np.ndarray, n_calibration: int,
                 alpha: float) -> dict:
    """Recalibrate on 1,000 random partitions of a fixed pooled loss matrix."""
    crc.assert_monotone(losses)
    # With monotone rows, an unchanged column sum means an identical column.
    # Keep the rightmost of each plateau: CRC takes the largest feasible threshold.
    counts = losses.sum(axis=0)
    keep = np.r_[True, counts[1:-1] != counts[2:], True]
    losses, grid = losses[:, keep], grid[keep]
    rng = np.random.default_rng(RESPLIT_SEED)
    risks = np.empty(N_RESPLITS)
    for i in range(N_RESPLITS):
        order = rng.permutation(len(losses))
        cal, test = order[:n_calibration], order[n_calibration:]
        j = crc.calibrate_from_losses(losses[cal], grid, alpha).index
        risks[i] = losses[test, j].mean()
    return {
        "rng_seed": RESPLIT_SEED,
        "n_resplits": N_RESPLITS,
        "mean_realised_risk": float(risks.mean()),
        "fraction_above_alpha": float((risks > alpha).mean()),
    }


def selection_aurocs(scores: dict, errors: np.ndarray, eps: float) -> dict:
    labels = {
        "auroc_exceedance": errors > eps,
        "auroc_prefix_exceedance": np.maximum.accumulate(errors, axis=1) > eps,
    }
    # AUROC is undefined when either class is absent; keep the run record valid JSON.
    return {name: {metric: M.auroc(score, label) if label.any() and not label.all() else None
                   for metric, label in labels.items()} for name, score in scores.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", type=Path, required=True, help="a WP2 fit run record")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="use selection in place of test")
    a = ap.parse_args(argv)
    src = json.loads(a.record.read_text())
    if src.get("protocol_sha256") != protocol.protocol_sha256():
        raise SystemExit("WP2 record protocol hash does not match the current protocol")
    if src.get("metrics", {}).get("one_step_bound_met_by_every_member") is not True:
        raise SystemExit("WP2 record did not meet the one-step bound for every member")

    artifact = src["artifacts"][0]
    checkpoint = records.repo_root() / artifact["path"]
    if records.sha256_file(checkpoint) != artifact["sha256"]:
        raise SystemExit("checkpoint hash does not match the record")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, const = ckpt["config"], protocol.constants()
    reality_name, model, seed = src["reality"], src["model"], src["seed"]
    reality = REALITIES[reality_name]()
    if cfg["reality"] != reality.config or reality.config != const["realities"][reality_name]:
        raise SystemExit("the reality config does not match the checkpoint and protocol")
    if ckpt["seed"] != seed:
        raise SystemExit("checkpoint seed does not match the record")
    if not a.dry_run and (model != "fno" or cfg["members"] != const["loop"]["ensemble_members"]
                          or seed not in const["loop"]["seeds"]):
        raise SystemExit("CL1 requires a four-member FNO ensemble and a protocol seed")
    torch.set_num_threads(a.threads)
    ranges = [reality.param_ranges[k] for k in sorted(reality.param_ranges)]
    ens = Ensemble(lambda: MODELS[model](reality.num_spatial_dims, reality.shape[0], ranges,
                                         **cfg["model"]["arch"]), members=cfg["members"], seed=seed)
    ens.load_state_dict(ckpt["state_dict"])
    ens.to(a.device).eval()

    H, eps = reality.config["horizon"], reality.config["epsilon"]
    wm, crc_cfg = const["world_models"], const["crc"]
    n_cal, alpha = crc_cfg["n_calibration"], crc_cfg["alpha"]
    grid = threshold_grid(crc_cfg)
    n_steps = const["monitors"]["standardise_on_first_steps"]
    names = [M.EnsembleSpread.name, M.SpectrumDrift.name]
    if reality_name == "ks":
        names.append(M.BudgetResidual.name)
    arms = {"primary": names[:1], "secondary": names}
    eval_cfg = {"source_run": src["run_id"], "checkpoint_sha256": artifact["sha256"],
                "crc": crc_cfg, "monitor_arms": arms, "train_scale_steps": n_steps,
                "resplit_seed": RESPLIT_SEED, "n_resplits": N_RESPLITS, "dry_run": a.dry_run}
    device = f"torch-{torch.__version__}:{a.device}"
    if a.device == "cpu":
        device += f" ({a.threads} threads)"
    rec = records.new_record("cl1-eval", reality_name, model, seed, eval_cfg, device)
    rec["source_run"] = src["run_id"]
    rec["dry_run"] = a.dry_run

    def dream(split, n, **kwargs):
        data = load_or_generate(reality_name, split, n, H, **kwargs)
        rec["solver_steps"] += int(data["solver_steps"])
        errors, scores = dreams_and_scores(ens, reality, data, H, None, a.device)
        if any(x.shape != (n, H) or not np.isfinite(x).all() for x in (errors, *scores.values())):
            raise ValueError(f"invalid dream scores or errors on {split}")
        return errors, scores

    _, train = dream("train", wm["train_episodes_round0"], round_=0)
    early = {name: train[name][:, :n_steps] for name in names}
    scales = {arm: M.Combiner(members).fit(early) for arm, members in arms.items()}
    e_cal, s_cal = dream("calibration", n_cal, round_=0)
    cal = {arm: scale.combine(s_cal) for arm, scale in scales.items()}
    rules = {arm: crc.calibrate_crc(scores, e_cal, grid, alpha, eps, H) for arm, scores in cal.items()}

    e_sel, s_sel = dream("selection", wm["selection_episodes"])
    aurocs = selection_aurocs({**s_sel, "combined_max": scales["secondary"].combine(s_sel)}, e_sel, eps)

    # The only test read, after every train/selection/calibration computation.
    if a.dry_run:
        split, e_test, s_test = "selection", e_sel, s_sel
    else:
        split = "test"
        e_test, s_test = dream(split, crc_cfg["n_test"])
    rec["metrics"] = {
        "split_for_risk": split,
        "split_for_calibration": "calibration round 0",
        "split_for_ranking": "selection",
        "n_test": len(e_test),
        "n_calibration": n_cal,
        "alpha": alpha,
        "epsilon": eps,
        "horizon": H,
        "train_score_mean_std": {n: [scales["secondary"].mu[n], scales["secondary"].sigma[n]] for n in names},
        "selection_auroc": aurocs,
        "monitors_not_computed": ["M2_stride_consistency: needs a model trained at twice the stride",
                                  "M5_latent_mahalanobis: no latent model in CL1"]
                                 + ([] if reality_name == "ks" else ["M3_budget_residual: KS only"]),
    }
    pooled_errors = np.vstack([e_cal, e_test])
    for arm, scale in scales.items():
        scores = scale.combine(s_test)
        losses = crc.loss_matrix(np.vstack([cal[arm], scores]), pooled_errors, grid, eps, H)
        rec["metrics"][arm] = {
            "monitors": arms[arm],
            **risk_metrics(scores, e_test, rules[arm], eps, H),
            "resplits": resplit_risk(losses, grid, n_cal, alpha),
        }
    path = records.write_record(records.finish(rec))
    if a.manifest is not None:
        records.append_manifest(rec, a.manifest)
    print(json.dumps({"record": str(path), "source_run": rec["source_run"], "dry_run": a.dry_run,
                      "protocol_sha256": rec["protocol_sha256"], **rec["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
