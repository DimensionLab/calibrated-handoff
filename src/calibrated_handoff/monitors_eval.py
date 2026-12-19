"""Monitor ranking on the selection split, and a development check of
the calibrated stop rule (WP3 acceptance; WP4 on real scores).

    python -m calibrated_handoff.monitors_eval --record out/icwm2027/wp2-fno/<run>.json

For the ensemble of a WP2 run record:

1. dreams H steps from frame 0 of every training, calibration and
   selection episode; the dream that would be handed over is the
   ensemble mean, and e(t) is its relative L2 error against the solver;
2. fits the standardisation of every monitor on the training-split
   dreams only;
3. reports, on the selection split, the AUROC of each monitor and of
   the combination against the true exceedance 1[e(t) > eps] (pooled
   over episodes and steps), and against the prefix exceedance
   1[max_{t' <= t} e(t') > eps], which is the event the loss counts;
4. calibrates lambda_hat by CRC on the fresh calibration episodes of
   round 0 and reports the realised risk and stopping time on the
   selection split.

Step 4 is a development check, not claim CL1: CL1 is read on the test
split, once, under a frozen protocol. The test split is not touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import crc, monitors as M, protocol, records
from .data import load_or_generate
from .models import MODELS, Ensemble
from .reality import REALITIES

# Threshold grid in standardised score units, fixed before any
# calibration data is seen: the solver-only action, then -3 to 30 in
# steps of 0.1. A proposal until the protocol is frozen.
GRID = np.concatenate([[-np.inf], np.round(np.arange(-3.0, 30.0001, 0.1), 10)])


# Early-scaled M1 development candidate for KS FNO. Preserve GRID for the published comparators.
KS_M1_STEPS = 8
KS_M1_GRID = np.r_[-np.inf, np.arange(-300, 3001) / 100]
KS_M1_NAME = "M1_early_fine"


def ks_m1_scale(train_scores):
    name = M.EnsembleSpread.name
    return M.Combiner([name]).fit({name: train_scores[name][:, :KS_M1_STEPS]})


def dreams_and_scores(ens, reality, data: dict, H: int, mah: M.LatentMahalanobis | None, device: str = "cpu"):
    """Per episode: error of the ensemble mean (E, H) and raw monitor
    scores {name: (E, H)}."""
    x, cond = torch.as_tensor(data["x"]), torch.as_tensor(data["cond"])
    names = [str(n) for n in data["param_names"]]
    dt = float(reality.config["frame_stride"]) * reality.dt
    mons = [M.EnsembleSpread(), M.SpectrumDrift()]
    if reality.name == "ks":
        mons.append(M.BudgetResidual())
    err, scores = [], {m.name: [] for m in mons}
    if mah is not None:
        scores[mah.name] = []
    with torch.no_grad():
        for a in range(0, x.shape[0], 32):
            xb, cb = x[a : a + 32], cond[a : a + 32]
            z = ens.dream(ens.encode(xb[:, 0].to(device), cb.to(device)), H, cb.to(device))  # (M, H, B, ...)
            f = ens.decode(z).cpu().numpy()  # (M, H, B, C, *spatial)
            zn = z.cpu().numpy()
            for b in range(xb.shape[0]):
                d = M.Dream(
                    fields=f[:, :, b],
                    start=xb[b, 0].numpy(),
                    params={n: float(cb[b, i]) for i, n in enumerate(names)},
                    dt=dt,
                    domain_extent=reality.domain_extent,
                    latents=zn[:, :, b],
                )
                truth = xb[b, 1 : H + 1].numpy().astype(np.float64)
                diff = (d.mean - truth).reshape(H, -1)
                err.append(np.linalg.norm(diff, axis=1) / np.linalg.norm(truth.reshape(H, -1), axis=1))
                for m in mons:
                    scores[m.name].append(m.score(d))
                if mah is not None:
                    scores[mah.name].append(mah.score(d))
    return np.stack(err), {k: np.stack(v) for k, v in scores.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", required=True, help="a WP2 run record (models.fit)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    src = json.loads(Path(a.record).read_text())
    ckpt = torch.load(records.repo_root() / src["artifacts"][0]["path"], weights_only=False)
    if records.sha256_file(records.repo_root() / src["artifacts"][0]["path"]) != src["artifacts"][0]["sha256"]:
        raise SystemExit("checkpoint hash does not match the record")
    cfg, const = ckpt["config"], protocol.constants()
    reality = REALITIES[src["reality"]]()
    if cfg["reality"] != reality.config:
        raise SystemExit("the reality config changed since the model was trained")
    H, eps, alpha = int(reality.config["horizon"]), float(reality.config["epsilon"]), float(const["crc"]["alpha"])
    names = sorted(reality.param_ranges)
    ens = Ensemble(lambda: MODELS[src["model"]](reality.num_spatial_dims, reality.shape[0], [reality.param_ranges[k] for k in names], **cfg["model"]["arch"]), members=cfg["members"], seed=ckpt["seed"])
    ens.load_state_dict(ckpt["state_dict"])
    ens.to(a.device).eval()

    wm = const["world_models"]
    tr = load_or_generate(src["reality"], "train", wm["train_episodes_round0"], H, round_=0)
    sel = load_or_generate(src["reality"], "selection", wm["selection_episodes"], H)
    cal = load_or_generate(src["reality"], "calibration", const["crc"]["n_calibration"], H, round_=0)

    mah = None
    if src["model"] == "latent":  # M5: Gaussian on encodings of true training states
        with torch.no_grad():
            xt = torch.as_tensor(tr["x"])
            flat = xt.reshape(-1, *xt.shape[2:])[:: max(1, xt.shape[0] * xt.shape[1] // 8192)]
            z = ens.encode(flat.to(a.device), None).cpu().numpy()  # (M, n, C, *spatial)
        mah = M.LatentMahalanobis().fit(M.LatentMahalanobis.features(z))

    early_m1 = reality.name == "ks" and src["model"] == "fno"
    extra_config = {"ks_m1": {"train_steps": KS_M1_STEPS, "grid": [-3, 30, 0.01]}} if early_m1 else {}
    rec = records.new_record("wp3-monitors", src["reality"], src["model"], src["seed"], {"source_run": src["run_id"], "grid": [float(GRID[1]), float(GRID[-1]), len(GRID)], "config": cfg, **extra_config}, f"torch-{torch.__version__}:{a.device}")
    rec["solver_steps"] = int(cal["solver_steps"])
    e_tr, s_tr = dreams_and_scores(ens, reality, tr, H, mah, a.device)
    e_sel, s_sel = dreams_and_scores(ens, reality, sel, H, mah, a.device)
    e_cal, s_cal = dreams_and_scores(ens, reality, cal, H, mah, a.device)

    mon_names = list(s_tr)
    comb = M.Combiner(mon_names).fit(s_tr)
    single = {n: M.Combiner([n]).fit(s_tr) for n in mon_names}
    label = e_sel > eps
    prefix = np.maximum.accumulate(e_sel, axis=1) > eps

    def variants(scores):
        out = {n: single[n].combine(scores) for n in mon_names}
        out["combined_max"] = comb.combine(scores)
        return out

    v_sel, v_cal = variants(s_sel), variants(s_cal)
    if early_m1:
        scale = ks_m1_scale(s_tr)
        v_sel[KS_M1_NAME] = scale.combine(s_sel)
        v_cal[KS_M1_NAME] = scale.combine(s_cal)
    n_sel = e_sel.shape[0]
    margin = 3 * np.sqrt(alpha * (1 - alpha) / n_sel)
    table = {}
    for name in v_sel:
        grid = KS_M1_GRID if name == KS_M1_NAME else GRID
        r = crc.calibrate_crc(v_cal[name], e_cal, grid, alpha, eps, H)

        taus = np.zeros(n_sel) if r.index == 0 else np.array([crc.stopping_time(s, r.lam_hat, H) for s in v_sel[name]])
        L = np.array([crc.episode_loss(e, int(t), eps) for e, t in zip(e_sel, taus)])
        table[name] = {
            "auroc_exceedance": M.auroc(v_sel[name], label),
            "auroc_prefix_exceedance": M.auroc(v_sel[name], prefix),
            "lambda_hat": r.lam_hat,
            "grid_index": r.index,
            "calibration_risk": r.risk_hat,
            "selection_risk": float(L.mean()),
            "selection_losses": int(L.sum()),
            "selection_mean_tau": float(taus.mean()),
            "selection_median_tau": float(np.median(taus)),
        }
    first = np.where(prefix.any(axis=1), prefix.argmax(axis=1) + 1, H + 1)
    rec["metrics"] = {
        "split_for_ranking_and_risk": "selection",
        "split_for_calibration": "calibration round 0",
        "epsilon": eps,
        "alpha": alpha,
        "horizon": H,
        "n_selection": int(n_sel),
        "n_calibration": int(e_cal.shape[0]),
        "risk_bound_alpha_plus_3se": float(alpha + margin),
        "exceedance_base_rate_selection": float(label.mean()),
        "oracle_first_exceedance_frame_selection": {"q10": float(np.quantile(first, 0.1)), "median": float(np.median(first)), "q90": float(np.quantile(first, 0.9)), "never": int((first > H).sum())},
        "train_score_mean_std": {n: [comb.mu[n], comb.sigma[n]] for n in mon_names},
        "monitors": table,
        "not_computed": ["M2_stride_consistency: needs a model trained at twice the stride"] + ([] if mah is not None else ["M5_latent_mahalanobis: field-space model, no latent"]) + ([] if reality.name == "ks" else ["M3_budget_residual: implemented for KS only"]),
    }
    if early_m1:
        rec["metrics"]["ks_m1_early_scale"] = [scale.mu[M.EnsembleSpread.name], scale.sigma[M.EnsembleSpread.name]]
    path = records.write_record(records.finish(rec))
    print(json.dumps({"record": str(path), "commit": rec["commit"], "protocol_sha256": rec["protocol_sha256"], **rec["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
