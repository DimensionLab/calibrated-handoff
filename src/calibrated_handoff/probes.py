"""CL9: readout and intervention on frozen-Fourier KS representations.

The training/selection lock is written before reading probe-namespace data.
Readout and steerability are independent verdicts (protocol §7.5).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from . import protocol, records
from .data import episode_seed, load_or_generate
from .models import Ensemble, FrozenFourierModel
from .reality import ExponaxKS, State

TARGETS = ("energy", "gradient", "peak")
DOSES = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
ZERO = 2
ALPHAS = (1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0)
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED, SHUFFLE_SEED, DIRECTION_SEED = 900, 901, 902
N_PROBE = 64
SLOPE_EPS = 1e-8
ENERGY_QUANTILES = (0.005, 0.995)
LEAKAGE_Q, LEAKAGE_MARGIN = 0.95, 0.1
AMPLITUDE_GAIN = 0.1
THREADS = 3


def log_energy(u: np.ndarray) -> np.ndarray:
    energy = np.square(u, dtype=np.float64).mean(axis=-1) / 2
    return np.log(np.maximum(energy, np.finfo(np.float64).tiny))


def observables(u: np.ndarray, extent: float) -> np.ndarray:
    """Natural logs of energy, mean squared spectral derivative, and peak amplitude.

    ``u`` is (..., grid). Nonzero conjugate pairs carry 2|û| (unit sine
    has amplitude one); the unpaired Nyquist carries |û|.
    """
    u = np.asarray(u, dtype=np.float64)
    n = u.shape[-1]
    uh = np.fft.rfft(u, norm="forward")
    k = (2 * np.pi) * np.fft.rfftfreq(n, d=extent / n)
    ux = np.fft.irfft(1j * k * uh, n=n, norm="forward")
    amplitude = 2 * np.abs(uh[..., 1:])
    if n % 2 == 0:
        amplitude[..., -1] *= 0.5
    rest = np.stack([(ux**2).mean(axis=-1), amplitude.max(axis=-1)], axis=-1)
    return np.concatenate([log_energy(u)[..., None], np.log(np.maximum(rest, np.finfo(np.float64).tiny))], axis=-1)


def shuffled_targets(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return y[rng.permutation(len(y))]


def r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return 1 - ((y - pred)**2).sum(axis=(0, 1)) / ((y - y.mean(axis=(0, 1)))**2).sum(axis=(0, 1))


@dataclass(frozen=True)
class Ridge:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    alpha: np.ndarray
    selection_r2: np.ndarray

    def predict(self, z: np.ndarray) -> np.ndarray:
        return ((z - self.mean) / self.scale) @ self.coef + self.intercept


def fit_ridge(z: np.ndarray, y: np.ndarray, sel_z: np.ndarray, sel_y: np.ndarray) -> Ridge:
    """Fit each ridge on train (mean squared error + alpha * squared norm).

    Select each penalty by pooled frame R² on selection, smallest on ties.
    No refit on selection. Axes: episode, frame, feature/observable.
    """
    x, y_flat = z.reshape(-1, z.shape[-1]), y.reshape(-1, y.shape[-1])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    x = (x - mean) / scale
    intercept = y_flat.mean(axis=0)
    gram, rhs = x.T @ x / len(x), x.T @ (y_flat - intercept) / len(x)
    sel_x = (sel_z - mean) / scale
    coefficients, scores = [], []
    for penalty in ALPHAS:
        coef = np.linalg.solve(gram + penalty * np.eye(x.shape[-1]), rhs)
        coefficients.append(coef)
        scores.append(r2(sel_y, sel_x @ coef + intercept))
    selected, target = np.argmax(scores, axis=0), np.arange(y.shape[-1])
    return Ridge(mean, scale, np.asarray(coefficients)[selected, :, target].T, intercept,
                 np.asarray(ALPHAS)[selected], np.asarray(scores)[selected, target])


def readout(y: np.ndarray, pred: np.ndarray, control: np.ndarray) -> list[dict]:
    """Paired percentile bootstrap of pooled-frame R² improvement, by episode."""
    score, shuffled = r2(y, pred), r2(y, control)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(y), size=(BOOTSTRAPS, len(y)))
    # Center for numerical stability; each draw has its own pooled frame mean.
    centered = y - y.mean(axis=(0, 1))
    ss = (centered**2).sum(axis=1)[draws].sum(axis=1) - centered.sum(axis=1)[draws].sum(axis=1)**2 / np.prod(y.shape[:2])
    sse_gain = ((y - control)**2 - (y - pred)**2).sum(axis=1)
    lo, hi = np.quantile(sse_gain[draws].sum(axis=1) / ss, [0.025, 0.975], axis=0)
    return [dict(r2=float(a), r2_shuffled=float(b), r2_improvement=float(a-b), ci95=[float(l), float(h)],
                 decodable=bool(a >= 0.5 and a-b >= 0.1 and l > 0))
            for a, b, l, h in zip(score, shuffled, lo, hi, strict=True)]


def edits(z: np.ndarray, ridge: Ridge) -> tuple[np.ndarray, np.ndarray]:
    # Undo the feature scaler before taking a direction in raw codec units.
    coef = (ridge.coef / ridge.scale[:, None]).T
    norm = np.linalg.norm(coef, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("a ridge direction has zero norm")
    unit = coef / norm
    dose_scale = (z @ unit.T).std(axis=(0, 1))[:, None]
    random = np.random.default_rng(DIRECTION_SEED).normal(size=coef.shape)
    return unit * dose_scale, random * (dose_scale / np.linalg.norm(random, axis=1, keepdims=True))


def load_member(path: Path, reality: ExponaxKS, unit_gain: bool) -> tuple[FrozenFourierModel, dict]:
    src = json.loads(path.read_text())
    exp_id = "wp2-frozen-fourier" + ("-unit-gain" if unit_gain else "")
    expected = dict(exp_id=exp_id, status="ok", seed=0, reality="ks", model="frozen-fourier",
                    protocol_sha256=protocol.protocol_sha256())
    if any(src.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path}: expected a successful seed-0 {exp_id} record for the current protocol")
    if not unit_gain and src["metrics"]["one_step_bound_met_by_every_member"] is not True:
        raise ValueError(f"{path}: ensemble failed the one-step selection bound")
    artifact, = src["artifacts"]
    checkpoint = records.repo_root() / artifact["path"]
    if records.sha256_file(checkpoint) != artifact["sha256"]:
        raise ValueError(f"{checkpoint}: SHA256 does not match fit record")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    members = 1 if unit_gain else protocol.constants()["loop"]["ensemble_members"]
    codec = "unit-gain-control" if unit_gain else "synthetic-pretrained"
    if (cfg["members"] != members or cfg["reality"] != reality.config or cfg["codec"] != codec
            or ckpt["seed"] != 0 or records.sha256_json(cfg) != src["config_sha256"]):
        raise ValueError(f"{checkpoint}: mismatched checkpoint configuration")
    ranges = [reality.param_ranges[k] for k in sorted(reality.param_ranges)]
    ens = Ensemble(lambda: FrozenFourierModel(1, 1, ranges, **cfg["model"]["arch"]), members=members, seed=0)
    ens.load_state_dict(ckpt["state_dict"])
    return ens.models[0].eval(), {"run_id": src["run_id"], "checkpoint": artifact}


def encode(model: FrozenFourierModel, fields: np.ndarray) -> np.ndarray:
    return model.codec.encode(torch.from_numpy(fields)).numpy().squeeze(-2).astype(np.float64)


def intervention(reality: ExponaxKS, model: FrozenFourierModel, data: dict, z: np.ndarray,
                 energy_range: np.ndarray, direction: np.ndarray | None, *, solver_only: bool = False) -> dict:
    """OLS per episode on dose responses relative to zero, on common support.

    An entire frame is excluded from fitting if any of its five doses
    fails the input energy screen, so all slopes compare the same
    frame population. A None direction is physical amplitude rescaling
    (equivalent to rescaling the codec latent because decoding is linear).
    """
    slopes = {name: np.full((len(z), len(TARGETS)), np.nan)
              for name in (("reference",) if solver_only else ("decoded", "reference", "model"))}
    rejected = np.zeros(len(DOSES), dtype=int)
    admitted = np.zeros(len(z), dtype=int)
    stride, extent = reality.config["frame_stride"], reality.domain_extent
    for e, (latent, seed, cond) in enumerate(zip(z, data["seeds"], data["cond"], strict=True)):
        params = reality.sample_params(np.random.default_rng(int(seed)))
        edited = (latent[None] * (1 + AMPLITUDE_GAIN * DOSES[:, None, None]) if direction is None
                  else latent[None] + DOSES[:, None, None] * direction)
        edited = torch.from_numpy(edited[:, :, None, :].astype(np.float32))
        decoded = model.codec.decode(edited).numpy()
        energy = log_energy(decoded[..., 0, :])
        reject = (energy < energy_range[0]) | (energy > energy_range[1])
        rejected += reject.sum(axis=1)
        common = np.flatnonzero(~reject.any(axis=0))
        admitted[e] = len(common)
        if not len(common):
            continue
        start = decoded[:, common]
        replay = np.stack([
            np.asarray(reality.step(reality.restart(State(field, stride * int(t), params)), stride).u)
            for dose in start for t, field in zip(common, dose, strict=True)
        ]).reshape(start.shape)
        responses = {"reference": replay}
        if not solver_only:
            h = model.dynamics.encode(edited[:, common].flatten(0, 1))
            c = torch.from_numpy(np.broadcast_to(cond, (len(h), len(cond))).copy())
            forecast = model.decode(model.dream(h, 1, c)[0]).numpy().reshape(start.shape)
            responses.update(decoded=start, model=forecast)
        for name, response in responses.items():
            levels = observables(response[..., 0, :], extent)
            # The replay and dream each use their own same-start, zero-dose response.
            changes = (levels - levels[ZERO]).mean(axis=1)
            slopes[name][e] = DOSES @ changes / (DOSES @ DOSES)
    return {"slopes": slopes, "reject_fraction": float(rejected.sum() / (len(DOSES) * np.prod(z.shape[:2]))),
            "reject_fraction_by_dose": (rejected / np.prod(z.shape[:2])).tolist(),
            "common_frame_fraction": float(admitted.sum() / np.prod(z.shape[:2])),
            "episodes_scored": int(np.count_nonzero(admitted))}


def leakage(slopes: np.ndarray, t: int) -> np.ndarray:
    kept = np.abs(slopes[:, t]) > SLOPE_EPS
    other = np.arange(len(TARGETS)) != t
    return np.max(np.abs(slopes[kept][:, other]), axis=1) / np.abs(slopes[kept, t])


def summarize(run: dict, t: int) -> dict:
    result = {k: v for k, v in run.items() if k != "slopes"}
    slopes = run["slopes"]
    for name, slope in slopes.items():
        values = slope[~np.isnan(slope[:, t]), t]
        ratios = leakage(slope, t)
        if len(values):
            result[f"{name}_slope"] = float(np.median(values))
        if len(ratios):
            result[f"{name}_leakage"] = float(np.median(ratios))
        result[f"{name}_leakage_n"] = len(ratios)
    ref, mdl = slopes["reference"][:, t], slopes["model"][:, t]
    kept = (np.abs(ref) > SLOPE_EPS) & np.isfinite(mdl)
    result["slope_ratio_n"] = int(kept.sum())
    if kept.any():
        result["slope_ratio"] = float(np.median(mdl[kept] / ref[kept]))
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--control-record", type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    a = ap.parse_args(argv)
    torch.set_num_threads(THREADS)
    const = protocol.constants()
    reality = ExponaxKS()
    if reality.config != const["realities"]["ks"]:
        raise ValueError("KS reality differs from the frozen protocol")
    extent, horizon = reality.domain_extent, reality.config["horizon"]
    models, sources = {}, {}
    for name, path in (("learned", a.record), ("unit_gain", a.control_record)):
        models[name], sources[name] = load_member(path, reality, unit_gain=name == "unit_gain")
    wm = const["world_models"]
    config = {
        "sources": sources, "member": 0, "horizon": horizon, "doses": DOSES.tolist(),
        "train_episodes": wm["train_episodes_round0"], "selection_episodes": wm["selection_episodes"],
        "probe_seeds": [episode_seed("probe", i) for i in range(N_PROBE)],
        "ridge_penalties": ALPHAS, "ridge_rule": "train-only feature scaling and fit; maximize pooled-frame selection R², smallest alpha on ties",
        "readout_rule": "true fields on all H+1 frames; shuffle whole target trajectories independently in train and selection; score against true probe targets",
        "shuffle_seed": SHUFFLE_SEED, "bootstrap_seed": BOOTSTRAP_SEED, "bootstraps": BOOTSTRAPS,
        "decodable_rule": "pooled-frame R² >= 0.50, improvement >= 0.10, paired episode-bootstrap percentile 95% CI lower bound > 0",
        "direction_seed": DIRECTION_SEED, "direction_rule": "ridge direction in raw codec units; dose unit is train projection SD; Gaussian direction matched in raw norm",
        "screen_quantiles": ENERGY_QUANTILES,
        "screen_rule": "reject if edited log mean energy falls outside the true training-frame [0.5, 99.5] percentiles; use common frames accepted at all five doses",
        "screen_reason": "dealiased band is roundoff; screen moved to the energy range on training data before the probe split was generated",
        "slope_rule": "OLS over dose of mean log-observable change from matched zero dose, per episode, for decoded input, Exponax replay, and decoded member-0 dream",
        "slope_denominator_floor": SLOPE_EPS,
        "leakage_quantile": LEAKAGE_Q, "leakage_margin": LEAKAGE_MARGIN,
        "leakage_rule": "per episode maximum absolute off-target/target slope ratio; omit denominator magnitude <= 1e-8; bound per target and representation is p95 of training reference replay along probe direction plus 0.1",
        "positive_control_gain": AMPLITUDE_GAIN, "zero_control_rule": "dose 0 is the matched unedited baseline (zero delta by construction)",
        "steerable_rule": "median reference slope magnitude > 1e-8; median model and reference signs equal; median episode model/reference ratio in [0.8, 1.2] excluding |reference| <= 1e-8; median model leakage <= training bound",
    }
    train = load_or_generate("ks", "train", config["train_episodes"], horizon)
    sel = load_or_generate("ks", "selection", config["selection_episodes"], horizon)
    train_y, sel_y = [observables(d["x"][..., 0, :], extent) for d in (train, sel)]
    rng = np.random.default_rng(SHUFFLE_SEED)
    train_shuffled, sel_shuffled = shuffled_targets(train_y, rng), shuffled_targets(sel_y, rng)
    energy_range = np.quantile(train_y[..., 0], ENERGY_QUANTILES)
    config.update(training_log_energy_range=energy_range.tolist(), representations={})
    fits = {}
    with torch.inference_mode():
        for name, model in models.items():
            z, zs = encode(model, train["x"]), encode(model, sel["x"])
            ridge = fit_ridge(z, train_y, zs, sel_y)
            shuffled = fit_ridge(z, train_shuffled, zs, sel_shuffled)
            directions, random = edits(z, ridge)
            bounds = {}
            for t, target in enumerate(TARGETS):
                fit = intervention(reality, model, train, z, energy_range, directions[t], solver_only=True)
                values = leakage(fit["slopes"]["reference"], t)
                if not len(values):
                    raise ValueError(f"no nonzero training reference slopes: {name}/{target}")
                bounds[target] = float(np.quantile(values, LEAKAGE_Q) + LEAKAGE_MARGIN)
            fits[name] = ridge, shuffled, directions, random, bounds
            config["representations"][name] = dict(leakage_bounds=bounds, alpha=ridge.alpha.tolist(),
                shuffled_alpha=shuffled.alpha.tolist(), selection_r2=ridge.selection_r2.tolist(),
                shuffled_selection_r2=shuffled.selection_r2.tolist(), dose_scales=np.linalg.norm(directions, axis=1).tolist())

        rec = records.new_record("cl9-probes", "ks", "frozen-fourier", 0, config, f"torch-{torch.__version__}:cpu ({THREADS} threads); Exponax CPU")
        rec.update(config=config, locked_utc=records.utc_now())
        path = records.write_record(rec)
        print(f"Training lock written before probe read: {path}", flush=True)
        probe = load_or_generate("ks", "probe", N_PROBE, horizon)
        if probe["seeds"].tolist() != config["probe_seeds"]:
            raise ValueError("probe cache does not match the locked episode IDs")
        y = observables(probe["x"][..., 0, :], extent)
        rec["metrics"] = {"split": "probe"}
        for name, model in models.items():
            ridge, shuffled, directions, random, bounds = fits[name]
            z = encode(model, probe["x"])
            scores = readout(y, ridge.predict(z), shuffled.predict(z))
            positive = intervention(reality, model, probe, z, energy_range, None)
            arm = rec["metrics"][name] = {}
            for t, target in enumerate(TARGETS):
                primary = summarize(intervention(reality, model, probe, z, energy_range, directions[t]), t)
                negative = summarize(intervention(reality, model, probe, z, energy_range, random[t]), t)
                ref, mdl = primary.get("reference_slope", 0), primary.get("model_slope", 0)
                steerable = (abs(ref) > SLOPE_EPS and np.sign(ref) == np.sign(mdl)
                             and 0.8 <= primary.get("slope_ratio", 0) <= 1.2
                             and primary.get("model_leakage", np.inf) <= bounds[target])
                arm[target] = {**scores[t], **primary, "steerable": bool(steerable),
                               "leakage_bound": bounds[target], "amplitude_control": summarize(positive, t),
                               "random_control": negative, "zero_control_delta": 0.0}

    rec["solver_steps"] = reality.steps_spent + sum(int(d["solver_steps"]) for d in (train, sel, probe))
    records.write_record(records.finish(rec))
    if a.manifest is not None:
        records.append_manifest(rec, a.manifest)
    print(json.dumps({"record": str(path), "metrics": rec["metrics"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
