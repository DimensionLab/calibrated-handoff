"""Core statistics and split handling of the frozen CL1 evaluation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy.stats import binom

from calibrated_handoff import crc, evaluate as ev, monitors as M, protocol, records
from calibrated_handoff.models import MODELS, Ensemble
from synthetic import EPS, H, LAMS, episodes


@pytest.mark.parametrize("k", [0, 70, 71, 500])
def test_risk_ci_and_supported(k):
    """§7.2: 70/500 passes the 0.140249... gate, 71/500 fails.

    Hand-counted taus are 1 and 3 (score exactly at lambda does not stop).
    The exact Clopper–Pearson endpoints invert the two binomial tails to
    0.025 within 1e-12; at 0 or 500 losses one endpoint is 0 or 1 exactly.
    """
    scores = np.tile([0., 0., 0., 1.], (500, 1))
    scores[:250, 0] = 1.
    scores[250:, 2] = 1.
    errors = np.zeros_like(scores)
    errors[:min(k, 250), 0] = 0.2
    errors[250:250 + max(0, k - 250), 1] = 0.2  # exceedance before stop, not at it
    rule = crc.CRCResult(0.0, 1, 0.09, 100, 0.1, np.array([0.0, 0.09]))
    r = ev.risk_metrics(scores, errors, rule, eps=0.1, H=4)
    assert r["test_losses"] == k and r["risk_test"] == k / 500
    assert r["risk_bound_alpha_plus_3se"] == pytest.approx(0.14024922359499623, abs=1e-12)
    assert r["supported"] is (k <= 70)
    assert r["mean_tau"] == r["median_tau"] == 2
    assert r["solver_call_fraction"] == 0.5
    lo, hi = r["risk_test_ci95"]
    if k:
        assert binom.sf(k - 1, 500, lo) == pytest.approx(0.025, abs=1e-12)
    else:
        assert lo == 0.0
    if k < 500:
        assert binom.cdf(k, 500, hi) == pytest.approx(0.025, abs=1e-12)
    else:
        assert hi == 1.0


def test_resplits_exchangeable():
    """Appendix A, Theorem 1 bounds the mean loss by alpha, not violation rate.

    A 0.01 slack allows for the fixed 1,000 random partitions of this pool.
    Compare both summaries to literal full-grid CRC recalibration, to 1e-12.
    """
    scores, errors = episodes(np.random.default_rng(42), 600)
    losses = crc.loss_matrix(scores, errors, LAMS, EPS, H)
    r = ev.resplit_risk(losses, LAMS, 100, 0.1)
    assert 0.03 < r["mean_realised_risk"] <= 0.11  # not vacuous solver-only
    assert r["n_resplits"] == 1000
    rng = np.random.default_rng(r["rng_seed"])
    brute = []
    for _ in range(1000):
        ids = rng.permutation(600)
        j = crc.calibrate_from_losses(losses[ids[:100]], LAMS, 0.1).index
        brute.append(losses[ids[100:], j].mean())
    assert r["mean_realised_risk"] == pytest.approx(np.mean(brute), abs=1e-12)
    assert r["fraction_above_alpha"] == pytest.approx(np.mean(np.array(brute) > 0.1), abs=1e-12)


def test_grid_from_config():
    """§7.1: exactly 10,301 hundredths from -3.00 through 100.00 plus solver-only."""
    cfg = yaml.safe_load((protocol.package_root() / "configs" / "crc.yaml").read_text())
    grid = ev.threshold_grid(cfg)
    assert np.isneginf(grid[0])
    assert len(grid) == 10302
    np.testing.assert_array_equal(grid[1:], np.arange(-300, 10001) / 100)


@pytest.mark.parametrize("matches_hash,meets_bound,message", [
    (True, False, "one-step bound"),
    (True, 1, "one-step bound"),
    (False, True, "protocol hash"),
])
def test_refuses_unqualified_fit(tmp_path, monkeypatch, matches_hash, meets_bound, message):
    """§7.2 and frozen record rules: a failed gate permits exactly zero episode reads."""
    def no_data(*args, **kwargs):
        pytest.fail(f"gate must precede all episode reads: {args}")

    monkeypatch.setattr(ev, "load_or_generate", no_data)
    path = tmp_path / "fit.json"
    path.write_text(json.dumps({
        "protocol_sha256": protocol.protocol_sha256() if matches_hash else "old",
        "metrics": {"one_step_bound_met_by_every_member": meets_bound},
    }))
    with pytest.raises(SystemExit, match=message):
        ev.main(["--record", str(path)])


def test_dry_run_uses_selection_once(tmp_path, monkeypatch):
    """Dry-run substitution is exact: train/cal/selection once each, never test.

    With all errors zero, every threshold is feasible by CRC §7.2, hence
    lambda=max(grid) and risk 0 in both arms. Manifest and record agree.
    """
    const = protocol.constants()
    reality = ev.REALITIES["ks"]()
    arch = {"width": 2, "modes": 2, "layers": 1}
    cfg = {"reality": reality.config, "model": {"arch": arch}, "members": 4}
    ens = Ensemble(lambda: MODELS["fno"](1, 1, list(reality.param_ranges.values()), **arch), members=4, seed=0)
    ckpt = tmp_path / "fit.pt"
    torch.save({"config": cfg, "state_dict": ens.state_dict(), "seed": 0}, ckpt)
    src = records.new_record("wp2-fno", "ks", "fno", 0, cfg, "cpu")
    src["artifacts"] = [{"path": str(ckpt), "sha256": records.sha256_file(ckpt)}]
    src["metrics"] = {"one_step_bound_met_by_every_member": True}
    path = records.write_record(src, tmp_path)
    splits = []

    def load(reality_name, split, n, H, **kwargs):
        assert split != "test"
        splits.append((split, n, kwargs))
        return {"n": n, "solver_steps": n}

    def dreams(_ensemble, _reality, data, horizon, _mah, _device):
        zero = np.zeros((data["n"], horizon))
        return zero, {monitor.name: zero for monitor in (M.EnsembleSpread, M.SpectrumDrift, M.BudgetResidual)}

    monkeypatch.setattr(ev, "load_or_generate", load)
    monkeypatch.setattr(ev, "dreams_and_scores", dreams)
    monkeypatch.setattr(records, "repo_root", lambda: Path(tmp_path))
    manifest = tmp_path / "manifest.jsonl"
    assert ev.main(["--record", str(path), "--device", "cpu", "--threads", "1",
                    "--manifest", str(manifest), "--dry-run"]) == 0
    wm = const["world_models"]
    assert splits == [("train", wm["train_episodes_round0"], {"round_": 0}),
                      ("calibration", const["crc"]["n_calibration"], {"round_": 0}),
                      ("selection", wm["selection_episodes"], {})]
    rec = json.loads(manifest.read_text())
    assert rec == json.loads((tmp_path / "out" / "icwm2027" / "cl1-eval" / f"{rec['run_id']}.json").read_text())
    assert rec["dry_run"] is True and rec["source_run"] == src["run_id"]
    assert rec["metrics"]["n_test"] == wm["selection_episodes"]
    assert rec["metrics"]["split_for_risk"] == "selection"
    for arm in ("primary", "secondary"):
        assert rec["metrics"][arm]["risk_test"] == 0.0
        assert rec["metrics"][arm]["lambda_hat"] == ev.threshold_grid(const["crc"])[-1]
