"""Core budget, seed-isolation and repeatability checks for protocol §7.3."""

from pathlib import Path

import numpy as np
import torch

from calibrated_handoff import crc, protocol, records, rounds
from calibrated_handoff.monitors import Combiner, EnsembleSpread
from calibrated_handoff.reality import REALITIES


def test_acquisition_charges_equal_steps(monkeypatch):
    """Each strategy labels 4×8 frames at KS stride 4 = 128 charged steps.

    Also report the independent 8×2000 reset burn-in and allow only this
    round's train seeds into the newly acquired data (§2, §3 and §7.3).
    """
    const = protocol.constants()
    reality = REALITIES["ks"]()
    cfg = dict(const["rounds"], candidate_pool=8, segments_per_round=4, segment_frames=8)
    m1 = EnsembleSpread.name
    scale = Combiner([m1]).fit({m1: np.array([[0., 1.]])})
    calibration = crc.CRCResult(2., 1, 0., 8, .5, np.zeros(2))  # negligible spread => tau = H
    nu = np.linspace(.80, 1.20, 5, dtype=np.float32)[:, None]
    monkeypatch.setattr(rounds, "rollout_rel_l2", lambda *a, **kw: np.ones((4, len(nu), 1)))

    class ToyEnsemble:
        def dream_fields(self, starts, horizon, cond):
            return torch.stack([starts + .01 * i for i in range(4)])[:, None].expand(-1, horizon, -1, -1, -1)

    starts = {}
    real_trajectory = reality.trajectory

    def trajectory(start, n_frames, every):
        starts[strategy].append(start.step)
        return real_trajectory(start, n_frames, every)

    monkeypatch.setattr(reality, "trajectory", trajectory)
    for strategy in cfg["strategies"]:
        starts[strategy] = []
        block, steps, burn_in, tau = rounds.acquire(reality, ToyEnsemble(), None, nu, scale, calibration,
                                                    strategy, 1, cfg, np.random.default_rng(0), "cpu")
        assert steps == 128
        assert burn_in == 16000
        assert block["x"].shape[:2] == (4, 9)  # handoff is frame zero, then 8 solver frames
        assert len(set(block["seeds"])) == 4
        assert ((101_000_000 <= block["seeds"]) & (block["seeds"] < 101_000_008)).all()
        assert starts[strategy] == [4 * t for t in tau]
        if strategy == "grounded":
            assert tau == [64] * 4  # calibrated stops use H, not the segment length
        elif strategy in ("random", "al_ensemble_variance", "difficulty_biased"):
            assert tau == [0] * 4


def test_tiny_cpu_repeats_metrics_and_keeps_splits_separate(tmp_path, monkeypatch):
    """§2–3 seed namespaces stay disjoint and same CPU seed reproduces the payload.

    Use a reduced FNO architecture and batch in the fixture (the CLI prove-once
    uses the unmodified KS architecture and batch). Never generate test data.
    """
    pkg = protocol.package_root()
    monkeypatch.setenv("CALIBRATED_HANDOFF_PROTOCOL", str(protocol.protocol_path()))
    scratch_pkg = tmp_path / "packages" / "calibrated-handoff"
    model_cfg = scratch_pkg / "configs" / "models" / "fno.yaml"
    model_cfg.parent.mkdir(parents=True)
    config = (pkg / "configs" / "models" / "fno.yaml").read_text()
    model_cfg.write_text(config.replace("width: 48, modes: 32, layers: 4", "width: 4, modes: 4, layers: 2")
                         .replace("batch: 64", "batch: 8"))
    reality_cfg = scratch_pkg / "configs" / "realities" / "ks.yaml"
    reality_cfg.parent.mkdir()
    reality_cfg.write_bytes((pkg / "configs" / "realities" / "ks.yaml").read_bytes())
    monkeypatch.setattr(protocol, "package_root", lambda: scratch_pkg)
    monkeypatch.setattr(records, "repo_root", lambda: tmp_path)

    def check_split_load(*args, **kwargs):
        assert args[1] != "test"
        return load(*args, **kwargs)

    load = rounds.load_or_generate
    monkeypatch.setattr(rounds, "load_or_generate", check_split_load)
    manifest = tmp_path / "runs.jsonl"
    previous_threads = torch.get_num_threads()
    try:
        first, _ = rounds.run("grounded", 0, tiny=True, threads=1, manifest=manifest)
        second, _ = rounds.run("grounded", 0, tiny=True, threads=1, manifest=manifest)
    finally:
        torch.set_num_threads(previous_threads)
    # Provenance (timestamps, path, run ID) varies; model bytes and metrics do not.
    assert first["config_sha256"] == second["config_sha256"]
    assert first["metrics"] == second["metrics"]
    assert first["artifacts"][0] == second["artifacts"][0]  # shared round-0 checkpoint
    assert first["artifacts"][1]["sha256"] == second["artifacts"][1]["sha256"]
    assert first["solver_steps"] == second["solver_steps"] == 32 * 64 * 4 + 128
    assert first["metrics"]["test_seeds"] == list(range(300_000_000, 300_000_008))
    for r, m in enumerate(first["metrics"]["rounds"]):
        train_min = 100_000_000 + r * 1_000_000
        assert all(train_min <= s < train_min + 1_000_000 for s in m["added_train_seeds"])
        cal_min = 200_000_000 + r * 1_000_000
        assert m["calibration_seeds"] == list(range(cal_min, cal_min + 8))
        assert m["tau"] == [0] * 8  # with n=8, the CRC correction 1/9 is greater than .1
    assert len(Path(manifest).read_text().splitlines()) == 2
