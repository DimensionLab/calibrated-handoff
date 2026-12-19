"""CL3/CL4 analysis on synthetic round records (protocol §7.3)."""

import numpy as np
import pytest

from calibrated_handoff import analyze_rounds as A

CONST = {"rounds": {"strategies": ["grounded", "random"], "bootstrap": 2000},
         "loop": {"seeds": [0, 1, 2], "rounds": 2}}


def _rec(strategy, seed, taus, test_seeds=None):
    return {"run_id": f"{strategy}-{seed}", "exp_id": f"rounds-{strategy}", "seed": seed, "status": "ok",
            "metrics": {"evaluation_split": "test", "horizon": 64, "test_seeds": test_seeds or list(range(len(taus[0]))),
                        "rounds": [{"round": r, "tau": list(t), "risk_test": 0.08, "cl1_supported": True}
                                   for r, t in enumerate(taus)]}}


def _recs(shift):
    rng = np.random.default_rng(0)
    out = {}
    for n in (0, 1, 2):
        base = rng.integers(10, 30, size=200)
        out[("grounded", n)] = _rec("grounded", n, [base, base + shift])
        out[("random", n)] = _rec("random", n, [base, base])
    return out


def test_clear_gain_is_supported():
    """Exact (constant paired differences). A constant +3 step paired gain has a degenerate interval at 3: supported for every seed,
    and grounded's call fraction falls by 3/64 from round 0 to round 1 (CL4)."""
    out = A.analyse(_recs(3), CONST)
    assert out["cl3"]["random"]["verdict"] == "supported"
    assert all(p["ci95"] == pytest.approx([3, 3]) for p in out["cl3"]["random"]["per_seed"])
    assert out["cl4"]["verdict"] == "supported"
    assert out["cl4"]["per_seed"][0]["mean_diff"] == pytest.approx(-3 / 64)


def test_no_gain_is_not_supported():
    """Exact. Zero paired difference: the interval is [0, 0], not above 0."""
    out = A.analyse(_recs(0), CONST)
    assert out["cl3"]["random"]["verdict"] == "not supported"
    assert out["cl4"]["verdict"] == "not supported"


def test_unpaired_test_episodes_are_refused():
    """Contract: pairing needs identical test episodes in identical order."""
    recs = _recs(3)
    recs[("random", 1)]["metrics"]["test_seeds"] = list(range(1, 201))
    with pytest.raises(ValueError, match="different test episodes"):
        A.analyse(recs, CONST)


def test_missing_record_is_refused():
    """Contract: every strategy and seed must be present."""
    recs = _recs(3)
    del recs[("random", 2)]
    with pytest.raises(ValueError, match="missing"):
        A.analyse(recs, CONST)


def test_one_baseline_risk_miss_vetoes_cl4():
    """CL4 is a conjunction (protocol 7.3): a clear fall of grounded's call fraction on every seed
    is still "not supported" when one baseline cell misses the CL1 limit; never "weakened"."""
    recs = _recs(3)
    recs[("random", 2)]["metrics"]["rounds"][1]["cl1_supported"] = False
    out = A.analyse(recs, CONST)
    assert out["cl4"]["call_fraction_falls_every_seed"] is True
    assert out["cl4"]["verdict"] == "not supported"


def test_cl4_with_one_seed_not_falling_is_not_supported():
    """The fall must hold on every seed; two of three is not supported for CL4."""
    recs = _recs(3)
    g = recs[("grounded", 1)]["metrics"]["rounds"]
    g[1]["tau"] = g[0]["tau"]
    assert A.analyse(recs, CONST)["cl4"]["verdict"] == "not supported"
