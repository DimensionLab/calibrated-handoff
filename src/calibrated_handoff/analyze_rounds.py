"""CL3 and CL4 from the round records (frozen protocol §7.3).

Reads the ``rounds-<strategy>`` records of the manifest (status ok,
evaluated on the test split), and writes one ``cl3-analysis`` record:

- CL3: for each baseline and seed, a paired bootstrap over test episodes
  of the round-3 stop of grounded minus the baseline's (both strategies
  stop the same 500 test episodes, in the same order). Supported against
  a baseline when the 95 % interval is above 0 for every seed; weakened
  for two of three seeds.
- CL4: for grounded, the paired bootstrap of the solver-call fraction at
  round 3 minus round 0 (``-(tau_3 - tau_0) / H``), below 0 for every
  seed, and the CL1 rule holding in every round and strategy.

No model runs here: the per-episode stops are in the records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import protocol, records

BOOTSTRAP_SEED = 7_3


def load(manifest: Path) -> dict[tuple[str, int], dict]:
    """Last line wins per run_id; one active record per (strategy, seed)."""
    latest = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[r["run_id"]] = r
    out: dict[tuple[str, int], dict] = {}
    for r in latest.values():
        if r["status"] != "ok" or not r["exp_id"].startswith("rounds-"):
            continue
        if r["metrics"].get("tiny") or r["metrics"].get("evaluation_split") != "test":
            continue
        key = (r["exp_id"].removeprefix("rounds-"), r["seed"])
        if key in out:
            raise ValueError(f"two active round records for {key}: supersede one")
        out[key] = r
    return out


def paired_ci(diff: np.ndarray, B: int, rng: np.random.Generator) -> list[float]:
    """Percentile 95 % interval of the mean of paired differences."""
    idx = rng.integers(0, len(diff), size=(B, len(diff)))
    means = diff[idx].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def verdict(lows_above: list[bool]) -> str:
    k = sum(lows_above)
    return "supported" if k == len(lows_above) else "weakened" if k == len(lows_above) - 1 else "not supported"


def analyse(recs: dict[tuple[str, int], dict], const: dict) -> dict:
    cfg = const["rounds"]
    seeds, B = const["loop"]["seeds"], int(cfg["bootstrap"])
    last = const["loop"]["rounds"] - 1
    strategies = cfg["strategies"]
    missing = [(s, n) for s in strategies for n in seeds if (s, n) not in recs]
    if missing:
        raise ValueError(f"missing round records: {missing}")
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    def tau(strategy, seed, r):
        rd = recs[(strategy, seed)]["metrics"]["rounds"][r]
        if rd["round"] != r:
            raise ValueError("rounds out of order")
        return np.asarray(rd["tau"], dtype=float)

    for n in seeds:  # paired only if every strategy saw the same test episodes in the same order
        ref = recs[("grounded", n)]["metrics"]["test_seeds"]
        if any(recs[(s, n)]["metrics"]["test_seeds"] != ref for s in strategies):
            raise ValueError(f"seed {n}: strategies saw different test episodes")

    out = {"bootstrap": B, "bootstrap_seed": BOOTSTRAP_SEED, "round": last, "cl3": {}, "cl4": {}, "mean_tau": {}, "risk": {}}
    for s in strategies:
        out["mean_tau"][s] = [[float(tau(s, n, r).mean()) for r in range(last + 1)] for n in seeds]
        out["risk"][s] = [[recs[(s, n)]["metrics"]["rounds"][r]["risk_test"] for r in range(last + 1)] for n in seeds]
    for b in strategies:
        if b == "grounded":
            continue
        per = []
        for n in seeds:
            d = tau("grounded", n, last) - tau(b, n, last)
            per.append({"seed": n, "mean_diff": float(d.mean()), "ci95": paired_ci(d, B, rng)})
        out["cl3"][b] = {"per_seed": per, "verdict": verdict([p["ci95"][0] > 0 for p in per])}
    H = recs[("grounded", seeds[0])]["metrics"]["horizon"]
    per = []
    for n in seeds:
        d = -(tau("grounded", n, last) - tau("grounded", n, 0)) / H
        per.append({"seed": n, "mean_diff": float(d.mean()), "ci95": paired_ci(d, B, rng)})
    cl1_all = all(rd["cl1_supported"] for r in recs.values() for rd in r["metrics"]["rounds"])
    # CL4 is a strict conjunction (protocol section 7.3): every seed's interval below 0 AND the CL1
    # rule in every round and strategy. There is no "weakened" for it.
    falls = all(p["ci95"][1] < 0 for p in per)
    out["cl4"] = {"per_seed": per, "cl1_every_round_and_strategy": cl1_all,
                  "call_fraction_falls_every_seed": falls,
                  "verdict": "supported" if falls and cl1_all else "not supported"}
    out["source_runs"] = sorted(r["run_id"] for r in recs.values())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--append", action="store_true", help="append the analysis record to the manifest")
    a = ap.parse_args(argv)
    const = protocol.constants()
    rec = records.new_record("cl3-analysis", const["rounds"]["reality"], const["rounds"]["model"], 0,
                             {"rounds": const["rounds"], "seeds": const["loop"]["seeds"]}, "cpu (analysis only)")
    rec["metrics"] = analyse(load(a.manifest), const)
    records.write_record(records.finish(rec))
    if a.append:
        records.append_manifest(rec, a.manifest)
    print(json.dumps({k: rec["metrics"][k] for k in ("cl3", "cl4", "mean_tau")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
