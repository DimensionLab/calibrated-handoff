# Calibrated Handoff

Companion code for the ICWM 2027 paper **Knowing When to Stop Dreaming:
Calibrated Handoff from Learned Simulators to Numerical Solvers**. The code
trains learned simulators, calibrates when to hand trajectories back to a
numerical solver, and evaluates the resulting risk and solver-call fraction
for Kuramoto–Sivashinsky and Kolmogorov flow.

## Install and test

From the directory containing `pyproject.toml` (Python 3.11 or 3.12):

```sh
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
uv sync --locked
uv run pytest -q
uv run python -m calibrated_handoff.protocol --check --hash
```

[PROTOCOL.md](PROTOCOL.md) defines the splits and claim decision rules.
[results/manifest.jsonl](results/manifest.jsonl) gives the measured values
and hashes of the original artifacts. The artifacts themselves are not
bundled; regenerate them by running the commands below.

## Provenance

The code was developed in DimensionLab's SuperSolve monorepo. The runs in
[results/manifest.jsonl](results/manifest.jsonl) carry the original frozen
protocol v1.0 SHA256, `5c18cb76b1a8efe94e56b747262049d2768a247f069c0a9bccfd2c0f8da0c1b1`, also recorded in
[PROTOCOL-ORIGINAL.sha256](PROTOCOL-ORIGINAL.sha256). The bundled
[public protocol](PROTOCOL.md) lists its redactions and has a different
hash; `calibrated_handoff.protocol --hash` and newly reproduced run records
use the public hash.

The manifest is a record of the published measurements, not a bundle of
fit inputs. `evaluate` and `probes` require individual fit records and
checkpoints and reject fit records with a different protocol hash. Use the
new fit records produced by the commands below for reproduction.

## Reproduce the experiments

Place the project two levels inside a writable scratch directory (for
example, `scratch/packages/calibrated-handoff`). Run the commands from the
project directory. The experiment code stores caches, fit records and
checkpoints in `out/icwm2027/` **two levels above** the project. Set
`CALIBRATED_HANDOFF_PROTOCOL="$PWD/PROTOCOL.md"` to use the bundled protocol
explicitly. Write new results to a separate manifest, not the bundled one.

**CL1 (held-out handoff risk and solver calls):** train each FNO ensemble
and pass the `record` path printed by `fit` to `evaluate`. A model that
misses its one-step bound is not evaluated on the test split.

```sh
for reality in ks kolmogorov; do
  for seed in 0 1 2; do
    uv run python -m calibrated_handoff.models.fit --reality "$reality" --model fno \
      --seed "$seed" --device cpu --threads 3 > fit.json || exit 1
    record=$(uv run python -c 'import json; print(json.load(open("fit.json"))["record"])') || exit 1
    uv run python -m calibrated_handoff.evaluate --record "$record" --device cpu \
      --threads 3 --manifest reproduced.jsonl || exit 1
  done
done
```

**CL3 and CL4 (grounded acquisition and solver-call fraction):** run all
five equal-budget strategies for all three seeds. Each invocation trains
its own round-0 model and runs through round 3. Then compare strategies
and rounds using the paired bootstrap.

```sh
for seed in 0 1 2; do
  for strategy in grounded random uniform_time al_ensemble_variance difficulty_biased; do
    uv run python -m calibrated_handoff.rounds --seed "$seed" --strategy "$strategy" \
      --device cpu --threads 3 --manifest reproduced.jsonl || exit 1
  done
done
uv run python -m calibrated_handoff.analyze_rounds --manifest reproduced.jsonl --append
```

**CL9 (latent readout and intervention probes):** fit the frozen-Fourier
model and the unit-gain control on KS and use their two printed records.

```sh
uv run python -m calibrated_handoff.models.fit --reality ks --model frozen-fourier \
  --seed 0 --device cpu --threads 3 > learned.json
uv run python -m calibrated_handoff.models.fit --reality ks --model frozen-fourier \
  --seed 0 --device cpu --threads 3 --unit-gain-control > control.json
learned=$(uv run python -c 'import json; print(json.load(open("learned.json"))["record"])')
control=$(uv run python -c 'import json; print(json.load(open("control.json"))["record"])')
uv run python -m calibrated_handoff.probes --record "$learned" --control-record "$control" \
  --manifest reproduced.jsonl
```

The original fits, test runs, 15 round runs and probes took about **14
hours total** on an AMD EPYC-Genoa CPU with 3–4 threads. Per-stage times
were not reported in the aggregate budget; run records include timings
where measured. CL10 is a theorem, not a training run; `tests/test_crc.py`
checks the stopping and risk-control implementation on synthetic inputs.
Other claims were dropped or were outside the experiments reported here.
