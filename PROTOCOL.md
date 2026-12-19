> Public copy of protocol v1.0. The runs in `results/manifest.jsonl` were made under the original, SHA256 `5c18cb76b1a8efe94e56b747262049d2768a247f069c0a9bccfd2c0f8da0c1b1`. This copy differs only in the redacted lines listed below; the constants block and all unredacted lines in section 7 (including its decision rules) are byte-identical.
> Redactions (original line numbers, counted from 1): 4, 5, 13, 16, 20, 21, 41, 140, 141, 142, 229, 290, 389.

# ICWM 2027 experimental protocol

Status: **FROZEN v1.0, 17 Dec 2026.** Frozen for the ICWM 2027
submission. The protocol
was frozen before any episode of the test split
was generated or read. Draft v0.1 (11 Nov) was the development
protocol; its runs are development records only. A change after this
freeze is a new protocol version with a new hash, and runs made under
the old one are marked superseded, not deleted. Section 7 is the frozen
analysis plan: monitors, threshold grid, test split, rounds and the
decision rule of every claim.

For new runs, the SHA256 of this file (CRLF folded to LF) goes into the run record:

```bash
uv run python -m calibrated_handoff.protocol --hash
```

The constants the code reads are the YAML block in section 2. The files
under `configs/` must equal it;
`python -m calibrated_handoff.protocol --check` and `tests/test_protocol.py`
fail if they do not.

Nothing in this file is a result of the paper. Section 5 holds two
measurements of the solvers alone (no model), which the plan requires
here before any model trains.

## 1. What is decided and what is proposed

| Constant | Value | Standing |
|---|---|---|
| Risk level alpha | 0.1 | decided (plan WP4; paper appendix B) |
| Rounds, seeds | 4 rounds, 3 seeds | decided (plan WP5; paper appendix B) |
| Ensemble members | 4 | plan default (WP2) |
| Layer 2 gate | paired bootstrap, B = 10 000, 95 % interval excludes 0, guarantee re-established | decided (plan WP7) |
| Monitor combination | maximum of scores standardised on the training split; secondary arm only (section 7.1) | decided (plan WP3); demoted to a secondary, descriptive arm in v1.0 |
| Realities' grids, time steps, parameter ranges | section 2 | proposed 11 Nov by the dev agent, from the exploratory runs in section 6 |
| Dreamed step, horizon H, tolerance epsilon | section 2 | proposed |
| Twin perturbation | 1e-4 relative | proposed |
| Calibration episodes per round n, LTT delta, ACI step | 100, 0.1, 0.01 | proposed |
| Threshold grid | solver-only action, then −3.00 to 100.00 in steps of 0.01 | frozen v1.0 (section 7.1), from the selection-split development runs |
| Primary monitor | M1 ensemble spread, standardised on the first 8 dreamed steps of the training dreams | frozen v1.0 (section 7.1); replaces the maximum combination, which the development runs ranked below M1 alone |
| Test split size | 500 episodes per reality | frozen v1.0 (section 7.2) |
| Needs weights (CL5) | not run | CL5 is out of the ICWM 2027 submission (section 7.6) |
| Probe targets and thresholds (CL9) | section 7.5 | frozen v1.0, before any probe run |
| One-step error bound for world models | KS 0.02; Kolmogorov 0.02 | KS proposed 11 Nov, written before any model was evaluated on held-out KS data; Kolmogorov written 17 Dec 2026, before any Kolmogorov model was trained or evaluated (section 2, world models) |
| Round-0 training pool and selection split | 256 and 64 episodes | proposed |

## 2. Constants

```yaml protocol-constants
status: "FROZEN v1.0 (2026-12-17)"
realities:
  ks:
    domain_extent: 100.0
    num_points: 256
    dt: 0.25
    param_ranges:
      hyperviscosity: [0.75, 1.25]
    ic_cutoff: 5
    burn_in_steps: 2000
    twin_perturbation: 1.0e-4
    frame_stride: 4
    horizon: 64
    epsilon: 0.1
    ceiling_frames: 160
  kolmogorov:
    domain_extent: 6.283185307179586
    num_points: 64
    dt: 0.01
    param_ranges:
      viscosity: [0.01, 0.02]
      forcing: [0.8, 1.2]
    drag: -0.1
    injection_mode: 4
    ic_cutoff: 5
    burn_in_steps: 5000
    twin_perturbation: 1.0e-4
    frame_stride: 20
    horizon: 64
    epsilon: 0.1
    ceiling_frames: 250
crc:
  alpha: 0.1
  delta: 0.1
  n_calibration: 100
  aci_gamma: 0.01
  lambda_grid: [-3.0, 100.0, 0.01]   # solver-only action first, then start, stop, step
  n_test: 500
monitors:
  primary: M1
  standardise_on_first_steps: 8
  secondary: max_of_standardised  # M1, M3 (KS only), M4; descriptive arm
  handed_state: ensemble_mean
rounds:
  reality: ks
  model: fno
  round0_train_episodes: 32
  segments_per_round: 64
  segment_frames: 32
  candidate_pool: 256
  strategies: [grounded, random, uniform_time, al_ensemble_variance, difficulty_biased]
  bootstrap: 10000
loop:
  rounds: 4
  seeds: [0, 1, 2]
  ensemble_members: 4
world_models:
  train_episodes_round0: 256   # each `horizon` dreamed steps long
  selection_episodes: 64
  one_step_bound:              # mean relative L2 of one dreamed step on S, every member
    ks: 0.02
    kolmogorov: 0.02
seed_namespaces:
  train: 100000000        # + 1000000 * round + index
  calibration: 200000000  # + 1000000 * round + index; fresh every round
  selection: 300000000    # + index
  test: 400000000         # + index; read once per frozen run
  ceiling: 500000000      # + index; section 5
  probe: 600000000        # + index; CL9 confirmatory episodes (section 7.5)
```

### Realities

**Kuramoto–Sivashinsky (1D).** `u_t + u u_x + u_xx + nu u_xxxx = 0` on a
periodic interval of length 100, 256 points, conservative form,
integrated by Exponax `KuramotoSivashinskyConservative` (ETDRK2, 2/3
dealiasing), `dt = 0.25`. The episode parameter is the hyperviscosity
`nu`, uniform on [0.75, 1.25]; at fixed length this is the same family
as changing the domain length to `100 / sqrt(nu)`. An episode starts
from a random truncated Fourier series (modes up to 5), burnt in for
2000 steps (500 time units).

**Kolmogorov flow (2D).** Vorticity form on `[0, 2 pi)^2`, 64 × 64,
Exponax `KolmogorovFlowVorticity` (ETDRK2, 2/3 dealiasing), `dt = 0.01`,
drag −0.1, forcing on wavenumber 4. Episode parameters: viscosity
uniform on [0.01, 0.02] and forcing amplitude uniform on [0.8, 1.2].
Burn-in 5000 steps (50 time units).

**D2Q9 cylinder (WP1b).** Not specified yet. It needs a GPU
restart path that does not exist and a
decision on its inclusion.

### Dream, error, handoff

A dreamed step is `frame_stride` solver steps (1.0 time unit for KS,
0.2 for Kolmogorov). The horizon `H` is 64 dreamed steps. The error at
dreamed step `t` is the relative L2 discrepancy between the dream and
the solver trajectory of the same episode,
`e(t) = ||x_hat_t − x_t||_2 / ||x_t||_2`, over the whole field. The
handoff tolerance is `epsilon = 0.1`. The stopping time and the episode
loss are equations (1)–(2) of the paper's section 3: with the combined
score `s_t` and a threshold `lambda`,
`tau = min(H, first t ≥ 1 with s_t > lambda)`, and the loss is 1 when
`max over 1 ≤ t ≤ tau of e(t) > epsilon`. The first grid point is the
solver-only action (`tau = 0`, loss 0).

### World models

The round-0 training pool is 256 episodes of `H` dreamed steps from the
`train` namespace, round 0. The selection split is 64 episodes. An
ensemble has 4 members; member `m` of run seed `s` is initialised and
shuffled from `1000 s + m`.

**One-step bound (WP2 acceptance).** A model is accepted for the loop
only if the mean relative L2 error of one dreamed step, over every
consecutive pair of frames of the selection episodes, is at most
**0.02 on KS** for every ensemble member. The value is a fifth of
`epsilon`: a model that spends more than that on its first step leaves
no useful horizon before the handoff tolerance. It was written on
11 Nov 2026 before any model had been evaluated on held-out KS data. A
model that misses it is reported as missing it; the bound is not moved
to fit a model.

**Kolmogorov: 0.02**, every member, by the same reasoning (a fifth of
`epsilon`). Written on 17 Dec 2026, before any Kolmogorov world model
had been trained or evaluated.

Architectures and training settings are `configs/models/*.yaml`; they
are choices, they may be changed on the selection split only, and each
run record carries the hash of the settings it used.

## 3. Splits and seeds

Every episode is identified by (reality, parameters, seed). The seed is
the namespace base plus an index, so that the four splits cannot
overlap. Parameters are drawn from a NumPy `default_rng` seeded with the
same integer.

- **Train pool.** Grows each round with the handoffs of that round.
- **Calibration `C_r`.** `n_calibration` fresh episodes per round, used
  once, for the threshold of that round and nothing else.
- **Selection `S`.** For every model, monitor and recipe choice.
- **Test `T`.** Frozen; read once per frozen run. No test episode ever
  enters training or calibration (checked by hash in WP5).

The run seeds are 0, 1 and 2: they seed model initialisation, data
order and the acquisition randomness.

## 4. Metrics, baselines and stop rules

**Metrics.** `risk_test`: fraction of test episodes whose loss is 1 at
the calibrated threshold, per round, with a binomial interval. Solver
call fraction: solver steps spent divided by the solver steps of the
solver-only run, burn-in, calibration and post-handoff steps included.
Test error at the horizon and cost to a target error, with bootstrap
intervals. Monitor AUROC against true exceedance, on `S` only. Wall
clock at equal accuracy on one device (WP8).

**Claim CL1 is supported** in a round only if `risk_test` is at most
`alpha` plus three binomial standard errors,
`alpha + 3 sqrt(alpha (1 − alpha) / n_test)`. The size of the test
split is not set yet (WP5).

**Baselines** for acquisition at equal solver steps (±1 %): random,
uniform in time, AL4PDE-like (ensemble variance over parameters),
difficulty-biased (simplified OGAS-style). For Layer 2 at equal compute:
the data loop alone, the fixed human recipe, random search in the same
space.

**Stop rules** are the plan's checkpoints G1–G6 with their fallbacks. No
new experiments after G5 (14 Dec 2026). A missing run becomes a stated
limitation. Failed runs keep their records.

## 5. Solver-only measurements

Required before any model trains (plan WP1). Both were run on
11 Nov 2026 on an Apple M1 Max (CPU, float32, JAX 0.12.0.1, Exponax
0.2.1) with `python -m calibrated_handoff.reality.ceiling --reality <name>
--episodes 64`; the records are under `out/icwm2027/ceiling/` on that
machine (git-ignored).

**Twin predictability ceiling.** Two solver runs whose start states
differ by white noise of relative standard deviation 1e-4 (the twin
perturbation); the first dreamed step at which their relative L2
discrepancy exceeds `epsilon` = 0.1. 64 episodes from the `ceiling`
namespace, parameters drawn from the protocol ranges.

| Reality | Episodes | min | 10 % | median | 90 % | max | never crossed | In time units (median) | Record |
|---|---|---|---|---|---|---|---|---|---|
| KS | 64 | 32 | 52.9 | 79.5 | 105.4 | 137 | 0 of 64 (run length 160) | 79.5 | `ceiling-809c3b615676` at commit `02f0710`; repeated bit-identically as `ceiling-9d49418007cc` at `4b463a4` |
| Kolmogorov | 64 | 84 | 106.3 | 126.5 | 165.4 | 194 | 0 of 64 (run length 250) | 25.3 | `ceiling-d3375dec5b33` at `4b463a4` |

The `4b463a4` records carry `+dirty`: the tree then held the untracked,
not yet imported `models/` directory; the reality code was the
committed one.

Reading. On KS the proposed horizon `H` = 64 lies between the 10 %
quantile and the median of the ceiling: for at least a tenth of the
episodes not even the solver, started 1e-4 away, stays within
`epsilon` for 64 steps, so no model can be expected to dream the full
horizon on every episode, and a stop before `H` is the expected
outcome there, not a defect. On Kolmogorov the earliest twin crossing
(step 84) is beyond `H` = 64. Whether to shorten the KS horizon is a
protocol decision for the freeze; it has not been changed.

**Solver cost.** Seconds per solver step, median of 5 warm repeats of
2000 steps. The machine was heavily loaded by unrelated builds during
all of these (load average between 45 and several hundred), so they are
recorded as measured and must not be used for the economics (WP8).

| Reality | Median | Range | Record |
|---|---|---|---|
| KS, 256 points | 1.51e-5 s | 1.39e-5 to 6.64e-5 s | `ceiling-9d49418007cc` |
| KS, 256 points (earlier run) | 8.31e-5 s | 4.95e-5 to 1.30e-4 s | `ceiling-809c3b615676` |
| Kolmogorov, 64 × 64 | 1.29e-4 s | 1.27e-4 to 1.30e-4 s | `ceiling-d3375dec5b33` |

## 6. Exploratory runs behind the proposals

Unrecorded scratch runs on 11 Nov 2026 (Apple M1 Max, CPU, float32, 3–6
seeds each); they chose the proposals above and are not evidence for
anything else.

- KS at length 64 with 128 points settled, for the one seed tried, on a
  state whose twin did not separate in 150 time units. Length 100 with
  256 points separated for every seed and every `nu` tried (0.75, 1.0,
  1.25), with the twin error passing 0.1 between 40 and 125 time units
  from a 1e-4 perturbation.
- Kolmogorov at 64 × 64 was not finite with `dt` = 0.05 or 0.02 and was
  stable at 0.01; 128 × 128 at `dt` = 0.01 was not finite. For
  viscosity 0.01–0.02 the Fourier amplitude in the last fifth of the
  retained band was 0.2–1.1 % of the peak; at viscosity 0.005 it was
  about 2 %, which is why the range stops at 0.01.

## 7. Frozen analysis plan (v1.0)

Everything in this section was written on 17 Dec 2026, before any
episode of the test split or the probe namespace was generated. The
selection-split numbers it relies on are the development records of
draft v0.1.

### 7.1 Monitors, grid and the handed state

- **Primary score:** M1, the ensemble spread of the dream, standardised
  by the mean and standard deviation of M1 over the first 8 dreamed
  steps of the model's dreams of its own training episodes. Same rule
  for every reality and every model.
- **Grid:** the solver-only action, then −3.00 to 100.00 in steps of
  0.01, in standardised units. `lambda_hat` is the largest feasible grid
  point (paper equation for `lambda_hat`, appendix A).
- **Handed state:** the ensemble mean at the stopping time.
- **Secondary arm (descriptive, no claim):** the maximum of M1, M3 (KS
  only) and M4, each standardised on the first 8 training dreamed steps,
  on the same grid. Its test risk, mean stop and AUROC are reported next
  to M1. CL2 as written in the plan (the combination ranks better than
  spread) is withdrawn: the development runs ranked it below M1 alone
  (AUROC 0.747 and 0.785 against 0.983 and 0.992).
- AUROC of every monitor is reported on the selection split only.

### 7.2 CL1: handoff risk on the test split

For each reality (KS, Kolmogorov) and run seed 0, 1, 2:

1. Train the 4-member FNO ensemble on the 256 round-0 training episodes
   (`configs/models/fno.yaml`). The model must meet its one-step bound
   on the selection split; a miss is reported and that seed is not
   evaluated on the test split.
2. Calibrate `lambda_hat` on the 100 round-0 calibration episodes at
   `alpha` = 0.1.
3. Read the 500 test episodes once: `risk_test` is the fraction whose
   prefix error up to the stop exceeds `epsilon`; also the mean stop,
   the solver-call fraction `1 − mean(tau)/H` and the Clopper–Pearson
   95 % interval of `risk_test`.

**Supported** for a reality when `risk_test` ≤ `alpha + 3 sqrt(alpha
(1 − alpha) / 500)` = 0.1402 for every evaluated seed. **Secondary,
descriptive:** for each seed, 1000 random re-splits of the 600
calibration and test episodes into 100 calibration and 500 test
episodes; report the mean realised risk (the quantity the theorem
bounds) and the fraction of re-splits above `alpha`.

### 7.3 CL3 and CL4: grounded rounds on KS

The dense FNO on KS, 4 members, the KS training recipe, retrained from
scratch every round on the whole pool. Round 0 trains on the first 32
round-0 training episodes (2048 one-step pairs). Rounds 1, 2 and 3 each
add 64 solver segments of 32 dreamed-step frames (2048 pairs), so every
strategy spends exactly the same solver steps per round
(64 × 32 × `frame_stride`). Start states come from a candidate pool of
256 episodes of the `train` namespace at that round (burn-in is the same
for every strategy and is reported, not charged). Strategies:

- **grounded:** the first 64 candidates; dream with the current round's
  calibrated M1 rule; the solver restarts from the handed state and runs
  32 frames, which enter the pool.
- **uniform_time:** the same 64 candidates; the handoff time is drawn
  uniformly from {0, …, 32} instead of from the monitor; the solver
  continues from the handed state as in grounded. This isolates the
  calibrated stopping time.
- **random:** the same 64 candidates; the solver runs 32 frames from the
  true start state (more data of the round-0 kind).
- **al_ensemble_variance:** the 64 of the 256 candidates with the
  largest ensemble variance over the dreamed horizon (in the spirit of
  AL4PDE); solver 32 frames from the true start.
- **difficulty_biased:** hyperviscosity in 5 equal bins; a candidate is
  drawn with probability proportional to its bin's mean one-step error of
  the current model on the solver data acquired so far (round 0: the
  round-0 pool); 64 without replacement; solver 32 frames from the true
  start.

Each round draws 100 fresh calibration episodes (calibration namespace,
that round), shared by all strategies, and evaluates on the 500 test
episodes of section 7.2. Seeds 0, 1, 2.

- **CL3 (primary endpoint):** the mean stop on the test split at the
  calibrated threshold after round 3 (the safe dream length). For each
  baseline and seed, a paired bootstrap over test episodes (10 000
  resamples) of grounded minus baseline. **Supported** against a
  baseline when the 95 % interval is above 0 for all three seeds;
  **weakened** for two of three; otherwise not supported. Secondary:
  test one-step relative L2 and the median first crossing of `epsilon`.
- **CL4:** for grounded, the solver-call fraction `1 − mean(tau)/H` at
  round 3 is below round 0 (paired bootstrap interval of the difference
  below 0 for all seeds), and the CL1 rule of section 7.2 holds in every
  round and strategy.

### 7.4 CL7: same-GPU timing (stretch)

On one GPU in one session (`--gpu-exclusive`): the in-house D2Q9
lattice-Boltzmann solver on the M8 cylinder grid (880 × 166, Re 100) and
the M8 dense FNO architecture (4 layers, 32 × 32 modes, width 48),
batch 1, f32 and bf16 autocast. Five repeats each; median and range.
**Supported** when one FNO 100-step jump takes longer than 100 solver
steps in every repeat. CL8 is reported only if its accuracy data can be
regenerated on the same device.

### 7.5 CL9: latent probes (stretch)

Model: the frozen-Fourier KS ensemble, seed 0, and the
unit-gain codec as the control representation. Scalers, ridge penalties
and intervention directions are fitted on training episodes and locked
on the selection split; the confirmatory evaluation uses 64 episodes of
the `probe` namespace, read once.

- **Readout:** ridge probes from flattened latent frames to log mean
  energy, log mean squared gradient and log peak nonzero Fourier
  amplitude. **Decodable** when held-out R² ≥ 0.50 and R² exceeds the
  trajectory-shuffled control by ≥ 0.10 with a paired episode-bootstrap
  95 % interval above 0.
- **Steerability:** signed doses ±0.25, ±0.5 and 0 (training projection
  standard deviations) along the probe direction; the edited decoded
  state is replayed through the solver. **Steerable** when the reference
  slope is nonzero, the signs match and the median model/reference slope
  ratio lies in [0.8, 1.2]; the off-target leakage bound is fixed on
  training data before the probe episodes are generated. Positive
  control: amplitude rescaling; negative controls: a norm-matched random
  direction and the zero dose. Readout alone cannot pass steerability.

### 7.6 Out of this submission

CL5 (needs-weighted allocation), CL6 (bounded recipe search), CL11 (3D)
and Kolmogorov rounds are not run for ICWM 2027. They stay in the plan
and are not claimed. Learn-then-Test and ACI remain in the code and are
not part of any claim.

