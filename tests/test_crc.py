"""WP4 acceptance tests on synthetic exchangeable episodes.

The plan's acceptance criteria (execution plan, WP4):
  1. over 1000 repeats the realised risk is at most alpha plus three
     binomial standard errors;
  2. a deliberately non-monotone loss trips the monotonicity assertion.
The claim check on held-out *reality* episodes is the third criterion
and needs real monitor scores (WP3); it is not here.
"""

import numpy as np
import pytest

from calibrated_handoff import crc
from synthetic import EPS, H, LAMS, episodes

ALPHA = 0.1
REPEATS = 1000
# Three binomial standard errors of a mean of REPEATS Bernoulli(alpha)
# draws: 3 * sqrt(0.1 * 0.9 / 1000) = 0.0285, so the bound is 0.1285.
MARGIN = 3 * np.sqrt(ALPHA * (1 - ALPHA) / REPEATS)


def realised(rule, n, seed, rate_scale_test=1.0):
    """Mean test loss over REPEATS independent draws of (n calibration
    episodes, 1 test episode). One test episode per repeat keeps the
    REPEATS losses independent, so the binomial standard error is exact."""
    rng = np.random.default_rng(seed)
    losses, taus = [], []
    for _ in range(REPEATS):
        S, E = episodes(rng, n)
        St, Et = episodes(rng, 1, rate_scale=rate_scale_test)
        L = crc.loss_matrix(np.vstack([S, St]), np.vstack([E, Et]), LAMS, EPS)
        j = rule(L[:n])
        losses.append(L[n, j])
        taus.append(0 if j == 0 else crc.stopping_time(St[0], LAMS[j]))
    return float(np.mean(losses)), float(np.mean(taus))


def crc_rule(L):
    return crc.calibrate_from_losses(L, LAMS, ALPHA).index


@pytest.mark.parametrize("n", [20, 100])
def test_realised_risk_at_most_alpha(n):
    """E[L_{n+1}(lambda_hat)] <= alpha (paper Theorem 1; Angelopoulos et
    al., arXiv:2208.02814, Theorem 1). Expected: realised risk over 1000
    repeats <= 0.1 + 0.0285. Also expected, so that the bound is not met
    vacuously by never dreaming: a mean stopping time above H / 4 and a
    realised risk above 0.03 (the threshold grid is fine compared with
    the spread of the scores, so the rule should sit near alpha; observed
    values are printed)."""
    risk, tau = realised(crc_rule, n, seed=2027)
    print(f"n={n}: realised risk {risk:.3f} (bound {ALPHA + MARGIN:.4f}), mean tau {tau:.1f} of {H}")
    assert risk <= ALPHA + MARGIN
    assert risk > 0.03 and tau > H / 4


def test_the_test_can_fail():
    """Power of the test above. A rule that takes the largest threshold
    with empirical risk <= 2 alpha has expected loss near 0.2 and must
    exceed alpha + 3 SE. If it passed, the acceptance test could not
    detect a broken calibrator."""

    def loose(L):
        return int(np.nonzero(L.mean(axis=0) <= 2 * ALPHA)[0].max())

    risk, _ = realised(loose, 100, seed=2027)
    assert risk > ALPHA + MARGIN


def test_bound_needs_exchangeability():
    """The assumption is not decoration: test episodes whose error grows
    twice as fast as the calibration episodes' (with the same monitor)
    are not exchangeable with them, and the realised risk leaves the
    bound. Expected: above alpha + 3 SE. This is why calibration is
    refreshed every round."""
    risk, _ = realised(crc_rule, 100, seed=2027, rate_scale_test=2.0)
    print(f"shifted test episodes: realised risk {risk:.3f}")
    assert risk > ALPHA + MARGIN


def test_non_monotone_loss_trips_assertion():
    """Falsification test of the plan. The endpoint loss 1[e_tau > eps]
    is not monotone in the threshold when the error oscillates; the
    calibrator must refuse it."""
    S, E = episodes(np.random.default_rng(1), 500)
    L = crc.loss_matrix(S, E, LAMS, EPS, kind="endpoint")
    with pytest.raises(crc.NonMonotoneLossError):
        crc.calibrate_from_losses(L, LAMS, ALPHA)
    # the paper's loss on the same episodes is accepted
    crc.calibrate_from_losses(crc.loss_matrix(S, E, LAMS, EPS), LAMS, ALPHA)


def test_loss_matrix_matches_definitions():
    """The vectorised loss equals the scalar definitions of tau and L."""
    S, E = episodes(np.random.default_rng(2), 40)
    L = crc.loss_matrix(S, E, LAMS, EPS)
    for i in range(40):
        for j in range(1, len(LAMS), 7):
            tau = crc.stopping_time(S[i], LAMS[j], H)
            assert L[i, j] == crc.episode_loss(E[i], tau, EPS)
    assert not L[:, 0].any()


def test_stopping_time_and_loss_by_hand():
    """Exact: stopping time and loss equal hand-computed values for equations (1)-(2)."""
    s = np.array([0.1, 0.5, 0.2, 0.9])
    assert crc.stopping_time(s, 0.4) == 2
    assert crc.stopping_time(s, 0.5) == 4  # strict inequality: 0.5 does not stop
    assert crc.stopping_time(s, 2.0) == 4  # never stops: tau = H
    assert crc.stopping_time(s, 0.0) == 1
    e = np.array([0.01, 0.2, 0.01, 0.01])
    assert crc.episode_loss(e, 0, 0.1) == 0
    assert crc.episode_loss(e, 1, 0.1) == 0
    assert crc.episode_loss(e, 2, 0.1) == 1
    assert crc.episode_loss(e, 4, 0.1) == 1  # prefix maximum, not the endpoint


def test_too_few_episodes_means_solver_only():
    """With n < 1/alpha - 1 = 9 no threshold is feasible (1/(n+1) > alpha)
    and the rule must return the solver-only action."""
    S, E = episodes(np.random.default_rng(3), 8)
    r = crc.calibrate_crc(S, E, LAMS, ALPHA, EPS)
    assert r.index == 0 and r.risk_hat == 0.0


def test_calibrator_rejects_bad_input():
    """Contract: the calibrator refuses malformed grids and loss matrices."""
    S, E = episodes(np.random.default_rng(4), 20)
    L = crc.loss_matrix(S, E, LAMS, EPS)
    bad = L.copy()
    bad[:, 0] = 1
    with pytest.raises(ValueError):
        crc.calibrate_from_losses(bad, LAMS, ALPHA)
    with pytest.raises(ValueError):
        crc.loss_matrix(S, E, LAMS[::-1], EPS)


def test_ltt_high_probability():
    """Learn-then-Test, fixed-sequence (Angelopoulos et al.,
    arXiv:2110.01052): P(R(lambda_hat) > alpha) <= delta. Expected: over
    1000 calibration draws of n = 100 the violation frequency is at most
    delta + 3 sqrt(delta (1 - delta) / 1000) = 0.1285. The true risk
    R(lambda) is a Monte Carlo estimate from 100 000 episodes (standard
    error at most 0.0016), so a threshold counts as a violation only if
    its estimated risk exceeds alpha by more than 0.005."""
    delta = 0.1
    rng = np.random.default_rng(5)
    Sp, Ep = episodes(rng, 100_000)
    R = crc.loss_matrix(Sp, Ep, LAMS, EPS).mean(axis=0)
    viol, idx = 0, []
    for _ in range(REPEATS):
        S, E = episodes(rng, 100)
        r = crc.ltt_calibrate(S, E, LAMS, ALPHA, EPS, delta)
        viol += R[r.index] > ALPHA + 0.005
        idx.append(r.index)
    freq = viol / REPEATS
    print(f"LTT violation frequency {freq:.3f}; dreaming threshold chosen in {np.mean(np.array(idx) > 0):.3f} of draws")
    assert freq <= delta + 3 * np.sqrt(delta * (1 - delta) / REPEATS)
    assert np.mean(np.array(idx) > 0) > 0.5  # not vacuous


def test_aci_long_run_rate():
    """Gibbs and Candes (arXiv:2106.00170), Proposition 4.1:
    |mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T)
    for any sequence, as long as the level is respected at the ends
    (err = 0 when alpha_t <= 0, err = 1 when alpha_t >= 1). Here the
    episode law drifts (the error probability at a fixed level doubles
    half-way); expected: the bound holds exactly, since it is a
    telescoping identity and not a statistical statement."""
    alpha, gamma, T = 0.1, 0.01, 5000
    rng = np.random.default_rng(6)
    a, errs = alpha, []
    for t in range(T):
        drift = 1.0 if t < T // 2 else 2.0
        p = min(1.0, max(0.0, a) * drift)  # miscalibrated by the drift factor
        err = 0 if a <= 0 else 1 if a >= 1 else int(rng.random() < p)
        errs.append(err)
        a = crc.aci_update(a, err, alpha, gamma)
    gap = abs(np.mean(errs) - alpha)
    assert gap <= (max(alpha, 1 - alpha) + gamma) / (gamma * T)
