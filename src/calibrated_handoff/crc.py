"""Conformal risk control on the stopping time (WP4).

Notation follows section 3 of the paper. An episode has a monitor score
s_t and an error e_t for dreamed steps t = 1..H (arrays index t - 1).
The threshold grid is Lambda = {lambda_1 < ... < lambda_m}; grid index 0
is the *solver-only action*: nothing is dreamed, tau = 0 and the loss
is 0 whatever the numeric value stored there (conventionally -inf). For
every other grid point

    tau_lambda = min(H, min{t >= 1 : s_t > lambda}),
    L(lambda)  = 1[ max_{1 <= t <= tau_lambda} e_t > eps ].

Raising lambda can only delay the stop, the prefix grows, and L is
non-decreasing on the grid. With exchangeable calibration and test
episodes,

    lambda_hat = max{ lambda in Lambda :
                      n/(n+1) R_hat_n(lambda) + 1/(n+1) <= alpha }

(lambda_1 if the set is empty) satisfies E[L_{n+1}(lambda_hat)] <= alpha
(paper Theorem 1 and appendix A; the non-decreasing, finite-grid form of
Angelopoulos et al., arXiv:2208.02814, Theorem 1). The proof needs the
monotonicity, so ``calibrate_from_losses`` refuses a loss matrix that is
not monotone instead of returning a threshold with no guarantee.

Note on the handed state: the loss covers the prefix up to and including
tau, the first step whose score exceeded the threshold. Handing the
solver the last state that passed (tau - 1) is covered by the same
bound, because its prefix is shorter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class NonMonotoneLossError(AssertionError):
    """The loss is not non-decreasing along the grid: the CRC bound does
    not apply and no threshold may be issued."""


@dataclass(frozen=True)
class CRCResult:
    lam_hat: float
    index: int  # position of lam_hat in the grid; 0 is the solver-only action
    risk_hat: float  # empirical risk R_hat_n(lam_hat) on the calibration set
    n: int
    alpha: float
    risks: np.ndarray  # R_hat_n over the whole grid


def stopping_time(s: np.ndarray, lam: float, H: int | None = None) -> int:
    """tau = min(H, first t >= 1 with s_t > lam); s[t - 1] is s_t.

    This is the rule for a dreaming grid point. The solver-only action
    (grid index 0) has tau = 0 by definition and does not call this.
    """
    s = np.asarray(s)
    H = len(s) if H is None else int(H)
    over = np.nonzero(s[:H] > lam)[0]
    return int(over[0]) + 1 if over.size else H


def episode_loss(err: np.ndarray, tau: int, eps: float) -> int:
    """1 if the error exceeded eps anywhere on the prefix 1..tau.
    The maximum over the empty prefix (tau = 0) is 0."""
    if tau <= 0:
        return 0
    return int(np.max(np.asarray(err)[:tau]) > eps)


def loss_matrix(S: np.ndarray, E: np.ndarray, lams: np.ndarray, eps: float, H: int | None = None, kind: str = "prefix_max") -> np.ndarray:
    """Losses of n episodes on the grid, shape (n, m), column 0 all zero.

    ``kind="prefix_max"`` is the paper's loss. ``kind="endpoint"`` judges
    only the state at tau, 1[e_tau > eps]; it is *not* monotone in lambda
    (the error can dip back under eps) and exists so that the
    falsification test has a realistic wrong loss to feed the calibrator.
    """
    S = np.asarray(S, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    lams = np.asarray(lams, dtype=np.float64)
    if S.shape != E.shape or S.ndim != 2:
        raise ValueError("S and E must both have shape (episodes, H)")
    H = S.shape[1] if H is None else int(H)
    S, E = S[:, :H], E[:, :H]
    if np.any(np.diff(lams) <= 0):
        raise ValueError("the grid must be strictly increasing")
    # first t with s_t > lam  <=>  first t with running-max(s)_t > lam, so
    # tau - 1 is the number of steps whose running max is still <= lam.
    cs = np.maximum.accumulate(S, axis=1)
    taus = np.empty((S.shape[0], len(lams)), dtype=np.int64)
    for a in range(0, S.shape[0], 1024):  # chunked: (episodes, H, m) booleans
        below = (cs[a : a + 1024, :, None] <= lams[None, None, :]).sum(axis=1)
        taus[a : a + 1024] = np.minimum(H, below + 1)
    if kind == "prefix_max":
        judged = np.maximum.accumulate(E, axis=1)
    elif kind == "endpoint":
        judged = E
    else:
        raise ValueError(f"unknown loss kind {kind!r}")
    L = (np.take_along_axis(judged, taus - 1, axis=1) > eps).astype(np.int8)
    L[:, 0] = 0  # solver-only action
    return L


def assert_monotone(L: np.ndarray) -> None:
    bad = np.nonzero((np.diff(L.astype(np.int16), axis=1) < 0).any(axis=1))[0]
    if bad.size:
        raise NonMonotoneLossError(
            f"loss decreases along the threshold grid for {bad.size} of {L.shape[0]} episodes "
            f"(first: episode {int(bad[0])}); the CRC bound needs a non-decreasing loss"
        )


def calibrate_from_losses(L: np.ndarray, lams: np.ndarray, alpha: float) -> CRCResult:
    """The calibration rule on a loss matrix (n, m) with values in {0, 1}."""
    L = np.asarray(L)
    lams = np.asarray(lams, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] != len(lams):
        raise ValueError("L must have shape (episodes, len(lams))")
    if not np.isin(L, (0, 1)).all():
        raise ValueError("losses must be 0 or 1")
    if L[:, 0].any():
        raise ValueError("the solver-only action (grid index 0) must have loss 0")
    assert_monotone(L)
    n = L.shape[0]
    risks = L.mean(axis=0)
    feasible = np.nonzero(n / (n + 1) * risks + 1.0 / (n + 1) <= alpha)[0]
    j = int(feasible.max()) if feasible.size else 0
    return CRCResult(lam_hat=float(lams[j]), index=j, risk_hat=float(risks[j]), n=n, alpha=float(alpha), risks=risks)


def calibrate_crc(S: np.ndarray, E: np.ndarray, lams: np.ndarray, alpha: float, eps: float, H: int | None = None) -> CRCResult:
    """lambda_hat from n calibration episodes: scores S and errors E of
    shape (n, H), the grid (solver-only action first), the risk level
    and the tolerance."""
    return calibrate_from_losses(loss_matrix(S, E, lams, eps, H), lams, alpha)


def ltt_calibrate(S: np.ndarray, E: np.ndarray, lams: np.ndarray, alpha: float, eps: float, delta: float, H: int | None = None) -> CRCResult:
    """Learn-then-Test with fixed-sequence testing (Angelopoulos et al.,
    arXiv:2110.01052): P( R(lambda_hat) <= alpha ) >= 1 - delta over the
    calibration draw, for i.i.d. episodes.

    The hypotheses H_j: R(lambda_j) > alpha are tested in grid order,
    least risky first, each at level delta with the exact binomial tail
    p_j = P( Bin(n, alpha) <= n R_hat_n(lambda_j) ), and testing stops at
    the first failure. Fixed-sequence testing controls the family-wise
    error at delta without a multiplicity correction. Grid index 0 has
    risk 0 by construction and needs no test. The paper states this
    variant but does not claim it as its theorem.
    """
    from scipy.stats import binom

    L = loss_matrix(S, E, lams, eps, H)
    assert_monotone(L)
    n = L.shape[0]
    counts = L.sum(axis=0)
    rejected = binom.cdf(counts[1:], n, alpha) <= delta
    # last grid point before the first hypothesis that is not rejected
    j = int(rejected.size if rejected.all() else np.argmin(rejected))
    risks = counts / n
    return CRCResult(lam_hat=float(np.asarray(lams)[j]), index=j, risk_hat=float(risks[j]), n=n, alpha=float(alpha), risks=risks)


def aci_update(alpha_t: float, err_t: int, alpha: float, gamma: float) -> float:
    """Adaptive conformal inference step (Gibbs and Candes,
    arXiv:2106.00170): alpha_{t+1} = alpha_t + gamma (alpha - err_t).

    ``alpha_t`` is the working level at which the next threshold is
    calibrated, ``err_t`` the realised loss of the episode just run. No
    exchangeability is assumed; the long-run loss rate is pinned to
    alpha by the telescoping identity
    sum_t (alpha - err_t) = (alpha_{T+1} - alpha_1) / gamma,
    provided the caller plays safe (loss 0) whenever alpha_t <= 0 and
    may fail freely only while alpha_t >= 1. This is the drift variant,
    not a corollary of the CRC theorem.
    """
    return float(alpha_t + gamma * (alpha - err_t))
