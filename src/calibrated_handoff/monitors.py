"""Introspection monitors M1-M5 (WP3).

A monitor turns a dream into a score per dreamed step, s_t, that should
rise before the error does. It sees the dream, the state the dream
started from, and the known physical parameters. It never sees the
solver's future, and this module may not import the reality package
(tests/test_monitors.py::test_monitors_do_not_import_reality): the
physics a monitor needs (a budget, a spectrum) is written here from the
equation, on numpy arrays.

A dream is a ``Dream``: the decoded fields of every ensemble member
(M, T, C, *spatial), the start field (C, *spatial), the parameters by
name, and optionally the latent trajectory (M, T, ...).

Scores are standardised with statistics fitted on the training split
only and combined by a maximum (protocol, monitor combination).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-12


@dataclass
class Dream:
    fields: np.ndarray  # (M, T, C, *spatial), physical units
    start: np.ndarray  # (C, *spatial): the true state the dream began from
    params: dict[str, float]
    dt: float  # time per dreamed step
    domain_extent: float
    latents: np.ndarray | None = None  # (M, T, ...)

    @property
    def mean(self) -> np.ndarray:
        return self.fields.mean(axis=0)


def _norm(a: np.ndarray, keep: int) -> np.ndarray:
    """L2 norm over all but the first ``keep`` axes."""
    return np.sqrt((a.reshape(*a.shape[:keep], -1) ** 2).sum(axis=-1))


class EnsembleSpread:
    """M1. Root-mean-square distance of the members from their mean,
    relative to the norm of the mean field."""

    name = "M1_ensemble_spread"

    def score(self, d: Dream) -> np.ndarray:
        if d.fields.shape[0] < 2:
            raise ValueError("ensemble spread needs at least two members")
        dev = _norm(d.fields - d.mean[None], keep=2)  # (M, T)
        return np.sqrt((dev**2).mean(axis=0)) / (_norm(d.mean, keep=1) + EPS)


class StrideConsistency:
    """M2. Discrepancy between one jump of 2k steps and two jumps of k
    steps from the same state, relative to the two-jump field.

    It needs a second dream made by a model trained at twice the stride
    (``coarse``: (T // 2, C, *spatial), frame j at dreamed step 2 (j+1)).
    The score at an odd step repeats the previous even step's value (0
    before the first comparison).
    """

    name = "M2_stride_consistency"

    def score(self, d: Dream, coarse: np.ndarray | None = None) -> np.ndarray:
        if coarse is None:
            raise ValueError("stride consistency needs the dream of a stride-2k model")
        T = d.fields.shape[1]
        fine = d.mean[1::2][: coarse.shape[0]]
        s_even = _norm(coarse[: fine.shape[0]] - fine, keep=1) / (_norm(fine, keep=1) + EPS)
        s = np.zeros(T)
        for j, v in enumerate(s_even):
            s[2 * j + 1 : 2 * j + 3] = v
        return s


def ks_energy_and_power(u: np.ndarray, hyperviscosity: float, L: float) -> tuple[np.ndarray, np.ndarray]:
    """Energy E = (1/2) mean(u^2) and its production rate for
    u_t + u u_x + u_xx + nu u_xxxx = 0 on a periodic interval:

        dE/dt = mean(u_x^2) - nu mean(u_xx^2),

    because the advection term integrates to zero. Derivatives are
    spectral. u: (..., N)."""
    n = u.shape[-1]
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    uh = np.fft.rfft(u, axis=-1) / n
    w = np.where(np.arange(len(k)) == 0, 1.0, 2.0)  # one-sided spectrum weights
    if n % 2 == 0:
        w[-1] = 1.0
    p = np.abs(uh) ** 2 * w
    energy = 0.5 * p.sum(axis=-1)
    power = (k**2 * p).sum(axis=-1) - hyperviscosity * (k**4 * p).sum(axis=-1)
    return energy, power


class BudgetResidual:
    """M3. Violation of the energy balance implied by the known
    viscosity, on the ensemble-mean dream of a KS episode:

        r_t = | E_t - E_{t-1} - dt (P_t + P_{t-1}) / 2 | / E_0,

    with E_0 the energy of the true start state. The trapezoid rule over
    one dreamed step is not exact even for the true solution (a dreamed
    step spans several solver steps), so the score has a nonzero
    baseline on true data; the standardisation on the training split
    removes it. Only the KS budget is implemented.
    """

    name = "M3_budget_residual"

    def score(self, d: Dream) -> np.ndarray:
        if "hyperviscosity" not in d.params or d.start.ndim != 2:
            raise NotImplementedError("the budget residual is implemented for the 1D KS reality only")
        nu = d.params["hyperviscosity"]
        traj = np.concatenate([d.start[None, 0], d.mean[:, 0]])  # (T + 1, N)
        E, P = ks_energy_and_power(traj.astype(np.float64), nu, d.domain_extent)
        return np.abs(E[1:] - E[:-1] - d.dt * 0.5 * (P[1:] + P[:-1])) / (E[0] + EPS)


def _spectrum(u: np.ndarray, ndim: int) -> np.ndarray:
    """Power per wavenumber (1D) or per integer wavenumber shell (2D,
    square grid) over the last ``ndim`` axes."""
    if ndim == 1:
        return np.abs(np.fft.rfft(u, axis=-1)) ** 2
    n = u.shape[-1]
    p = np.abs(np.fft.fft2(u, axes=(-2, -1))) ** 2
    k = np.fft.fftfreq(n, 1.0 / n)
    shell = np.rint(np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)).astype(int)
    out = np.zeros(u.shape[:-2] + (n // 2 + 1,))
    for s in range(n // 2 + 1):
        out[..., s] = p[..., shell == s].sum(axis=-1)
    return out


class SpectrumDrift:
    """M4. Departure of the dreamed spectrum from the spectrum of the
    true state the dream started from: root-mean-square difference of
    log10 power over the retained (2/3-rule) shells, on the ensemble
    mean."""

    name = "M4_spectrum_drift"

    def score(self, d: Dream) -> np.ndarray:
        ndim = d.start.ndim - 1
        ref = _spectrum(d.start.astype(np.float64), ndim).sum(axis=0)
        cur = _spectrum(d.mean.astype(np.float64), ndim).sum(axis=1)  # (T, shells)
        keep = slice(1, max(2, (d.start.shape[-1] // 3)))
        diff = np.log10(cur[:, keep] + EPS) - np.log10(ref[keep] + EPS)[None]
        return np.sqrt((diff**2).mean(axis=1))


@dataclass
class LatentMahalanobis:
    """M5. Mahalanobis distance of a pooled latent feature (the mean
    over space of every latent channel, averaged over members) from a
    Gaussian fitted on latents of the training split. Written from the
    textbook definition; no code from another project."""

    name: str = "M5_latent_mahalanobis"
    mean_: np.ndarray | None = None
    prec_: np.ndarray | None = None
    ridge: float = 1e-6

    @staticmethod
    def features(latents: np.ndarray) -> np.ndarray:
        """(M, T, C, *spatial) -> (T, C)."""
        z = latents.mean(axis=0)
        return z.reshape(*z.shape[:2], -1).mean(axis=-1)

    def fit(self, train_features: np.ndarray) -> "LatentMahalanobis":
        """train_features: (n, C), from encodings of true training states."""
        f = np.asarray(train_features, dtype=np.float64)
        self.mean_ = f.mean(axis=0)
        cov = np.cov(f, rowvar=False) + self.ridge * np.eye(f.shape[1])
        self.prec_ = np.linalg.inv(cov)
        return self

    def score(self, d: Dream) -> np.ndarray:
        if self.mean_ is None:
            raise ValueError("fit the Gaussian on the training split first")
        if d.latents is None:
            raise ValueError("this dream carries no latents")
        x = self.features(d.latents).astype(np.float64) - self.mean_
        return np.sqrt(np.einsum("tc,cd,td->t", x, self.prec_, x))


@dataclass
class Combiner:
    """Maximum of standardised scores. ``fit`` takes scores computed on
    dreams of the *training* split only; calibration, selection and test
    episodes never touch these statistics."""

    names: list[str]
    mu: dict[str, float] = field(default_factory=dict)
    sigma: dict[str, float] = field(default_factory=dict)

    def fit(self, train_scores: dict[str, np.ndarray]) -> "Combiner":
        for n in self.names:
            s = np.asarray(train_scores[n], dtype=np.float64)
            self.mu[n], self.sigma[n] = float(s.mean()), float(s.std() + EPS)
        return self

    def standardise(self, name: str, s: np.ndarray) -> np.ndarray:
        return (np.asarray(s, dtype=np.float64) - self.mu[name]) / self.sigma[name]

    def combine(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        return np.max(np.stack([self.standardise(n, scores[n]) for n in self.names]), axis=0)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` for the binary ``label``
    (rank statistic with ties averaged); nan if one class is empty."""
    from scipy.stats import rankdata

    s, y = np.asarray(score).ravel(), np.asarray(label).ravel().astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
