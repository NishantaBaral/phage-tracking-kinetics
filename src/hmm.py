"""Switching-diffusion HMM for an observed track.

fit_labeled learns shared motion parameters. fit_unlabeled adapts the movie
scale and two identifiable rates to positions. posterior returns marginal
counts, changes and particle mobility weights using the whole trajectory.
"""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

NOISE_UM = 0.026  # Standard camera noise in micrometers
MULTIPLIER_GRID = np.linspace(-2.1, 2.1, 7)  # standard deviations of log multiplier
END_MARGIN = 3    # a track last seen this close to the movie end may simply be unfinished


def diffusivity(k, D1, alpha):
    return D1 / (1 + alpha * (np.asarray(k) - 1))


@dataclass
class Params:
    D1: float
    alpha: float
    kon: float
    kloss: float
    start: np.ndarray  # probability of each count 1..N at the first observation
    N: int = 6
    noise: float = NOISE_UM
    spread: float = 0.0  # particle-to-particle sd of log diffusivity

    def particles(self):
        """(log weight, parameters) for each value of the per-particle multiplier."""
        if self.spread == 0:
            return [(0.0, self)]
        weight = np.exp(-MULTIPLIER_GRID ** 2 / 2)
        return [(np.log(w), replace(self, D1=self.D1 * np.exp(self.spread * z), spread=0.0))
                for w, z in zip(weight / weight.sum(), MULTIPLIER_GRID)]


class Tracks:
    """Observations sorted by track and frame, arranged to step through all tracks at once."""

    def __init__(self, frame, dt, n_frames):
        track, at = frame.track_id.to_numpy(), frame.frame.to_numpy()
        if not ((np.diff(track) > 0) | ((np.diff(track) == 0) & (np.diff(at) > 0))).all():
            raise ValueError('Sort by track and frame, with one observation per frame.')
        first = np.flatnonzero(np.r_[True, np.diff(track) != 0])
        length = np.diff(np.r_[first, len(frame)])
        order = np.argsort(-length, kind='stable')
        self.first, self.length = first[order], length[order]
        self.active = (self.length[:, None] > np.arange(self.length[0])).sum(axis=0)
        self.gap = np.diff(at, prepend=at[0])
        self.gap[first] = 0
        self.r2 = np.diff(frame.x_um, prepend=0) ** 2 + np.diff(frame.y_um, prepend=0) ** 2
        self.left = at[self.first + self.length - 1] < n_frames - 1 - END_MARGIN
        self.dt, self.size = dt, len(frame)


def step_tables(p, tracks):
    """Transition probabilities and 2D Gaussian variances for every gap length."""
    if hasattr(p, "time_tables"):
        return p.time_tables(tracks)
    k = np.arange(p.N + 1)
    G = np.diag(p.kon * (p.N - k[:-1]), 1) + np.diag(p.kloss * k[1:], -1)
    G[0] = 0
    G -= np.diag(G.sum(axis=1))
    D = diffusivity(k[1:], p.D1, p.alpha)
    gaps = np.arange(tracks.gap.max() + 1)
    P = np.array([expm(G * g * tracks.dt) for g in gaps])
    # A change inside the interval is represented by the average of the two diffusivities.
    var = (D[:, None] + D)[None] * gaps[:, None, None] * tracks.dt + 2 * p.noise ** 2
    return P[:, 1:, 1:], P[1, 1:, 0], var


def step_weights(rows, tracks, P, var):
    if hasattr(tracks, "block_weights"):
        return tracks.block_weights(rows, P, var)
    g = tracks.gap[rows]
    v = var[g]
    return P[g] * np.exp(-tracks.r2[rows, None, None] / (2 * v)) / (2 * np.pi * v)


def forward(p, tracks):
    """Filter every track. Returns one log likelihood per track."""
    P, leave, var = step_tables(p, tracks)
    f = np.empty((tracks.size, p.N))
    f[tracks.first] = p.start
    logl = np.zeros(len(tracks.first))
    for depth in range(1, tracks.length[0]):
        rows = tracks.first[:tracks.active[depth]] + depth
        new = np.einsum('ni,nij->nj', f[rows - 1], step_weights(rows, tracks, P, var))
        total = new.sum(axis=1)
        logl[:len(rows)] += np.log(total)
        f[rows] = new / total[:, None]
    last = tracks.first + tracks.length - 1
    terminal = np.where(tracks.left[:, None], leave, 1.0)
    logl += np.log((f[last] * terminal).sum(axis=1))
    return logl, f, terminal, (P, var)


def log_likelihood(p, tracks):
    return np.logaddexp.reduce([w + forward(q, tracks)[0] for w, q in p.particles()]).sum()


def posterior(p, tracks):
    """Count probabilities at each observation, gain/loss probabilities for the step into it,
    and each particle's probability of every diffusivity multiplier."""
    parts = [(w, *smooth(q, tracks)) for w, q in p.particles()]
    logl = np.array([w + l for w, l, _, _ in parts])
    weight = np.exp(logl - np.logaddexp.reduce(logl))
    track = np.empty(tracks.size, dtype=int)
    for i, (a, n) in enumerate(zip(tracks.first, tracks.length)):
        track[a:a + n] = i
    gamma = sum(w[track, None] * part[2] for w, part in zip(weight, parts))
    change = sum(w[track, None] * part[3] for w, part in zip(weight, parts))
    return gamma, change, weight


def smooth(p, tracks):
    """Forward-backward for one diffusivity multiplier."""
    logl, f, b, (P, var) = forward(p, tracks)
    gamma = np.empty_like(f)
    change = np.zeros((tracks.size, 2))
    b = b / b.sum(axis=1, keepdims=True)
    for depth in range(tracks.length[0] - 1, -1, -1):
        n = tracks.active[depth]
        rows = tracks.first[:n] + depth
        g = f[rows] * b[:n]
        gamma[rows] = g / g.sum(axis=1, keepdims=True)
        if depth:
            down = step_weights(rows, tracks, P, var) * b[:n, None, :]
            joint = f[rows - 1][:, :, None] * down
            total = joint.sum(axis=(1, 2))
            change[rows, 0] = np.triu(joint, 1).sum(axis=(1, 2)) / total
            change[rows, 1] = np.tril(joint, -1).sum(axis=(1, 2)) / total
            back = down.sum(axis=2)
            b[:n] = back / back.sum(axis=1, keepdims=True)
    return logl, gamma, change


def fit_labeled(movies, manifest, N=6):
    """Parameters from known counts. Each movie gets its own D1 and all share alpha, because
    pooling movies with different D1 distorts alpha. The returned D1 is the geometric mean."""
    steps, jumps, ends, variances = [], {}, np.zeros(N), []
    start = np.full(N, 0.5)
    for name, frame in movies.items():
        info = manifest.loc[name]
        tracks = Tracks(frame, info.dt_s, info.n_frames)
        k = frame.bonds.to_numpy()
        start += np.bincount(k[tracks.first] - 1, minlength=N)
        np.add.at(ends, k[(tracks.first + tracks.length - 1)[tracks.left]] - 1, 1)
        rows = np.flatnonzero(tracks.gap)
        table = jumps.setdefault(info.dt_s, (tracks, np.zeros((20, N, N))))[1]
        np.add.at(table, (tracks.gap[rows], k[rows - 1] - 1, k[rows] - 1), 1)
        same = rows[(tracks.gap[rows] == 1) & (k[rows] == k[rows - 1])]
        msd = pd.Series(tracks.r2[same]).groupby(k[same]).agg(['size', 'mean'])
        # Spread of each particle's mean relative step, beyond what finite sampling explains.
        relative = pd.Series(tracks.r2[same] / msd['mean'].loc[k[same]].to_numpy())
        each = relative.groupby(frame.track_id.to_numpy()[same]).agg(['size', 'mean', 'var'])
        each = each[each['size'] >= 200]
        variances.append(each['mean'].var() - (each['var'] / each['size']).mean())
        steps.append(msd.assign(dt=info.dt_s, movie=len(steps)))
    steps = pd.concat(steps)

    def motion(q):
        D = diffusivity(steps.index.to_numpy(), np.exp(q[1:])[steps.movie], np.exp(q[0]))
        expected = 4 * D * steps.dt + 4 * NOISE_UM ** 2
        return (steps['size'] * (np.log(expected) + steps['mean'] / expected)).sum()

    q = minimize(motion, np.log([0.8] + [0.4] * len(movies)), method='Nelder-Mead').x
    base = Params(np.exp(q[1:].mean()), np.exp(q[0]), 0.01, 0.01, start / start.sum(), N,
                  spread=np.sqrt(max(np.mean(variances), 0)))

    def kinetics(q):
        p = replace(base, kon=np.exp(q[0]), kloss=np.exp(q[1]))
        total = 0
        for tracks, table in jumps.values():
            P, leave, _ = step_tables(p, tracks)
            total -= (table[:len(P)] * np.log(np.maximum(P, 1e-300))).sum() + (ends * np.log(leave)).sum()
        return total

    kon, kloss = np.exp(minimize(kinetics, np.log([0.01, 0.01]), method='Nelder-Mead').x)
    return replace(base, kon=kon, kloss=kloss)


def fit_unlabeled(p, tracks):
    """Refit D1 and the two rates to positions alone. alpha and the start distribution stay fixed."""
    def loss(q):
        D1, kon, kloss = np.exp(q)
        return -log_likelihood(replace(p, D1=D1, kon=kon, kloss=kloss), tracks)

    x0 = np.log([p.D1, p.kon, p.kloss])
    simplex = np.vstack([x0, x0 + 0.3 * np.eye(3)])
    fit = minimize(loss, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex, xatol=2e-3, fatol=0.1, maxfev=250))
    if not fit.success:
        print('  warning: fit stopped early:', fit.message)
    D1, kon, kloss = np.exp(fit.x)
    return replace(p, D1=D1, kon=kon, kloss=kloss)
