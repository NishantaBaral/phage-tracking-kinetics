"""Can the falling LPS level be read from positions, and does it reveal kdig? Real movies only.

    python phase1_depletion.py

Digestion uses up LPS, so c(t) = 1 - used * A(t) / A(end), where A(t) is the number of
bond-seconds so far, over all particles. Gains happen at kon * c(t) * (N - k). 'used' is
the fraction of LPS gone by the end. It is fitted with D1, kon and kloss by exact maximum
likelihood, which is what EM or an ELBO with exact inference would also reach.
If particles digest from a common stock of S molecules, used = kdig * A(end) / S.
"""
import phase1_hmm as hmm
from phase1_blocks import BlockTracks
from phase1_hmm import PROJECT, PUBLIC, Params, diffusivity, fit_labeled, load_examples, log_likelihood, posterior
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields, replace
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize

BLOCK, BINS = 2, 12


@dataclass
class Depleting(Params):
    used: float = 0.0
    shape: tuple = (0.0,) * BINS  # A(t) / A(end) at the middle of each time bin


def step_tables(p, tracks):
    k = np.arange(p.N + 1)
    gaps = np.arange(tracks.gap.max() + 1)
    P = np.empty((len(gaps), BINS, p.N + 1, p.N + 1))
    for b, a in enumerate(p.shape):
        G = np.diag(p.kon * (1 - p.used * a) * (p.N - k[:-1]), 1) + np.diag(p.kloss * k[1:], -1)
        G[0] = 0
        G -= np.diag(G.sum(axis=1))
        P[:, b] = [expm(G * g * tracks.dt) for g in gaps]
    D = diffusivity(k[1:], p.D1, p.alpha)
    var = (D[:, None] + D)[None] * gaps[:, None, None] * tracks.dt + 2 * p.noise ** 2
    return P[:, :, 1:, 1:], P[1, -1, 1:, 0], var


def step_weights(rows, tracks, P, var):
    v = var[1:tracks.sum_r2.shape[1]].reshape(tracks.sum_r2.shape[1] - 1, -1)
    log_density = -(tracks.sum_r2[rows, 1:] @ (0.5 / v)) - tracks.n_steps[rows, 1:] @ np.log(2 * np.pi * v)
    return P[tracks.gap[rows], tracks.bin[rows]] * np.exp(log_density).reshape(len(rows), *var.shape[1:])


def bond_seconds(count, frame, info):
    """Bond-seconds in each time bin for all particles, scaled up from the labeled fraction."""
    b = np.minimum(frame.frame.to_numpy() * BINS // int(info.n_frames), BINS - 1)
    per_track = frame.groupby('track_id').frame
    seen = len(frame) / (per_track.max() - per_track.min() + 1).sum()
    return np.bincount(b, count, minlength=BINS) * info.dt_s / info.label_fraction / seen


def label_estimate(frame, A):
    """The same quantity straight from known counts: gains per free site over time."""
    k, at = frame.bonds.to_numpy(), frame.frame.to_numpy()
    ok = (np.diff(frame.track_id) == 0) & (np.diff(at) == 1)
    b = (at[:-1] * BINS // 3600)[ok]
    gains = np.bincount(b, np.maximum(np.diff(k), 0)[ok], minlength=BINS)
    free = np.bincount(b, (6 - k[:-1])[ok], minlength=BINS)
    shape = (np.cumsum(A) - A / 2) / A.sum()

    def loss(q):
        rate = np.exp(q[0]) * (1 - q[1] * shape) * free
        return np.inf if (rate <= 0).any() else (rate - gains * np.log(rate)).sum()

    q = minimize(loss, [np.log(gains.sum() / free.sum()), 0.1], method='Nelder-Mead').x
    h = 0.01
    H = np.array([[(loss(q + h * (x + y)) - loss(q + h * (x - y)) - loss(q - h * (x - y)) + loss(q - h * (x + y))) / (4 * h * h)
                   for x in np.eye(2)] for y in np.eye(2)])
    return q[1], np.sqrt(np.linalg.inv(H)[1, 1])


def job(args):
    name, folder, base, info, start = args
    frame = pd.read_parquet(PUBLIC / folder / 'tracks' / f'{name}.parquet').sort_values(['track_id', 'frame']).reset_index(drop=True)
    tracks = BlockTracks(frame, info.dt_s, info.n_frames, BLOCK)
    p = replace(base, **start)
    count = tracks.expand(posterior(p, tracks)[0]) @ np.arange(1, 7)  # ordinary HMM, constant LPS
    A = bond_seconds(count, frame, info)
    tracks.bin = np.minimum(frame.frame.to_numpy()[tracks.anchor] * BINS // int(info.n_frames), BINS - 1)
    hmm.step_tables, hmm.step_weights = step_tables, step_weights
    p = Depleting(**{f.name: getattr(p, f.name) for f in fields(Params)}, shape=tuple((np.cumsum(A) - A / 2) / A.sum()))

    def at(q):
        return replace(p, D1=np.exp(q[0]), kon=np.exp(q[1]), kloss=np.exp(q[2]), used=q[3])

    def loss(q):
        return np.inf if q[3] >= 0.98 else -log_likelihood(at(q), tracks)

    x0 = np.r_[np.log([p.D1, p.kon, p.kloss]), 0.1]
    flat = minimize(lambda q: loss(np.r_[q, 0]), x0[:3], method='Nelder-Mead',
                    options=dict(initial_simplex=np.vstack([x0[:3], x0[:3] + 0.05 * np.eye(3)]), xatol=1e-3, fatol=0.05))
    fit = minimize(loss, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=np.vstack([x0, x0 + np.diag([.05, .1, .1, .2])]), xatol=1e-3, fatol=0.05, maxfev=400))
    step = np.diag([0.01, 0.03, 0.03, 0.05])
    H = np.array([[(loss(fit.x + x + y) - loss(fit.x + x - y) - loss(fit.x - x + y) + loss(fit.x - x - y)) / (4 * x.sum() * y.sum())
                   for x in step] for y in step])
    sd = np.sqrt(np.diag(np.linalg.inv(H)))
    best = at(fit.x)
    row = dict(movie=name, condition=info.condition_id, used=best.used, used_sd=sd[3], gain_in_fit=flat.fun - fit.fun,
               kon=best.kon, kloss=best.kloss, D1=best.D1, kon_flat=np.exp(flat.x[1]), kloss_flat=np.exp(flat.x[2]),
               bond_seconds=A.sum(), converged=fit.success)
    if 'bonds' in frame:
        row['used_labels'], row['used_labels_sd'] = label_estimate(frame, bond_seconds(frame.bonds.to_numpy(), frame, info))
    return row


def main():
    movies, manifest = load_examples()
    base = fit_labeled(movies, manifest)
    jobs = []
    for r in pd.read_csv(PROJECT / 'phase1_hmm_parameters.csv').query("source == 'refit'").itertuples():
        jobs.append((r.movie, 'examples_bonds', base, manifest.loc[r.movie], dict(D1=r.D1, kon=r.kon, kloss=r.kloss)))
    info = pd.read_csv(PUBLIC / 'examples_kinetics' / 'movies.csv').set_index('movie_id')
    start = pd.read_csv(PROJECT / 'phase1_kinetics_check.csv').pivot(index='movie', columns='quantity', values='estimate')
    for m, r in start.iterrows():
        jobs.append((m, 'examples_kinetics', base, info.loc[m], dict(D1=r['D1 vs D_anchor'], kon=r['kon'], kloss=r['koff + kdig'])))
    with ProcessPoolExecutor(6) as pool:
        rows = pd.DataFrame(pool.map(job, jobs))
    truth = pd.read_csv(PUBLIC / 'examples_kinetics' / 'kinetics.csv').rename(columns={'movie_id': 'movie'})
    rows = rows.merge(truth.assign(kloss_true=truth.koff + truth.kdig, kon_true=truth.kon)[['movie', 'kon_true', 'kloss_true', 'kdig']],
                      on='movie', how='left')
    rows['stock'] = rows.kdig * rows.bond_seconds / rows.used
    rows.to_csv(PROJECT / 'phase1_depletion.csv', index=False)
    print(rows.round(5).T.to_string())


if __name__ == '__main__':
    main()
