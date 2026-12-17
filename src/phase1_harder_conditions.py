"""How well would the HMM do on C05 (high noise) and C11 (5 s frames)? Real labeled movies only.

    python phase1_harder_conditions.py

C05: add camera error to the labeled movies, matching levels measured in the real C05 movies
(0.040 to 0.076 um, 0.057 typical). C11: keep every fifth frame. True counts give real scores.
'Path-averaged' sums over all the ways the count could change between two frames, instead of
using the average of the two end diffusivities.
"""
import phase1_hmm as hmm
from phase1_condition import camera_error
from phase1_hmm import PROJECT, NOISE_UM, Tracks, diffusivity, fit_labeled, fit_unlabeled, load_examples, posterior
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from scipy.linalg import expm

GRID, MERGE, SUBSTEP = 480, 6, 0.25  # fine grid for the calculation, merged for the likelihood
plain_tables, plain_weights = hmm.step_tables, hmm.step_weights


@lru_cache(maxsize=4)
def path_tables(kon, kloss, alpha, N, dt, max_gap):
    """For each gap and start count: joint chance of the end count and the accumulated variance (D1 = 1)."""
    k = np.arange(N + 1)
    G = np.diag(kon * (N - k[:-1]), 1) + np.diag(kloss * k[1:], -1)
    G[0] = 0
    G -= np.diag(G.sum(axis=1))
    d = 2 * diffusivity(k[1:], 1.0, alpha)
    W, V = np.zeros((max_gap + 1, N * N, GRID // MERGE)), np.ones((max_gap + 1, GRID // MERGE))
    for gap in range(1, max_gap + 1):
        T = gap * dt
        steps = int(round(T / SUBSTEP))
        P = expm(G * T / steps)[1:, 1:]
        width = (d[0] - d[-1]) * T / (0.9 * GRID)  # spare room, so nothing spills off the top
        shift = (d - d[-1]) * T / steps / width  # bins gained per substep in each state
        table = np.zeros((N, N, GRID))
        table[np.arange(N), np.arange(N), 0] = 1

        def move(table, amount):
            out = np.zeros_like(table)
            for j, s in enumerate(amount):
                whole, part = int(s), s - int(s)
                out[:, j, whole:] += (1 - part) * table[:, j, :GRID - whole]
                out[:, j, whole + 1:] += part * table[:, j, :GRID - whole - 1]
            return out

        for _ in range(steps):
            table = move(np.einsum('ajv,jk->akv', move(table, shift / 2), P), shift / 2)
        assert np.allclose(table.sum(axis=2), expm(G * T)[1:, 1:], atol=1e-6)
        W[gap] = table.reshape(N * N, -1, MERGE).sum(axis=2)
        V[gap] = (d[-1] * T + width * np.arange(GRID)).reshape(-1, MERGE).mean(axis=1)
    return W, V


def averaged_tables(p, tracks):
    W, V = path_tables(p.kon, p.kloss, p.alpha, p.N, tracks.dt, int(tracks.gap.max()))
    _, leave, _ = plain_tables(p, tracks)
    return W, leave, p.D1 * V + 2 * p.noise ** 2


def averaged_weights(rows, tracks, W, var):
    N = int(np.sqrt(W.shape[1]))
    out, g = np.empty((len(rows), N * N)), tracks.gap[rows]
    for gap in np.unique(g):
        at = g == gap
        out[at] = np.exp(-tracks.r2[rows[at], None] / (2 * var[gap])) / (2 * np.pi * var[gap]) @ W[gap].T
    return out.reshape(-1, N, N)


def thin(frame, keep=5):
    f = frame[frame.frame % keep == 0]
    f = f.assign(frame=f.frame // keep)
    return f[f.groupby('track_id').frame.transform('size') >= 5].reset_index(drop=True)


def job(args):
    name, case, method, movies, manifest = args
    train = {m: f for m, f in movies.items() if m != name}
    info, frame = manifest.loc[name], movies[name]
    p = fit_labeled(train, manifest)
    dt, n_frames = info.dt_s, int(info.n_frames)
    if case.startswith('noise'):
        sigma = float(case.split()[1])
        rng = np.random.default_rng(157)
        add = np.sqrt(sigma ** 2 - NOISE_UM ** 2)
        frame = frame.assign(x_um=frame.x_um + rng.normal(0, add, len(frame)), y_um=frame.y_um + rng.normal(0, add, len(frame)))
        if method == 'noise measured':
            p = replace(p, noise=camera_error(frame))
    elif case == '5 s frames':
        start = sum(np.bincount(thin(f).groupby('track_id').bonds.first() - 1, minlength=6) for f in train.values()) + 0.5
        p = replace(p, start=start / start.sum())
        full, frame = frame, thin(frame)
        dt, n_frames = 5.0, n_frames // 5
        if method == 'path-averaged':
            hmm.step_tables, hmm.step_weights = averaged_tables, averaged_weights
        elif method == 'all 1 s frames used':  # what the skipped frames would have added
            q = fit_unlabeled(fit_labeled(train, manifest), Tracks(full, 1.0, 3600))
            g = posterior(q, Tracks(full, 1.0, 3600))[0]
            key = pd.MultiIndex.from_frame(full[['track_id', 'frame']])
            at = key.get_indexer(pd.MultiIndex.from_arrays([frame.track_id, frame.frame * 5]))
            return summary(name, case, method, g[at], frame, q)
    tracks = Tracks(frame, dt, n_frames)
    fit = fit_unlabeled(p, tracks)
    result = summary(name, case, method, posterior(fit, tracks)[0], frame, fit)
    hmm.step_tables, hmm.step_weights = plain_tables, plain_weights
    return result


def summary(name, case, method, gamma, frame, fit):
    k = frame.bonds.to_numpy()
    error = np.abs(gamma.argmax(axis=1) + 1 - k)
    common = np.bincount(k).max()
    return dict(movie=name, case=case, method=method, positions=len(k), exact=(error == 0).sum(), within_one=(error <= 1).sum(),
                absolute_error=error.sum(), confidence=gamma.max(axis=1).sum(), most_common=common,
                noise=fit.noise, D1=fit.D1, kon=fit.kon, kloss=fit.kloss)


def main(only=None):
    movies, manifest = load_examples()
    cases = [('as recorded', 'HMM')]
    cases += [(f'noise {s}', m) for s in (0.057, 0.076) for m in ('noise ignored', 'noise measured')]
    cases += [('5 s frames', m) for m in ('HMM', 'path-averaged', 'all 1 s frames used')]
    if only:
        cases = [c for c in cases if c[1] == only]
    with ProcessPoolExecutor(9) as pool:
        rows = pd.DataFrame(pool.map(job, [(n, c, m, movies, manifest) for c, m in cases for n in movies]))
    if only:  # keep the other saved results and their order
        old = pd.read_csv(PROJECT / 'phase1_harder_conditions.csv')
        old.loc[old.method == only, rows.columns] = rows.to_numpy()
        rows = old.infer_objects()
    truth = pd.read_csv(PROJECT / 'phase1_hmm_parameters.csv').query("source == 'true (reference)'").set_index('movie')
    for q in ['D1', 'kon', 'kloss']:
        rows[f'{q}_vs_labels'] = rows[q] / truth.loc[rows.movie, q].to_numpy()
    rows.to_csv(PROJECT / 'phase1_harder_conditions.csv', index=False)
    s = rows.groupby(['case', 'method'], sort=False)[['positions', 'exact', 'within_one', 'absolute_error', 'confidence', 'most_common']].sum()
    print(s.drop(columns='positions').div(s.positions, axis=0).round(4).to_string(), '\n')
    rows['share'] = rows.exact / rows.positions
    print(rows[['movie', 'case', 'method', 'share', 'noise', 'D1_vs_labels', 'kon_vs_labels', 'kloss_vs_labels']].round(3).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
