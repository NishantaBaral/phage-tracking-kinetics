"""Switching Kalman smoother: hidden true position and hidden bond count, seen through camera error.

    python phase1_kalman.py

For every possible count the filter keeps a Gaussian belief about the true position. Each step
considers all 36 pairs of counts, then merges them back to one Gaussian per count (the usual
second-order merging). Going backward, the chance of the earlier count given the later one
already includes the later camera position. Without camera error this is exactly the HMM.

Test: labeled movies with camera error added. 0.15 and 0.30 um are far beyond any real movie
in the challenge. They show whether the method pays off when camera error is large.
"""
from observations import camera_error
from paths import PROJECT
from hmm import NOISE_UM, Tracks, fit_labeled, fit_unlabeled, posterior, step_tables
from phase0_kl_mixture import load_examples
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.optimize import minimize

LEVELS = [NOISE_UM, 0.057, 0.076, 0.15, 0.30]


def kalman_filter(p, tracks, xy, keep=False):
    """Log likelihood of each track, final count chances and, if asked, the backward kernels."""
    P, leave, V = step_tables(replace(p, noise=0.0), tracks)
    r = p.noise ** 2
    count = len(tracks.first)
    w = np.tile(p.start, (count, 1))
    m = np.repeat(xy[tracks.first][:, None], p.N, axis=1)
    s = np.full((count, p.N), r)
    logl = np.zeros(count)
    back = np.empty((tracks.size, p.N, p.N), dtype=np.float32) if keep else None
    for depth in range(1, tracks.length[0]):
        n = tracks.active[depth]
        rows = tracks.first[:n] + depth
        g = tracks.gap[rows]
        ahead = s[:n, :, None] + V[g]                      # position variance before seeing the frame
        S = ahead + r
        miss = xy[rows][:, None] - m[:n]                   # surprise for each earlier count
        d2 = (miss ** 2).sum(axis=2)[:, :, None]
        joint = w[:n, :, None] * P[g] * np.exp(-d2 / (2 * S)) / (2 * np.pi * S)
        total = joint.sum(axis=(1, 2))
        logl[:n] += np.log(total)
        now = joint.sum(axis=1)
        cond = joint / now[:, None]                        # earlier count given the new one
        K = ahead / S
        mean = m[:n, :, None] + K[..., None] * miss[:, :, None]
        new = (cond[..., None] * mean).sum(axis=1)
        spread = ((mean - new[:, None]) ** 2).sum(axis=3) / 2
        s[:n] = (cond * (K * r + spread)).sum(axis=1)
        m[:n] = new
        w[:n] = now / total[:, None]
        if keep:
            back[rows] = cond
    terminal = np.where(tracks.left[:, None], leave, 1.0)
    end = w * terminal
    logl += np.log(end.sum(axis=1))
    return logl, end / end.sum(axis=1, keepdims=True), back


def log_likelihood(p, tracks, xy):
    return np.logaddexp.reduce([w + kalman_filter(q, tracks, xy)[0] for w, q in p.particles()]).sum()


def smooth(p, tracks, xy):
    """Chance of each count at every position, given the whole track."""
    logs, parts = [], []
    for w, q in p.particles():
        logl, now, back = kalman_filter(q, tracks, xy, keep=True)
        gamma = np.empty((tracks.size, p.N))
        for depth in range(tracks.length[0] - 1, -1, -1):
            n = tracks.active[depth]
            rows = tracks.first[:n] + depth
            gamma[rows] = now[:n]
            if depth:
                now[:n] = (back[rows] * now[:n, None]).sum(axis=2)
        logs.append(w + logl)
        parts.append(gamma)
    weight = np.exp(np.array(logs) - np.logaddexp.reduce(logs))
    track = np.empty(tracks.size, dtype=int)
    for i, (a, n) in enumerate(zip(tracks.first, tracks.length)):
        track[a:a + n] = i
    return sum(w[track, None] * g for w, g in zip(weight, parts))


def refit(p, tracks, xy):
    """D1, kon and kloss by maximum likelihood, starting from the HMM's answer."""
    def loss(q):
        return -log_likelihood(replace(p, D1=np.exp(q[0]), kon=np.exp(q[1]), kloss=np.exp(q[2])), tracks, xy)
    x0 = np.log([p.D1, p.kon, p.kloss])
    fit = minimize(loss, x0, method='Nelder-Mead', options=dict(
        initial_simplex=np.vstack([x0, x0 + 0.08 * np.eye(3)]), xatol=3e-3, fatol=0.1, maxfev=120))
    D1, kon, kloss = np.exp(fit.x)
    return replace(p, D1=D1, kon=kon, kloss=kloss), fit.success


def job(args):
    name, sigma, movies, manifest = args
    frame, info = movies[name], manifest.loc[name]
    p = fit_labeled({m: f for m, f in movies.items() if m != name}, manifest)
    rng = np.random.default_rng(157)
    add = np.sqrt(max(sigma ** 2 - NOISE_UM ** 2, 0))
    frame = frame.assign(x_um=frame.x_um + rng.normal(0, add, len(frame)), y_um=frame.y_um + rng.normal(0, add, len(frame)))
    if sigma > NOISE_UM:
        p = replace(p, noise=camera_error(frame))
    tracks, xy = Tracks(frame, info.dt_s, info.n_frames), frame[['x_um', 'y_um']].to_numpy()
    hmm = fit_unlabeled(p, tracks)
    kalman, done = refit(hmm, tracks, xy)
    k = frame.bonds.to_numpy()
    rows = []
    for method, gamma, fit in [('HMM', posterior(hmm, tracks)[0], hmm), ('Switching Kalman smoother', smooth(kalman, tracks, xy), kalman)]:
        guess = gamma.argmax(axis=1) + 1
        rows.append(dict(movie=name, sigma=sigma, method=method, positions=len(k), exact=(guess == k).sum(),
                         absolute_error=np.abs(guess - k).sum(), bits=-np.log2(gamma[np.arange(len(k)), k - 1] + 1e-12).sum(),
                         noise=fit.noise, D1=fit.D1, kon=fit.kon, kloss=fit.kloss, converged=done))
    return rows


def main():
    movies, manifest = load_examples()
    with ProcessPoolExecutor(8) as pool:
        rows = pd.DataFrame(sum(pool.map(job, [(m, s, movies, manifest) for s in LEVELS[::-1] for m in movies]), []))
    truth = pd.read_csv(PROJECT / 'phase1_hmm_parameters.csv').query("source == 'true (reference)'").set_index('movie')
    for q in ['D1', 'kon', 'kloss']:
        rows[f'{q}_vs_labels'] = rows[q] / truth.loc[rows.movie, q].to_numpy()
    rows.to_csv(PROJECT / 'phase1_kalman.csv', index=False)
    s = rows.groupby(['sigma', 'method'])[['positions', 'exact', 'absolute_error', 'bits']].sum()
    print(s[['exact', 'absolute_error', 'bits']].div(s.positions, axis=0).round(4).to_string(), '\n')
    rows['share'] = rows.exact / rows.positions
    print(rows.sort_values(['sigma', 'movie', 'method'])[['sigma', 'movie', 'method', 'share', 'noise', 'D1_vs_labels', 'kon_vs_labels',
          'kloss_vs_labels', 'converged']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
