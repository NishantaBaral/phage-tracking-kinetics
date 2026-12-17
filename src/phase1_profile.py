"""How far can koff and kdig be told apart? Profile likelihood with a falling LPS level.

    python phase1_profile.py

Digestion uses up LPS: c(t) = 1 - used * A(t) / A(end), with A the bond-seconds of all particles.
Gains run at kon c(t) (N - k) and landings at a rate proportional to c(t), as in the challenge README.
For each fixed 'used', D1, kon and kloss are refitted. Bond gains and landings are kept separate so
they can be compared. used = kdig A(end) / S, where S is the LPS stock, so kdig needs S as well.
"""
import phase1_hmm as hmm
from phase1_blocks import BlockTracks
from phase1_depletion import BINS, BLOCK, Depleting, bond_seconds, step_tables, step_weights
from phase1_harder_conditions import thin  # noqa: F401  (kept for 5 s movies)
from phase1_hmm import PROJECT, PUBLIC, Params, fit_labeled, load_examples, log_likelihood, posterior
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

GRID = np.r_[0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.27, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
plain = hmm.step_tables, hmm.step_weights


def landing_likelihood(frame, A, n_frames):
    """Poisson likelihood of the landing times for each value on the grid, best overall rate."""
    first = frame.groupby('track_id').frame.min().to_numpy()
    first = first[first > 0]                     # a particle present at the start did not land
    edges = np.linspace(0, 1, BINS + 1) * n_frames
    fraction = np.interp(first, edges, np.r_[0, np.cumsum(A)] / A.sum())
    fine = np.interp(np.linspace(0, n_frames, 2001), edges, np.r_[0, np.cumsum(A)] / A.sum())
    return np.array([np.log(1 - u * fraction).sum() - len(first) * np.log(np.mean(1 - u * fine)) for u in GRID])


def job(args):
    name, path, p, info, kind = args
    frame = pd.read_parquet(path).sort_values(['track_id', 'frame']).reset_index(drop=True)
    n_frames = int(info.n_frames)
    tracks = BlockTracks(frame, info.dt_s, n_frames, BLOCK)
    tracks.bin = np.minimum(frame.frame.to_numpy()[tracks.anchor] * BINS // n_frames, BINS - 1)
    hmm.step_tables, hmm.step_weights = plain
    gamma = tracks.expand(posterior(p, tracks)[0])
    A = bond_seconds(gamma @ np.arange(1, 7), frame, info)
    hmm.step_tables, hmm.step_weights = step_tables, step_weights
    base = Depleting(**{f.name: getattr(p, f.name) for f in fields(Params)}, shape=tuple((np.cumsum(A) - A / 2) / A.sum()))
    q, logs, pars = np.log([p.D1, p.kon, p.kloss]), [], []
    for u in GRID:
        fit = minimize(lambda q: -log_likelihood(replace(base, D1=np.exp(q[0]), kon=np.exp(q[1]), kloss=np.exp(q[2]), used=u), tracks),
                       q, method='Nelder-Mead', options=dict(initial_simplex=np.vstack([q, q + np.diag([.01, .08, .03])]),
                                                             xatol=2e-3, fatol=0.02, maxfev=80))
        q = fit.x
        logs.append(-fit.fun)
        pars.append(np.exp(q))
        if len(logs) > 4 and max(logs) - logs[-1] > 60:
            break                                # far outside anything plausible
    n = len(logs)
    pars, landing = np.array(pars), landing_likelihood(frame, A, n_frames)[:n]
    return pd.DataFrame(dict(movie=name, kind=kind, condition=info.condition_id, used=GRID[:n], gains=logs, landings=landing,
                             D1=pars[:, 0], kon=pars[:, 1], kloss=pars[:, 2], bond_seconds=A.sum()))


def main():
    movies, manifest = load_examples()
    base = fit_labeled(movies, manifest)
    jobs = []
    for r in pd.read_csv(PROJECT / 'phase1_hmm_parameters.csv').query("source == 'refit'").itertuples():
        jobs.append((r.movie, PUBLIC / 'examples_bonds' / 'tracks' / f'{r.movie}.parquet', replace(base, D1=r.D1, kon=r.kon, kloss=r.kloss),
                     manifest.loc[r.movie], 'counts known'))
    info = pd.read_csv(PUBLIC / 'examples_kinetics' / 'movies.csv').set_index('movie_id')
    start = pd.read_csv(PROJECT / 'phase1_kinetics_check.csv').pivot(index='movie', columns='quantity', values='estimate')
    for m, r in start.iterrows():
        jobs.append((m, PUBLIC / 'examples_kinetics' / 'tracks' / f'{m}.parquet',
                     replace(base, D1=r['D1 vs D_anchor'], kon=r['kon'], kloss=r['koff + kdig']), info.loc[m], 'rates known'))
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv').set_index('movie_id')
    main_fits = pd.read_csv(PROJECT / 'phase1_main_fits.csv')
    for r in main_fits[main_fits.condition.isin(sys.argv[1:] or ['C02', 'C08', 'C13', 'C15'])].itertuples():
        jobs.append((r.movie, PUBLIC.parent / catalog.loc[r.movie].track_file, replace(base, D1=r.D1, kon=r.kon, kloss=r.kloss,
                                                                                       noise=r.noise_used), catalog.loc[r.movie], 'main set'))
    out = []
    with ProcessPoolExecutor(10) as pool:
        for i, done in enumerate(as_completed([pool.submit(job, j) for j in jobs]), 1):
            t = done.result()
            out.append(t)
            pd.concat(out).to_csv(PROJECT / 'phase1_profile.csv', index=False)
            both = t.gains + t.landings
            print(f"{i}/{len(jobs)} {t.condition[0]} {t.movie[0]} best used: gains {t.used[t.gains.idxmax()]}, landings "
                  f"{t.used[t.landings.idxmax()]}, both {t.used[both.idxmax()]}", flush=True)


if __name__ == '__main__':
    main()
