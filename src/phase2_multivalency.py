"""Does a movie have 6 or 18 binding sites? Fit the HMM both ways and compare the likelihoods.

    python phase2_multivalency.py check    # two movies of each kind, with timings
    python phase2_multivalency.py data     # 36 main-set movies with known truth
    python phase2_multivalency.py test     # the 75 test movies: truth hidden

With 18 sites a particle can hold far more bonds, and the extra drag makes it crawl, so the
movies differ in how slow their slowest particles are. The honest way to use that is the model
itself: fit D1, kon and kloss for N = 6 and for N = 18, then keep the N with the higher
likelihood of the same positions.

The start distribution is derived from the model instead of the labeled movies, so that both
values of N are treated the same way: a particle lands holding one bond at a uniform time inside
the frame, and a particle already present at frame 0 starts from the quasi-stationary
distribution of the chain.
"""
from phase1_condition import camera_error
from phase1_hmm import (PROJECT, PUBLIC, Params, Tracks, fit_labeled, load_examples,
                        log_likelihood, fit_unlabeled)
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import replace
import io
import sys
import time
import numpy as np
import pandas as pd
from phase2_files import save_csv
from scipy.linalg import expm

OUT = PROJECT / 'phase2_multivalency.csv'
TRACK_SAMPLE = 250   # enough tracks to tell the two apart, few enough to fit 18 bonds quickly
QUADRATURE = 8


def generator(p):
    k = np.arange(p.N + 1)
    G = np.diag(p.kon * (p.N - k[:-1]), 1) + np.diag(p.kloss * k[1:], -1)
    G[0] = 0
    return G - np.diag(G.sum(axis=1))


def start_distribution(p, dt, share_at_zero):
    """Counts at a track's first observation, from the kinetics alone."""
    G = generator(p)
    e1 = np.eye(p.N + 1)[1]
    land = np.mean([e1 @ expm(G * u) for u in (np.arange(QUADRATURE) + 0.5) / QUADRATURE * dt], axis=0)[1:]
    w, v = np.linalg.eig(generator(replace(p, N=p.N))[1:, 1:].T)
    quasi = np.abs(v[:, w.real.argmax()].real)
    start = (1 - share_at_zero) * land / land.sum() + share_at_zero * quasi / quasi.sum()
    return replace(p, start=start / start.sum())


def refit(p, tracks, dt, share_at_zero, N):
    """Fit D1, kon and kloss with N sites, keeping the start distribution consistent with them."""
    q = replace(p, N=N, kon=p.kon * 6 / N, start=np.r_[1.0, np.zeros(N - 1)])
    notes = io.StringIO()
    with redirect_stdout(notes):
        for _ in range(2):  # the start distribution depends on the rates, so alternate once
            q = fit_unlabeled(start_distribution(q, dt, share_at_zero), tracks)
    return q, log_likelihood(q, tracks), 'stopped early' not in notes.getvalue()


def sample_tracks(frame, seed=157):
    ids = np.unique(frame.track_id)
    if len(ids) <= TRACK_SAMPLE:
        return frame
    keep = np.random.default_rng(seed).choice(ids, TRACK_SAMPLE, replace=False)
    return frame[frame.track_id.isin(keep)].reset_index(drop=True)


def job(args):
    movie, path, dt, n_frames, base = args
    begin = time.time()
    # Frames are numbered 0 .. n_frames - 1 whatever the frame time, so n_frames needs no scaling.
    frame = sample_tracks(pd.read_parquet(path).sort_values(['track_id', 'frame']).reset_index(drop=True))
    p = replace(base, noise=camera_error(frame))
    share_at_zero = (frame.groupby('track_id').frame.min() == 0).mean()
    tracks = Tracks(frame, dt, n_frames)
    row = dict(movie=movie, tracks=len(tracks.first), positions=tracks.size, dt_s=dt,
               noise=p.noise, share_at_zero=share_at_zero)
    for N in (6, 18):
        q, logl, ok = refit(p, tracks, dt, share_at_zero, N)
        row.update({f'logl_{N}': logl, f'D1_{N}': q.D1, f'kon_{N}': q.kon, f'kloss_{N}': q.kloss,
                    f'converged_{N}': ok})
    row['logl_gap'] = row['logl_18'] - row['logl_6']
    row['per_position'] = row['logl_gap'] / row['positions']
    row['guess'] = 18 if row['logl_gap'] > 0 else 6
    row['seconds'] = time.time() - begin
    return row


def jobs_for(split, catalog, base, only=None):
    out = []
    for movie, info in catalog[catalog.split == split].iterrows():
        if only is not None and movie not in only:
            continue
        out.append((movie, PUBLIC.parent / info.track_file, info.dt_s, int(info.n_frames), base))
    return out


def validation_movies(catalog):
    # All 18-site movies plus the first two movies from each six-site condition.
    data = catalog[catalog.split == 'data']
    return (list(data[data.max_multivalency == 18].index) +
            list(data[data.max_multivalency == 6].groupby('condition_id').head(2).index))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'check'
    movies, manifest = load_examples()
    base = fit_labeled(movies, manifest)
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv').set_index('movie_id')
    if what == 'check':
        only = ['JIJHW7', 'NLY569', 'DV6T6B', 'M5LGSS']  # two 18-bond and two 6-bond movies
        todo = jobs_for('data', catalog, base, only)
    elif what == 'data':
        todo = jobs_for('data', catalog, base, validation_movies(catalog))
    else:
        todo = jobs_for(what, catalog, base)
    rows = pd.read_csv(OUT).to_dict('records') if OUT.exists() and what != 'check' else []
    done = {r['movie'] for r in rows}
    todo = [j for j in todo if j[0] not in done]
    print(f'{len(todo)} movies to classify')
    begin = time.time()
    with ProcessPoolExecutor(10) as pool:
        for i, finished in enumerate(as_completed([pool.submit(job, j) for j in todo]), 1):
            row = finished.result()
            rows = [r for r in rows if r['movie'] != row['movie']] + [row]
            if what != 'check':
                save_csv(pd.DataFrame(rows), OUT)
            truth = catalog.max_multivalency.get(row['movie'], np.nan)
            print(f"{i}/{len(todo)} {row['movie']} guess {row['guess']} truth {truth} "
                  f"gap {row['logl_gap']:.0f} ({row['per_position']:+.4f} per position) | "
                  f"{row['seconds']:.0f} s, total {(time.time() - begin) / 60:.1f} min", flush=True)
    table = pd.DataFrame(rows)
    table['truth'] = table.movie.map(catalog.max_multivalency)
    table['condition'] = table.movie.map(catalog.condition_id)
    if table.truth.notna().any():
        known = table[table.truth.notna()]
        print(f"\nRight on {(known.guess == known.truth).sum()} of {len(known)} movies")
        print(pd.crosstab(known.truth, known.guess))
        print(known.groupby('condition').per_position.agg(['min', 'max']).round(4).to_string())
    print(table[['movie', 'condition', 'truth', 'guess', 'per_position', 'logl_gap',
                 'converged_6', 'converged_18']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
