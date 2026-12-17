"""Can we count bonds and tell 6 sites from 18 when the truth is 18? Simulated movies only.

    python site_checks.py

No real movie with 18 sites has known counts, so this is the only check of the 18-site model.
Each movie is simulated with known counts, then counted with 6 sites and with 18, and classified
by the same likelihood comparison the real run uses. The 18-site rates are chosen so that the
total rate of gaining a bond is similar to the matching 6-site condition, which is what the two
pictures of the particle mean: 6 tailspikes or the 3 pockets inside each of them.
"""
from paths import PROJECT
from hmm import Tracks, fit_labeled, fit_unlabeled, posterior, log_likelihood
from observations import load_examples
from simulator import Movie, simulate_movie
from site_selection import start_distribution
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
import io
import numpy as np
import pandas as pd
from checkpoint import save_csv

CASES = {'6 sites, like C09': dict(N=6, kon=0.0195, kloss=0.014),
         '18 sites, same total gain': dict(N=18, kon=0.0065, kloss=0.014),
         '18 sites, slower loss': dict(N=18, kon=0.0065, kloss=0.008)}


def one(args):
    label, settings, seed, base = args
    movie = Movie(D1=0.45, alpha=0.83, landings=200, n_frames=3600, dt=1.0, **settings)
    frame, _ = simulate_movie(movie, np.random.default_rng(seed))
    frame = frame.sort_values(['track_id', 'frame']).reset_index(drop=True)
    truth = frame.bonds.to_numpy()
    tracks = Tracks(frame, movie.dt, movie.n_frames)
    share_at_zero = (frame.groupby('track_id').frame.min() == 0).mean()
    row = dict(case=label, seed=seed, true_sites=movie.N, positions=len(frame),
               tracks=len(tracks.first), true_mean_count=truth.mean())
    for N in (6, 18):
        p = replace(base, N=N, noise=movie.noise, kon=base.kon * 6 / N, start=np.r_[1.0, np.zeros(N - 1)])
        with redirect_stdout(io.StringIO()):
            for _ in range(2):
                p = fit_unlabeled(start_distribution(p, movie.dt, share_at_zero), tracks)
        gamma = posterior(p, tracks)[0]
        guess = gamma.argmax(axis=1) + 1
        row.update({f'logl_{N}': log_likelihood(p, tracks), f'exact_{N}': (guess == truth).mean(),
                    f'error_{N}': np.abs(guess - truth).mean(), f'mean_count_{N}': guess.mean(),
                    f'kon_{N}': p.kon, f'kloss_{N}': p.kloss, f'D1_{N}': p.D1})
    row['guess_sites'] = 18 if row['logl_18'] > row['logl_6'] else 6
    row['right'] = row['guess_sites'] == movie.N
    row['exact_at_truth'] = row[f"exact_{movie.N}"]
    row['exact_at_guess'] = row[f"exact_{row['guess_sites']}"]
    return row


def main():
    movies, manifest = load_examples()
    base = fit_labeled(movies, manifest)
    jobs = [(label, s, seed, base) for label, s in CASES.items() for seed in (11, 22)]
    with ProcessPoolExecutor(6) as pool:
        rows = pd.DataFrame(pool.map(one, jobs))
    save_csv(rows, PROJECT / 'phase2_sites_check.csv')
    print(rows[['case', 'seed', 'true_sites', 'guess_sites', 'right', 'logl_6', 'logl_18',
                'true_mean_count', 'mean_count_6', 'mean_count_18', 'exact_6', 'exact_18',
                'exact_at_guess']].round(4).to_string(index=False))
    print(f"\nRight on {rows.right.sum()} of {len(rows)} simulated movies")
    print(f"Exact counts using the true number of sites:  {rows.exact_at_truth.mean():.4f}")
    print(f"Exact counts using the number we would guess: {rows.exact_at_guess.mean():.4f}")


if __name__ == '__main__':
    main()
