"""Bond counts and rates for the movies Phase 1 left out: 18 binding sites, and the test set.

    python phase2_run_all.py labeled18   # does 18 sites still work at 6? check
    python phase2_run_all.py data18      # the 10 movies of C01 and C03
    python phase2_run_all.py test        # the 75 test movies

Settings follow phase1_run.py: camera error measured in each movie, the slowing per bond and the
particle-to-particle spread from the labeled movies, and D1, kon and kloss fitted to each movie's
positions. Two things are new:

- Any number of sites. With 18 sites the start distribution cannot be copied from the labeled
  movies, so it is derived from the kinetics (phase2_multivalency.start_distribution).
- The test movies give the frame time but not the number of sites or the noise level, so the
  number of sites comes from phase2_multivalency.csv and the noise is always measured.

Safe to stop and restart: a movie already in the output file with a saved count file is skipped.
"""
from phase1_condition import D1_TO_ANCHOR, camera_error
from phase1_harder_conditions import thin
from phase1_hmm import PROJECT, PUBLIC, Tracks, fit_labeled, fit_unlabeled, load_examples, posterior
from phase2_multivalency import start_distribution
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import replace
import io
import argparse
import time
import numpy as np
import pandas as pd
from phase2_files import save_csv

BONDS = PROJECT / 'submission' / 'bonds'


def fit_movie(args):
    movie, path, dt, n_frames, N, base, write = args
    begin = time.time()
    raw = pd.read_parquet(path)
    frame = raw.sort_values(['track_id', 'frame']).reset_index(drop=True)
    measured = camera_error(frame)
    share_at_zero = (frame.groupby('track_id').frame.min() == 0).mean()
    p = replace(base, noise=measured, N=N, kon=base.kon * 6 / N, start=np.r_[1.0, np.zeros(N - 1)])
    tracks = Tracks(frame, dt, n_frames)
    notes = io.StringIO()
    with redirect_stdout(notes):
        for _ in range(2):  # the start distribution depends on the rates, so alternate once
            p = fit_unlabeled(start_distribution(p, dt, share_at_zero), tracks)
    gamma = posterior(p, tracks)[0]
    guess = gamma.argmax(axis=1) + 1
    row = dict(movie=movie, sites=N, tracks=len(tracks.first), positions=len(frame), dt_s=dt,
               noise=measured, share_at_zero=share_at_zero, D1=p.D1, D_anchor=p.D1 * D1_TO_ANCHOR,
               kon=p.kon, kloss=p.kloss, confidence=gamma.max(axis=1).mean(),
               mean_count=(gamma @ np.arange(1, N + 1)).mean(), top_count=guess.max(),
               share_at_top=(guess == N).mean(), converged='stopped early' not in notes.getvalue(),
               seconds=time.time() - begin)
    if 'bonds' in frame:
        k = frame.bonds.to_numpy()
        row.update(exact=(guess == k).mean(), mean_abs_error=np.abs(guess - k).mean())
    if write:
        if len(guess) != len(raw) or not np.isfinite(gamma).all():
            raise ValueError(f'{movie}: incomplete counts')
        BONDS.mkdir(parents=True, exist_ok=True)
        save_csv(frame[['track_id', 'frame']].assign(bonds=guess), BONDS / f'{movie}.csv')
    return row


def labeled_jobs(base):
    """The same real labeled movies, allowed up to 18 sites. Counts above 6 should stay rare and
    accuracy should hold up; this is the only real check available for the 18-site model."""
    movies, manifest = load_examples()
    jobs = []
    for N in (6, 18):
        for name in movies:
            info = manifest.loc[name]
            jobs.append((f'{name}_N{N}', PUBLIC / 'examples_bonds' / 'tracks' / f'{name}.parquet',
                         info.dt_s, int(info.n_frames), N, base, False))
    return jobs


def selected_sites(rows):
    """Only trust a test classification if both fits converged."""
    valid = rows.converged_6.eq(True) & rows.converged_18.eq(True)
    return rows.guess.where(valid, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('what', choices=['labeled18', 'data18', 'test'])
    parser.add_argument('--six-sites', action='store_true', help='Use the six-site fallback for all test movies')
    args = parser.parse_args()
    what = args.what
    if args.six_sites and what != 'test':
        parser.error('--six-sites is only for test movies')
    out = PROJECT / f'phase2_{what}_fits.csv'
    movies, manifest = load_examples()
    base = fit_labeled(movies, manifest)
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv').set_index('movie_id')
    if what == 'labeled18':
        jobs = labeled_jobs(base)
    elif what == 'data18':
        chosen = catalog[(catalog.split == 'data') & (catalog.max_multivalency == 18)]
        jobs = [(m, PUBLIC.parent / r.track_file, r.dt_s, int(r.n_frames), 18, base, True)
                for m, r in chosen.iterrows()]
    else:
        chosen = catalog[catalog.split == 'test']
        if args.six_sites:
            print('Using six sites for all test movies')
            sites = pd.Series(6, index=chosen.index)
        else:
            classified = pd.read_csv(PROJECT / 'phase2_multivalency.csv').set_index('movie', verify_integrity=True)
            sites = selected_sites(classified)
        missing = set(chosen.index) - set(sites.index)
        if missing:
            raise ValueError(f'{len(missing)} test movies not classified yet, e.g. {sorted(missing)[:3]}')
        jobs = [(m, PUBLIC.parent / r.track_file, r.dt_s, int(r.n_frames), int(sites[m]), base, True)
                for m, r in chosen.iterrows()]
    rows = pd.read_csv(out).to_dict('records') if out.exists() else []
    expected = {j[0]: j[4] for j in jobs}
    done = {r['movie'] for r in rows if r['sites'] == expected.get(r['movie'])
            and (what == 'labeled18' or (BONDS / f"{r['movie']}.csv").exists())}
    # Invalidate stale records before replacing a count file for a different site decision.
    # On interruption the next run must not pair the new counts with the old fit.
    if len(done) < len(rows):
        checkpoint = pd.read_csv(out)
        save_csv(checkpoint[checkpoint.movie.isin(done)], out)
        rows = [row for row in rows if row['movie'] in done]
    jobs = [j for j in jobs if j[0] not in done]
    jobs.sort(key=lambda j: -catalog.n_tracks.get(j[0], 0))
    print(f'{len(jobs)} movies to fit')
    begin = time.time()
    with ProcessPoolExecutor(10) as pool:
        for i, finished in enumerate(as_completed([pool.submit(fit_movie, j) for j in jobs]), 1):
            row = finished.result()
            rows = [r for r in rows if r['movie'] != row['movie']] + [row]
            save_csv(pd.DataFrame(rows).sort_values('movie'), out)
            extra = f" exact {row['exact']:.4f}" if 'exact' in row else ''
            print(f"{i}/{len(jobs)} {row['movie']} N={row['sites']} kon {row['kon']:.5f} kloss {row['kloss']:.5f} "
                  f"D1 {row['D1']:.3f} mean count {row['mean_count']:.2f} top {row['top_count']} "
                  f"confidence {row['confidence']:.3f}{extra} | {row['seconds']:.0f} s, "
                  f"total {(time.time() - begin) / 60:.1f} min", flush=True)
    table = pd.DataFrame(rows)
    cols = [c for c in ['movie', 'sites', 'kon', 'kloss', 'D1', 'mean_count', 'top_count', 'share_at_top',
                        'confidence', 'exact', 'mean_abs_error', 'converged'] if c in table]
    print(table[cols].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
