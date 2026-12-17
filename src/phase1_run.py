"""Fit main-set movies with up to 6 bonds and save their bond counts and rates.

    python phase1_run.py

Safe to stop and restart: a movie already in phase1_main_fits.csv with a saved count file is skipped.
Settings are the ones tested on labeled movies: camera error measured where it matters (C05, C10),
0.026 um elsewhere, and starting counts from thinned labeled movies for 5 s frames.
LPS is treated as constant, so kon is an average over the movie and only koff + kdig is known.
"""
from phase1_condition import D1_TO_ANCHOR, camera_error
from phase1_harder_conditions import thin
from phase1_hmm import PROJECT, PUBLIC, NOISE_UM, Tracks, fit_labeled, fit_unlabeled, load_examples, posterior
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import replace
import io
import time
import numpy as np
import pandas as pd

OUT, BONDS = PROJECT / 'phase1_main_fits.csv', PROJECT / 'submission' / 'bonds'


def fit_movie(movie, info, p):
    begin = time.time()
    raw = pd.read_parquet(PUBLIC.parent / info.track_file)
    frame = raw.sort_values(['track_id', 'frame']).reset_index(drop=True)
    measured = camera_error(frame)
    if info.noise == 'high' or info.dt_s < 1:
        p = replace(p, noise=measured)
    tracks = Tracks(frame, info.dt_s, int(info.n_frames))
    notes = io.StringIO()
    with redirect_stdout(notes):
        fit = fit_unlabeled(p, tracks)
    gamma = posterior(fit, tracks)[0]
    counts = frame[['track_id', 'frame']].assign(bonds=gamma.argmax(axis=1) + 1)
    if len(counts) != len(raw) or not np.isfinite(gamma).all():
        raise ValueError(f'{movie}: incomplete counts')
    BONDS.mkdir(parents=True, exist_ok=True)
    part = BONDS / f'.{movie}.part'
    counts.to_csv(part, index=False)
    part.rename(BONDS / f'{movie}.csv')
    share = np.bincount(counts.bonds, minlength=7)[1:] / len(counts)
    return dict(movie=movie, condition=info.condition_id, tracks=len(tracks.first), positions=len(frame), noise_used=fit.noise,
                noise_measured=measured, D1=fit.D1, D_anchor=fit.D1 * D1_TO_ANCHOR, kon=fit.kon, kloss=fit.kloss,
                confidence=gamma.max(axis=1).mean(), mean_count=(gamma @ np.arange(1, 7)).mean(), share_at_6=share[5],
                converged='stopped early' not in notes.getvalue(), seconds=time.time() - begin)


def main():
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv').set_index('movie_id')
    todo = catalog[(catalog.split == 'data') & (catalog.max_multivalency == 6)]
    rows = pd.read_csv(OUT).to_dict('records') if OUT.exists() else []
    if not rows:  # the five C10 movies were fitted earlier with the same settings
        c10 = pd.read_csv(PROJECT / 'phase1_C10_fits.csv').query("check == 'full'")
        rows = [dict(movie=r.movie, condition='C10', tracks=r.tracks, positions=r.positions, noise_used=r.noise, noise_measured=r.noise,
                     D1=r.D1, D_anchor=r.D_anchor, kon=r.kon, kloss=r.kloss, confidence=r.confidence, mean_count=r.mean_count,
                     converged=True) for r in c10.itertuples()]
    done = {r['movie'] for r in rows if (BONDS / f"{r['movie']}.csv").exists()}
    todo = todo[~todo.index.isin(done)]
    todo = todo.sort_values('n_tracks', ascending=False)
    movies, manifest = load_examples()
    p = fit_labeled(movies, manifest)
    start = sum(np.bincount(thin(f).groupby('track_id').bonds.first() - 1, minlength=6) for f in movies.values()) + 0.5
    slow = replace(p, start=start / start.sum())
    begin, failed = time.time(), []
    with ProcessPoolExecutor(10) as pool:
        jobs = {pool.submit(fit_movie, m, todo.loc[m], slow if todo.loc[m].dt_s > 1 else p): m for m in todo.index}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                row = job.result()
            except Exception as e:
                failed.append(jobs[job])
                print(f'FAILED {jobs[job]}: {e}', flush=True)
                continue
            rows = [r for r in rows if r['movie'] != row['movie']] + [row]
            pd.DataFrame(rows).sort_values(['condition', 'movie']).to_csv(OUT, index=False)
            print(f"{i}/{len(jobs)} {row['condition']} {row['movie']} kon {row['kon']:.5f} kloss {row['kloss']:.5f} D1 {row['D1']:.3f} "
                  f"confidence {row['confidence']:.3f} converged {row['converged']} | {row['seconds']:.0f} s, total {(time.time() - begin) / 60:.1f} min",
                  flush=True)
    print('Finished. Failed:', failed or 'none')


if __name__ == '__main__':
    main()
