"""Fit every main-set movie of one condition from its real positions, with checks that need no labels.

    python phase1_condition.py C10

Camera error is measured in each movie. The slowing per bond, particle spread and starting
counts come from the three labeled movies. D1, kon and koff + kdig are fitted to each movie.
Checks: separate halves of the tracks, and the same movie thinned to one-second frames.
"""
from phase1_hmm import PROJECT, PUBLIC, Tracks, fit_labeled, fit_unlabeled, load_examples, posterior
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import numpy as np
import pandas as pd

D1_TO_ANCHOR = 1 / 0.824  # mean ratio in the three movies with known D_anchor


def camera_error(frame):
    """Position error makes consecutive steps anticorrelated by minus its variance."""
    track, at = frame.track_id.to_numpy(), frame.frame.to_numpy()
    step = np.diff(frame[['x_um', 'y_um']].to_numpy(float), axis=0)
    ok = (np.diff(track) == 0) & (np.diff(at) == 1)
    both = ok[1:] & ok[:-1]
    return np.sqrt(max(-(step[1:] * step[:-1]).sum(axis=1)[both].mean() / 2, 0))


def fit_job(job):
    movie, check, p, info = job
    frame = pd.read_parquet(PUBLIC.parent / info.track_file).sort_values(['track_id', 'frame']).reset_index(drop=True)
    p = replace(p, noise=camera_error(frame))
    dt, n_frames = info.dt_s, int(info.n_frames)
    if check.startswith('half'):
        frame = frame[frame.track_id.rank(method='dense').astype(int) % 2 == int(check[-1])]
    elif check == '1 s frames':
        keep = round(1 / dt)
        frame = frame[frame.frame % keep == 0]
        frame = frame.assign(frame=frame.frame // keep)
        dt, n_frames = dt * keep, (n_frames - 1) // keep + 1
    tracks = Tracks(frame, dt, n_frames)
    fit = fit_unlabeled(p, tracks)
    row = dict(movie=movie, check=check, tracks=len(tracks.first), positions=tracks.size, noise=fit.noise,
               D1=fit.D1, D_anchor=fit.D1 * D1_TO_ANCHOR, kon=fit.kon, kloss=fit.kloss)
    if check == 'full':
        gamma = posterior(fit, tracks)[0]
        row['confidence'] = gamma.max(axis=1).mean()
        row['mean_count'] = (gamma @ np.arange(1, p.N + 1)).mean()
        folder = PROJECT / 'submission' / 'bonds'
        folder.mkdir(parents=True, exist_ok=True)
        frame[['track_id', 'frame']].assign(bonds=gamma.argmax(axis=1) + 1).to_csv(folder / f'{movie}.csv', index=False)
    return row


def confidence_job(job):
    """Does the model's own confidence match its real accuracy on a labeled movie?"""
    name, movies, manifest = job
    info = manifest.loc[name]
    tracks = Tracks(movies[name], info.dt_s, info.n_frames)
    p = fit_unlabeled(fit_labeled({k: v for k, v in movies.items() if k != name}, manifest), tracks)
    gamma = posterior(p, tracks)[0]
    return dict(movie=name, confidence=gamma.max(axis=1).mean(),
                real_accuracy=(gamma.argmax(axis=1) + 1 == movies[name].bonds.to_numpy()).mean())


def main(condition):
    movies, manifest = load_examples()
    p = fit_labeled(movies, manifest)
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv')
    chosen = catalog[(catalog.condition_id == condition) & (catalog.split == 'data')].set_index('movie_id')
    if (chosen.max_multivalency != p.N).any():
        raise ValueError(f'This script handles movies with up to {p.N} bonds.')
    checks = ['full', 'half 0', 'half 1'] + (['1 s frames'] if (chosen.dt_s < 1).all() else [])
    with ProcessPoolExecutor(9) as pool:
        trust = pool.map(confidence_job, [(m, movies, manifest) for m in movies])
        fits = pool.map(fit_job, [(m, c, p, chosen.loc[m]) for c in checks for m in chosen.index])
        trust, fits = pd.DataFrame(trust), pd.DataFrame(fits)
    fits.to_csv(PROJECT / f'phase1_{condition}_fits.csv', index=False)
    print(trust.round(4).to_string(index=False), '\n')
    print(fits.round(5).to_string(index=False), '\n')
    print(fits.pivot(index='movie', columns='check', values=['kon', 'kloss', 'D1']).round(5).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
