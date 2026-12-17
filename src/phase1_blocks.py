"""Time coarse-graining: follow the bond count once per block, but keep every squared step.

    python phase1_blocks.py labeled    real movies with known counts
    python phase1_blocks.py C10        compare with the every-frame fits

The hidden count is tracked only at the first observation of each block (and the last of each
track). All steps in between are scored together, so no position is thrown away. With one
frame per block this is the ordinary HMM.
"""
import phase1_hmm as hmm
from phase1_condition import camera_error
from phase1_hmm import PROJECT, PUBLIC, Tracks, fit_labeled, fit_unlabeled, load_examples, log_likelihood, posterior
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import sys
import time
import numpy as np
import pandas as pd


class BlockTracks(Tracks):
    def __init__(self, frame, dt, n_frames, block):
        frame = frame.reset_index(drop=True)
        track, at = frame.track_id.to_numpy(), frame.frame.to_numpy()
        every = Tracks(frame, dt, n_frames)
        new = np.r_[True, np.diff(track) != 0]
        anchor = new | np.r_[np.diff(track) != 0, True] | np.r_[True, np.diff(at // block) != 0]
        self.anchor = np.flatnonzero(anchor)
        super().__init__(frame.iloc[self.anchor], dt, n_frames)
        # Sum squared steps by gap length over the steps that lead up to each anchor.
        owner = np.searchsorted(self.anchor, np.arange(len(frame)))
        steps = np.flatnonzero(every.gap)
        shape = (self.size, every.gap.max() + 1)
        cell = owner[steps] * shape[1] + every.gap[steps]
        self.sum_r2 = np.bincount(cell, every.r2[steps], minlength=shape[0] * shape[1]).reshape(shape)
        self.n_steps = np.bincount(cell, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
        self.at, self.track = at, track

    def expand(self, gamma):
        """Count probabilities at every observation, interpolated between block anchors."""
        n = len(self.at)
        right = np.searchsorted(self.anchor, np.arange(n))
        left = np.maximum(right - (self.anchor[right] != np.arange(n)), 0)
        a, b = self.at[self.anchor[left]], self.at[self.anchor[right]]
        w = np.divide(self.at - a, b - a, out=np.zeros(n), where=b > a)[:, None]
        return gamma[left] * (1 - w) + gamma[right] * w


single_step_weights = hmm.step_weights


def step_weights(rows, tracks, P, var):
    if not isinstance(tracks, BlockTracks):
        return single_step_weights(rows, tracks, P, var)
    v = var[1:tracks.sum_r2.shape[1]].reshape(tracks.sum_r2.shape[1] - 1, -1)
    log_density = -(tracks.sum_r2[rows, 1:] @ (0.5 / v)) - tracks.n_steps[rows, 1:] @ np.log(2 * np.pi * v)
    return P[tracks.gap[rows]] * np.exp(log_density).reshape(len(rows), *var.shape[1:])


hmm.step_weights = step_weights  # the HMM functions now accept either kind of track


def labeled_job(job):
    name, block, movies, manifest = job
    info, test = manifest.loc[name], movies[name]
    start = fit_labeled({k: v for k, v in movies.items() if k != name}, manifest)
    tracks = BlockTracks(test, info.dt_s, info.n_frames, block)
    fit = fit_unlabeled(start, tracks)
    guess = tracks.expand(posterior(fit, tracks)[0]).argmax(axis=1) + 1
    error = np.abs(guess - test.bonds.to_numpy())
    return dict(movie=name, block_s=block * info.dt_s, exact=(error == 0).mean(), absolute_error=error.mean(),
                D1=fit.D1, kon=fit.kon, kloss=fit.kloss)


def labeled():
    movies, manifest = load_examples()
    name = 'BWPU3Z'
    info = manifest.loc[name]
    p = fit_labeled({name: movies[name]}, manifest)
    a = log_likelihood(p, Tracks(movies[name], info.dt_s, info.n_frames))
    b = log_likelihood(p, BlockTracks(movies[name], info.dt_s, info.n_frames, 1))
    print(f'Log likelihood, ordinary {a:.6f}, one-frame blocks {b:.6f}', flush=True)
    assert abs(a - b) < 1e-5 * abs(a) and abs(a - b) < 1e-2
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 9) as pool:
        rows = pd.DataFrame(pool.map(labeled_job, [(m, b, movies, manifest) for b in (1, 2, 3, 5) for m in movies]))
    rows.to_csv(PROJECT / 'phase1_blocks_labeled.csv', index=False)
    print(rows.round(5).to_string(index=False))


def condition_job(job):
    movie, p, info, block = job
    frame = pd.read_parquet(PUBLIC.parent / info.track_file).sort_values(['track_id', 'frame']).reset_index(drop=True)
    p = replace(p, noise=camera_error(frame))
    every = Tracks(frame, info.dt_s, int(info.n_frames))
    blocks = BlockTracks(frame, info.dt_s, int(info.n_frames), block)
    clock = []
    for tracks in (every, blocks):
        begin = time.perf_counter()
        log_likelihood(p, tracks)
        clock.append(time.perf_counter() - begin)
    fit = fit_unlabeled(p, blocks)
    guess = blocks.expand(posterior(fit, blocks)[0]).argmax(axis=1) + 1
    full = pd.read_csv(PROJECT / 'submission' / 'bonds' / f'{movie}.csv')
    if not np.array_equal(full[['track_id', 'frame']], frame[['track_id', 'frame']]):
        raise ValueError(f'{movie}: saved counts do not line up with the positions.')
    gap = np.abs(guess - full.bonds.to_numpy())
    return dict(movie=movie, D1=fit.D1, kon=fit.kon, kloss=fit.kloss, same_count=(gap == 0).mean(),
                within_one=(gap <= 1).mean(), speedup=clock[0] / clock[1])


def condition(name):
    movies, manifest = load_examples()
    p = fit_labeled(movies, manifest)
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv')
    chosen = catalog[(catalog.condition_id == name) & (catalog.split == 'data')].set_index('movie_id')
    block = round(1 / chosen.dt_s.iloc[0])
    with ProcessPoolExecutor(5) as pool:
        rows = pd.DataFrame(pool.map(condition_job, [(m, p, chosen.loc[m], block) for m in chosen.index]))
    full = pd.read_csv(PROJECT / f'phase1_{name}_fits.csv').query("check == 'full'").set_index('movie')
    for q in ['D1', 'kon', 'kloss']:
        rows[f'{q}_vs_full'] = rows[q] / full.loc[rows.movie, q].to_numpy()
    rows.to_csv(PROJECT / f'phase1_{name}_blocks.csv', index=False)
    print(rows.round(4).to_string(index=False))


if __name__ == '__main__':
    labeled() if sys.argv[1] == 'labeled' else condition(sys.argv[1])
