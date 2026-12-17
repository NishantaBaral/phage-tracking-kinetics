"""How far can time be coarse-grained before short events are lost? Real labeled movies only.

    python phase1_compression.py

Parameters stay at their one-second fits, so differences come from the blocks alone.
A visit is an unbroken stretch at one count within a track.
"""
from blocks import BlockTracks
from paths import PROJECT
from metrics import contiguous_blocks
from compare import find_events, rotated, score_events
from hmm import fit_labeled, posterior
from phase0_kl_mixture import load_examples
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd

BLOCKS = [1, 2, 3, 5, 8, 10, 15, 20, 30]
EDGES = [0, 2, 5, 10, 20, np.inf]
NAMES = ['1-2 s', '3-5 s', '6-10 s', '11-20 s', 'over 20 s']


def job(args):
    name, block, movies, manifest = args
    frame, info = movies[name], manifest.loc[name]
    saved = pd.read_csv(PROJECT / 'phase1_hmm_parameters.csv').query("movie == @name and source == 'refit'").iloc[0]
    p = replace(fit_labeled({k: v for k, v in movies.items() if k != name}, manifest),
                **{q: saved[q] for q in ['D1', 'alpha', 'kon', 'kloss', 'spread']})
    tracks = BlockTracks(frame, info.dt_s, info.n_frames, block)
    gamma, change, _ = posterior(p, tracks)
    full = tracks.expand(gamma)
    full /= full.sum(axis=1, keepdims=True)
    k = frame.bonds.to_numpy()
    bits = np.log2(np.maximum(full[np.arange(len(k)), k - 1], 1e-12))
    prior = np.bincount(k - 1, minlength=p.N) / len(k)

    new = (np.diff(frame.track_id, prepend=-1) != 0) | (np.diff(k, prepend=0) != 0)
    visit = new.cumsum() - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:], len(k)] - 1
    seconds = (frame.frame.to_numpy()[last] - frame.frame.to_numpy()[first] + 1) * info.dt_s
    length = np.digitize(seconds, EDGES, right=True) - 1
    # With the true count known at every block boundary, which visits are never sampled?
    # The extra anchor at each track end is left out: it is not part of the regular grid.
    at, track = frame.frame.to_numpy(), frame.track_id.to_numpy()
    grid = np.r_[True, (np.diff(track) != 0) | (np.diff(at // block) != 0)]
    sampled = np.bincount(visit, grid, len(first)) > 0
    right = full.argmax(axis=1) + 1 == k

    # Spread each block's change probability evenly over the steps inside it.
    owner = np.searchsorted(tracks.anchor, np.arange(len(k)))
    inside = np.maximum(np.diff(tracks.anchor, prepend=-1), 1)
    spread = change[owner] / inside[owner, None]
    events = find_events(spread, frame, 2, 0.2)
    runs = contiguous_blocks(frame)
    hit = score_events(k, events, runs, 2)
    luck = score_events(k, rotated(events, frame, np.random.default_rng(157)), runs, 2)['matched']

    rows = []
    for i, label in enumerate(NAMES):
        v, x = length == i, length[visit] == i
        rows.append(dict(movie=name, block_s=block, visit=label, visits=v.sum(), sampled=sampled[v].sum(),
                         positions=x.sum(), right=right[x].sum(), bits=bits[x].sum(), prior_bits=np.log2(prior[k[x] - 1]).sum()))
    return rows, dict(movie=name, block_s=block, luck=luck, **hit)


def main():
    movies, manifest = load_examples()
    with ProcessPoolExecutor(9) as pool:
        out = list(pool.map(job, [(m, b, movies, manifest) for b in BLOCKS for m in movies]))
    rows = pd.DataFrame([r for o in out for r in o[0]])
    rows.to_csv(PROJECT / 'phase1_compression.csv', index=False)
    s = rows.groupby(['block_s', 'visit'])[['visits', 'sampled', 'positions', 'right', 'bits', 'prior_bits']].sum()
    total = s.groupby('block_s').sum()
    info = (total.bits - total.prior_bits) / total.positions
    print(pd.DataFrame(dict(exact=total.right / total.positions, bits=info, bits_kept=info / info.loc[1],
                            visits_sampled=total['sampled'] / total.visits)).round(4).to_string())
    for title, v in [('Visits sampled at least once', s['sampled'] / s.visits), ('Exact count', s.right / s.positions)]:
        print(f'\n{title}\n', v.unstack()[NAMES].round(3).to_string())
    print('\nShare of visits and positions\n', s.loc[1][['visits', 'positions']].div(total.loc[1, ['visits', 'positions']]).loc[NAMES].round(3).to_string())
    e = pd.DataFrame([o[1] for o in out]).groupby('block_s')[['true_events', 'predicted_events', 'matched', 'luck']].sum()
    e = e.assign(recall=e.matched / e.true_events, luck_recall=e.luck / e.true_events, precision=e.matched / e.predicted_events,
                 luck_precision=e.luck / e.predicted_events)
    e.to_csv(PROJECT / 'phase1_compression_events.csv')
    print('\nChanges found within 2 s\n', e.round(3).to_string())
    by = rows.groupby(['movie', 'block_s'])[['positions', 'right', 'visits', 'sampled', 'bits', 'prior_bits']].sum()
    by['info'] = (by.bits - by.prior_bits) / by.positions
    print('\nBits kept by movie\n', by['info'].unstack(0).pipe(lambda d: d / d.loc[1]).round(3).to_string())
    print('\nVisits sampled by movie\n', (by['sampled'] / by.visits).unstack(0).round(3).to_string())


if __name__ == '__main__':
    main()
