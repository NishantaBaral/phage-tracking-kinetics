"""Are some areas of the membrane slower? Real labeled movies only.

    python phase1_location_test.py

Each squared step is divided by the mean for its true count and by its particle's own mean.
If place matters, what is left over agrees between different particles in the same square.
The spread between places is estimated only from pairs of different particles.
Null: shift each particle's leftovers along its own path, which breaks the link to place.
Control: the same test after planting a known 10% pattern in the real steps.
"""
from paths import PROJECT
from phase0_kl_mixture import load_examples
import numpy as np
import pandas as pd

SQUARES = [2, 5, 10, 20]     # um
PERIODS = {'whole movie': 3600, '10 min': 600}
SHUFFLES = 500
MIN_STEPS = 50


def shared_variance(e, cell, pair, particle_of_pair_cell, n_cells):
    """Average product of leftovers over pairs of different particles in the same cell."""
    s_pair = np.bincount(pair, e, minlength=len(particle_of_pair_cell))
    n_pair = np.bincount(pair, minlength=len(particle_of_pair_cell)).astype(float)
    s = np.bincount(particle_of_pair_cell, s_pair, minlength=n_cells)
    n = np.bincount(particle_of_pair_cell, n_pair, minlength=n_cells)
    return ((s ** 2).sum() - (s_pair ** 2).sum()) / ((n ** 2).sum() - (n_pair ** 2).sum())


def prepare(frame, planted):
    s = frame.assign(mx=(frame.x_um + frame.x_um.shift()) / 2, my=(frame.y_um + frame.y_um.shift()) / 2)[frame.stable]
    u = s.step.to_numpy() ** 2
    if planted:
        # 20 um squares, alternately 10% faster and 10% slower
        u = u * (1 + 0.1 * np.sign(np.sin(np.pi * s.mx / 20) * np.sin(np.pi * s.my / 20))).to_numpy()
    u = u / pd.Series(u).groupby(s.bonds.to_numpy()).transform('mean').to_numpy()
    track = s.track_id.to_numpy()
    group = pd.Series(u).groupby(track)
    keep = group.transform('size').to_numpy() >= MIN_STEPS
    e = (u / group.transform('mean').to_numpy() - 1)[keep]
    return s[keep], e, pd.factorize(track[keep])[0]


def main():
    rng = np.random.default_rng(157)
    movies, _ = load_examples()
    rows = []
    for name, frame in movies.items():
        for planted in (False, True):
            s, e, track = prepare(frame, planted)
            first = np.flatnonzero(np.r_[True, np.diff(track) != 0])
            length = np.diff(np.r_[first, len(track)])
            place = np.arange(len(track)) - first[track]
            shifts = [first[track] + (place + (rng.uniform(0.1, 0.9, len(first)) * length).astype(int)[track]) % length[track]
                      for _ in range(SHUFFLES)]
            for size in SQUARES:
                for label, period in PERIODS.items():
                    key = pd.DataFrame(dict(a=np.floor(s.mx / size), b=np.floor(s.my / size), c=s.t_s // period))
                    cell = key.groupby(['a', 'b', 'c']).ngroup().to_numpy()
                    pair, index = pd.factorize(cell.astype(np.int64) * (track.max() + 1) + track)
                    owner = (index // (track.max() + 1)).astype(int)
                    args = (cell, pair, owner, cell.max() + 1)
                    v = shared_variance(e, *args)
                    null = np.array([shared_variance(e[i], *args) for i in shifts])
                    excess, sd = v - null.mean(), null.std()
                    rows.append(dict(movie=name, planted=planted, square_um=size, period=label, steps=len(e), particles=len(first),
                                     z=excess / sd, p=(1 + (null >= v).sum()) / (1 + SHUFFLES),
                                     spread_pct=100 * np.sign(excess) * np.sqrt(abs(excess)),
                                     upper95_pct=100 * np.sqrt(max(excess, 0) + 1.645 * sd)))
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT / 'phase1_location_test.csv', index=False)
    for planted, g in out.groupby('planted'):
        print('\nPLANTED 10% PATTERN (control)' if planted else '\nREAL DATA')
        print(g.drop(columns='planted').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
