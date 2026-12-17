"""Fit six-site HMMs to the separate examples with known kinetic parameters."""
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from paths import PROJECT, PUBLIC
from hmm import Tracks, fit_labeled, fit_unlabeled
from observations import load_examples


def fit_kinetics_movie(job):
    name, p, info = job
    frame = pd.read_parquet(PUBLIC / 'examples_kinetics' / 'tracks' / f'{name}.parquet').sort_values(['track_id', 'frame'])
    return fit_unlabeled(p, Tracks(frame, info.dt_s, info.n_frames))


def kinetics():
    movies, manifest = load_examples()
    p = fit_labeled(movies, manifest)
    folder = PUBLIC / 'examples_kinetics'
    info = pd.read_csv(folder / 'movies.csv').set_index('movie_id')
    answers = pd.read_csv(folder / 'kinetics.csv').set_index('movie_id')
    with ProcessPoolExecutor(3) as pool:
        fits = dict(zip(answers.index, pool.map(fit_kinetics_movie, [(m, p, info.loc[m]) for m in answers.index])))
    rows = []
    for name, fit in fits.items():
        a = answers.loc[name]
        for quantity, estimate, truth in [('kon', fit.kon, a.kon), ('koff + kdig', fit.kloss, a.koff + a.kdig),
                                          ('D1 vs D_anchor', fit.D1, a.D_anchor)]:
            rows.append(dict(movie=name, quantity=quantity, estimate=estimate, truth=truth, ratio=estimate / truth))
    table = pd.DataFrame(rows)
    table.to_csv(PROJECT / 'phase1_kinetics_check.csv', index=False)
    print(table.round(5).to_string(index=False))



if __name__ == '__main__':
    kinetics()
