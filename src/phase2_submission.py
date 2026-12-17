"""Build and check the submission: one rate row per movie, and bond counts for all 150 movies.

    python phase2_submission.py landings   # measure the fall in landings (once)
    python phase2_submission.py build      # write params_data.csv and params_test.csv

Where each number comes from:

kon       Fitted per movie. The fits assume a steady LPS level, so they give an average over the
          movie, while the challenge asks for the value at the start. For the 20 movies where the
          falling-LPS fit was run (C02, C08, C13, C15) both numbers are known, and their ratio
          tracks how much the rate of new landings falls during the movie, since landings are
          proportional to the LPS level. That one-parameter rule is calibrated on those movies,
          checked by leaving each out, and then applied everywhere else.
koff,kdig Only their sum is visible in a movie with a steady LPS level. Profile likelihood
          separates them in C02, C08 and C13. Elsewhere the split is unknown, so both get the
          median share seen in the movies where it is known; the score is a log error, so a
          middling guess costs less than guessing zero.
D_anchor  D1 / 0.824, the ratio measured in the three movies with known D_anchor.
"""
from phase1_condition import D1_TO_ANCHOR
from phase1_hmm import PROJECT, PUBLIC
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from phase2_files import save_csv

SUB = PROJECT / 'submission'
LANDINGS = PROJECT / 'phase2_landings.csv'


def landing_trend(args):
    """How many particles land in each third of the movie, and how many positions the movie has."""
    movie, path, n_frames = args
    frame = pd.read_parquet(path, columns=['track_id', 'frame'])
    first = frame.groupby('track_id').frame.min().to_numpy()
    thirds = np.bincount(np.minimum(first * 3 // int(n_frames), 2), minlength=3)
    return dict(movie=movie, positions=len(frame), tracks=len(first), at_zero=int((first == 0).sum()),
                early=int(thirds[0]), middle=int(thirds[1]), late=int(thirds[2]))


def measure_landings(catalog):
    jobs = [(m, PUBLIC.parent / r.track_file, r.n_frames) for m, r in catalog.iterrows()]
    with ProcessPoolExecutor(10) as pool:
        rows = pd.DataFrame(pool.map(landing_trend, jobs))
    # Particles present at frame 0 did not land during the movie.
    rows['early'] = rows.early - rows.at_zero
    rows['landing_ratio'] = (rows.late + 0.5) / (rows.early + 0.5)
    rows.to_csv(LANDINGS, index=False)
    print(rows.round(3).to_string(index=False))
    return rows


def kon_rule(known):
    """log(kon_start / kon_steady) = b * decline, with decline = -log(landing ratio), through zero.
    A movie whose landings do not fall needs no correction, so the rule has no intercept."""
    x, y = known.decline.to_numpy(), np.log(known.kon_start / known.kon_steady).to_numpy()
    b = (x @ y) / (x @ x)
    loo = [((np.delete(x, i) @ np.delete(y, i)) / (np.delete(x, i) @ np.delete(x, i))) * x[i] - y[i]
           for i in range(len(x))]
    return b, np.sqrt(np.mean(np.square(loo)))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else 'build'
    catalog = pd.read_csv(PROJECT / 'movie_catalog.csv').set_index('movie_id')
    catalog = catalog[catalog.split.isin(['data', 'test'])]
    if what == 'landings':
        measure_landings(catalog)
        return

    land = pd.read_csv(LANDINGS).set_index('movie')
    fits = []
    for path, sites in [('phase1_main_fits.csv', 6), ('phase2_data18_fits.csv', 18), ('phase2_test_fits.csv', None)]:
        f = PROJECT / path
        if not f.exists():
            print(f'missing {path}: those movies will be left out')
            continue
        t = pd.read_csv(f)
        t['sites'] = t.sites if 'sites' in t else sites
        fits.append(t[['movie', 'sites', 'D1', 'kon', 'kloss']])
    fits = pd.concat(fits).drop_duplicates('movie', keep='last').set_index('movie')
    fits['decline'] = -np.log(land.landing_ratio.reindex(fits.index))

    ranges = pd.read_csv(PROJECT / 'phase1_kdig_ranges.csv').set_index('movie')
    truth = pd.read_csv(PUBLIC / 'examples_kinetics' / 'kinetics.csv').set_index('movie_id')
    known = ranges[ranges.index.isin(fits.index)].join(fits[['kon', 'decline']].rename(columns={'kon': 'kon_steady'}))
    b, spread = kon_rule(known.dropna(subset=['decline']))
    print(f'kon correction: factor exp({b:.3f} * decline in landings), '
          f'typical error when a movie is left out {spread:.3f} in log, on {len(known)} movies')

    share = pd.concat([(truth.kdig / (truth.koff + truth.kdig)),
                       (ranges.kdig / ranges.kloss)[ranges.verdict != 'not separable']])
    default_share = float(share.median())
    print(f'kdig share of koff + kdig: median {default_share:.3f} over {len(share)} movies '
          f'with an estimate (range {share.min():.2f} to {share.max():.2f})')

    out = fits.copy()
    out['kon'] = out.kon * np.exp(b * out.decline.fillna(0))
    usable = ranges[ranges.verdict != 'not separable']
    out['kdig_share'] = out.index.map(usable.kdig / usable.kloss).fillna(default_share)
    out['source'] = np.where(out.index.isin(usable.index), 'profile likelihood', 'median share')
    out['kdig'] = out.kloss * out.kdig_share
    out['koff'] = out.kloss - out.kdig
    out['D_anchor'] = out.D1 * D1_TO_ANCHOR
    # Movies whose own starting kon was fitted directly keep that value.
    direct = ranges.kon_start[ranges.index.isin(out.index)]
    out.loc[direct.index, 'kon'] = direct
    out.loc[direct.index, 'source'] = out.loc[direct.index, 'source'] + ', kon from falling LPS'

    out['split'] = catalog.split.reindex(out.index)
    SUB.mkdir(exist_ok=True)
    for split in ('data', 'test'):
        template = pd.read_csv(PUBLIC / f'submission_template_{split}.csv')[['movie_id']]
        rows = template.merge(out.reset_index().rename(columns={'movie': 'movie_id'}),
                              on='movie_id', how='left')
        gaps = rows[rows.kon.isna()].movie_id.tolist()
        if gaps:
            print(f'{split}: {len(gaps)} movies have no fit yet, e.g. {gaps[:5]}')
        save_csv(rows[['movie_id', 'kon', 'koff', 'kdig', 'D_anchor']], SUB / f'params_{split}.csv')
        print(f'wrote {SUB / f"params_{split}.csv"} with {rows.kon.notna().sum()} of {len(rows)} movies filled')

    print('\nBond count files')
    missing, wrong = [], []
    for movie, r in catalog.iterrows():
        f = SUB / 'bonds' / f'{movie}.csv'
        if not f.exists():
            missing.append(movie)
            continue
        with f.open() as stream:
            n = sum(1 for _ in stream) - 1
        if n != land.positions.get(movie, n):
            wrong.append((movie, n, int(land.positions[movie])))
    print(f'{len(catalog) - len(missing)} of {len(catalog)} movies have a count file')
    if missing:
        print(f'  missing, e.g.: {missing[:5]}')
    if wrong:
        print(f'  wrong number of rows: {wrong[:5]}')
    save_csv(out.round(6).reset_index(), PROJECT / 'phase2_submission_rates.csv')
    print()
    summary = out.assign(condition=catalog.condition_id.reindex(out.index).fillna('test'))
    print(summary.groupby('condition')[['kon', 'koff', 'kdig', 'D_anchor']].median().round(5).to_string())


if __name__ == '__main__':
    main()
