"""Would a published diffusion-contact calibration improve the HMM? Real example movies only.

Knight et al. 2010, Biophys J 99:2879: D = D_lipid / N for N = 1 to 3 bound lipids, no offset.

    python phase1_calibration.py

Each law gives the diffusivity with k bonds relative to one bond. D1, kon and kloss are then
fitted to each movie's positions as usual. Counts are scored on the labeled movies, with
anything learned from labels taken from the other two. D_anchor is scored on the movies where
it is known.
"""
import phase1_hmm as hmm
from phase1_hmm import PROJECT, PUBLIC, Tracks, fit_labeled, fit_unlabeled, load_examples, posterior
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd


def measured_ratios(movies, manifest):
    """Mean squared step at each known count relative to one bond, averaged over movies."""
    logs = []
    for frame in movies.values():
        r2 = (frame.step ** 2)[frame.stable].groupby(frame.bonds).mean() - 4 * hmm.NOISE_UM ** 2
        logs.append(np.log(r2 / r2.loc[1]).to_numpy())
    return np.exp(np.mean(logs, axis=0))


LAWS = {'ours: friction k + 0.2, learned from labels': None,
        'Knight: friction proportional to k': lambda k: 1 / k,
        'one value per count, learned from labels': 'table'}


def job(args):
    name, law, kind, movies, manifest, path, info = args
    train = {m: f for m, f in movies.items() if m != name}
    p = fit_labeled(train, manifest)
    rule = LAWS[law]
    if rule == 'table':
        ratio = measured_ratios(train, manifest)
        hmm.diffusivity = lambda k, D1, alpha: D1 * ratio[np.asarray(k) - 1]
    elif rule is not None:
        hmm.diffusivity = lambda k, D1, alpha: D1 * rule(np.asarray(k, dtype=float))
    frame = movies[name] if kind == 'counts' else pd.read_parquet(path).sort_values(['track_id', 'frame']).reset_index(drop=True)
    tracks = Tracks(frame, info.dt_s, info.n_frames)
    fit = fit_unlabeled(p, tracks)
    row = dict(movie=name, law=law, kind=kind, logl=hmm.log_likelihood(fit, tracks), alpha=p.alpha, D1=fit.D1, kon=fit.kon, kloss=fit.kloss)
    if kind == 'counts':
        k, guess = frame.bonds.to_numpy(), posterior(fit, tracks)[0].argmax(axis=1) + 1
        row.update(positions=len(k), exact=(guess == k).sum(), absolute_error=np.abs(guess - k).sum())
    hmm.diffusivity = original
    return row


original = hmm.diffusivity


def main():
    movies, manifest = load_examples()
    folder = PUBLIC / 'examples_kinetics'
    info = pd.read_csv(folder / 'movies.csv').set_index('movie_id')
    answers = pd.read_csv(folder / 'kinetics.csv').set_index('movie_id')
    jobs = [(m, law, 'counts', movies, manifest, None, manifest.loc[m]) for law in LAWS for m in movies]
    jobs += [(m, law, 'rates', movies, manifest, folder / 'tracks' / f'{m}.parquet', info.loc[m]) for law in LAWS for m in answers.index]
    with ProcessPoolExecutor(9) as pool:
        rows = pd.DataFrame(pool.map(job, jobs))
    rows['logl_vs_ours'] = rows.logl - rows.movie.map(rows[rows.law.str.startswith('ours')].set_index('movie').logl)
    for q in ['D_anchor', 'kon']:
        rows[f'{q}_true'] = rows.movie.map(answers[q])
    rows['kloss_true'] = rows.movie.map(answers.koff + answers.kdig)
    rows['D1_over_D_anchor'] = rows.D1 / rows.D_anchor_true
    rows['kon_ratio'], rows['kloss_ratio'] = rows.kon / rows.kon_true, rows.kloss / rows.kloss_true
    rows.to_csv(PROJECT / 'phase1_calibration.csv', index=False)
    c = rows[rows.kind.eq('counts')]
    s = c.groupby('law', sort=False)[['positions', 'exact', 'absolute_error', 'logl_vs_ours']].sum()
    s['exact'], s['absolute_error'] = s.exact / s.positions, s.absolute_error / s.positions
    print(s.drop(columns='positions').round(4).to_string(), '\n')
    print(c.assign(share=c.exact / c.positions).pivot(index='law', columns='movie', values='share').loc[s.index].round(4).to_string(), '\n')
    r = rows[rows.kind.eq('rates')]
    print(r[['law', 'movie', 'logl_vs_ours', 'D1', 'D_anchor_true', 'D1_over_D_anchor', 'kon_ratio', 'kloss_ratio']].round(4).to_string(index=False))
    print('\nMeasured mobility relative to one bond, all labeled movies:', measured_ratios(movies, manifest).round(4))
    print('Knight 1/k:', (1 / np.arange(1, 7)).round(4))


if __name__ == '__main__':
    main()
