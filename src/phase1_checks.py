"""Two checks of the HMM.

    python phase1_checks.py simulation   known event times, same pipeline
    python phase1_checks.py kinetics     movies with known rates, no counts
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from phase1_hmm import (PROJECT, PUBLIC, TOLERANCE_SECONDS, Tracks, evaluate_all, fit_labeled, fit_unlabeled,
                        load_examples, report)
from phase1_simulator import Movie, simulate_movie
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 20261215
DWELL_EDGES = [0, 2, 5, 10, 20, 40, np.inf]


def simulated_twins(movies, manifest):
    """One simulated movie per labeled movie, using parameters measured from its labels."""
    rng = np.random.default_rng(SEED)
    twins, events = {}, {}
    for name, frame in movies.items():
        info = manifest.loc[name]
        p = fit_labeled({name: frame}, manifest)
        gap = Tracks(frame, info.dt_s, info.n_frames).gap
        missed = 1 - (gap > 0).sum() / gap.sum()
        settings = dict(kon=p.kon, kloss=p.kloss, D1=p.D1, alpha=p.alpha, D_spread=p.spread, missed=missed,
                        dt=info.dt_s, n_frames=int(info.n_frames))
        # Some particles leave before five observations. Scale landings to match the track count.
        pilot, _ = simulate_movie(Movie(landings=2000, **settings), rng)
        landings = frame.track_id.nunique() * 2000 / pilot.track_id.nunique()
        sim, events[name] = simulate_movie(Movie(landings=landings, **settings), rng)
        single = sim.track_id.eq(sim.track_id.shift()) & sim.frame.diff().eq(1)
        sim['step'] = np.hypot(sim.x_um.diff(), sim.y_um.diff()) / np.sqrt(sim.t_s.diff().where(single))
        sim['stable'] = single & sim.bonds.eq(sim.bonds.shift())
        twins[name] = sim
        print(f'{name}: real {frame.track_id.nunique()} tracks, {len(frame)} positions, mean count '
              f'{frame.bonds.mean():.2f} | simulated {sim.track_id.nunique()}, {len(sim)}, {sim.bonds.mean():.2f}')
    return twins, events


def true_changes(sim, events, dt):
    """Place exact events in the one-frame intervals that contain them."""
    e = events.copy()
    e['dwell_after'] = e.groupby('track_id').t_s.shift(-1) - e.t_s
    e['frame'] = np.ceil(e.t_s / dt).astype(int)
    rows = sim[['track_id', 'frame']].assign(row=np.arange(len(sim)), after_gap=sim.step.isna().to_numpy())
    e = e.merge(rows[~rows.after_gap], on=['track_id', 'frame'])
    e['direction'] = e.after - e.before
    e['shortest_dwell'] = e[['dwell_before', 'dwell_after']].min(axis=1)
    net = e.groupby('row').direction.sum().abs().sum()
    alone = e[~e.row.duplicated(keep=False)]
    return alone, len(e), int(len(e) - net)


def match(truth, guess, track, tolerance):
    """One-to-one matches in the same direction and track. Returns index pairs."""
    pairs = []
    for direction in [-1, 1]:
        t = truth[truth.direction == direction].sort_values('row')
        g = guess[guess.direction == direction].sort_values('row')
        i = j = 0
        tr, gr = t.row.to_numpy(), g.row.to_numpy()
        while i < len(tr) and j < len(gr):
            if track[tr[i]] != track[gr[j]]:
                i, j = (i + 1, j) if tr[i] < gr[j] else (i, j + 1)
            elif gr[j] - tr[i] < -tolerance:
                j += 1
            elif gr[j] - tr[i] > tolerance:
                i += 1
            else:
                pairs.append((t.index[i], g.index[j]))
                i, j = i + 1, j + 1
    return pairs


def simulation():
    movies, manifest = load_examples()
    twins, exact = simulated_twins(movies, manifest)
    output = evaluate_all(twins, manifest)
    report(output, 'phase1_simulation')
    detail, hidden = [], []
    for name, sim in twins.items():
        dt = manifest.loc[name, 'dt_s']
        truth, total, cancelled = true_changes(sim, exact[name], dt)
        hidden.append((total, cancelled))
        track = sim.track_id.to_numpy()
        doob = output[name][3]['Doob (Phase 0)']
        step = np.sign(np.diff(doob, prepend=doob[0])) * sim.step.notna().to_numpy()
        e = output[name][4]['refit']
        guesses = {'Doob (Phase 0)': pd.DataFrame(dict(row=np.flatnonzero(step), direction=step[step != 0])),
                   'HMM events, 0.35': e[e.expected >= 0.35], 'HMM events, 0.2': e[e.expected >= 0.2]}
        for method, g in guesses.items():
            g = g.reset_index(drop=True)
            error = pd.Series(np.nan, index=truth.index)
            for t, j in match(truth, g, track, TOLERANCE_SECONDS / dt):
                error[t] = sim.t_s.iloc[g.row[j]] - dt / 2 - truth.t_s[t]
            detail.append(truth.assign(method=method, movie=name, timing_error_s=error))
    detail = pd.concat(detail, ignore_index=True)
    total, cancelled = np.sum(hidden, axis=0)
    print(f'\nExact events inside one-frame intervals: {total}. Invisible because they cancel within a frame: '
          f'{cancelled} ({cancelled / total:.1%})')
    detail['dwell_bin'] = pd.cut(detail.shortest_dwell, DWELL_EDGES)
    found = detail.timing_error_s.notna()
    table = found.groupby([detail.method, detail.dwell_bin], observed=True).mean().unstack(0)
    table['events'] = detail[detail.method.eq('Doob (Phase 0)')].groupby('dwell_bin', observed=True).size()
    table.to_csv(PROJECT / 'phase1_simulation_dwell.csv')
    print('\nShare of events found, by the shorter of the two neighbouring dwell times (s)')
    print(table.round(3).to_string())
    print('\nMatched-event timing error (s)')
    print(detail[found].groupby('method').timing_error_s.agg(
        ['size', 'mean', lambda x: x.abs().median()]).round(3).to_string())
    plot(table)


def plot(table):
    fig, ax = plt.subplots(figsize=(8, 4.2), layout='constrained')
    labels = ['0–2', '2–5', '5–10', '10–20', '20–40', 'over 40']
    for method, color in [('Doob (Phase 0)', '#6e797a'), ('HMM events, 0.35', '#137c80'), ('HMM events, 0.2', '#a64a2a')]:
        ax.plot(labels, table[method] * 100, marker='o', color=color, lw=2, label=method)
    ax.set(xlabel='Shorter of the two neighbouring dwell times (s)', ylabel='Events found (%)', ylim=(0, None),
           title='Simulated movies: events found within ±2 s')
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(PROJECT / 'phase1_simulation_dwell.png', dpi=160)
    plt.close(fig)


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
    {'simulation': simulation, 'kinetics': kinetics}[sys.argv[1]]()
