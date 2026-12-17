"""Does zero-dimensional persistent homology add anything to the HMM? Real labeled movies only.

    python phase1_topology.py

1. Path shape: H0 of the points in a window. Deaths are the minimum-spanning-tree edges.
2. Timeline: drop rises and falls of the HMM's expected count with persistence below a threshold.
3. Events: persistent rises and falls of local speed, alone and as support for HMM events.
Settings are chosen on two movies and scored on the third.
"""
from paths import PROJECT
from hmm import Tracks, fit_labeled, posterior, MULTIPLIER_GRID
from metrics import contiguous_blocks
from compare import find_events, rotated, score_events
from phase0_kl_mixture import load_examples
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd

WINDOWS = [8, 16, 32]
BINS = 12
TAUS = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def track_bounds(frame):
    first = np.flatnonzero(np.r_[True, np.diff(frame.track_id) != 0])
    return first, np.r_[first[1:], len(frame)]


def window_features(frame, w):
    """H0 summaries of w consecutive points around each position, and the plain mean squared step."""
    xy = frame[['x_um', 'y_um']].to_numpy()
    first, stop = track_bounds(frame)
    length = np.repeat(stop - first, stop - first)
    lo, hi = np.repeat(first, stop - first), np.repeat(stop, stop - first)
    start = np.clip(np.arange(len(frame)) - w // 2, lo, np.maximum(hi - w, lo))
    ok = length >= w
    out = {n: np.full(len(frame), np.nan) for n in ['total', 'largest', 'entropy', 'msd']}
    rows = np.flatnonzero(ok)
    for chunk in np.array_split(rows, max(1, len(rows) // 40000)):
        P = xy[start[chunk][:, None] + np.arange(w)]
        n = np.arange(len(chunk))
        best = np.full((len(chunk), w), np.inf)
        free = np.ones((len(chunk), w), dtype=bool)
        free[:, 0] = False
        now = np.zeros(len(chunk), dtype=int)
        deaths = np.empty((len(chunk), w - 1))
        for j in range(w - 1):  # Prim's algorithm on every window at once
            best = np.minimum(best, ((P - P[n, now][:, None]) ** 2).sum(axis=2))
            now = np.where(free, best, np.inf).argmin(axis=1)
            deaths[:, j] = np.sqrt(best[n, now])
            free[n, now] = False
        total = deaths.sum(axis=1)
        share = deaths / total[:, None]
        out['total'][chunk] = np.log(total / (w - 1))
        out['largest'][chunk] = np.log(deaths.max(axis=1) / total * (w - 1))
        out['entropy'][chunk] = -(share * np.log(share + 1e-12)).sum(axis=1)
        out['msd'][chunk] = 0.5 * np.log((np.diff(P, axis=1) ** 2).sum(axis=2).mean(axis=1))
    return out


def turning_points(f, tau):
    """Alternating minima and maxima of a 1D signal whose persistence exceeds tau."""
    points, low, high, seek = [], 0, 0, 0
    for i in range(1, len(f)):
        if f[i] > f[high]:
            high = i
        if f[i] < f[low]:
            low = i
        if seek >= 0 and f[high] - f[i] > tau:     # the maximum at 'high' is persistent
            if seek == 0 and low < high and f[high] - f[low] > tau:
                points.append(low)
            points.append(high)
            low, high, seek = i, i, -1
        elif seek <= 0 and f[i] - f[low] > tau:    # the minimum at 'low' is persistent
            if seek == 0 and high < low and f[high] - f[low] > tau:
                points.append(high)
            points.append(low)
            low, high, seek = i, i, 1
    return points


def simplify(f, tau):
    """Make the signal monotone between persistent turning points, removing smaller wiggles."""
    if tau == 0 or len(f) < 3:
        return f
    cuts = [0, *turning_points(f, tau), len(f) - 1]
    out = f.copy()
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b > a:
            s = f[a:b + 1]
            if s[-1] >= s[0]:
                out[a:b + 1] = (np.maximum.accumulate(s) + np.minimum.accumulate(s[::-1])[::-1]) / 2
            else:
                out[a:b + 1] = (np.minimum.accumulate(s) + np.maximum.accumulate(s[::-1])[::-1]) / 2
    return out


def speed_events(frame, speed, tau):
    """One event per persistent rise or fall, placed where it crosses its middle level."""
    found = []
    for a, b in zip(*track_bounds(frame)):
        f = speed[a:b]
        good = np.isfinite(f)
        if good.sum() < 5:
            continue
        idx = np.flatnonzero(good)
        g = f[idx]
        cuts = turning_points(g, tau)
        for i, j in zip(cuts[:-1], cuts[1:]):
            middle = (g[i] + g[j]) / 2
            up = g[j] > g[i]
            cross = i + np.flatnonzero((g[i:j + 1] >= middle) if up else (g[i:j + 1] <= middle))[0]
            found.append((a + idx[cross], -1 if up else 1, abs(g[j] - g[i])))  # faster means a lost bond
    return pd.DataFrame(found, columns=['row', 'direction', 'persistence'])


def prepare(args):
    name, movies, manifest = args
    frame, info = movies[name], manifest.loc[name]
    saved = pd.read_csv(PROJECT / 'phase1_hmm_parameters.csv').query("movie == @name and source == 'refit'").iloc[0]
    p = replace(fit_labeled({k: v for k, v in movies.items() if k != name}, manifest),
                **{q: saved[q] for q in ['D1', 'alpha', 'kon', 'kloss', 'spread']})
    tracks = Tracks(frame, info.dt_s, info.n_frames)
    gamma, change, weight = posterior(p, tracks)
    own = np.empty(len(frame))
    for a, n, m in zip(tracks.first, tracks.length, (weight * (p.spread * MULTIPLIER_GRID)[:, None]).sum(axis=0)):
        own[a:a + n] = m
    scale = 0.5 * (np.log(4 * p.D1) + own)  # this movie's and this particle's own speed
    features = {}
    for w in WINDOWS:
        for key, v in window_features(frame, w).items():
            features[key, w] = v - scale if key in ('total', 'msd') else v
    mean = gamma @ np.arange(1, 7)
    bounds = list(zip(*track_bounds(frame)))
    cleaned = {t: np.concatenate([simplify(mean[a:b], t) for a, b in bounds]) for t in TAUS}
    events = find_events(change, frame, 2, 0.1)
    topo = {t: speed_events(frame, features['msd', 16] if t else None, t) for t in (0.3, 0.45, 0.6, 0.8)}
    return dict(name=name, k=frame.bonds.to_numpy(), gamma=gamma, features=features, cleaned=cleaned, events=events,
                topo=topo, frame=frame[['track_id', 'frame']], blocks=contiguous_blocks(frame))


def hmm_cell(gamma):
    """Summarize the HMM's answer: best count, runner-up, and how sure it is."""
    order = np.argsort(-gamma, axis=1)
    sure = np.digitize(gamma[np.arange(len(gamma)), order[:, 0]], [0.4, 0.5, 0.6, 0.75])
    return order[:, 0] * 30 + order[:, 1] * 5 + sure


def lookup(train, test, keys):
    """Most common true count for each (HMM answer, feature bins) cell in the training movies."""
    def cells(d, edges):
        c = hmm_cell(d['gamma'])
        for key, e in zip(keys, edges):
            v = d['features'][key]
            c = c * (BINS + 1) + np.where(np.isfinite(v), np.searchsorted(e, v), BINS)
        return c
    edges = [np.nanquantile(np.concatenate([d['features'][key] for d in train]), np.arange(1, BINS) / BINS) for key in keys]
    size = 180 * (BINS + 1) ** len(keys)
    table = np.zeros((size, 6))
    for d in train:
        np.add.at(table, (cells(d, edges), d['k'] - 1), 1)
    prior = 20 * test['gamma']  # thin cells fall back to the HMM
    return (table[cells(test, edges)] + prior).argmax(axis=1) + 1


def main():
    movies, manifest = load_examples()
    with ProcessPoolExecutor(3) as pool:
        data = {d['name']: d for d in pool.map(prepare, [(m, movies, manifest) for m in movies])}
    rows, event_rows, rng = [], [], np.random.default_rng(157)
    for name, test in data.items():
        train = [d for m, d in data.items() if m != name]
        k = test['k']
        guesses = {'HMM': test['gamma'].argmax(axis=1) + 1, 'HMM + table, no new clue': lookup(train, test, [])}
        for w in WINDOWS:
            guesses[f'HMM + ordinary step size, {w} points'] = lookup(train, test, [('msd', w)])
            guesses[f'HMM + H0 total, {w} points'] = lookup(train, test, [('total', w)])
            guesses[f'HMM + H0 largest, {w} points'] = lookup(train, test, [('largest', w)])
            guesses[f'HMM + H0 entropy, {w} points'] = lookup(train, test, [('entropy', w)])
        guesses['HMM + H0 total and largest, 16 points'] = lookup(train, test, [('total', 16), ('largest', 16)])
        rounded = {t: lambda d, t=t: np.clip(np.floor(d['cleaned'][t] + 0.5), 1, 6) for t in TAUS}
        best = max(TAUS[1:], key=lambda t: sum((rounded[t](d) == d['k']).sum() for d in train))
        guesses['HMM expected count, rounded'] = rounded[0](test)
        guesses['HMM expected count, cleaned by persistence'] = rounded[best](test)
        for method, g in guesses.items():
            rows.append(dict(movie=name, method=method, positions=len(k), exact=(g == k).sum(), absolute_error=np.abs(g - k).sum(),
                             threshold=best if 'cleaned' in method else np.nan))

        def add(label, e, setting):
            hit = score_events(k, e, test['blocks'], 2)
            luck = score_events(k, rotated(e, test['frame'], rng), test['blocks'], 2)['matched']
            event_rows.append(dict(movie=name, setting=setting, method=label, **hit, luck=luck))

        hmm_events = test['events'].sort_values('expected', ascending=False)
        for t, topo in test['topo'].items():
            add('persistent speed changes', topo, t)
            add('HMM, same number', hmm_events.head(len(topo)), t)
            supported = np.zeros(len(hmm_events), dtype=bool)
            for direction in (-1, 1):
                at = np.sort(topo.row[topo.direction == direction].to_numpy())
                mine = (hmm_events.direction == direction).to_numpy()
                r = hmm_events.row.to_numpy()[mine]
                i = np.searchsorted(at, r)
                near = np.minimum(np.abs(at[np.clip(i, 0, len(at) - 1)] - r), np.abs(at[np.clip(i - 1, 0, len(at) - 1)] - r))
                supported[mine] = near <= 3
            both = hmm_events[supported]
            add('HMM events with topological support', both, t)
            add('HMM, same number as supported', hmm_events.head(len(both)), t)
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT / 'phase1_topology.csv', index=False)
    s = out.groupby('method', sort=False)[['positions', 'exact', 'absolute_error']].sum()
    table = (out.assign(a=100 * out.exact / out.positions).pivot(index='method', columns='movie', values='a').loc[s.index])
    table['all'], table['mean error'] = 100 * s.exact / s.positions, s.absolute_error / s.positions
    print(table.round(3).to_string())
    print('\nChosen persistence thresholds:', out.dropna().set_index('movie').threshold.to_dict())
    ev = pd.DataFrame(event_rows)
    ev.to_csv(PROJECT / 'phase1_topology_events.csv', index=False)
    e = ev.groupby(['setting', 'method'], sort=False)[['true_events', 'predicted_events', 'matched', 'luck']].sum()
    e = e.assign(precision=e.matched / e.predicted_events, luck_precision=e.luck / e.predicted_events,
                 recall=e.matched / e.true_events, luck_recall=e.luck / e.true_events)
    print('\n', e.round(3).to_string())


if __name__ == '__main__':
    main()
