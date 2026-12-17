"""Bayes error with the HMM: how low can the count error go, and does deciding by it help?

Real labeled movies only, each scored with nothing learned from its own labels:
    python phase2_bayes_error.py

1. Bayes error. The HMM's own value is 1 - mean(largest posterior). A second estimate does not
   trust the HMM's probabilities: nearest neighbours among positions of OTHER tracks of the same
   movie, using their true counts, with the Cover-Hart lower bound.
2. Decisions. Choose counts by smallest expected error, with or without a correction of the
   posterior (one temperature, one offset per count) learned on the other two movies.
3. Trust. Accuracy of the most confident positions.
"""
from phase1_hmm import (PROJECT, Tracks, fit_labeled, fit_unlabeled, load_examples, posterior,
                        log_likelihood, step_tables, step_weights)
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.special import log_softmax

CACHE = PROJECT / '.bayes-cache'
K = 6


def viterbi(p, tracks, weight):
    """Most likely whole path, each track using its most probable diffusivity multiplier."""
    parts, best = p.particles(), weight.argmax(axis=0)
    out = np.empty(tracks.size, dtype=int)
    for m, (_, q) in enumerate(parts):
        P, leave, var = step_tables(q, tracks)
        for i in np.flatnonzero(best == m):
            a, n = tracks.first[i], tracks.length[i]
            s, back = np.log(q.start), np.empty((n, K), dtype=int)
            if n > 1:
                w = np.log(np.maximum(step_weights(np.arange(a + 1, a + n), tracks, P, var), 1e-300))
            for t in range(1, n):
                joint = s[:, None] + w[t - 1]
                back[t] = joint.argmax(axis=0)
                s = joint[back[t], np.arange(K)]
            if tracks.left[i]:
                s = s + np.log(leave)
            k = s.argmax()
            for t in range(n - 1, -1, -1):
                out[a + t] = k
                k = back[t, k] if t else k
    return out + 1


def infer(args):
    """Posterior of `target`, with labels used only from `sources`."""
    target, sources, movies, manifest = args
    path = CACHE / f'{target}_from_{"_".join(sources)}.npz'
    if not path.exists():
        info = manifest.loc[target]
        tracks = Tracks(movies[target], info.dt_s, info.n_frames)
        p = fit_unlabeled(fit_labeled({m: movies[m] for m in sources}, manifest), tracks)
        gamma, _, weight = posterior(p, tracks)
        path_guess = viterbi(p, tracks, weight) if target not in sources else np.zeros(0, int)
        np.savez(path, gamma=gamma, viterbi=path_guess)
    z = np.load(path)
    return (target, sources), (z['gamma'], z['viterbi'])


def correct(q, gamma):
    return log_softmax(np.exp(q[0]) * np.log(np.maximum(gamma, 1e-12)) + np.r_[0, q[1:]], axis=1)


def learn(pairs, smooth_error):
    """Correction learned from (posterior, true count) pairs, each movie weighing the same.
    Either by likelihood, or by minimizing the expected number of wrong counts directly."""
    pairs = [(g[::5], k[::5]) for g, k in pairs]  # neighbouring positions say nearly the same

    def loss(q):
        total = 0
        for g, k in pairs:
            l = correct(q, g)
            at = np.arange(len(k))
            if smooth_error:
                sharp = log_softmax(8 * l, axis=1)  # close to the hard choice, but smooth
                total -= np.exp(sharp[at, k - 1]).mean()
            else:
                total -= l[at, k - 1].mean()
        return total
    start = np.zeros(K)
    if smooth_error:
        start = learn(pairs, False)
    return minimize(loss, start, method='L-BFGS-B').x


def features(gamma, frame, info):
    """What the neighbours are compared on: the HMM posterior, plus raw step sizes around each
    position at four time scales, in case the HMM missed something in them."""
    logit = np.sqrt(gamma)
    t = frame.track_id.to_numpy()
    step = pd.Series(frame.step.to_numpy() ** 2 / 1.0)
    local = []
    for w in (3, 9, 31, 101):
        mean = step.groupby(t).transform(lambda s: s.rolling(w, center=True, min_periods=1).mean())
        local.append(np.log(mean.fillna(step.mean()).to_numpy() + 1e-4))
    local = np.column_stack(local)
    return logit, np.column_stack([logit, 0.25 * (local - local.mean(0)) / local.std(0)])


def neighbours(args):
    """Nearest-neighbour error inside one movie; neighbours always come from the other tracks."""
    name, which, x, k, track, seed = args
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.unique(track))
    half = np.isin(track, ids[:len(ids) // 2])
    first = wrong = total = 0
    for side in (half, ~half):
        tree = cKDTree(x[side])
        test = rng.choice(np.flatnonzero(~side), min(40000, (~side).sum()), replace=False)
        _, near = tree.query(x[test], k=300)
        labels = k[side][near]
        first += (labels[:, 0] != k[test]).sum()
        votes = np.stack([(labels == c).sum(axis=1) for c in range(1, K + 1)], axis=1)
        wrong += (votes.argmax(axis=1) + 1 != k[test]).sum()
        total += len(test)
    r, c = first / total, (K - 1) / K
    return dict(movie=name, compared_on=which, positions=total, nearest_error=r,
                lower_bound=c * (1 - np.sqrt(max(0, 1 - r / c))), upper_bound=wrong / total)


def main():
    CACHE.mkdir(exist_ok=True)
    movies, manifest = load_examples()
    names = list(movies)
    truth = {m: movies[m].bonds.to_numpy() for m in names}
    jobs = []
    for held in names:
        rest = tuple(m for m in names if m != held)
        jobs += [(t, rest, movies, manifest) for t in names]
    with ProcessPoolExecutor(9) as pool:
        result = dict(pool.map(infer, jobs))

        rows, bayes, trust, calibration, offsets = [], [], [], [], []
        near = []
        for held in names:
            rest = tuple(m for m in names if m != held)
            (g, path), k = result[held, rest], truth[held]
            train = [(result[m, rest][0], truth[m]) for m in rest]
            q_like, q_error, q_own = learn(train, False), learn(train, True), learn([(g, k)], True)
            offsets += [dict(movie=held, correction=c, sharpness=np.exp(q[0]), **{f'offset_{i+2}': v for i, v in enumerate(q[1:])})
                        for c, q in [('likelihood', q_like), ('fewest errors', q_error), ('own labels', q_own)]]
            guesses = {
                'HMM, most probable count (current)': g.argmax(1) + 1,
                'HMM, most probable whole path': path,
                'HMM, smallest expected distance (median)': (g.cumsum(1) < 0.5).sum(1) + 1,
                'HMM + correction, likelihood': correct(q_like, g).argmax(1) + 1,
                'HMM + correction, fewest errors': correct(q_error, g).argmax(1) + 1,
                'cheating: correction from its own labels': correct(q_own, g).argmax(1) + 1}
            rows += [dict(movie=held, method=m, positions=len(k), exact=(v == k).sum(), absolute_error=np.abs(v - k).sum(),
                          within_one=(np.abs(v - k) <= 1).sum()) for m, v in guesses.items()]
            top, right = g.max(1), g.argmax(1) + 1 == k
            bayes.append(dict(movie=held, positions=len(k), hmm_bayes_error=1 - top.mean(), real_error=1 - right.mean()))
            trust.append(pd.DataFrame(dict(movie=held, confidence=top, right=right,
                                           one=np.abs(g.argmax(1) + 1 - k) <= 1, count=k)))
            posterior_only, both = features(g, movies[held], manifest.loc[held])
            t = movies[held].track_id.to_numpy()
            near += [pool.submit(neighbours, (held, w, x, k, t, 157))
                     for w, x in [('HMM posterior', posterior_only), ('HMM posterior + raw steps', both)]]
        near = pd.DataFrame([f.result() for f in near])

    rows = pd.DataFrame(rows)
    rows = pd.concat([rows, rows.groupby('method', as_index=False, sort=False).sum(numeric_only=True).assign(movie='all')])
    for c in ('exact', 'absolute_error', 'within_one'):
        rows[c] = rows[c] / rows.positions
    rows.to_csv(PROJECT / 'phase2_bayes_error_decisions.csv', index=False)
    print(rows.pivot(index='method', columns='movie', values='exact').loc[rows.method.unique()].round(4).to_string(), '\n')
    print(rows[rows.movie.eq('all')].drop(columns=['movie', 'positions']).round(4).to_string(index=False), '\n')

    bayes = pd.DataFrame(bayes)
    w = bayes.positions / bayes.positions.sum()
    bayes.loc[len(bayes)] = ['all', bayes.positions.sum(), (w * bayes.hmm_bayes_error).sum(), (w * bayes.real_error).sum()]
    bayes.to_csv(PROJECT / 'phase2_bayes_error.csv', index=False)
    print(bayes.round(4).to_string(index=False), '\n')
    near.to_csv(PROJECT / 'phase2_bayes_error_neighbours.csv', index=False)
    print(near.round(4).to_string(index=False), '\n')
    print(pd.DataFrame(offsets).round(3).to_string(index=False), '\n')

    trust = pd.concat(trust)
    trust['bin'] = pd.cut(trust.confidence, np.arange(0.1, 1.01, 0.1))
    print(trust.groupby('bin', observed=True).agg(share=('right', lambda r: len(r) / len(trust)), confidence=('confidence', 'mean'),
                                                  right=('right', 'mean')).round(3).to_string(), '\n')
    s = trust.sort_values('confidence', ascending=False)
    cover = pd.DataFrame([dict(movie=m, kept=f, exact=d.right[:int(f * len(d))].mean(), within_one=d.one[:int(f * len(d))].mean(),
                               lowest_confidence=d.confidence.iloc[int(f * len(d)) - 1])
                          for m, d in [('all', s)] + list(s.groupby('movie')) for f in (.05, .1, .2, .3, .5, .75, 1)])
    cover.to_csv(PROJECT / 'phase2_bayes_error_trust.csv', index=False)
    print(cover.pivot(index='kept', columns='movie', values='exact').round(3).to_string(), '\n')
    running = s.right.expanding().mean().to_numpy()
    for goal in (.9, .8, .7):
        n = np.flatnonzero(running[1000:] >= goal)
        print(f'{goal:.0%} exact is reached by keeping the top {0 if not len(n) else (n[-1] + 1001) / len(s):.1%}')
    print(trust.groupby('count').agg(share=('right', lambda r: len(r) / len(trust)), right=('right', 'mean'),
                                     confidence=('confidence', 'mean')).round(3).to_string())


if __name__ == '__main__':
    main()
