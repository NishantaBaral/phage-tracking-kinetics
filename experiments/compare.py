"""Reproduce the historical baseline and HMM comparisons on labeled examples."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd

from hmm import Tracks, fit_labeled, fit_unlabeled, posterior
from paths import PROJECT
from metrics import TOLERANCE_SECONDS, contiguous_blocks, matched_events, score
from phase0_kl_mixture import load_examples
from phase0_distances import choose, distance_scores, relative_cost
from phase0_doob import decode, estimate_chain

THRESHOLDS = (0.5, 0.35, 0.2)


def find_events(change, frame, window, threshold):
    """Peaks in the expected number of gains (or losses) within +/- window frames.

    Returns (row, direction, expected number). Row i is the observation just after the change.
    """
    found = []
    for start, stop in contiguous_blocks(frame):
        for column, direction in enumerate([1, -1]):
            c = change[start + 1:stop, column]
            if len(c) == 0:
                continue
            padded = np.r_[np.zeros(window), c, np.zeros(window)]
            mass = np.convolve(padded, np.ones(2 * window + 1), 'valid')
            taken = np.zeros(len(c), dtype=bool)
            for i in np.argsort(-mass, kind='stable'):
                if mass[i] < threshold:
                    break
                near = slice(max(0, i - 2 * window), i + 2 * window + 1)
                if not taken[near].any():
                    taken[i] = True
                    # Report the probability-weighted centre of this peak.
                    a = max(0, i - window)
                    local = c[a:i + window + 1]
                    centre = a + int(round((np.arange(len(local)) @ local) / local.sum()))
                    found.append((start + 1 + centre, direction, mass[i]))
    return pd.DataFrame(found, columns=['row', 'direction', 'expected'])


def score_events(actual, events, blocks, tolerance):
    """Same matching rule as phase0_smoothing.score, for events given directly."""
    truth_total = hits = 0
    for direction in [-1, 1]:
        rows = np.sort(events.row[events.direction == direction].to_numpy())
        for start, stop in blocks:
            truth = start + 1 + np.flatnonzero(np.sign(np.diff(actual[start:stop])) == direction)
            a, b = np.searchsorted(rows, [start, stop])
            truth_total += len(truth)
            hits += matched_events(truth, rows[a:b], tolerance)
    return dict(true_events=truth_total, predicted_events=len(events), matched=hits)


def rotated(events, frame, rng):
    """Move each track's events together by a random offset, keeping their number and spacing.
    Matches that remain show how often events agree by luck."""
    first = np.flatnonzero(np.r_[True, np.diff(frame.track_id) != 0])
    length = np.diff(np.r_[first, len(frame)])
    track = np.searchsorted(first, events.row, side='right') - 1
    offset = (rng.uniform(0.25, 0.75, len(first)) * length).astype(int)
    return events.assign(row=first[track] + (events.row - first[track] + offset[track]) % length[track])


def count_changes(guess, blocks):
    """Express the changes in a predicted count sequence as events."""
    step = np.sign(np.diff(guess, prepend=guess[0]))
    step[[start for start, _ in blocks]] = 0
    return pd.DataFrame(dict(row=np.flatnonzero(step), direction=step[step != 0]))


def phase0_predictions(train, test, manifest):
    """The Phase 0 distance classifier and Doob decoder, unchanged."""
    classes = np.unique(np.concatenate([v.bonds for v in train.values()]))
    kl, w1 = distance_scores(list(train.values()), test, classes, span_steps=1)
    cost = (relative_cost(kl) + relative_cost(w1)) / 2
    emissions = np.exp(-np.nan_to_num(cost))
    initial, q = estimate_chain(train, manifest, classes)
    common = pd.concat([v.bonds for v in train.values()]).mode().iloc[0]
    return {'KL + W1 (Phase 0)': choose(cost, classes, common),
            'Doob (Phase 0)': classes[decode(emissions, contiguous_blocks(test), initial, q, condition=True)]}


def evaluate(job):
    """Hold out one movie and score every method on it."""
    name, movies, manifest = job
    test, info = movies[name], manifest.loc[name]
    train = {k: v for k, v in movies.items() if k != name}
    tracks = Tracks(test, info.dt_s, info.n_frames)
    trained = fit_labeled(train, manifest)
    fits = {'training movies': trained,
            'refit, no particle spread': fit_unlabeled(replace(trained, spread=0.0), tracks),
            'refit': fit_unlabeled(trained, tracks),
            'true (reference)': fit_labeled({name: test}, manifest)}
    blocks = contiguous_blocks(test)
    tolerance = TOLERANCE_SECONDS / info.dt_s
    actual = test.bonds.to_numpy()
    predictions = phase0_predictions(train, test, manifest)
    events = {}
    for label, p in fits.items():
        gamma, change, _ = posterior(p, tracks)
        predictions[f'HMM, {label}'] = gamma.argmax(axis=1) + 1
        events[label] = find_events(change, test, int(tolerance), min(THRESHOLDS))
    rng = np.random.default_rng(157)

    def luck(e):
        return score_events(actual, rotated(e, test, rng), blocks, tolerance)['matched']

    rows = [dict(movie=name, method=m, **score(actual, guess, blocks, tolerance),
                 matched_by_luck=luck(count_changes(guess, blocks))) for m, guess in predictions.items()]
    detector = [dict(movie=name, method=label, threshold=t, **score_events(actual, kept, blocks, tolerance),
                     matched_by_luck=luck(kept))
                for label, e in events.items() for t in THRESHOLDS for kept in [e[e.expected >= t]]]
    parameters = [dict(movie=name, source=s, D1=p.D1, alpha=p.alpha, kon=p.kon, kloss=p.kloss, spread=p.spread)
                  for s, p in fits.items()]
    return rows, detector, parameters, predictions, events


def evaluate_all(movies, manifest):
    with ProcessPoolExecutor(len(movies)) as pool:
        return dict(zip(movies, pool.map(evaluate, [(name, movies, manifest) for name in movies])))


def add_rates(results):
    if 'exact' in results:
        results['exact_accuracy'] = results.exact / results.positions
        results['mean_absolute_error'] = results.absolute_error / results.positions
    results['event_precision'] = results.matched / results.predicted_events
    results['event_recall'] = results.matched / results.true_events
    results['luck_precision'] = results.matched_by_luck / results.predicted_events
    results['luck_recall'] = results.matched_by_luck / results.true_events
    return results


def summarize(rows, keys=('method',)):
    results = pd.DataFrame(rows)
    pooled = results.groupby(list(keys), as_index=False, sort=False).sum(numeric_only=True).assign(movie='all')
    return add_rates(pd.concat([results, pooled], ignore_index=True))


def report(output, stem):
    counts = summarize([r for o in output.values() for r in o[0]])
    detector = summarize([r for o in output.values() for r in o[1]], ['method', 'threshold'])
    parameters = pd.DataFrame([r for o in output.values() for r in o[2]])
    counts.to_csv(PROJECT / f'{stem}_scores.csv', index=False)
    detector.to_csv(PROJECT / f'{stem}_event_scores.csv', index=False)
    parameters.to_csv(PROJECT / f'{stem}_parameters.csv', index=False)
    print(counts[['movie', 'method', 'exact_accuracy', 'mean_absolute_error', 'event_precision',
                  'event_recall', 'luck_precision', 'luck_recall']].round(4).to_string(index=False))
    print(detector[detector.movie.eq('all')][['method', 'threshold', 'event_precision', 'event_recall',
                                               'luck_precision', 'luck_recall']]
          .round(4).to_string(index=False))
    print(parameters.round(5).to_string(index=False))


def main():
    movies, manifest = load_examples()
    report(evaluate_all(movies, manifest), 'phase1_hmm')


if __name__ == '__main__':
    main()
