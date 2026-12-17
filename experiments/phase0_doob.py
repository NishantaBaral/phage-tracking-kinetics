"""KL + Wasserstein sequence decoding conditioned on an observed run lasting to its last frame."""
from phase0_kl_mixture import PROJECT, SHOW_MOVIE, SHOW_TRACK, load_examples
from phase0_distances import choose, distance_scores, relative_cost
from phase0_smoothing import TOLERANCE_SECONDS, contiguous_blocks, plot_example, score
import numpy as np
import pandas as pd


def estimate_chain(training, manifest, classes):
    """Learn segment-start frequencies and next-frame visibility from training labels."""
    size = len(classes)
    starts = np.full(size, 0.5)
    counts = np.full((size, size), 0.5)
    breaks = np.full(size, 0.5)
    for movie, frame in training.items():
        state = np.searchsorted(classes, frame.bonds)
        indices = np.asarray(contiguous_blocks(frame))
        first, last = indices[:, 0], indices[:, 1] - 1
        starts += np.bincount(state[first], minlength=size)
        continuing = np.ones(len(frame), dtype=bool)
        continuing[last] = False
        src = np.flatnonzero(continuing)
        np.add.at(counts, (state[src], state[src + 1]), 1)
        # A gap or early track ending breaks visibility. Movie-end observations are censored.
        observed_break = frame.frame.to_numpy()[last] < manifest.loc[movie, 'n_frames'] - 1
        breaks += np.bincount(state[last[observed_break]], minlength=size)
    return starts / starts.sum(), counts / (counts.sum(axis=1) + breaks)[:, None]


def survival_kernels(q, max_steps):
    """h[r] = Q^r 1 up to a common scale. kernels[r] conditions on r remaining steps."""
    h = np.ones((max_steps + 1, len(q)))
    kernels = np.empty((max_steps + 1, *q.shape))
    kernels[0] = np.eye(len(q))
    for r in range(1, max_steps + 1):
        weighted = q * h[r - 1][None, :]
        sums = weighted.sum(axis=1)
        kernels[r] = weighted / sums[:, None]
        h[r] = sums / sums.max()
    return h, kernels


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def decode(emissions, blocks, initial, q, condition):
    """Forward-backward marginal modes; process runs of different lengths in parallel."""
    starts, ends = np.asarray(blocks).T
    lengths = ends - starts
    order = np.argsort(lengths)[::-1]
    starts = starts[order]
    lengths = lengths[order]
    longest = lengths.max()
    active_sizes = np.bincount(lengths, minlength=longest + 1)[1:][::-1].cumsum()[::-1]
    h, kernels = survival_kernels(q, longest - 1)
    ordinary = normalize(q)
    forward = np.empty_like(emissions)
    start_weights = initial * h[lengths - 1] if condition else initial
    forward[starts] = normalize(start_weights * emissions[starts])
    for depth in range(1, longest):
        n = active_sizes[depth]
        at = starts[:n] + depth
        trans = kernels[lengths[:n] - depth] if condition else ordinary
        pred = (forward[at - 1, None, :] @ trans)[:, 0, :]
        forward[at] = normalize(pred * emissions[at])

    backward = np.ones((len(starts), len(initial)))
    choices = np.empty(len(emissions), dtype=int)
    for depth in range(longest - 1, -1, -1):
        n = active_sizes[depth]
        at = starts[:n] + depth
        choices[at] = (forward[at] * backward[:n]).argmax(axis=1)
        if depth:
            trans = kernels[lengths[:n] - depth] if condition else ordinary
            downstream = emissions[at] * backward[:n]
            backward[:n] = normalize((trans @ downstream[:, :, None])[:, :, 0])
    return choices


def main():
    movies, manifest = load_examples()
    rows = []
    for movie, test in movies.items():
        train = {k: v for k, v in movies.items() if k != movie}
        labels = pd.concat([v.bonds for v in train.values()])
        classes = np.sort(labels.unique())
        kl, w1 = distance_scores(list(train.values()), test, classes, span_steps=1)
        cost = (relative_cost(kl) + relative_cost(w1)) / 2
        # Fixed unit temperature. These overlapping-window evidence weights are heuristic.
        emissions = np.exp(-np.nan_to_num(cost, nan=0.0))
        initial, q = estimate_chain(train, manifest, classes)
        blocks = contiguous_blocks(test)
        plain = classes[decode(emissions, blocks, initial, q, condition=False)]
        conditioned = classes[decode(emissions, blocks, initial, q, condition=True)]
        independent = choose(cost, classes, labels.mode().iloc[0])
        for name, predicted in [('KL + W1', independent), ('Temporal', plain), ('Doob', conditioned)]:
            stats = score(test.bonds.to_numpy(), predicted, blocks, TOLERANCE_SECONDS / manifest.loc[movie, 'dt_s'])
            rows.append(dict(movie=movie, method=name, **stats))
        if movie == SHOW_MOVIE:
            sel = test.track_id.eq(SHOW_TRACK)
            plot_example(test.loc[sel], plain[sel], conditioned[sel], 'Doob · conditioned on continued observation',
                         PROJECT / 'phase0_doob.png', first_title='Temporal decoder · ordinary transitions')
    results = pd.DataFrame(rows)
    pooled = results.groupby('method', as_index=False).sum(numeric_only=True).assign(movie='all')
    results = pd.concat([results, pooled], ignore_index=True)
    results['exact_accuracy'] = results.exact / results.positions
    results['mean_absolute_error'] = results.absolute_error / results.positions
    results['event_precision'] = results.matched / results.predicted_events
    results['event_recall'] = results.matched / results.true_events
    results.to_csv(PROJECT / 'phase0_doob_scores.csv', index=False)
    print(results[['movie', 'method', 'exact_accuracy', 'mean_absolute_error', 'event_precision', 'event_recall']].to_string(index=False))


if __name__ == '__main__':
    main()
