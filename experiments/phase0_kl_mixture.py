"""Compare step-length distributions within a track, then classify KL scores with mixtures."""
from phase0_baseline import DATA, PROJECT, SHOW_MOVIE, SHOW_TRACK, WINDOW, local_mobility, predict
import numpy as np
import pandas as pd
from phase0_smoothing import TOLERANCE_SECONDS, contiguous_blocks, plot_example, score

BINS = 8
PSEUDOCOUNT = 0.5
MAX_SAMPLES = 12000


def reference_distributions(training, classes):
    pooled = pd.concat(training, ignore_index=True)
    steps = pooled.step.dropna()
    edges = steps.quantile(np.arange(1, BINS) / BINS).to_numpy()
    # Both endpoints must belong to the same count to contribute a reference step.
    templates = []
    for count in classes:
        stable = pooled.bonds.eq(count) & pooled.stable & pooled.step.notna()
        bins = np.searchsorted(edges, pooled.loc[stable, 'step'])
        histogram = np.bincount(bins, minlength=BINS) + PSEUDOCOUNT
        templates.append(histogram / histogram.sum())
    return edges, np.array(templates)


def window_histograms(frame, edges, span_steps=1):
    """Histogram features ending on each frame, wholly inside the original step window."""
    blocks = np.asarray(contiguous_blocks(frame))
    starts, stops = blocks.T
    lengths = stops - starts
    row = np.arange(len(frame))
    first = np.maximum(row - WINDOW // 2, np.repeat(starts + 1, lengths))
    stop = np.minimum(row + WINDOW // 2 + 1, np.repeat(stops, lengths))
    first = np.minimum(first + span_steps - 1, stop)
    bins = np.searchsorted(edges, frame.step)
    counts = np.empty((len(row), BINS))
    for b in range(BINS):
        prefix = np.r_[0, np.cumsum(bins == b)]
        counts[:, b] = prefix[stop] - prefix[first]
    p = (counts + PSEUDOCOUNT) / ((stop - first)[:, None] + BINS * PSEUDOCOUNT)
    p[stop == first] = np.nan
    return p


def window_distances(frame, edges, templates):
    p = window_histograms(frame, edges)
    # KL(P_window || Q_reference), in natural-log units.
    distances = (p * np.log(p)).sum(axis=1)[:, None] - p @ np.log(templates).T
    return distances


def component_log_density(x, mean, variance, weight):
    return np.log(weight) - 0.5 * (np.log(2 * np.pi * variance) +
                                   (x - mean) ** 2 / variance).sum(axis=1)


def fit_mixture(x):
    """EM for two diagonal Gaussians. Input KL features have training-set standardization."""
    # Initialize with a split along the KL score for the lowest count.
    order = np.argsort(x[:, 0])
    groups = np.array_split(order, 2)
    means = np.array([x[g].mean(axis=0) for g in groups])
    variances = np.array([x[g].var(axis=0) + 1e-4 for g in groups])
    weights = np.array([0.5, 0.5])
    previous = -np.inf
    for _ in range(150):
        a, b = [component_log_density(x, means[j], variances[j], weights[j]) for j in range(2)]
        total = np.logaddexp(a, b)
        likelihood = total.mean()
        if abs(likelihood - previous) < 1e-5:
            break
        previous = likelihood
        responsibility = np.column_stack((np.exp(a - total), np.exp(b - total)))
        mass = responsibility.sum(axis=0)
        weights = mass / len(x)
        for j in range(2):
            w = responsibility[:, j] / mass[j]
            means[j] = w @ x
            variances[j] = np.maximum(w @ ((x - means[j]) ** 2), 1e-4)
    return means, variances, weights


def classify(train_x, train_y, test_x, classes):
    valid = np.isfinite(train_x).all(axis=1)
    usable = np.isfinite(test_x).all(axis=1)
    center = train_x[valid].mean(axis=0)
    scale = np.maximum(train_x[valid].std(axis=0), 1e-8)
    x = (test_x[usable] - center) / scale
    scores = np.empty((len(x), len(classes)))
    rng = np.random.default_rng(157)
    for col, count in enumerate(classes):
        indices = np.flatnonzero(valid & (train_y == count))
        sample = rng.choice(indices, min(MAX_SAMPLES, len(indices)), replace=False)
        means, variances, weights = fit_mixture((train_x[sample] - center) / scale)
        a, b = [component_log_density(x, means[j], variances[j], weights[j]) for j in range(2)]
        scores[:, col] = np.logaddexp(a, b)  # equal prior on each count
    common = pd.Series(train_y).mode().iloc[0]
    nearest = np.full(len(test_x), common)
    mixture = nearest.copy()
    nearest[usable] = classes[test_x[usable].argmin(axis=1)]
    mixture[usable] = classes[scores.argmax(axis=1)]
    return nearest, mixture


def load_examples():
    movies = {}
    manifest = pd.read_csv(DATA / 'movies.csv').set_index('movie_id')
    for movie in manifest.index:
        frame = pd.read_parquet(DATA / 'tracks' / f'{movie}.parquet').sort_values(
            ['track_id', 'frame']).reset_index(drop=True)
        single = frame.track_id.eq(frame.track_id.shift()) & frame.frame.diff().eq(1)
        # Scale by sqrt(time) so steps from different frame intervals share units.
        frame['step'] = (np.hypot(frame.x_um.diff(), frame.y_um.diff()) /
                         np.sqrt(frame.t_s.diff().where(single)))
        frame['stable'] = single & frame.bonds.eq(frame.bonds.shift())
        frame['mobility'] = local_mobility(frame)
        movies[movie] = frame

    return movies, manifest


def main():
    movies, manifest = load_examples()
    rows = []
    for movie, test in movies.items():
        train = [v for k, v in movies.items() if k != movie]
        train_y = np.concatenate([v.bonds.to_numpy() for v in train])
        classes = np.unique(train_y)
        edges, templates = reference_distributions(train, classes)
        features = ['track_id', 'frame', 'step']
        train_x = np.concatenate([window_distances(v[features], edges, templates) for v in train])
        test_x = window_distances(test[features], edges, templates)
        nearest, mixture = classify(train_x, train_y, test_x, classes)
        baseline, _ = predict(pd.concat([v[['mobility', 'bonds']] for v in train]), test.mobility.to_numpy())
        if movie == SHOW_MOVIE:
            sel = test.track_id.eq(SHOW_TRACK)
            plot_example(test.loc[sel], nearest[sel], mixture[sel], 'KL + Gaussian mixture',
                         PROJECT / 'phase0_kl_mixture.png', first_title='Closest step distribution by KL')
        for method, pred in [('baseline', baseline), ('nearest_KL', nearest), ('KL_GMM', mixture)]:
            metrics = score(test.bonds.to_numpy(), pred, contiguous_blocks(test),
                            TOLERANCE_SECONDS / manifest.loc[movie, 'dt_s'])
            rows.append(dict(movie=movie, method=method, **metrics))
        print(f'Scored {movie}', flush=True)

    results = pd.DataFrame(rows)
    overall = results.groupby('method', as_index=False).sum(numeric_only=True).assign(movie='all')
    results = pd.concat([results, overall], ignore_index=True)
    results['exact_accuracy'] = results.exact / results.positions
    results['mean_absolute_error'] = results.absolute_error / results.positions
    results['event_precision'] = results.matched / results.predicted_events
    results['event_recall'] = results.matched / results.true_events
    results.to_csv(PROJECT / 'phase0_kl_mixture_scores.csv', index=False)
    print(results[['movie', 'method', 'exact_accuracy', 'mean_absolute_error',
                   'event_precision', 'event_recall']].to_string(index=False))


if __name__ == '__main__':
    main()
