"""Leave one movie out and compare distances on identical eight-bin step histograms."""
from phase0_kl_mixture import BINS, PROJECT, load_examples, reference_distributions, window_histograms
from phase0_smoothing import TOLERANCE_SECONDS, contiguous_blocks, score
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ['KL', 'Jensen–Shannon', 'Wasserstein-1', 'Hellinger', 'Total variation', 'MMD']


def bin_geometry(training, edges):
    steps = pd.concat([m.step.dropna() for m in training], ignore_index=True)
    support = steps.groupby(np.searchsorted(edges, steps)).median().to_numpy()
    if len(support) != BINS or np.any(np.diff(support) <= 0):
        raise ValueError('Expected eight distinct occupied training bins.')
    # Median distance between independent draws from the training steps (fixed seed).
    rng = np.random.default_rng(157)
    bandwidth = np.median(np.abs(rng.choice(steps, 50000) - rng.choice(steps, 50000)))
    if bandwidth <= 0:
        raise ValueError('Expected a positive kernel bandwidth.')
    kernel = np.exp(-0.5 * ((support[:, None] - support) / bandwidth) ** 2)
    return support, kernel


def distance_tables(p, references, support, kernel):
    """Return one window-by-count distance matrix per method."""
    tables = {name: np.empty((len(p), len(references))) for name in METHODS}
    tables['KL'] = (p * np.log(p)).sum(axis=1)[:, None] - p @ np.log(references).T
    for column, q in enumerate(references):
        diff = p - q
        middle = (p + q) / 2
        js = 0.5 * (p * np.log(p / middle) + q * np.log(q / middle)).sum(axis=1)
        tables['Jensen–Shannon'][:, column] = np.sqrt(np.maximum(0, js))
        tables['Wasserstein-1'][:, column] = np.abs(diff.cumsum(axis=1)[:, :-1]) @ np.diff(support)
        tables['Hellinger'][:, column] = np.sqrt(0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum(axis=1))
        tables['Total variation'][:, column] = 0.5 * np.abs(diff).sum(axis=1)
        mmd_sq = ((diff @ kernel) * diff).sum(axis=1)
        tables['MMD'][:, column] = np.sqrt(np.maximum(0, mmd_sq))
    return tables


def distance_scores(train, test, classes, span_steps):
    edges, templates = reference_distributions(train, classes)
    sample = pd.concat([v.step.dropna() for v in train], ignore_index=True)
    support = sample.groupby(np.searchsorted(edges, sample)).median().to_numpy()
    p = window_histograms(test[['track_id', 'frame', 'step']], edges, span_steps=span_steps)
    kl = (p * np.log(p)).sum(axis=1)[:, None] - p @ np.log(templates).T
    cdf = p.cumsum(axis=1)[:, :-1]
    w1 = np.column_stack([np.abs(cdf - q.cumsum()[:-1]) @ np.diff(support) for q in templates])
    return kl, w1


def relative_cost(cost):
    """Give equal ranges to the two distance measures before adding their scores."""
    low = cost.min(axis=1, keepdims=True)
    spread = cost.max(axis=1, keepdims=True) - low
    return (cost - low) / np.maximum(spread, 1e-12)


def choose(cost, classes, default):
    valid = np.isfinite(cost).all(axis=1)
    predicted = np.full(len(cost), default)
    predicted[valid] = classes[cost[valid].argmin(axis=1)]
    return predicted


def plot_results(results):
    overall = results[results.movie.eq('all')].set_index('method').loc[METHODS]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10.8, 3.8), layout='constrained')
    for ax, metric, title in zip(axes, ['exact_accuracy', 'event_precision', 'event_recall'],
                                 ['Correct count', 'Reported changes confirmed', 'Known changes detected']):
        values = overall[metric] * 100
        ax.barh(values.index, values, color=['#6e797a'] + ['#137c80'] * 5)
        ax.bar_label(ax.containers[0], fmt='%.1f%%', padding=3, fontsize=9)
        ax.set(title=title, xlim=(0, values.max() * 1.26), xlabel='Percent')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('Distance measures on the same held-out trajectory windows')
    fig.savefig(PROJECT / 'phase0_distances.png', dpi=160)
    plt.close(fig)


def main():
    movies, manifest = load_examples()
    rows = []
    for movie, test in movies.items():
        train = [v for key, v in movies.items() if key != movie]
        labels = pd.concat([v.bonds for v in train])
        classes = np.sort(labels.unique())
        edges, templates = reference_distributions(train, classes)
        support, kernel = bin_geometry(train, edges)
        p = window_histograms(test[['track_id', 'frame', 'step']], edges)
        predictions = {method: np.full(len(test), labels.mode().iloc[0]) for method in METHODS}
        for first in range(0, len(p), 16384):
            batch = p[first:first + 16384]
            valid = np.flatnonzero(np.isfinite(batch).all(axis=1))
            for method, table in distance_tables(batch[valid], templates, support, kernel).items():
                predictions[method][first + valid] = classes[table.argmin(axis=1)]
        blocks = contiguous_blocks(test)
        for method, counts in predictions.items():
            metrics = score(test.bonds.to_numpy(), counts, blocks, TOLERANCE_SECONDS / manifest.loc[movie, 'dt_s'])
            rows.append(dict(movie=movie, method=method, **metrics))
    results = pd.DataFrame(rows)
    overall = results.groupby('method', as_index=False).sum(numeric_only=True).assign(movie='all')
    results = pd.concat([results, overall], ignore_index=True)
    results['exact_accuracy'] = results.exact / results.positions
    results['mean_absolute_error'] = results.absolute_error / results.positions
    results['event_precision'] = results.matched / results.predicted_events
    results['event_recall'] = results.matched / results.true_events
    results.to_csv(PROJECT / 'phase0_distance_scores.csv', index=False)
    plot_results(results)
    print(results.pivot(index='method', columns='movie', values='exact_accuracy').to_string())
    print(results[results.movie.eq('all')][['method', 'mean_absolute_error', 'event_precision', 'event_recall']].to_string(index=False))


if __name__ == '__main__':
    main()
