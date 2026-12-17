"""Evaluate adding observed Brownian-bridge midpoint residuals to KL and Wasserstein scores."""
from phase0_kl_mixture import PROJECT, SHOW_MOVIE, SHOW_TRACK, load_examples
from phase0_distances import distance_scores, relative_cost, choose
from phase0_smoothing import TOLERANCE_SECONDS, contiguous_blocks, plot_example, score
import numpy as np
import pandas as pd


def bridge_residual(frame):
    """Time-normalized midpoint residual, stored at the final observation of each triplet."""
    continuous = frame.track_id.eq(frame.track_id.shift()) & frame.frame.diff().eq(1)
    valid = continuous & continuous.shift(fill_value=False)
    dt = frame.t_s.diff().where(continuous)
    if (dt <= 0).any():
        raise ValueError("Expected timestamps to increase within contiguous segments.")
    a = dt.shift().where(valid)
    b = dt.where(valid)
    weight = a / (a + b)
    xy = frame[['x_um', 'y_um']].astype(float)
    expected = xy.shift(2) + (xy - xy.shift(2)).mul(weight, axis=0)
    error = xy.shift(1) - expected
    return np.hypot(error.x_um, error.y_um) / np.sqrt(a * b / (a + b))


def main():
    movies, manifest = load_examples()
    bridges = {}
    for movie, frame in movies.items():
        # stable concerns the two labels bracketing each step; both steps must qualify.
        bridges[movie] = frame[['track_id', 'frame', 'bonds']].assign(
            step=bridge_residual(frame[['track_id', 'frame', 't_s', 'x_um', 'y_um']]),
            stable=frame.stable & frame.stable.shift(fill_value=False))

    rows = []
    for movie, test in movies.items():
        train = [v for k, v in movies.items() if k != movie]
        labels = pd.concat([v.bonds for v in train])
        classes = np.sort(labels.unique())
        default = labels.mode().iloc[0]
        kl, w1 = distance_scores(train, test, classes, 1)
        bridge_kl, bridge_w1 = distance_scores(
            [v for k, v in bridges.items() if k != movie], bridges[movie], classes, 2)
        steps = (relative_cost(kl) + relative_cost(w1)) / 2
        bridge = (relative_cost(bridge_kl) + relative_cost(bridge_w1)) / 2
        # A two-point segment has step evidence only; a singleton uses the training mode.
        combined = np.where(np.isfinite(bridge), (steps + bridge) / 2, steps)
        predictions = {name: choose(cost, classes, default) for name, cost in [
            ('KL', kl), ('Wasserstein-1', w1), ('KL + W1', steps), ('KL + W1 + bridge', combined)]}
        blocks = contiguous_blocks(test)
        for method, pred in predictions.items():
            metrics = score(test.bonds.to_numpy(), pred, blocks, TOLERANCE_SECONDS / manifest.loc[movie, 'dt_s'])
            rows.append(dict(movie=movie, method=method, **metrics))
        if movie == SHOW_MOVIE:
            sel = test.track_id.eq(SHOW_TRACK)
            plot_example(test.loc[sel], predictions['KL + W1'][sel], predictions['KL + W1 + bridge'][sel],
                         'Step lengths and observed bridge deviations', PROJECT / 'phase0_bridge.png',
                         first_title='Step lengths alone · KL and Wasserstein')

    results = pd.DataFrame(rows)
    pooled = results.groupby('method', as_index=False).sum(numeric_only=True).assign(movie='all')
    results = pd.concat([results, pooled], ignore_index=True)
    results['exact_accuracy'] = results.exact / results.positions
    results['mean_absolute_error'] = results.absolute_error / results.positions
    results['event_precision'] = results.matched / results.predicted_events
    results['event_recall'] = results.matched / results.true_events
    results.to_csv(PROJECT / 'phase0_bridge_scores.csv', index=False)
    print(results[['movie', 'method', 'exact_accuracy', 'mean_absolute_error', 'event_precision', 'event_recall']].to_string(index=False))


if __name__ == '__main__':
    main()
