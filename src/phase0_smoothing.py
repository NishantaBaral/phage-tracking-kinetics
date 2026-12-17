"""Evaluate temporal Gaussian smoothing of baseline predictions or input coordinates."""
from phase0_baseline import PROJECT, DATA, SHOW_MOVIE, SHOW_TRACK, held_out_predictions
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SIGMA_SECONDS = 2.0
TOLERANCE_SECONDS = 2.0


def contiguous_blocks(frame):
    cut = frame.track_id.diff().ne(0) | frame.frame.diff().ne(1)
    starts = np.flatnonzero(cut)
    return list(zip(starts, np.r_[starts[1:], len(frame)]))


def gaussian_average(values, blocks, sigma_frames):
    # Truncate the kernel at four standard deviations. Normalize at each boundary.
    radius = int(np.ceil(4 * sigma_frames))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
    result = np.empty(len(values), dtype=float)
    for start, stop in blocks:
        segment = values[start:stop]
        center = slice(radius, radius + len(segment))
        sums = np.convolve(segment, weights, 'full')[center]
        mass = np.convolve(np.ones(len(segment)), weights, 'full')[center]
        result[start:stop] = sums / mass
    return result


def smooth_counts(counts, blocks, sigma_frames):
    return np.floor(gaussian_average(counts, blocks, sigma_frames) + 0.5).astype(int)


def smooth_coordinates(positions, dt):
    blocks = contiguous_blocks(positions)
    result = positions.copy()
    for col in ["x_um", "y_um"]:
        result[col] = gaussian_average(positions[col].to_numpy(), blocks, SIGMA_SECONDS / dt)
    return result


def matched_events(truth, estimate, tolerance):
    # Both inputs are sorted event frames for one direction in one contiguous segment.
    i = j = hits = 0
    while i < len(truth) and j < len(estimate):
        distance = estimate[j] - truth[i]
        if distance < -tolerance:
            j += 1
        elif distance > tolerance:
            i += 1
        else:
            hits += 1
            i += 1
            j += 1
    return hits


def score(actual, predicted, blocks, tolerance):
    true_events = predicted_events = hits = 0
    for start, stop in blocks:
        change = np.sign(np.diff(actual[start:stop]))
        guess = np.sign(np.diff(predicted[start:stop]))
        for direction in [-1, 1]:
            truth = np.flatnonzero(change == direction)
            estimate = np.flatnonzero(guess == direction)
            true_events += len(truth)
            predicted_events += len(estimate)
            hits += matched_events(truth, estimate, tolerance)
    return dict(positions=len(actual), exact=int((predicted == actual).sum()),
                absolute_error=int(np.abs(predicted - actual).sum()),
                true_events=true_events, predicted_events=predicted_events, matched=hits)


def plot_example(data, raw, filtered, filtered_title, output_path, first_title='Original baseline'):
    age = data.t_s.to_numpy() - data.t_s.iloc[0]
    blocks = np.split(np.arange(len(data)), np.flatnonzero(np.diff(data.frame) != 1) + 1)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, sharey=True, layout='constrained')
    for ax, guess, name in zip(axes, [raw, filtered], [first_title, filtered_title]):
        for i, block in enumerate(blocks):
            visible = block[age[block] <= 120]
            if len(visible):
                ax.step(age[visible], data.bonds.to_numpy()[visible], where='post', color='#a64a2a',
                        lw=2.2, label='Known count' if i == 0 else None)
                ax.step(age[visible], guess[visible], where='post', color='#006e74',
                        ls='--', lw=1.7, label='Prediction' if i == 0 else None)
        ax.set(ylabel='Count', yticks=range(1, 7), title=name, xlim=(0,120))
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(ncol=2, loc='upper left')
    axes[1].set_xlabel('Seconds since first observation')
    fig.suptitle(f'{SHOW_MOVIE} · track {SHOW_TRACK} · first two minutes')
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main(coordinates=False):
    dt = pd.read_csv(DATA / 'movies.csv').set_index('movie_id').dt_s
    rows = []
    stem = 'phase0_coordinate_smoothing' if coordinates else 'phase0_smoothing'
    title = 'Coordinates smoothed before training' if coordinates else 'After Gaussian smoothing'
    method = 'gaussian_coordinates' if coordinates else 'gaussian'
    if coordinates:
        retrained = held_out_predictions(preprocess_positions=smooth_coordinates)
    for movie, test, raw, _ in held_out_predictions():
        blocks = contiguous_blocks(test)
        if coordinates:
            filtered_movie, filtered_test, filtered, _ = next(retrained)
            if filtered_movie != movie or not test[['track_id', 'frame']].equals(
                    filtered_test[['track_id', 'frame']]):
                raise ValueError("Unpaired observations in held-out comparison")
        else:
            filtered = smooth_counts(raw, blocks, SIGMA_SECONDS / dt[movie])
        for name, guess in [('original', raw), (method, filtered)]:
            scores = score(test.bonds.to_numpy(), guess, blocks, TOLERANCE_SECONDS / dt[movie])
            rows.append(dict(movie=movie, method=name, **scores))
        if movie == SHOW_MOVIE:
            sel = test.track_id.eq(SHOW_TRACK)
            plot_example(test.loc[sel], raw[sel], filtered[sel], title, PROJECT / f'{stem}.png')
    results = pd.DataFrame(rows)
    overall = results.groupby('method', as_index=False).sum(numeric_only=True).assign(movie='all')
    results = pd.concat([results, overall], ignore_index=True)
    results['exact_accuracy'] = results.exact / results.positions
    results['mean_absolute_error'] = results.absolute_error / results.positions
    results['event_precision'] = results.matched / results.predicted_events
    results['event_recall'] = results.matched / results.true_events
    results.to_csv(PROJECT / f'{stem}_scores.csv', index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', action='store_true',
                        help='Smooth x and y before fitting and predicting the held-out movies.')
    main(parser.parse_args().coordinates)
