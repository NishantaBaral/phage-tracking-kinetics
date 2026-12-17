"""Count errors and one-to-one matching of changes within contiguous observations."""
import numpy as np

TOLERANCE_SECONDS = 2.0


def contiguous_blocks(frame):
    cut = frame.track_id.diff().ne(0) | frame.frame.diff().ne(1)
    starts = np.flatnonzero(cut)
    return list(zip(starts, np.r_[starts[1:], len(frame)]))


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
