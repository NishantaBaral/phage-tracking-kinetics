"""Evaluate the selected HMM by holding out each labeled movie in turn."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from checkpoint import save_csv
from hmm import Tracks, fit_labeled, fit_unlabeled, posterior
from metrics import TOLERANCE_SECONDS, contiguous_blocks, score
from observations import load_examples
from paths import PROJECT


def assess(frame, gamma):
    """Compute per-observation errors and classify centered five-frame windows."""
    truth = frame.bonds.to_numpy(dtype=int)
    if gamma.shape != (len(frame), 6) or not np.allclose(gamma.sum(axis=1), 1):
        raise ValueError("Invalid posterior probabilities")
    predicted = gamma.argmax(axis=1) + 1
    err = abs(predicted - truth)
    window = np.full(len(frame), "edge or gap", dtype=object)
    if len(frame) >= 5:
        valid = (np.diff(frame.track_id) == 0) & (np.diff(frame.frame) == 1)
        full = np.lib.stride_tricks.sliding_window_view(valid, 4).all(1)
        changed = np.lib.stride_tricks.sliding_window_view(np.diff(truth) != 0, 4).any(1)
        window[2:-2] = np.where(full, np.where(changed, "change", "stable"), "edge or gap")
    return pd.DataFrame(dict(actual=truth, predicted=predicted, window=window,
                             confidence=gamma.max(axis=1), exact=err == 0, within_one=err <= 1,
                             abs_error=err, bias=predicted - truth))


def evaluate(job):
    name, movies, manifest = job
    train = {m: frame for m, frame in movies.items() if m != name}
    test, info = movies[name], manifest.loc[name]
    tracks = Tracks(test, info.dt_s, info.n_frames)
    fit = fit_unlabeled(fit_labeled(train, manifest), tracks)
    gamma = posterior(fit, tracks)[0]
    details = assess(test, gamma)
    counts = score(details.actual.to_numpy(), details.predicted.to_numpy(),
                   contiguous_blocks(test), TOLERANCE_SECONDS / info.dt_s)
    params = dict(movie=name, source="refit", D1=fit.D1, alpha=fit.alpha,
                  kon=fit.kon, kloss=fit.kloss, spread=fit.spread)
    return params, counts, details


def summarize(parts, out):
    """Regenerate the five public count tables, without movie IDs."""
    out.mkdir(parents=True, exist_ok=True)
    data = pd.concat(parts, ignore_index=True)
    data["confidence_band"] = pd.cut(data.confidence, [0, .4, .5, .6, .7, .8, .9, 1.000001],
                                    labels=["0-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"])
    data["group"] = "all"
    for group in ("group", "actual", "window", "confidence_band"):
        table = data.groupby(group, observed=True).agg(
            positions=("exact", "size"), exact=("exact", "mean"), within_one=("within_one", "mean"),
            mae=("abs_error", "mean"), bias=("bias", "mean"), confidence=("confidence", "mean"))
        if group == "group":
            print(table.to_string())
            table.to_csv(out/"count_accuracy.csv", float_format="%.12g", index=False)
        else:
            table.to_csv(out/f"by_{group}.csv", float_format="%.12g")
    cross = pd.crosstab(data.actual, data.predicted).reindex(index=range(1,7), columns=range(1,7), fill_value=0)
    cross.rename(columns=lambda n: f"predicted_{n}").to_csv(out/"confusion_counts.csv")


def main():
    movies, manifest = load_examples()
    with ProcessPoolExecutor(len(movies)) as pool:
        rows = list(pool.map(evaluate, [(m, movies, manifest) for m in movies]))
    params, totals, parts = zip(*rows)
    save_csv(pd.DataFrame(params), PROJECT/"phase1_hmm_parameters.csv")
    counts = pd.DataFrame(totals, index=list(movies))
    counts.loc["all"] = counts.sum()
    counts["method"] = "HMM, refit"
    counts["exact_accuracy"] = counts.exact / counts.positions
    counts["mean_absolute_error"] = counts.absolute_error / counts.positions
    counts["event_precision"] = counts.matched / counts.predicted_events
    counts["event_recall"] = counts.matched / counts.true_events
    save_csv(counts.rename_axis("movie").reset_index(), PROJECT/"phase1_hmm_scores.csv")
    summarize(parts, PROJECT/"analysis")


if __name__ == "__main__":
    main()
