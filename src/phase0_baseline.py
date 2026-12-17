"""Held-out movie evaluation. Run with python phase0_baseline.py."""
from paths import PROJECT, PUBLIC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = PUBLIC / "examples_bonds"
WINDOW = 15
SHOW_MOVIE = "8PXAOX"
SHOW_TRACK = 157


def local_mobility(positions):
    """Average squared step per second near each position, truncated at gaps."""
    if positions.duplicated(["track_id", "frame"]).any():
        raise ValueError("Expected one observation per track and frame")
    time = positions.t_s.to_numpy()
    frame = positions.frame.to_numpy()
    track = positions.track_id.to_numpy()
    contiguous = (track[1:] == track[:-1]) & (np.diff(frame) == 1)
    duration = np.diff(time)
    if np.any(duration[contiguous] <= 0):
        raise ValueError("Contiguous observations require increasing timestamps")
    dx, dy = np.diff(positions[["x_um", "y_um"]].to_numpy(dtype=float), axis=0).T
    step = np.zeros(len(frame))
    step[1:] = np.divide(dx**2 + dy**2, duration, where=contiguous,
                         out=np.zeros_like(dx))

    # Step j ends at observation j. Prefix sums allow a different window at each edge.
    starts = np.flatnonzero(np.r_[True, ~contiguous])
    ends = np.r_[starts[1:], len(frame)]
    length = ends - starts
    row = np.arange(len(frame))
    first = np.maximum(row - WINDOW // 2, np.repeat(starts + 1, length))
    stop = np.minimum(row + WINDOW // 2 + 1, np.repeat(ends, length))
    prefix = np.r_[0.0, step.cumsum()]
    return np.divide(prefix[stop] - prefix[first], stop - first, where=stop > first,
                     out=np.full(len(frame), np.nan))


def predict(training, mobility):
    common = int(training.bonds.mode().iloc[0])
    typical = training.groupby("bonds").mobility.median().dropna()
    # Nearest by proportional difference in mobility. An isolated point uses the common count.
    positive = typical[typical > 0]
    if positive.empty:
        raise ValueError("No positive training mobility")
    pred = np.full(len(mobility), common)
    usable = np.isfinite(mobility)
    values = np.maximum(mobility[usable], np.finfo(float).tiny)
    differences = np.abs(np.log(values[:, None]) - np.log(positive.to_numpy()))
    pred[usable] = positive.index.to_numpy()[differences.argmin(axis=1)]
    return pred, common


def plot_track(track, scores):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    age = track.t_s.to_numpy() - track.t_s.iloc[0]
    blocks = np.split(np.arange(len(track)), np.flatnonzero(np.diff(track.frame) > 1) + 1)
    for ax, horizon, title in zip(axes, [age[-1], min(120, age[-1])],
                                  ["Whole track", "First two minutes"]):
        for name, color, style in [("bonds", "#af4826", "-"), ("prediction", "#006a78", "--")]:
            values = track[name].to_numpy()
            for block in blocks:
                visible = block[age[block] <= horizon]
                if len(visible):
                    ax.step(age[visible], values[visible], where="post", color=color,
                            linestyle=style, lw=1.55, marker=".", markersize=2)
        ax.set(xlim=(0, horizon), yticks=range(1, 7), ylabel="Count", title=title)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], color="#af4826", label="Known count"),
               plt.Line2D([], [], color="#006a78", ls="--", label="Predicted count")]
    axes[0].legend(handles=handles, loc="upper right", ncol=2)
    axes[1].set_xlabel("Seconds since first observation")
    fig.suptitle(f"Movie {SHOW_MOVIE} · track {SHOW_TRACK}\n"
                 f"Exact across all {scores['tracks']} held-out tracks: "
                 f"{scores['exact_accuracy']:.1%}    |    Constant guess: {scores['constant_accuracy']:.1%}")
    fig.savefig(PROJECT / "phase0_held_out_track.png", dpi=170)
    plt.close(fig)


def held_out_predictions(preprocess_positions=None):
    """Train on the other labeled movies and yield predictions in temporal order."""
    movies = {}
    for info in pd.read_csv(DATA / "movies.csv").itertuples():
        movie = info.movie_id
        frame = pd.read_parquet(DATA / "tracks" / f"{movie}.parquet")
        frame = frame.sort_values(["track_id", "frame"]).reset_index(drop=True)
        positions = frame[["track_id", "frame", "t_s", "x_um", "y_um"]]
        if preprocess_positions is not None:
            positions = preprocess_positions(positions, info.dt_s)
        frame["mobility"] = local_mobility(positions)
        movies[movie] = frame

    for held_out, test in movies.items():
        train = pd.concat([df[["mobility", "bonds"]] for key, df in movies.items()
                           if key != held_out], ignore_index=True)
        pred, common = predict(train, test.mobility.to_numpy())
        yield held_out, test, pred, common


def main():
    rows = []
    for held_out, test, pred, common in held_out_predictions():
        actual = test.bonds.to_numpy()
        errors = np.abs(pred - actual)
        scores = dict(held_out_movie=held_out, tracks=test.track_id.nunique(), positions=len(test),
                      exact_accuracy=(errors == 0).mean(), mean_absolute_error=errors.mean(),
                      constant_guess=common, constant_accuracy=(actual == common).mean(),
                      constant_mean_absolute_error=np.abs(actual - common).mean())
        rows.append(scores)
        if held_out == SHOW_MOVIE:
            selected = test.track_id.eq(SHOW_TRACK)
            plot_track(test.loc[selected].assign(prediction=pred[selected]), scores)
    results = pd.DataFrame(rows)
    results.to_csv(PROJECT / "phase0_baseline_scores.csv", index=False)
    print(results.to_string(index=False))
    for col in ["exact_accuracy", "constant_accuracy"]:
        print(f"Position-weighted {col}: {np.average(results[col], weights=results.positions):.2%}")


if __name__ == "__main__":
    main()
