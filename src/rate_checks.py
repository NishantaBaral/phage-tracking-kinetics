"""Rotate the three known kinetic examples through the pooled prediction rule.

Reuse the position-only six-site fits. Hide each example's four answers from
calibration, including the stock estimate behind the other movies' shares.
The examples already informed model development, so this is a diagnostic.
"""
import numpy as np
import pandas as pd

import phase1_profile_ranges as profiles
from phase2_submission import kon_rule, landing_trend
from quality import load_table, require

# Additive constants in the organizer's parameter scorer.
EPS = {"kon": 1e-4, "koff": 1e-4, "kdig": 1e-4, "D_anchor": 1e-3}


def correction(work, ranges):
    steady = load_table(work/"phase1_main_fits.csv").kon
    landings = load_table(work/"phase2_landings.csv")
    train = ranges.loc[ranges.index.isin(steady.index), ["kon_start"]].copy()
    train["kon_steady"] = steady
    train["decline"] = -np.log(landings.landing_ratio)
    require(len(train) == 20 and train.notna().all().all(), "Incomplete formation calibration")
    return kon_rule(train)[0]


def share_calibrator(work, examples):
    errors = pd.read_csv(work/"phase1_depletion.csv").dropna(subset=["used_labels"])
    profiles.SYSTEMATIC = np.sqrt(((errors.used - errors.used_labels)**2).mean())
    table = pd.read_csv(work/"phase1_profile.csv")
    level = {"C08": 6., "C15": .167}
    curves = {m: profiles.Profile(t, level.get(t.condition.iloc[0], 1.))
              for m, t in table.groupby("movie")}
    # Cache each non-kinetic movie's stock constraint. A constant offset in
    # log likelihood cancels during profiling. No held-out movie enters here.
    others = {m: p for m, p in curves.items() if m not in examples}
    caps = {m: profiles.stock_evidence([], [p]) for m, p in others.items()}

    def pooled(train):
        known = [(curves[m], row.kdig) for m, row in train.iterrows()]
        evidence = profiles.stock_evidence(known, []) + sum(caps.values())
        shares = (train.kdig / (train.koff + train.kdig)).tolist()
        for m, p in others.items():
            grid, values, loss, _ = profiles.kdig_profile(p, evidence - caps[m])
            best, lo, hi = profiles.limits(grid, values)
            if (hi - lo) / loss < .7:
                shares.append(best / loss)
        return float(np.median(shares))
    return pooled


def predict(fits, train, share, b, landing_ratio):
    """The answer table contains training rows only. The target is the missing movie."""
    held, = fits.index.difference(train.index)
    scale = (fits.loc[train.index, "D1 vs D_anchor"] / train.D_anchor).mean()
    loss = fits.at[held, "koff + kdig"]
    return dict(kon=fits.at[held, "kon"] * landing_ratio**(-b),
                koff=loss*(1-share), kdig=loss*share,
                D_anchor=fits.at[held, "D1 vs D_anchor"] / scale)


def score(estimated, truth):
    require(estimated.index.equals(truth.index), "Movie order differs")
    rows = []
    for key, eps in EPS.items():
        obs, pred = truth[key], estimated[key]
        require(np.isfinite(pred).all() and pred.ge(0).all(), f"Invalid {key}")
        rel = (pred/obs.where(obs > 0) - 1).dropna()
        rows.append(dict(parameter=key, movies=len(obs),
                         mean_abs_log10_err=np.abs(np.log10((pred + eps)/(obs + eps))).mean(),
                         positive_truths=len(rel), mean_abs_relative_err=rel.abs().mean(),
                         min_relative_err=rel.min(), max_relative_err=rel.max(),
                         mean_abs_error_at_zero=pred[obs.eq(0)].mean()))
    return pd.DataFrame(rows)


def check(data, work):
    source = data/"examples_kinetics"
    truth = load_table(source/"kinetics.csv", "movie_id")
    info = load_table(source/"movies.csv", "movie_id")
    fits = pd.read_csv(work/"phase1_kinetics_check.csv").pivot(
        index="movie", columns="quantity", values="estimate")
    require(len(truth) == 3 and set(truth.index) == set(fits.index), "Incomplete examples")
    ranges = load_table(work/"phase1_kdig_ranges.csv")
    b = correction(work, ranges)
    pooled = share_calibrator(work, truth.index)
    predictions = []
    for m in truth.index:
        land = landing_trend((m, source/"tracks"/f"{m}.parquet", info.at[m, "n_frames"]))
        ratio = (land["late"] + .5) / (land["early"] - land["at_zero"] + .5)
        train = truth.drop(m)
        predictions.append(predict(fits, train, pooled(train), b, ratio))
    estimated = pd.DataFrame(predictions, index=truth.index)
    # Separate consistency check after all three predictions are fixed.
    reference = pd.concat([truth.kdig/(truth.kdig + truth.koff),
                           ranges.loc[ranges.verdict.ne("not separable"), "share"]]).median()
    require(np.isclose(pooled(truth), reference, rtol=1e-10), "Pooled calibration mismatch")
    summary = score(estimated, truth)
    out = work/"analysis"
    out.mkdir(parents=True, exist_ok=True)
    estimated.to_csv(out/"kinetic_predictions.csv")
    summary.to_csv(out/"kinetic_validation.csv", index=False, float_format="%.10g")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    from paths import PROJECT, PUBLIC
    check(PUBLIC, PROJECT)
