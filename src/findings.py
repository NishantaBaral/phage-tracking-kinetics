"""How the fitted rates vary between experimental conditions, saved as aggregate tables.

    python run_pipeline.py summarize --data public --work work/reviewed

condition_kinetics.csv has one row per main-set condition. kinetic_findings.csv holds the LPS
scaling and the comparison of conditions that share a particle type, site count and concentrations.
"""
import numpy as np
import pandas as pd
from quality import load_table, require

LPS_SERIES = ["C15", "C09", "C13", "C08"]        # 9NA, six sites, 0.167 to 6 times the reference LPS
REFERENCE, SLOWER = ["C05", "C09", "C10", "C11"], ["C04", "C12"]  # 9NA, six sites, reference concentrations


def power_law(x, y):
    """Exponent, its standard error and the value at x = 1, by least squares on logarithms."""
    a, b = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    slope, start = np.polyfit(a, b, 1)
    rest = b - start - slope*a
    error = np.sqrt(rest @ rest / (len(a) - 2) / ((a - a.mean())**2).sum())
    return slope, error, np.exp(start)


def by_condition(fits, settings, landings, ranges):
    rows = []
    for name, g in fits.groupby("condition"):
        s, seen, profile = settings.loc[name], landings.loc[g.index], ranges[ranges.condition.eq(name) & ranges.index.isin(g.index)]
        row = dict(condition=name, particle=s.particle, sites=int(s.max_multivalency), rel_particle=s.rel_particle_conc,
                   rel_lps=s.rel_lps_conc, dt_s=s.dt_s, noise=s.noise, movies=len(g))
        for key, col in [("kon", "kon"), ("loss", "kloss"), ("D_anchor", "D_anchor")]:
            row.update({f"{key}_{stat}": getattr(g[col], stat)() for stat in ("median", "min", "max")})
        row["landing_change"] = seen.late.sum()/seen.early.sum() - 1
        if len(profile) == len(g):
            row.update(digestion_above_zero=int(profile.kdig_low.gt(0).sum()), digestion_share_median=profile.share.median())
        rows.append(row)
    return pd.DataFrame(rows)


def comparisons(fits, settings, ranges):
    rows = []
    def add(finding, value, movies, error=np.nan): rows.append(dict(finding=finding, value=value, standard_error=error, movies=movies))
    q = fits[fits.condition.isin(LPS_SERIES)]
    lps = q.condition.map(settings.rel_lps_conc)
    for label, col in [("starting kon", "kon"), ("kon assuming steady LPS", "kon_steady")]:
        slope, error, start = power_law(lps, q[col])
        add(f"LPS exponent of {label}", slope, len(q), error)
        add(f"{label} at reference LPS, from the fit", start, len(q))
    same = settings.loc[REFERENCE + SLOWER, ["particle", "max_multivalency", "rel_particle_conc", "rel_lps_conc"]]
    require(len(same.drop_duplicates()) == 1, "Compared conditions have different settings")
    a, b = (fits[fits.condition.isin(names)] for names in (REFERENCE, SLOWER))
    for col, label in [("kon", "kon"), ("kloss", "total loss")]:
        add(f"median {label}, {' '.join(REFERENCE)}", a[col].median(), len(a))
        add(f"median {label}, {' '.join(SLOWER)}", b[col].median(), len(b))
        add(f"ratio of median {label}", a[col].median()/b[col].median(), len(a) + len(b))
    add(f"smallest total loss, {' '.join(REFERENCE)}", a.kloss.min(), len(a))
    add(f"largest total loss, {' '.join(SLOWER)}", b.kloss.max(), len(b))
    high = ranges[ranges.condition.isin(["C02", "C08", "C13"])]
    add("median digestion share, C02 C08 C13", high.share.median(), len(high))
    return pd.DataFrame(rows)


def export(work, data):
    fits = load_table(work/"analysis"/"movie_sensitivity.csv")
    fits = fits[fits.split.eq("data")]
    settings = pd.read_csv(data/"conditions.csv").set_index("condition_id")
    landings, ranges = load_table(work/"phase2_landings.csv"), load_table(work/"phase1_kdig_ranges.csv")
    for name, table in [("condition_kinetics", by_condition(fits, settings, landings, ranges)),
                        ("kinetic_findings", comparisons(fits, settings, ranges))]:
        table.to_csv(work/"analysis"/f"{name}.csv", index=False, float_format="%.6g")
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    from paths import PROJECT, PUBLIC
    export(PROJECT, PUBLIC)
