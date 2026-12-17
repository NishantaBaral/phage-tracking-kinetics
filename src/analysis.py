"""Aggregate completed fits without interpreting posterior confidence as ground truth."""
from pathlib import Path
import numpy as np
import pandas as pd
from quality import load_table, require


def summarize(work):
    cat = load_table(work/"movie_catalog.csv","movie_id")
    base = load_table(work/"phase1_main_fits.csv").assign(sites=6)
    fits = pd.concat([base,load_table(work/"phase2_data18_fits.csv"),load_table(work/"phase2_test_fits.csv")],
                     verify_integrity=True).sort_index()
    rates = pd.concat([load_table(work/f"submission/params_{split}.csv","movie_id") for split in ("data","test")],
                      verify_integrity=True).reindex(fits.index)
    require(len(fits) == 150 and len(base) == 65 and np.isfinite(rates.values).all(), "Incomplete fits")
    require(np.allclose(rates.koff+rates.kdig,fits.kloss), "Loss split mismatch")
    ranges = load_table(work/"phase1_kdig_ranges.csv").reindex(fits.index)
    details = fits[["positions","sites","confidence","converged","mean_count","kloss"]].join(rates)
    details["split"] = cat.split
    details["condition"] = cat.condition_id
    details["dt_s"] = cat.dt_s
    details["kon_steady"] = fits.kon
    details["kon_change_factor"] = rates.kon / fits.kon
    details["kon_source"] = np.where(ranges.kon_start.notna(),"profile","landing correction")
    details["share_evidence"] = ranges.verdict.fillna("no profile")
    details["digestion_share"] = rates.kdig / fits.kloss
    details["share_source"] = np.where(ranges.verdict.isin(["separable","partly"]),"profile","pooled")
    has = details.share_source.eq("profile")
    require(np.allclose(details.digestion_share[has], ranges.share[has]) and
            np.allclose(details.digestion_share[~has],details.digestion_share[~has].median()), "Unexpected share")
    # Only transfer the fraction to the submission total. The profile uses its own total.
    details["share_profile_low"] = ranges.share_low
    details["share_profile_high"] = ranges.share_high
    details["sensitivity_basis"] = np.where(ranges.share_low.isna(), "all feasible splits", "profile share")
    details["kdig_low_fixed_total"] = fits.kloss*ranges.share_low.fillna(0)
    details["kdig_high_fixed_total"] = fits.kloss*ranges.share_high.fillna(1)
    details["koff_low_fixed_total"] = fits.kloss-details.kdig_high_fixed_total
    details["koff_high_fixed_total"] = fits.kloss-details.kdig_low_fixed_total
    # Change only which of the three calibration movies supplies the D1 / D_anchor factor.
    known = pd.read_csv(work/"phase1_kinetics_check.csv")
    ratios = known.loc[known.quantity.eq("D1 vs D_anchor"), "ratio"]
    require(len(ratios)==3 and (ratios>0).all(),"Incomplete calibration")
    details["D_anchor_calibration_min"] = fits.D1/ratios.max()
    details["D_anchor_calibration_max"] = fits.D1/ratios.min()
    details["group"] = details.condition.fillna("Test")
    rows = []
    for group, g in details.groupby("group"):
        rows.append(dict(group=group, movies=len(g), positions=int(g.positions.sum()),
                         six_sites=int(g.sites.eq(6).sum()), eighteen_sites=int(g.sites.eq(18).sum()),
                         mean_count=np.average(g.mean_count,weights=g.positions),
                         model_confidence=np.average(g.confidence,weights=g.positions),
                         median_kon=g.kon.median(), median_loss=g.kloss.median(),
                         median_D_anchor=g.D_anchor.median(), pooled_splits=int(g.share_source.eq("pooled").sum())))
    return details.rename_axis("movie"),pd.DataFrame(rows)


def site_checks(work):
    cat = load_table(work/"movie_catalog.csv","movie_id")
    decisions = load_table(work/"phase2_multivalency.csv")
    decisions["truth"] = cat.max_multivalency
    valid = decisions.loc[decisions.truth.notna()]
    cross = pd.crosstab(valid.truth.astype(int), valid.guess).reindex(index=[6,18],columns=[6,18],fill_value=0)
    sim = pd.read_csv(work/"phase2_sites_check.csv")
    simulated = sim.groupby("true_sites").agg(movies=("seed","size"), six=("exact_6","mean"),
                                                 eighteen=("exact_18","mean")).reset_index()
    return cross.rename(columns={6:"called_6",18:"called_18"}),simulated


def export(work, out):
    out.mkdir(exist_ok=True,parents=True)
    details,groups=summarize(work)
    cross,simulated=site_checks(work)
    details.to_csv(out/"movie_sensitivity.csv",float_format="%.12g")
    groups.to_csv(out/"conditions.csv",index=False,float_format="%.9g")
    cross.to_csv(out/"site_validation.csv")
    simulated.to_csv(out/"site_simulations.csv",index=False,float_format="%.9g")
    print(groups.to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print("Case counts by split and evidence")
    print(pd.crosstab(details.split,details.share_evidence))
    print("All fits converged",details.converged.all())


if __name__=="__main__":
    from paths import PROJECT
    export(PROJECT, PROJECT/"analysis")
