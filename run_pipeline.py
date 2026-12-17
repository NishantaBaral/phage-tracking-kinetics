"""Rebuild challenge predictions with explicit input and output directories."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src"
sys.path.insert(0, str(SOURCE))
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from quality import catalog, check_inputs, load_table, pack, require, verify
from phase2_files import save_csv
from phase2_multivalency import validation_movies
from phase2_sites_check import CASES
import numpy as np
import pandas as pd


def stage(script, *args):
    target = SOURCE / (script + ".py")
    print(f"\nRunning {script}", *args, flush=True)
    child = subprocess.Popen([sys.executable, "-u", str(target), *args], cwd=ROOT,
                             start_new_session=os.name == "posix")
    try:
        if child.wait():
            raise RuntimeError(f"{script} stopped with status {child.returncode}")
    except BaseException:
        try:
            if os.name == "posix":
                os.killpg(child.pid, signal.SIGTERM)
            else:
                child.terminate()
        except ProcessLookupError:
            pass
        child.wait()
        raise


def allow_classification(sim, validation, known, policy):
    """The original policy required perfection. The reviewed rule checks the direction of errors."""
    require(set(validation.index) == set(known.index) and validation.index.is_unique, "Incomplete validation")
    expected = {(k, seed): v["N"] for k, v in CASES.items() for seed in (11,22)}
    require(sim.set_index(["case","seed"], verify_integrity=True).true_sites.to_dict() == expected,
            "Simulation cases incomplete")
    for df, key in [(sim,"guess_sites"), (validation,"guess")]:
        require(np.isfinite(df[["logl_6","logl_18"]].values).all() and
                df[key].eq(np.where(df.logl_18 > df.logl_6, 18, 6)).all(), "Invalid site decisions")
    truth = known.reindex(validation.index)
    correct = validation.guess.eq(truth)
    converged = validation.converged_6.eq(True) & validation.converged_18.eq(True)
    if not (sim.true_sites.eq(sim.guess_sites).all() and converged.all()):
        return False
    if policy == "overnight":
        return bool(correct.all())
    # Favor the classifier only if it avoids observed false 18 calls and
    # beats an all-six decision on known movies. No labels exist on test.
    return bool(correct[truth.eq(6)].all() and correct.sum() > truth.eq(6).sum())


def check_test(work, ids):
    scores = load_table(work / "phase2_multivalency.csv").reindex(ids)
    require(np.isfinite(scores[["logl_6","logl_18"]].values).all() and
            scores.guess.eq(np.where(scores.logl_18 > scores.logl_6,18,6)).all(), "Bad test comparisons")
    return scores.guess.where(scores.converged_6.eq(True) & scores.converged_18.eq(True), 6)


def predict(cat, work, policy):
    # Rebuild the original six-site fits and the auxiliary, independently labeled rate fits.
    for script, args in [
        ("phase1_hmm", []), ("phase1_checks", ["kinetics"]), ("phase1_condition", ["C10"]),
        ("phase1_run", []), ("phase1_depletion", []), ("phase1_profile", []),
        ("phase1_profile_ranges", []), ("phase2_submission", ["landings"]),
        ("phase2_sites_check", []), ("phase2_multivalency", ["data"]),
    ]:
        stage(script, *args)
    ids = validation_movies(cat)
    scores = load_table(work / "phase2_multivalency.csv").loc[ids]
    sim = pd.read_csv(work / "phase2_sites_check.csv")
    use = allow_classification(sim, scores, cat.loc[ids, "max_multivalency"], policy)
    test = cat.index[cat.split.eq("test")]
    if use:
        stage("phase2_multivalency","test")
        sites = check_test(work, test)
    else:
        print("Validation triggered the six-site test fallback.", flush=True)
        sites = pd.Series(6, index=test)
    stage("phase2_run_all","data18")
    stage("phase2_run_all","test", *([] if use else ["--six-sites"]))
    fits = load_table(work / "phase2_test_fits.csv")
    require(set(fits.index) == set(test) and fits.sites.reindex(test).eq(sites).all(), "Unexpected test fits")
    for name in ("phase1_main_fits","phase2_data18_fits","phase2_test_fits"):
        table = load_table(work / (name + ".csv"))
        require(table.converged.eq(True).all(), f"Review unconverged fits in {name}")
    stage("phase2_submission","build")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["check","evaluate","predict","verify","package","explore","summarize","rates"])
    ap.add_argument("--data", type=Path, default=ROOT/"public", help="Extracted challenge public directory")
    ap.add_argument("--work", type=Path, default=ROOT/"work")
    ap.add_argument("--policy", choices=["reviewed","overnight"], default="reviewed")
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    data, work = args.data.resolve(), args.work.resolve()
    if not (data/"conditions.csv").is_file():
        ap.error("Supply --data with the extracted challenge directory containing conditions.csv")
    os.environ.update(TRACKING_DATA=str(data), TRACKING_OUTPUT=str(work))
    if args.command == "verify":
        files, n = verify(data, work)
        print(f"Verified {len(files)} CSV files and {n:,} positions")
        return
    if args.command == "package":
        pack(data, work, args.archive or work/"submission.zip")
        return
    cat = catalog(data)
    print(f"Inputs verified for {check_inputs(data,cat):,} challenge positions")
    if args.command == "check":
        return
    work.mkdir(exist_ok=True, parents=True)
    diagnostics = {"explore": "explorer", "summarize": "analysis", "rates": "rate_checks"}
    if args.command in diagnostics:
        stage(diagnostics[args.command])
        return
    if args.command == "predict":
        stamp = work/"policy.txt"
        run_key = f"{data}\n{args.policy}\n"
        require(not stamp.exists() or stamp.read_text() == run_key, "Use a separate --work for each dataset and policy")
        require(stamp.exists() or not (work/"submission").exists(), "Choose a fresh work directory to preserve prior results")
        stamp.write_text(run_key)
    save_csv(cat.reset_index(), work/"movie_catalog.csv")
    if args.command == "evaluate":
        stage("phase1_hmm")
    else:
        predict(cat,work,args.policy)
        pack(data, work, args.archive or work/"submission.zip")


if __name__ == "__main__":
    main()
