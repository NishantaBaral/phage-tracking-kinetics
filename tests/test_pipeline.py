"""Fast tests with generated fixtures. No challenge data or credentials required."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import run_pipeline as pipeline
import numpy as np
import pandas as pd
from quality import check_counts, pack, verify
from rate_checks import predict, score
from hmm import Tracks, Params, posterior
from blocks import BlockTracks
from depletion import Depleting, BINS
from evaluate import assess, summarize
from metrics import contiguous_blocks, score as count_score
from site_selection import validation_movies
from site_checks import CASES
from checkpoint import save_csv
from fit_movies import selected_sites
from findings import power_law


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(track_id=[1]*6+[2]*2, frame=[0,1,2,3,4,7,0,1],
                                       x_um=np.arange(8)*.1, y_um=0., bonds=[1,1,2,2,2,1,2,1]))
        self.p = Params(.45, .8, .012, .01, np.eye(6)[0], spread=.1)

    def test_equal_one_frame_block_and_ordinary_likelihood(self):
        full = Tracks(self.frame, 1., 10)
        blocks = BlockTracks(self.frame, 1., 10, 1)
        np.testing.assert_allclose(posterior(self.p, full)[0], posterior(self.p, blocks)[0])

    def test_depletion_does_not_change_standard_model(self):
        frames = BlockTracks(self.frame, 1., 10, 2)
        frames.bin = np.zeros(frames.size, dtype=int)
        baseline = posterior(self.p, frames)[0]
        fixed = Depleting(**vars(self.p), used=0., shape=(.5,) * BINS)
        falling = Depleting(**vars(self.p), used=.4, shape=(.5,) * BINS)
        np.testing.assert_allclose(posterior(fixed, frames)[0], baseline)
        self.assertFalse(np.allclose(posterior(falling, frames)[0], baseline))
        np.testing.assert_allclose(posterior(self.p, frames)[0], baseline)

    def test_windows_and_events_respect_track_boundaries(self):
        truth = self.frame.bonds.to_numpy()
        details = assess(self.frame, np.eye(6)[truth-1])
        self.assertEqual(details.window.value_counts().to_dict(), {"change":1, "edge or gap":7})
        counts = count_score(truth, truth, contiguous_blocks(self.frame), 2)
        self.assertEqual(counts["matched"], 2)
        self.assertEqual(counts["exact"], len(truth))
        with tempfile.TemporaryDirectory() as temp:
            summarize([details], Path(temp))
            table = pd.read_csv(Path(temp)/"count_accuracy.csv")
            self.assertEqual(table.exact.iloc[0], 1.)
            self.assertEqual(table.positions.iloc[0], len(truth))


class Policies(unittest.TestCase):
    def setUp(self):
        self.sim = pd.DataFrame([dict(case=k,seed=s,true_sites=r["N"],guess_sites=r["N"],
                                      logl_6=0,logl_18=r["N"]-10) for k,r in CASES.items() for s in (11,22)])
        self.truth = pd.Series([6]*26+[18]*10)
        self.calls = pd.DataFrame(dict(guess=self.truth.copy(),logl_6=0,logl_18=self.truth-10,
                                       converged_6=True,converged_18=True))

    def allow(self, policy="reviewed"):
        return pipeline.allow_classification(self.sim,self.calls,self.truth,policy)

    def test_validate_both_rules(self):
        self.assertTrue(self.allow("overnight"))
        self.calls.loc[26,["guess","logl_18"]] = [6,-1]
        self.assertTrue(self.allow())
        self.assertFalse(self.allow("overnight"))

    def test_false_eighteen_triggers_fallback(self):
        self.calls.loc[0,["guess","logl_18"]] = [18,1]
        self.assertFalse(self.allow())

    def test_simulation_failure(self):
        self.sim.loc[0,["guess_sites","logl_18"]] = [18,1]
        self.assertFalse(self.allow())

    def test_invalid_evidence(self):
        self.calls.loc[3,"logl_6"] = np.nan
        with self.assertRaises(ValueError):
            self.allow()

    def test_unconverged(self):
        self.calls.loc[26,"converged_18"] = False
        self.assertFalse(self.allow())
        self.assertEqual((selected_sites(self.calls)==18).sum(),9)

    def test_design(self):
        cat = pd.DataFrame(dict(split=["data"]*75, condition_id=np.repeat(np.arange(15),5),
                                max_multivalency=[18]*10+[6]*65))
        ids = validation_movies(cat)
        self.assertEqual(len(ids),36)
        self.assertEqual((cat.loc[ids,"max_multivalency"]==18).sum(),10)


class KineticChecks(unittest.TestCase):
    def test_training_only_scale_and_conserved_loss(self):
        fits = pd.DataFrame({"kon": [.1, .2, .3], "D1 vs D_anchor": [.8, 1.2, .5],
                             "koff + kdig": [.06, .04, .02]}, index=["a", "b", "c"])
        train = pd.DataFrame({"D_anchor": [1., 1.]}, index=["a", "b"])
        estimate = predict(fits, train, .25, 1., .5)
        self.assertAlmostEqual(estimate["kon"], .6)
        self.assertAlmostEqual(estimate["D_anchor"], .5)
        self.assertAlmostEqual(estimate["kdig"], .005)
        self.assertAlmostEqual(estimate["koff"] + estimate["kdig"], .02)

    def test_true_zero_included_only_in_log_score_and_absolute_error(self):
        truth = pd.DataFrame(dict(kon=.1, koff=.1, kdig=[0., .01], D_anchor=.5))
        pred = truth.assign(kdig=[.0009, .01])
        row = score(pred, truth).set_index("parameter").loc["kdig"]
        self.assertEqual(row.positive_truths, 1)
        self.assertAlmostEqual(row.mean_abs_log10_err, .5)
        self.assertAlmostEqual(row.mean_abs_relative_err, 0.)
        self.assertAlmostEqual(row.mean_abs_error_at_zero, .0009)
        with self.assertRaises(ValueError):
            score(pred.iloc[::-1], truth)


class Files(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root/"work"
        self.data = self.root/"public"
        self.raw = self.root/"raw.parquet"
        self.out = self.root/"out.csv"
        self.rows = pd.DataFrame(dict(track_id=[1,1,2],frame=[0,2,0],bonds=[1,3,2]))
        self.rows.drop(columns="bonds").to_parquet(self.raw)

    def test_order_independent(self):
        save_csv(self.rows.iloc[::-1],self.out)
        self.assertEqual(check_counts(self.out,self.raw,6),3)

    def test_bad_outputs(self):
        for wrong in (self.rows.iloc[[0,1,1]], self.rows.iloc[:1], self.rows.assign(bonds=7),
                      self.rows.assign(bonds=0), self.rows.assign(frame=[0,1,0]), self.rows.assign(bonds=1.5)):
            save_csv(wrong,self.out)
            with self.assertRaises(ValueError):
                check_counts(self.out,self.raw,6)

    def test_interruption_keeps_previous_checkpoint(self):
        save_csv(self.rows,self.out)
        saved = self.out.read_bytes()
        with patch.object(pd.DataFrame,"to_csv",side_effect=OSError("test failure")), self.assertRaises(OSError):
            save_csv(self.rows,self.out)
        self.assertEqual(saved,self.out.read_bytes())

    def test_short_tracks_and_gaps(self):
        tracks = Tracks(self.rows.assign(x_um=[0.,.1,.2],y_um=0.),1.,3)
        for count in (6,18):
            p = Params(.4,.83,.01,.02,np.eye(count)[0],N=count,spread=.13)
            probs = posterior(p,tracks)[0]
            self.assertEqual(probs.shape,(3,count))
            np.testing.assert_allclose(probs.sum(axis=1),1)
            self.assertTrue((probs >= 0).all())

    def fixture(self):
        sub = self.work/"submission"
        save_csv(pd.DataFrame(dict(condition_id=["C01"],dt_s=1.,max_multivalency=6)),self.data/"conditions.csv")
        for split in ("data","test","examples_bonds","examples_kinetics"):
            ids=[split+str(i) for i in range(75 if split in ("data","test") else 1)]
            info=pd.DataFrame(dict(movie_id=ids,dt_s=1.,n_frames=3))
            if split!="test":
                info["condition_id"]="C01"
            save_csv(info,self.data/split/"movies.csv")
            if len(ids)==1: continue
            params = pd.DataFrame(dict(movie_id=ids,kon=.1,koff=0.,kdig=.2,D_anchor=.5))
            save_csv(params,self.data/f"submission_template_{split}.csv")
            save_csv(params,sub/f"params_{split}.csv")
            if split=="test":
                save_csv(pd.DataFrame(dict(movie=ids,sites=6)),self.work/"phase2_test_fits.csv")
            for m in ids:
                dest = self.data/split/"tracks"/f"{m}.parquet"
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(self.raw.read_bytes())
                save_csv(self.rows,sub/"bonds"/f"{m}.csv")
        (sub/"bonds/.DS_Store").write_text("ignored")

    def test_clean_archive(self):
        self.fixture()
        path=self.root/"submission.zip"
        pack(self.data,self.work,path)
        with zipfile.ZipFile(path) as z:
            self.assertEqual(len(z.namelist()),152)
            self.assertTrue(all(p.startswith("submission/") and p.endswith(".csv") for p in z.namelist()))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),path.with_suffix(".zip.sha256").read_text().split()[0])

    def test_missing_rate_fails(self):
        self.fixture()
        path=self.work/"submission/params_data.csv"
        params=pd.read_csv(path)
        params.loc[0,"kon"]=np.nan
        save_csv(params,path)
        with self.assertRaisesRegex(ValueError,"Invalid rate"):
            verify(self.data,self.work)

class FindingTests(unittest.TestCase):
    def test_power_law_recovers_exponent_and_reference_value(self):
        x = np.array([.167, 1, 1, 6])
        slope, error, start = power_law(x, .02*x**1.1)
        np.testing.assert_allclose([slope, start], [1.1, .02])
        self.assertLess(error, 1e-8)


if __name__=="__main__":
    unittest.main()
