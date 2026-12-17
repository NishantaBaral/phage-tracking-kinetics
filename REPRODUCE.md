# Reproducing the analysis

Install the five dependencies in [requirements.txt](requirements.txt) with Python 3.12. Run commands from the project root. The default output directory is `work/`. Use a new directory for a different dataset or decision policy.

## 1. Supply the dataset

The organizer’s extracted folder should contain `conditions.csv`, the two submission templates and the four folders `data`, `test`, `examples_bonds` and `examples_kinetics`. Each contains a movies table and a tracks directory. The rate examples include `kinetics.csv`. The commands below assume that folder is called `public`. An absolute path also works.

```sh
python run_pipeline.py check --data public
python run_pipeline.py evaluate --data public
```

The check reads movie metadata and the Parquet schemas. Evaluation rotates the labeled movie held out for scoring. It uses the other two movies to estimate shared parameters, then refits the target using positions alone. Compare the pooled row for `HMM, refit` in `work/phase1_hmm_scores.csv` with [the recorded scores](results/hmm.csv).

## 2. Build the submission

```sh
python run_pipeline.py predict --data public --work work/reviewed --policy reviewed
```

This runs the entire analysis from the supplied data, including evaluation, calibration, profiling, site validation and count fitting. It can take several hours. The code uses pools of up to ten processes. Run one pipeline at a time. Keep the machine powered and awake.

The input movie catalog is built from the organizer’s tables. The first six-site fits include measurements of camera error and checks on the fastest recordings. The profile stage uses saved fits to estimate depletion and the split between loss mechanisms. The two site models are compared on a common track sample. The program uses the known site counts for the main set and the selected policy on the test set.

For the baseline results currently shown in the report, use `--policy overnight --work work/overnight` instead. This requires perfect simulation and validation classifications with converged validation fits. Both modes check every output row against the original movie before creating a ZIP. A restart in the same work directory reuses completed classification and movie fit checkpoints, and reruns preparatory stages. Do not change source data in place between runs. Intermediate files stay in the work directory.

## 3. Verify, inspect and package

```sh
python run_pipeline.py verify --data public --work work/reviewed
python run_pipeline.py package --data public --work work/reviewed
python run_pipeline.py summarize --data public --work work/reviewed
python run_pipeline.py rates --data public --work work/reviewed
python run_pipeline.py explore --data public --work work/reviewed
```

The optional `rates` check reuses saved six-site fits and depletion profiles from `predict`. It holds each known kinetic movie out of the calibration in turn. It saves individual predictions in `analysis/kinetic_predictions.csv` and an aggregate table in `analysis/kinetic_validation.csv` under the work directory. The organizer’s scorer can check the four log errors directly.

```sh
python public/score.py params public/examples_kinetics/kinetics.csv work/reviewed/analysis/kinetic_predictions.csv
```

The archive has a `submission/` root with `params_data.csv`, `params_test.csv` and 150 movie CSVs in `bonds/`. Only these 152 files are selected. A SHA-256 checksum is saved alongside the ZIP. No upload takes place.

`analysis/movie_sensitivity.csv` contains the four submitted estimates, a steady-versus-adjusted formation comparison, single-calibrator diffusion bounds and a fixed-total sensitivity analysis for the two loss rates. Missing profile limits mean no profile was fitted. In those rows the sensitivity bounds span zero to total loss. The calibration bounds use the smallest and largest estimates obtained using each of the three calibrators individually. They show sensitivity to the choice of calibrator. They do not account for all sources of variability.

`tracks.html` is a self-contained explorer for the three labeled movies. It includes source measurements and is intended for local use. The [shareable demo](figures/demo.html) instead uses the seeded simulator. Regenerate it with `TRACKING_OUTPUT=figures python src/explorer.py --demo`.

## 4. Optional analyses

The core pipeline needs no neural network. The research scripts in `experiments/` are separate comparisons. To run them, set `PYTHONPATH=src`, `TRACKING_DATA=public` and `TRACKING_OUTPUT=work/reviewed` in the environment. Run the main workflow first for experiments requiring saved intermediate files. The neural experiment additionally needs PyTorch. The historical run used PyTorch 2.2.2. GPU and framework differences may change neural results.

The aggregate notebook depends on pandas and matplotlib. Opening it interactively requires a Jupyter installation. The optional offline explorer test uses Node.js and runs with `node tests/viewer.mjs`. It checks the rendering calls and selection controls using canvas stand-ins.
