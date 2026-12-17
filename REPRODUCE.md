# Reproducing the analysis

All commands run from the repository root on macOS or Linux. The main workflow uses Python 3.12 and the five packages in [requirements.txt](requirements.txt). The [historical experiments](experiments/) have separate instructions.

## 1. Inspect the results without the dataset

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reports/build.py
```

The tests use generated inputs. The report builder uses the included tables, comparison scores and simulated demo to regenerate [tracking.pdf](reports/tracking.pdf) and the six PNGs in [figures/](figures/). The [notebook](notebooks/results.ipynb) includes its outputs and can be viewed on GitHub. Running it interactively requires Jupyter.

Open [demo.html](figures/demo.html) locally to explore 22 simulated tracks. The optional first command below regenerates the demo with a fixed seed. The second tests the controls and rendering calls with Node.js.

```sh
TRACKING_OUTPUT=figures python src/explorer.py --demo
node tests/viewer.mjs
```

## 2. Verify the inputs and reproduce count accuracy

For the remaining steps, obtain the [organizer’s data](dataset/) separately. Use `--data public` for a folder at the repository root, or replace `public` with the extracted directory’s absolute path.

```sh
python run_pipeline.py check --data public
python run_pipeline.py evaluate --data public --work work/evaluation
```

The input check reads metadata and Parquet schemas and should find **56,212,606 challenge positions**. Evaluation rotates the held-out movie. It learns shared parameters using the other two labeled examples and fits the held-out movie from positions alone. This command runs the selected HMM only.

Compare `work/evaluation/analysis/count_accuracy.csv` with [the recorded result](results/count_accuracy.csv). The reference has **622,313 exact calls out of 1,109,999 observations**, with 96.86% within one bond. The same folder contains the confusion matrix and breakdowns by true count, confidence and five-frame window. `phase1_hmm_scores.csv` contains event precision and recall in the work directory.

## 3. Build all predictions

```sh
python run_pipeline.py predict --data public --work work/reviewed --policy reviewed
```

This runs evaluation, calibration, depletion profiling, the site comparison, full movie fits and archive verification. Allow several hours. The process pools use up to ten workers. Run one pipeline at a time and keep the computer awake.

The main set uses site counts from the catalog. The reviewed policy compares the site models on the same track sample in each test movie if validation passes. If either fit fails to converge for a test movie, its fallback is six. [The report](reports/methods.md#4-deciding-between-six-and-18-available-sites) explains the validation rule and its limitations.

`--policy reviewed` is the final submission. An earlier version, `--policy overnight --work work/overnight`, assigned six sites to every test movie because it required perfect simulation and validation classifications with converged validation fits. Use a separate work directory for every dataset and policy. Restarts reuse completed site decisions and movie fits and rerun preparatory stages. Intermediate files keep their historical `phase1_` and `phase2_` names.

## 4. Inspect and verify the outputs

These commands use an existing prediction directory. The final two repeat the checks and packaging already performed by `predict`.

```sh
python run_pipeline.py summarize --data public --work work/reviewed
python run_pipeline.py rates --data public --work work/reviewed
python run_pipeline.py explore --data public --work work/reviewed
python run_pipeline.py verify --data public --work work/reviewed
python run_pipeline.py package --data public --work work/reviewed
```

| Under `work/reviewed/` | Contents |
|---|---|
| `submission.zip` and `submission.zip.sha256` | Two parameter tables and 150 bond-count files under `submission/`, plus a separate archive checksum |
| `analysis/conditions.csv` | Summaries by main-set condition and an aggregate test row |
| `analysis/condition_kinetics.csv` and `analysis/kinetic_findings.csv` | Rates by condition, the LPS exponent and the comparison of conditions with the same listed settings |
| `analysis/movie_sensitivity.csv` | Four estimates per movie, steady and adjusted formation rates, calibration bounds and sensitivity to the loss split |
| `analysis/kinetic_validation.csv` | Aggregate errors when each known kinetic movie is held out of calibration |
| `analysis/kinetic_predictions.csv` | Individual predictions for the three kinetic examples |
| `tracks.html` | A self-contained explorer of the three labeled movies, including their source measurements |

The sensitivity analysis holds total loss fixed. For unprofiled movies it covers all possible splits. Diffusion bounds reflect the choice of calibration movie. Neither captures all sources of uncertainty.

Check the four log errors using the organizer’s scorer if supplied.

```sh
python public/score.py params public/examples_kinetics/kinetics.csv work/reviewed/analysis/kinetic_predictions.csv
```

The expected mean absolute log₁₀ errors are 0.0720 for formation, 0.2094 for release, 0.5219 for digestion and 0.0050 for diffusion. These are diagnostics on three examples. The pipeline saves files locally and never uploads an entry.
