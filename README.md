# Phage tracking kinetics

How many bonds hold a moving particle to a membrane? We use a hidden Markov model (HMM) to infer the bond count from each particle’s path. The same fit helps estimate three kinetic rates and the diffusion coefficient for each movie.

[Illustrated report](reports/tracking.pdf) · [Full methods](reports/methods.md) · [Results notebook](notebooks/results.ipynb) · [Reproduce the analysis](REPRODUCE.md)

![A simulated particle path, the hidden states and the inferred count timeline](figures/overview.png)

## Main code and results

Start with [`src/hmm.py`](src/hmm.py) for the model or [`run_pipeline.py`](run_pipeline.py) for the complete workflow. The [source guide](src/README.md) traces the path from coordinates to the submission files.

| Question | Code | Result |
|---|---|---|
| How well can we count bonds? | [HMM evaluation](src/evaluate.py) | [56.1% exact and 96.9% within one bond](results/count_accuracy.csv) |
| Can we identify six versus 18 available sites? | [Site selection](src/site_selection.py) | [35 of 36 known movies classified correctly](results/site_validation.csv) |
| How accurate are the four parameters? | [Estimation](src/submission.py) · [Validation](src/rate_checks.py) | [Errors on three known examples](results/kinetic_validation.csv) |
| How do conditions differ? | [Analysis](src/analysis.py) | [15 conditions and the test group](results/conditions.csv) |

The count results cover 1,109,999 positions from three labeled movies. Allowing each particle its own mobility raised exact accuracy from 49.1% to 56.1%. The [confusion matrix](figures/confusion.png) shows the most common error at six bonds, where the model often predicts five.

On three separate kinetic examples, mean absolute percentage error was 1.2% for diffusion, 18.6% for adjusted formation and 47.5% for release. Digestion averaged 22.6% error on the two positive cases. The zero case received an estimate of 0.00207 s⁻¹. [Why is separating the loss rates difficult?](reports/methods.md#5-estimating-the-four-movie-parameters)

**Release status · 17 December 2026**  The overnight baseline covers all 150 movies and 56,212,606 positions. The report and condition table describe that run. We are reviewing site assignments for the 75 test movies. No hidden score is available.

## Where to look

| Location | What you’ll find |
|---|---|
| [`src/`](src/) | The selected HMM, rate estimation, validation and packaging |
| [`dataset/`](dataset/) | Required input files, units, splits and instructions for placing the organizer’s data locally |
| [`results/`](results/) | Aggregate scores, error breakdowns and condition summaries |
| [`figures/`](figures/) | Figure gallery and an offline [interactive demo](figures/demo.html) with 22 simulated tracks |
| [`reports/`](reports/) · [`notebooks/`](notebooks/) | The paper, illustrated PDF and executed analysis notebook |
| [`REPRODUCE.md`](REPRODUCE.md) · [`tests/`](tests/) | Setup, commands, expected outputs and tests using generated data |
| [`experiments/`](experiments/) | Earlier comparisons and approaches we set aside, including Doob decoding, the Brownian bridge and neural corrections |

## Try it without the dataset

Download [demo.html](figures/demo.html) and open it locally to explore a simulated path and its bond counts. To rebuild the illustrated report on macOS or Linux, run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python reports/build.py
```

To fit real movies, follow the [reproduction guide](REPRODUCE.md). Raw trajectories, individual predictions, model weights and run logs stay local. AI coding assistance was used for software development, analysis and documentation.
