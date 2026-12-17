# Phage tracking kinetics

**Nishanta Baral and Brenda Alvarez**

How many bonds hold a moving particle to a membrane? We use a hidden Markov model (HMM) to infer the bond count from each particle’s path. The same fit helps estimate three kinetic rates and the diffusion coefficient for each movie.

**[Two-page summary](reports/summary.pdf)** · [Illustrated report](reports/tracking.pdf) · [Full methods](reports/methods.md) · [Results notebook](notebooks/results.ipynb) · [Reproduce the analysis](REPRODUCE.md)

![A simulated particle path, the hidden states and the inferred count timeline](figures/overview.png)

## What we found

- **Counts are accurate to within one bond.** The model gives the exact count at 56.1% of positions and is within one at 96.9%. Always guessing the most common count gives 21.6%.
- **More LPS makes bonds form faster, not last longer.** Over a 36-fold range of LPS, formation rises with an exponent of 1.08 ± 0.03 (0.89 without correcting for LPS used up) while the loss rate stays nearly constant.
- **Two kinetic groups share the same listed settings.** Two conditions lose bonds 5.6 times more slowly than four others, with no overlap across 30 movies.
- **Digestion shows when LPS runs down.** It is above zero in all 15 movies of three conditions where new landings fell by 26% to 33%.

![Formation and loss against LPS concentration, and two kinetic groups](figures/kinetics.png)

[How these were measured, and their limits](reports/methods.md#6-what-the-rates-show-across-conditions)

## Main code and results

Start with [`src/hmm.py`](src/hmm.py) for the model or [`run_pipeline.py`](run_pipeline.py) for the complete workflow. The [source guide](src/README.md) traces the path from coordinates to the submission files.

| Question | Code | Result |
|---|---|---|
| How well can we count bonds? | [HMM evaluation](src/evaluate.py) | [56.1% exact and 96.9% within one bond](results/count_accuracy.csv) |
| Can we identify six versus 18 available sites? | [Site selection](src/site_selection.py) | [35 of 36 known movies classified correctly](results/site_validation.csv) |
| How accurate are the four parameters? | [Estimation](src/submission.py) · [Validation](src/rate_checks.py) | [Errors on three known examples](results/kinetic_validation.csv) |
| How do conditions differ? | [Findings](src/findings.py) | [Rates by condition](results/condition_kinetics.csv) · [Exponents and ratios](results/kinetic_findings.csv) |

The count results cover 1,109,999 positions from three labeled movies. Allowing each particle its own mobility raised exact accuracy from 49.1% to 56.1%. The [confusion matrix](figures/confusion.png) shows the most common error at six bonds, where the model often predicts five.

On three separate kinetic examples, mean absolute percentage error was 1.2% for diffusion, 18.6% for adjusted formation and 47.5% for release. Digestion averaged 22.6% error on the two positive cases. The zero case received an estimate of 0.00207 s⁻¹. [Why is separating the loss rates difficult?](reports/methods.md#5-estimating-the-four-movie-parameters)

**Final results · 17 December 2026**  The submission covers all 150 movies and 56,212,606 positions. Of the 75 test movies, 63 were fitted with six binding sites and 12 with 18. The organizers hold the answers, so we have no score on these movies.

## Where to look

**For a quick read,** open the [two-page summary](reports/summary.pdf). **To understand the method,** read the [illustrated report](reports/tracking.pdf), then [`src/hmm.py`](src/hmm.py). **To run it,** follow [`REPRODUCE.md`](REPRODUCE.md).

```text
phage-tracking-kinetics/
├── run_pipeline.py   one entry point for the whole workflow
├── src/              the method we use; start with hmm.py
├── experiments/      what we tried and set aside, with scores
├── dataset/          file formats and where to put the organizer's data
├── results/          final tables: accuracy, rate errors, conditions
├── figures/          plots and an offline interactive demo
├── reports/          two-page summary, illustrated PDF and full methods
├── notebooks/        a walkthrough of the results
├── tests/            checks that run on generated data
└── REPRODUCE.md      setup, commands and expected outputs
```

Each of [`src/`](src/), [`experiments/`](experiments/), [`dataset/`](dataset/) and [`figures/`](figures/) has its own short guide.

## Try it without the dataset

Download [demo.html](figures/demo.html) and open it locally to explore a simulated path and its bond counts. To rebuild the illustrated report on macOS or Linux, run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python reports/build.py
```

To fit real movies, follow the [reproduction guide](REPRODUCE.md). Raw trajectories, individual predictions, model weights and run logs stay local. AI coding assistance was used for software development, analysis and documentation, with heavy input from the authors.
