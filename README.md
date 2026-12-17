# Counting bonds from single-particle motion

Can you tell how many bonds hold a particle to a membrane just by watching it move? This project estimates a bond count at every observed position and four kinetic parameters per movie for a phage tracking challenge.

[Full research report](reports/methods.md) · [Illustrated PDF](reports/tracking.pdf) · [Interactive demo](figures/demo.html) · [Results notebook](notebooks/results.ipynb) · [Reproduction guide](REPRODUCE.md)

![A simulated particle path, hidden states and the estimated bond timeline](figures/overview.png)

**Release status · 17 December 2026**  The overnight baseline covers all 150 movies and 56,212,606 positions. The report and condition table describe that run. We are reviewing site assignments for the 75 test movies. No hidden score is available.

## Main code and results

[run_pipeline.py](run_pipeline.py) runs the workflow. To follow the model, start with `fit_unlabeled` and `posterior` in [phase1_hmm.py](src/phase1_hmm.py). The first fits the movie from positions alone. The second estimates the probability of each bond count at every observation.

| Question | Main code | Results |
|---|---|---|
| How accurately can we count bonds? | [Hidden Markov model](src/phase1_hmm.py) | [Count accuracy](results/count_accuracy.csv) · [Method comparison](results/hmm.csv) |
| Does a movie have six or 18 sites? | [Site selection](src/phase2_multivalency.py) | [Known movies](results/site_validation.csv) · [Simulations](results/site_simulations.csv) |
| How accurate are the four parameters? | [Estimation](src/phase2_submission.py) · [Calibration check](src/rate_checks.py) | [Parameter errors](results/kinetic_validation.csv) |
| How do the estimates vary by condition? | [Summary calculations](src/analysis.py) | [Condition table](results/conditions.csv) |

The [results notebook](notebooks/results.ipynb) walks through the tables. For full movie predictions, see the [six-site main-set fits](src/phase1_run.py), [18-site and test fits](src/phase2_run_all.py) and [archive checks](src/quality.py).

## Findings

Across three labeled movies, the hidden Markov model (HMM) gave **56.1% exact counts** and **96.9% within one bond**. The mean absolute error was 0.471 bonds. These are position-weighted results for 1,109,999 observations from 1,412 tracks. All three movies have six sites and a one-second frame interval. They informed development, and the hidden challenge score is unknown.

| Method | Exact counts |
|---|---:|
| Most common count in training movies | 21.6% |
| Local movement in a short window | 35.8% |
| Step distributions compared by KL divergence | 40.9% |
| Temporal decoding with a Doob transform | 45.4% |
| HMM with a common mobility scale | 49.1% |
| HMM with a mobility scale for each particle | **56.1%** |
| Neural correction to the HMM, two runs | 48.3% and 44.8% |

The largest gain over the shared-speed HMM came from allowing particles to move at different speeds. Two neural corrections trained on pairs of movies transferred poorly to one held-out movie. See the [neural scores](results/network.csv) and [HMM comparisons](results/hmm.csv).

## From steps to counts

A phage moving on a membrane can bind several LPS molecules. Extra bonds increase drag. Short steps are therefore evidence of more bonds, but a single random step tells us little.

![State diagram with one-bond gains and losses and an absorbing zero state](figures/states.png)

For a particle with k bonds out of N possible sites, the steady-level model uses a gain rate of `kon × (N − k)` and a total loss rate of `(koff + kdig) × k`. At zero bonds the track ends. For a time gap the transition probabilities account for multiple possible state changes. Within a step the model approximates diffusivity with the average of the endpoint diffusivities.

The mobility model is `D(k) = m × D1 / (1 + α × (k − 1))`. Each track has its own multiplier m. We combine seven possible multipliers using the entire trajectory. Forward and backward passes give a probability for every possible count at every observed position. The submitted count is the most probable one. This is offline inference because later observations inform earlier estimates.

### What is hard to recover?

![Confusion matrix for the labeled examples](figures/confusion.png)

Six bonds are often mistaken for five. In complete five-frame windows, center-position accuracy falls from 58.8% in steady periods to 45.2% around changes. The model’s mean confidence of 57.8% is slightly optimistic. It does not establish a theoretical limit.

### How many sites?

The main set specifies six or 18 sites. For movies without that information we compare two likelihoods on the same sample of up to 250 tracks. Validation correctly identified all 26 known six-site movies and nine of ten known 18-site movies. This **35/36** measures the site classification, a different task from estimating individual counts.

![Exact count accuracy under the two site models in six simulations](figures/sites.png)

The initial overnight policy required perfect validation, so all test movies received six sites. The reviewed policy accepts the comparison if all simulated classifications pass, both fits converge on every validation movie, no known six-site movie is called 18, and the classifier beats predicting six for every validation movie. An unconverged comparison on a test movie falls back to six for that movie. We chose this rule after reviewing the validation errors. The validation sample is small and the impact on the hidden score is unknown.

### Rates and uncertainty

| Output | Meaning | Evidence |
|---|---|---|
| `kon` | Initial formation rate per free site, s⁻¹ | A fitted time trend for 20 movies and an adjustment based on landing counts elsewhere |
| `koff` | Release rate per bond, s⁻¹ | Estimated from the total loss rate and a split fraction |
| `kdig` | Digestion rate per bond, s⁻¹ | Same split, with large uncertainty when depletion is weak |
| `D_anchor` | Single-anchor diffusion, µm²/s | Calibrated against three separate known-rate movies |

We held out each known kinetic movie from calibration in turn. The mean absolute percentage errors were 1.2% for diffusion, 18.6% for adjusted formation and 47.5% for release. Digestion averaged 22.6% error on two positive examples. The third had zero digestion and an estimate of 0.00207 s⁻¹. These three examples also informed model development. See the [four parameter scores](results/kinetic_validation.csv) and [evaluation details](reports/methods.md#5-estimating-the-four-movie-parameters).

Motion mainly reveals the **sum** of the loss rates. Of the 20 movies with profiles, 13 provide enough information to use an individual split. The other 137 of 150 movies use a pooled digestion share of about 55%. This assumption is particularly uncertain if the true digestion rate is zero. The analysis separates profile evidence from the full physically feasible split at fixed total loss. Neither provides complete confidence intervals on all four parameters.

[Condition summaries](results/conditions.csv) include the main set and an aggregate test row. Mean confidence is a model probability. Scoring the 150 submissions requires the organizers’ hidden answers.

## Try it

Download [demo.html](figures/demo.html) and open it locally. It contains 22 simulated tracks with true and estimated counts. Selecting a time links the particle path and both timelines. The demo runs offline.

With Python 3.12 on macOS or Linux, run the following from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/report.py
```

The tests use generated fixtures. The illustrated report uses the included aggregate tables. For the challenge pipeline, obtain the organizer-provided data separately and follow [REPRODUCE.md](REPRODUCE.md).

## Repository map

| Location | Contents |
|---|---|
| [run_pipeline.py](run_pipeline.py) | Input checks, evaluation, prediction, verification and packaging |
| [src](src) | Motion model, inference, rate analysis and file checks |
| [experiments](experiments) | Alternative methods and diagnostics, including the optional neural experiment |
| [tests](tests) | Small numerical, policy, restart and archive checks |
| [results](results) | Aggregate results and validation summaries |
| [figures](figures) | Standalone figures and the simulated track explorer |
| [reports](reports) | Research report and illustrated PDF |
| [notebooks](notebooks) | Executed walkthrough of the aggregate results |

The repository excludes raw challenge data, individual submission files, local caches, model weights and private run logs. AI coding assistance was used for software development, analysis and documentation. The selected predictor is the statistical HMM.
