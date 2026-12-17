# What we tried and set aside

None of these scripts is needed to run the [final model](../src/hmm.py), and nothing in `src/` imports them. Scores are the share of positions with the exact bond count on the three labeled movies. For comparison, always guessing the most common count gets 21.6% and the final model gets **56.1%**.

## Helped, then beaten by the HMM

| Approach | Script | Exact |
|---|---|---:|
| Step size in a short window | [step_size.py](step_size.py) | 35.8% |
| Smoothing those predictions over time | [smoothing.py](smoothing.py) | 36.3% |
| Comparing step distributions with KL divergence | [kl_mixture.py](kl_mixture.py) · [distances.py](distances.py) | 40.9% |
| Adding time with a Doob transform | [doob.py](doob.py) | 45.4% |

## Did not help

| Approach | Script | Result |
|---|---|---|
| Brownian bridge | [brownian_bridge.py](brownian_bridge.py) | 40.3%, against 40.5% without it |
| Neural network on top of the HMM | [neural_hmm.py](neural_hmm.py) | 48.3% and 44.8% in two runs |
| Persistent homology on top of the HMM | [topology.py](topology.py) | 56.0% |
| Another rule for how bonds slow a particle | [mobility_law.py](mobility_law.py) | 55.5% |
| Kalman smoother | [kalman.py](kalman.py) | Ties the HMM at the noise levels in these movies |

## Checks on our assumptions

| Question | Script | Answer |
|---|---|---|
| Is the motion plain diffusion? | [diffusion_models.py](diffusion_models.py) | Yes, to within about 2% |
| Do earlier steps predict the next one? | [memory_test.py](memory_test.py) | No, under 0.001% of the variation |
| Are some areas of the membrane slower? | [location_test.py](location_test.py) | No consistent effect, at most about 1.3% |
| What do more noise and fewer frames cost? | [noise_and_sampling.py](noise_and_sampling.py) | 55.6% to 55.8% with high noise, 43.2% with every fifth frame |
| Do the fits hold up at five frames per second? | [condition_checks.py](condition_checks.py) | Halves of the tracks mostly agree within about 4% |
| Can steps be grouped in time? | [coarse_graining.py](coarse_graining.py) · [time_compression.py](time_compression.py) | Yes. Five-second blocks still give 55.9%, but short events are lost first |
| How precise are the event times? | [simulation_timing.py](simulation_timing.py) | Not reliable to within two seconds |
| How close is the HMM to the limit? | [bayes_error.py](bayes_error.py) | Nothing we tried beat it. The true limit is unknown |

[Method comparison](results/comparison.csv) · [Neural scores](results/network.csv) · [Validation design](../reports/methods.md#3-which-observations-are-informative)

The comparison table includes an HMM fitted to the target's own labels, for reference only. The row labeled `HMM, refit` is the final model, evaluated without the target's counts.

## Reproduce the comparisons

Install the [main dependencies](../requirements.txt) and supply the [dataset](../dataset/). From the repository root, give the experiments their own output directory so they cannot replace the production checkpoints.

```sh
export PYTHONPATH="$PWD/src"
export TRACKING_DATA="$PWD/public"
export TRACKING_OUTPUT="$PWD/work/comparisons"
mkdir -p "$TRACKING_OUTPUT"
python experiments/compare.py
```

[compare.py](compare.py) runs the distance classifier, Doob decoder and HMM variants side by side. It creates the historical `phase1_hmm_parameters.csv` used by several follow-up scripts. Run the other scripts individually. The condition checks also need a catalog, which `python run_pipeline.py evaluate --data public --work work/comparisons` can create before the comparison. The optional neural experiment additionally needs PyTorch. The historical runs used PyTorch 2.2.2. Output files keep their original `phase0_`, `phase1_` and `phase2_` names to match our saved logs.
