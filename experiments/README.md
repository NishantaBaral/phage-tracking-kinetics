# Experiments and approaches we set aside

This directory preserves the alternatives we tested and the checks that helped us choose the [final HMM](../src/hmm.py). Some approaches improved earlier baselines. Others were useful diagnostics. None is needed to run the selected model.

## What we tried

| Approach | Scripts | What we learned |
|---|---|---|
| Local motion, smoothing and Brownian bridge | [Baseline](phase0_baseline.py) · [Smoothing](phase0_smoothing.py) · [Bridge](phase0_bridge.py) · [Diffusion](phase0_sde.py) | Step size alone gave 35.8% exact. The bridge method reached about 40%. |
| Distributions and temporal decoding | [Mixtures](phase0_kl_mixture.py) · [Distances](phase0_distances.py) · [Doob decoder](phase0_doob.py) | Combining step distributions gave 40.5%. The Doob decoder reached 45.4%. |
| Motion and observation assumptions | [Calibration](phase1_calibration.py) · [Memory](phase1_memory_test.py) · [Location](phase1_location_test.py) · [Noise and sampling](phase1_harder_conditions.py) · [Condition checks](phase1_condition.py) | These checked whether changing the mobility law, tracking noise or sampling assumptions would help. |
| Alternative inference | [Kalman smoother](phase1_kalman.py) · [Topology](phase1_topology.py) · [Coarse-graining](phase1_blocks.py) · [Compression](phase1_compression.py) | None improved the selected count decoder. The rate analysis still uses short blocks for fitting depletion. |
| Timing and uncertainty | [Event simulation](simulation_timing.py) · [Error analysis](phase2_bayes_error.py) | Most counts were close even when the exact time of a change was unclear. |
| Neural correction | [Neural HMM](phase2_neural_hmm.py) | The two runs scored 48.3% and 44.8% exact. |

[Historical method comparison](results/comparison.csv) · [Neural scores](results/network.csv) · [Validation design](../reports/methods.md#3-which-observations-are-informative)

The comparison table includes an HMM fitted to the target labels for reference. Only the row labeled `HMM, refit` represents the selected model evaluated without the target counts. The main results are in [`results/`](../results/).

## Reproduce the comparisons

Install the [main dependencies](../requirements.txt) and supply the [dataset](../dataset/). From the repository root, give the experiments their own output directory so they cannot replace the production checkpoints.

```sh
export PYTHONPATH="$PWD/src"
export TRACKING_DATA="$PWD/public"
export TRACKING_OUTPUT="$PWD/work/comparisons"
mkdir -p "$TRACKING_OUTPUT"
python experiments/compare.py
```

[compare.py](compare.py) runs the distance classifier, Doob decoder and HMM variants side by side. It creates the historical `phase1_hmm_parameters.csv` used by several follow-up scripts. Run the other scripts individually. The condition checks also need a catalog, which `python run_pipeline.py evaluate --data public --work work/comparisons` can create before the comparison. The optional neural experiment additionally needs PyTorch. The historical runs used PyTorch 2.2.2. The filenames retain the original research phases to match saved experiment logs.
