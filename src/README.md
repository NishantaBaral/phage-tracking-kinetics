# The selected HMM workflow

[`run_pipeline.py`](../run_pipeline.py) is the single entry point. The model works directly with observed positions. A higher count generally slows a particle down, and particles can have different speeds at the same count.

| Step | Files | What happens |
|---|---|---|
| 1. Read tracks | [observations.py](observations.py) · [quality.py](quality.py) | Read the movie tables, order observations, handle frame spacing and check input columns. |
| 2. Infer counts | **[hmm.py](hmm.py)** | Fit motion and transition parameters, then infer a count distribution at each position. |
| 3. Evaluate | [evaluate.py](evaluate.py) · [metrics.py](metrics.py) | Hold one labeled movie out at a time and score the inferred counts and changes. |
| 4. Select the number of sites | [site_selection.py](site_selection.py) · [site_checks.py](site_checks.py) · [simulator.py](simulator.py) | Compare six and 18 sites, with checks on known and simulated cases. |
| 5. Fit all movies | [fit_six_site.py](fit_six_site.py) · [fit_movies.py](fit_movies.py) | The first fits the 65 six-site main movies. The second fits the ten 18-site main movies and all 75 test movies. |
| 6. Estimate kinetics | [fit_kinetics.py](fit_kinetics.py) · [depletion.py](depletion.py) · [blocks.py](blocks.py) · [profiles.py](profiles.py) · [profile_ranges.py](profile_ranges.py) | Calibrate mobility and examine how well the two loss rates can be separated. |
| 7. Export and check | [submission.py](submission.py) · [quality.py](quality.py) | Write the two parameter tables and verify every track and frame before building the ZIP. |
| 8. Inspect results | [analysis.py](analysis.py) · [findings.py](findings.py) · [rate_checks.py](rate_checks.py) · [explorer.py](explorer.py) | Summarize and compare conditions, check rates and build the track explorer. |

## Inside the model

Read [hmm.py](hmm.py) in this order to follow one prediction.

1. `fit_labeled` learns how mobility varies with the number of bonds and between particles.
2. `fit_unlabeled` estimates the movie’s mobility scale, formation rate and combined loss rate from positions alone.
3. `forward` and `smooth` use observations on either side of each frame. `posterior` averages over the possible particle speeds.
4. The movie fitters choose the most probable count at each observation.

[paths.py](paths.py) supplies the input and output directories. [checkpoint.py](checkpoint.py) writes completed tables safely. The [experiments](../experiments/) are optional and are never imported by the pipeline.

[Dataset format](../dataset/) · [Reproduction commands](../REPRODUCE.md) · [Statistical model](../reports/methods.md#2-statistical-model)
