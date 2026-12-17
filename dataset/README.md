# Dataset guide

Use the extracted files supplied by the challenge organizers. This directory documents the format. The repository includes aggregate results and a synthetic demo. The organizers’ tracks and answers are excluded.

Place the extracted folder at `public/` in the repository root, or supply its path with `--data`. A valid folder has this layout.

```text
public/
├── conditions.csv
├── submission_template_data.csv
├── submission_template_test.csv
├── examples_bonds/      movies.csv, tracks/*.parquet
├── examples_kinetics/   movies.csv, tracks/*.parquet, kinetics.csv
├── data/                movies.csv, tracks/*.parquet
├── test/                movies.csv, tracks/*.parquet
└── score.py             optional organizer scorer
```

| Split | Movies | Positions | Purpose |
|---|---:|---:|---|
| `examples_bonds` | 3 | 1,109,999 | Known bond counts for evaluating the HMM |
| `examples_kinetics` | 3 | 1,091,224 | Known movie-level rates and diffusion for calibration checks |
| `data` | 75 | 28,022,954 | Fifteen conditions with known site counts |
| `test` | 75 | 28,189,652 | Hidden conditions and site counts |

## Reading one movie

Each Parquet file contains one row per observed position. Within a movie, `track_id` and `frame` identify a row. Frame indices start at zero. `t_s` is time in seconds, and `x_um` and `y_um` are coordinates in micrometers. Only the bond examples include `bonds`. The movie table supplies frame spacing in seconds, frame count and the labeled fraction. A track may skip frames.

Each prediction uses an integer count from one to the available number of sites. The separate movie-level outputs are `kon` (initial formation per free site), `koff` (release per bond), `kdig` (digestion per bond), all in s⁻¹, and `D_anchor` (single-anchor diffusion) in µm²/s.

## Check the files

```sh
python run_pipeline.py check --data public
```

Expect 56,212,606 challenge positions across the two prediction splits. This command checks the inputs without fitting. Continue with the [reproduction guide](../REPRODUCE.md).
