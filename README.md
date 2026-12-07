# SCUDEM-2026

Model code and slides for SCUDEM XI 2026, Problem A (Pediatric Prosthetics), by
Sivamurugan Velmurugan, Arnav Krishnan and Prithvi Ram (Team 26028; coach Padmanabhan
Seshaiyer).

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the tests and writes every figure to `figures/` and every table to
`results/`. The slow steps (optimal lift, calibration cohort and growth forecasts) take
several minutes the first time and are then cached in `results/`.

## Model

| File | Contents |
| --- | --- |
| `params.py` | Model parameters |
| `growth.py` | Growth curves (Preece–Baines fit to CDC medians), body and socket geometry |
| `mechanics.py` | Planar arm dynamics and nonlinear socket contact |
| `tasks.py` | Lifting tasks: hold, curl, table-to-shelf lift, carry |
| `model.py` | Socket metrics, failure criteria, service life |
| `lifetime.py` | Service life against fitting age, regime map, rates of change |
| `msk.py` | Device burden and two-handed asymmetry |
| `optimal_lift.py` | Pressure-limited optimal lift |
| `sensitivity.py` | Sobol sensitivity analysis |
| `schedule.py` | Dynamic-programming replacement schedules |
| `fig_growth.py`, `fig_mechanics.py` | Growth and mechanics figures |
| `tests.py` | Checks of the building blocks |

## Calibration against data

| File | Contents |
| --- | --- |
| `girth.py` | Arm-girth scaling measured on 12,535 NHANES children |
| `lifetime_check.py` | Service life with the measured girth law, sock plies, cohort vs clinic data |
| `calibrate.py` | Tolerances that reproduce the clinic's replacement interval (Ghidini et al., 2025) |
| `growthfit.py` | Individual growth curves from the Berkeley Growth Study |
| `forecast.py` | Forecasting when a child's socket is outgrown; home-measurement policy |
| `design.py` | Socket design for growth: extra plies, length lead, telescoping forearm |

## Slides

`slides/presentation.pdf` is the presentation. To rebuild it, run `python
slides/make_figures.py` after `run_all.py`, then compile `slides/presentation.tex` with
`latexmk -pdf`.

## Data

- `data/statage.csv`, `data/wtage.csv`: CDC stature-for-age and weight-for-age tables.
- `data/nhanes/`: NHANES 2011–2018 body measures and demographics (CDC NCHS).
- `data/berkeley_growth.csv`: Berkeley Growth Study heights (Tuddenham and Snyder, 1954),
  from the R `fda` package.
