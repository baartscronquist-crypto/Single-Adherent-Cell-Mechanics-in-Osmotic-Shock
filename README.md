# Single Adherent Cell Mechanics in Osmotic Shock

This repository contains the minimal reproducibility package for the revised manuscript:

**A mechano-osmotic feedback couples cell volume to the rate of cell deformation**

The package is intentionally limited to the code, processed data, parameter files, and final figure outputs that correspond to the current revised manuscript and Supplementary Information. Exploratory runs, intermediate files, internal logs, draft TeX files, and obsolete analyses are not included.

## Repository Layout

```text
code/
  osmotic_cell_dynamics/          Core Python model package.
  run_dynamics_simulation.py      Command-line runner for a single simulation.
  scripts/                        Lightweight reproduction scripts.

configs/
  model_parameters.json
  fig7_model_comparison.json
  hypotonic_sensitivity_uncertainty.json
  poisson_ratio_control.json
  phase_diagram_config.json

data/
  processed_experimental/         Digitized or processed experimental traces used in the figures.
  processed_simulation/           Processed simulation outputs used in main and SI figures.
  sensitivity_uncertainty/        Final focused hypotonic sensitivity/uncertainty CSV files.

outputs/
  figures/                        Final reproduced figure panels.
  tables/                         Final table snippets used for SI reporting.

docs/
  data_dictionary.md
  reproduction_notes.md
```

## Quick Start

Create a Python environment with:

```bash
python -m pip install -r requirements.txt
```

Reproduce the main processed-data figures from the included CSV files:

```bash
python code/scripts/reproduce_fig7_model_comparison.py
python code/scripts/reproduce_hypotonic_sensitivity_uncertainty.py
python code/scripts/reproduce_poisson_ratio_control.py
python code/scripts/reproduce_dt_convergence.py
python code/scripts/reproduce_phase_diagrams.py
```

The scripts write PDFs to `outputs/figures/` by default. The phase-diagram script replots the retained processed grid data; the final assembled phase-diagram PDF used in the submission is also retained in `outputs/figures/`.

## Final Focused Sensitivity/Uncertainty Analysis

The final Supplementary Information uses a focused hypotonic analysis with the manuscript logistic shock protocol:

```text
S(t; tau) = 1 / (1 + exp[-12/tau * (t - tau/2)])
Pi_out(t) = Pi_0 + (Pi_target - Pi_0) * S(t; tau)
```

The final focused perturbation set is:

- `v_p`
- `epsilon_a(0)` implemented through `lambda_sf = 1 - epsilon_a(0)`
- shock duration `tau`
- final osmotic fraction `Pi_target`

The final focused analysis excludes `rho_0`, `gamma`, `E_m`, and the Poisson-ratio controls. Poisson-ratio effects are provided separately in `data/processed_simulation/poisson_ratio_traction_control.csv`.

## Notes on Scope

This repository matches the current revised manuscript and SI. Previous exploratory sensitivity folders and intermediate run records have been removed because they are not part of the current clean submission.

See `docs/data_dictionary.md` for file descriptions and `docs/reproduction_notes.md` for additional details.
