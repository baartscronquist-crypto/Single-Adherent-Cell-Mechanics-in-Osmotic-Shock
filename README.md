# Osmotic Cell Traction Dynamics -- Python Reference Implementation

Python implementation and processed-data package for the manuscript:

> **Kinematically-Dominated Regime Shapes Cell Traction Force Dynamics under Osmotic Shock**  
> Jiarui Gan, Xiapeng Wang, Wenjie Wu, Qingchuan Zhang, Shubo Zhang, and Shangquan Wu  
> *Biophysical Journal*, revised manuscript.

The code implements a mechanics-based model for adherent cells under osmotic shock. It couples transmembrane water transport, cortical and stress-fiber mechanics, edge kinematics, and adhesion-mediated force transmission to calculate dynamic edge traction force. The repository also provides the processed experimental traces, simulation outputs, parameter files, and figure-generation scripts used for the model-experiment comparisons and Supplementary Information analyses in the revised submission.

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

The repository is organized to match the Data Availability statement in the revised manuscript. Raw microscopy and traction-force datasets are available from the corresponding authors upon reasonable request; processed traces used for the included model-experiment comparisons are provided here.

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

## Additional Notes

See `docs/data_dictionary.md` for file descriptions and `docs/reproduction_notes.md` for additional details.
