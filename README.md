# Single Adherent Cell Mechanics in Osmotic Shock

This repository contains the computational code, processed data, figure-generation scripts, and final revision outputs associated with the manuscript:

> Kinematically-Dominated Regime Shapes Cell Traction Force Dynamics under Osmotic Shock

The repository is organized to match the Data Availability statement in the current revised manuscript. Raw microscopy and traction-force datasets are not included here; they are available from the corresponding authors upon reasonable request. Processed experimental data used for model--experiment comparison are included where redistribution is appropriate.

## Repository contents

```text
dynamics/
  Current Python model package used for the revised calculations.

python_repro_clean/
  Snapshot of the local Python implementation and processed input data used for the final manuscript figures and supplementary controls.

phase_diagrams/
  Phase-diagram script and generated CSV/PNG outputs from the earlier public release.

temp_sensitivity_uncertainty_bj5_no_reject/
  Base sensitivity/uncertainty runner used by the final logistic-protocol recalculation.

temp_sensitivity_uncertainty_logistic_protocol/
  Final focused hypotonic sensitivity/uncertainty workflow and raw outputs.

paper_reproducibility/
  Final submission provenance package: TeX snapshots, figure-generation scripts, processed data, final cited figure files, and the final SI panels.
```

## Python environment

Install the minimal Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

The final sensitivity/uncertainty recalculation was run with Python and the packages listed in `requirements.txt`. The calculation uses the manuscript logistic osmotic-shock protocol:

```text
S(t; tau) = 1 / (1 + exp[-12/tau * (t - tau/2)])
Pi_out(t) = Pi0 + (Pi_target - Pi0) * S(t; tau)
```

## Final focused sensitivity/uncertainty run

The final Supplementary Information sensitivity/uncertainty panels correspond to:

```text
temp_sensitivity_uncertainty_logistic_protocol/
  bj5_hypotonic_logistic_tau15_25_window5_no_rho0_config.json
  outputs/hypotonic_tau15_25_window5_no_rho0_dt001_n10_sens3_run2/
```

The focused scan varies:

```text
v_p:                         2.5e-7, 5e-7, 1e-6
epsilon_a(0):                0.01, 0.05, 0.09
tau:                         15, 20, 25 s
Pi_target_bar:               0.33, 0.45, 0.58
dt:                          0.01 s
uncertainty attempted sets:  10
failed runs:                 0
rejected runs:               0
retained sets:               10
```

Some metric quantiles in `uncertainty_summary.csv` use fewer than 10 finite values for individual metrics, as recorded in the `n` column of that file.

The relative span used for the sensitivity ranking is:

```text
(max(metric across sampled values) - min(metric across sampled values)) / max(abs(reference_metric), 1e-12)
```

## Key provenance files

```text
paper_reproducibility/current_submission_tex/
  manuscript_revised_clean.tex
  supplement_revised_clean.tex
  MANU_CLEAN_BJ_template.tex

paper_reproducibility/final_submission_figures/
  Figure files actually referenced by the current clean manuscript and SI.

paper_reproducibility/processed_data/
  Processed Fig. 7 model--experiment CSV files and SI control CSV files.

paper_reproducibility/figure_generation/
  Figure-generation scripts copied from the current final submission package.

paper_reproducibility/sensitivity_uncertainty_final_panels/
  Final PNG panels used in the Supplementary Information for the focused sensitivity and uncertainty analysis.
```

## Re-running the focused sensitivity/uncertainty workflow

From the repository root:

```bash
python temp_sensitivity_uncertainty_logistic_protocol/run_logistic_hypotonic_no_rho0.py --config temp_sensitivity_uncertainty_logistic_protocol/bj5_hypotonic_logistic_tau15_25_window5_no_rho0_config.json
```

This command writes outputs under the directory specified in the JSON config. The committed CSV files are the outputs used for the current SI panels.

## License

The code is distributed under the MIT license. See `LICENSE`.

