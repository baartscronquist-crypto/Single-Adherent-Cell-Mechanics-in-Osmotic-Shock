# Paper Reproducibility Package

This folder collects files that correspond directly to the current revised manuscript and Supplementary Information.

## What was copied from the current submission package

```text
current_submission_tex/
  Clean manuscript and SI TeX snapshots used to identify the current submission state.

final_submission_figures/BJ_final_submission_20260628/
  Only the figure files referenced by the current clean manuscript and SI.
  See included_figures_manifest.txt for the exact list.

figure_generation/BJ_final_submission_20260628_tools/
  Final figure-generation and plotting scripts from the submission package.

processed_data/fig7_model_experiment/
  Processed experimental and model CSV files for the Fig. 7 traction comparison.

processed_data/si_controls/
  Processed CSV files for SI damage-factor, Poisson-ratio, and convergence controls.

sensitivity_uncertainty_final_panels/
  Final PNG panels used in the focused hypotonic sensitivity and uncertainty analysis in the Supplementary Information.
```

## Final focused sensitivity/uncertainty analysis

The SI sensitivity/uncertainty text and panels correspond to the run:

```text
temp_sensitivity_uncertainty_logistic_protocol/
  outputs/hypotonic_tau15_25_window5_no_rho0_dt001_n10_sens3_run2/
```

The perturbation table is:

```text
temp_sensitivity_uncertainty_logistic_protocol/
  outputs/hypotonic_tau15_25_window5_no_rho0_dt001_n10_sens3_run2/
    parameter_perturbation_table_preview.csv
    parameter_perturbation_table_preview.tex
```

The final run configuration records:

```text
case: hypotonic
dt: 0.01 s
shock protocol: manuscript logistic protocol
time window: 0--5 s
quadrature order: 12
uncertainty attempted sets: 10
failed runs: 0
rejected runs: 0
retained sets: 10
```

The scanned parameters in the final focused run are:

```text
v_p
epsilon_a(0)
tau
Pi_target_bar
```

The final focused run excludes `rho_0`, `alpha`, `beta`, `gamma`, `E_m`, `mu`, and `nu_SF`. Poisson-ratio effects are handled separately in the SI elastic-control analysis.

## Important output files

```text
temp_sensitivity_uncertainty_logistic_protocol/
  outputs/hypotonic_tau15_25_window5_no_rho0_dt001_n10_sens3_run2/
    sensitivity/sensitivity_summary.csv
    sensitivity/sensitivity_rank.csv
    sensitivity/sensitivity_timeseries.csv
    uncertainty/uncertainty_samples.csv
    uncertainty/uncertainty_summary.csv
    uncertainty/uncertainty_timeseries.csv
    uncertainty/uncertainty_bands.csv
    uncertainty/uncertainty_osmotic_protocol_bands.csv
    uncertainty/uncertainty_osmotic_protocol_timeseries.csv
```

The final panels copied into the SI are:

```text
paper_reproducibility/sensitivity_uncertainty_final_panels/
  hypotonic_no_rho0_sensitivity_from_csv.png
  FigS_uncertainty_trajectory_preview.png
  FigS_uncertainty_osmotic_protocol_preview.png
  hypotonic_no_rho0_uncertainty_distributions_from_csv.png
```

