# Data Dictionary

This file lists the processed data files retained for the final revised submission.

## `data/processed_experimental/`

- `fig7b_liu_digitized.csv`: processed/digitized Liu et al. hypotonic traction trace used in Fig. 7b.
- `fig7c_mcf10a_experiment.csv`: processed MCF10A hypotonic traction trace used in Fig. 7c.

## `data/processed_simulation/`

- `fig7b_solver_curves.csv`: dynamic and constant-active-strain model curves for Fig. 7b.
- `fig7c_solver_curves.csv`: dynamic and constant-active-strain model curves for Fig. 7c.
- `poisson_ratio_traction_control.csv`: Poisson-ratio control output. The `control_type` column separates cortical `nu_m` and stress-fiber `nu_SF` controls.
- `dt_convergence_summary.csv`: numerical time-step convergence summary used in the SI.
- `phase_diagram_grids/*.csv`: processed grids used for the phase-diagram analysis.

## `data/sensitivity_uncertainty/`

- `perturbation_ranges.csv`: final focused perturbation ranges for the hypotonic sensitivity/uncertainty analysis.
- `sensitivity_rank.csv`: parameter rankings by relative span for each metric.
- `sensitivity_summary.csv`: one-at-a-time metric summary for each parameter level.
- `sensitivity_timeseries.csv`: time-series output for one-at-a-time parameter scans.
- `uncertainty_samples.csv`: sampled parameter sets and per-sample metrics.
- `uncertainty_summary.csv`: reliability and summary statistics for retained uncertainty samples.
- `uncertainty_bands.csv`: median and percentile bands for normalized traction trajectories.
- `uncertainty_timeseries.csv`: individual uncertainty trajectories.
- `osmotic_protocol_bands.csv`: median and percentile bands for the corresponding osmotic protocol.
- `osmotic_protocol_timeseries.csv`: individual osmotic protocol trajectories.

The final focused sensitivity/uncertainty analysis uses no rejection filter; all 10 sampled uncertainty parameter sets are retained.
