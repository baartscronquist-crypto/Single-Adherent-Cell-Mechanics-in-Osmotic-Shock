# Osmotic Cell Dynamics Python Port

This folder is a readable Python port of the MATLAB single-run osmotic
dynamics workflow:

```text
run_dynamics_simulation.m
setup_parameters_2D.m
solve_reference_state.m
solve_stable_state.m
solve_dynamics_1eqn_nodraw.m
calculate_energies_2D_Bessel*.m
calculate_macro_energies.m
generateSmoothPai.m
get_geom_from_sigma_t.m
```

The port intentionally focuses on the one-run dynamics simulation first.  The
original local result folder `results_dynamics_20260208_125409_BM` currently
contains zero-byte output files in this workspace, so it cannot be used as a
numerical regression target yet.  Once the real reference outputs are synced,
compare them against the CSV/NPZ/MAT files generated here.

## Named BM Parameter Set

The default entry point now loads a named parameter set instead of scattering
MATLAB-era constants at the top of analysis scripts.  The default set is
`bm`:

```text
rho_0                    = 2e16
Em                       = 1230 Pa
E_SF                     = 1e4 Pa
lambda_sf                = 0.95
v_max                    = 500e-9 m/s
active_strain_scale      = 1.0
active_strain_mode       = dynamic
hypotonic_final_fraction = 0.33
hypotonic_k              = 0.07
case                     = hypotonic
dt                       = 0.02 s
time_total               = 250 s
```

Use overrides only for controlled scans or figure reproduction:

```bash
python run_dynamics_simulation.py --override v_max=2.5e-7 --override active_strain_scale=1.25
```

From Python:

```python
from osmotic_cell_dynamics import setup_parameters_2d

params = setup_parameters_2d(parameter_set="bm")
scan_params = setup_parameters_2d(
    parameter_set="bm",
    overrides={"v_max": 250e-9, "active_strain_scale": 1.25},
)
```

## Run

From this directory:

```bash
python3 run_dynamics_simulation.py
```

For a fast smoke test:

```bash
python3 run_dynamics_simulation.py --time-total 0.2 --dt 0.02 --output-dir smoke_output --quiet
```

For faster exploratory runs, lower the Bessel energy quadrature order:

```bash
python3 run_dynamics_simulation.py --time-total 5 --quadrature-order 24 --output-dir quick_5s
```

For closer MATLAB comparison after reference data are available, use a higher
order:

```bash
python3 run_dynamics_simulation.py --quadrature-order 96 --output-dir bm_high_accuracy
```

## Sensitivity And Uncertainty Analyses

Reviewer-facing sensitivity analysis is separate from the benchmark run:

```bash
python scripts/run_sensitivity_analysis.py \
  --time-total 50 \
  --dt 0.02 \
  --quadrature-order 12 \
  --output-dir sensitivity_output
```

Default one-at-a-time sweeps include `v_max`, `active_strain_scale`,
`lambda_sf`, `rho_0`, `alpha`, `beta`, `gamma`, `hypotonic_k`,
`hypotonic_final_fraction`, and `mu`.  Outputs include:

```text
sensitivity_summary.csv
sensitivity_timeseries.csv
sensitivity_rank.csv
sensitivity_metrics.png
sensitivity_traction_overlay.png
sensitivity_config.json
```

Key drop metrics in `sensitivity_summary.csv`:

```text
early_min_edge_traction_norm   minimum T_edge/T_edge(0) in the first 50 s
early_drop_fraction            1 - early_min_edge_traction_norm
time_to_min_edge_traction_s    time of the minimum normalized traction
peak_edge_velocity_um_s        maximum |v_edge| in um/s
min_active_strain              most contractile active strain reached
```

Multi-parameter uncertainty analysis is a separate script:

```bash
python scripts/run_uncertainty_analysis.py \
  --n-samples 64 \
  --time-total 50 \
  --dt 0.02 \
  --quadrature-order 12 \
  --output-dir uncertainty_output
```

Outputs include sampled parameters, metric quantiles, and time-series bands:

```text
uncertainty_samples.csv
uncertainty_metric_quantiles.csv
uncertainty_reliability_summary.csv
uncertainty_bands.csv
uncertainty_bands.png
uncertainty_edge_traction_focused.png
uncertainty_drop_histogram.png
uncertainty_config.json
```

The default uncertainty ranges deliberately do not vary `Em`; the benchmark
stiffness remains `Em = 1230 Pa`.  The sampled parameters are `v_max`,
`active_strain_scale`, `lambda_sf`, `rho_0`, `alpha`, `beta`, `gamma`,
`hypotonic_k`, `hypotonic_final_fraction`, and `mu`.

## Poroelasticity Versus Poisson Ratio

In this code, `mu=0.5` is the Poisson ratio used in the elastic constitutive
terms.  It represents an incompressible elastic limit, not a poroelastic model.
Poroelasticity would require additional state variables or parameters such as
fluid pressure, permeability, hydraulic diffusivity, and a diffusion time scale
inside the cell/cortex.  Therefore, changing `mu` can be reported as an elastic
incompressibility sensitivity check, but it should not be described as having
implemented poroelasticity.

For the revision, the clean code-level statement is: the present benchmark
uses an incompressible elastic approximation (`mu=0.5`) and does not explicitly
resolve poroelastic solvent-flow relaxation.  The new sensitivity scripts can
scan `mu` near the incompressible limit, while the manuscript discussion should
treat poroelasticity as a limitation or future model extension.

Outputs:

```text
dynamic_data.mat               MATLAB-readable results
dynamic_data.npz               NumPy results
params.json                    simulation parameters
initial_conditions.json        initial steady state
solve_diagnostics.json         reference/stable solve diagnostics
hypotonic_timeseries.csv       readable time-series table
dynamics_comparison_plot.png   report figure
dynamics_comparison_plot_HQ.png
```

## Code Organization

```text
osmotic_cell_dynamics/
  parameters.py     parameter setup and MATLAB-style Params object
  geometry.py       spherical-cap geometry and sigma_t inversion
  stimulus.py       smooth hypo/hypertonic osmotic pressure protocol
  bessel_model.py   static/dynamic Bessel adhesion and stress-fiber energies
  energies.py       macro membrane energy and unified sigma objective
  solvers.py        reference state, stable state, and 1-equation DAE step
  dynamics.py       full time loop and artifact saving
  plotting.py       normalized comparison figure
```

## Notes On Numerical Differences

MATLAB's `integral`, `fminbnd`, and `fzero` are not bitwise identical to SciPy.
The Python port uses:

```text
scipy.optimize.minimize_scalar  for fminbnd-like bounded minimization
scipy.optimize.brentq/newton    for fzero-like root finding
fixed Gauss-Legendre quadrature for Bessel energy integrals
```

This makes the code deterministic and easier to test.  If exact matching to a
MATLAB reference becomes necessary, adjust quadrature order and solver
tolerances after the real reference files are available.

## Smoke Test

If `pytest` is installed:

```bash
python3 -m pytest tests/test_smoke_dynamics.py -q
```

Without `pytest`, run the same test function directly:

```bash
python3 - <<'PY'
from tests.test_smoke_dynamics import test_short_hypotonic_run_outputs_finite_arrays
test_short_hypotonic_run_outputs_finite_arrays()
print("smoke test passed")
PY
```

## Verified In This Workspace

The following commands have been run successfully in this workspace:

```bash
python3 -m py_compile osmotic_cell_dynamics/*.py run_dynamics_simulation.py
python3 run_dynamics_simulation.py --time-total 0.08 --dt 0.02 --output-dir smoke_output --quiet
python3 run_dynamics_simulation.py --time-total 10 --dt 0.02 --quadrature-order 24 --output-dir smoke_output_10s_q24 --quiet
python3 run_dynamics_simulation.py --time-total 250 --dt 0.02 --quadrature-order 24 --output-dir results_dynamics_python_BM_q24 --quiet
```

The 250 s quick BM run completed 12,500 finite time steps and wrote non-empty
MAT/NPZ/CSV/PNG outputs.  It is a Python-side stability check, not a final
MATLAB regression match, because the available
`results_dynamics_20260208_125409_BM` files are zero bytes in this workspace.
