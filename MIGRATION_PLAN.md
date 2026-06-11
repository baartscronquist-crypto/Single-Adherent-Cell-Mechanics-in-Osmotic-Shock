# Python Migration Plan

This file tracks how the historical MATLAB workspace should be reduced into a
maintainable Python release.  The goal is not to copy every exploratory script
one-for-one.  The release should preserve the scientific workflows, source
equations, reproducible examples, and regression data while leaving duplicate
plots, generated movies, zero-byte placeholders, and abandoned branches out of
the public package.

## Current Baseline

The converted dynamics package lives in:

```text
dynamics/osmotic_cell_dynamics/
```

It covers the single-run osmotic dynamics workflow centered on
`run_dynamics_simulation.m` and the 1-equation no-draw dynamics solver.

The local MATLAB reference folder now contains usable data:

```text
../results_dynamics_20260208_125409_BM/dynamic_data.mat
```

Observed reference settings:

```text
case       = hypotonic
dt         = 0.01 s
time_total = 1300 s
steps      = 130000
```

A practical Python validation run is:

```bash
cd dynamics
python3 run_dynamics_simulation.py \
  --time-total 250 \
  --dt 0.01 \
  --quadrature-order 24 \
  --output-dir results_dynamics_python_BM_dt001_250s_q24_verify \
  --quiet
```

For the first 250 s, this run follows the MATLAB reference closely enough for
porting work.  Remaining differences are dominated by solver and quadrature
choices, not by missing model fields.

## Source Classification

### dynamics

Keep as core simulation code:

```text
setup_parameters_2D.m
run_dynamics_simulation.m
solve_reference_state.m
solve_stable_state.m
solve_dynamics_1eqn_nodraw.m
solve_dynamics_1eqn*.m
solve_dynamics_2eqn*.m
solve_dynamics_3eqn*.m
solve_dynamics_4eqn.m
solve_dynamics_adaptive.m
system_of_*_equations_dynamic.m
solve_next_step_robust_4eqn.m
calculate_ion_increment.m
generateSmoothPai.m
get_geom_from_sigma_t.m
calculate_macro_energies.m
calculate_energies_2D_Bessel*.m
get_local_properties_Bessel*.m
objective_unified_sigma.m
constraint_unified.m
```

Port status:

```text
1-equation BM hypotonic run: converted
multi-equation variants: not converted
adaptive solver: not converted
damage/constant/first-order Bessel variants: not converted
```

### paper_figures

Keep as reproducible reporting scripts:

```text
results_dynamics_20260208_125409_BM/demo.m
results_dynamics_20260208_125409_BM/run_demo.m
plot_hypo_hype_comparison*.m
Paiout_dT_paper/*.m
save_history_plot.m
论文图/
```

Port status:

```text
export individual normalized dynamics figures: converted
legacy 4x4 comparison figure: partially covered by dynamics plotting
paper-specific dT/tau/chi figures: not converted
```

### traction

Keep traction profile, edge-force, and animation logic:

```text
get_single_traction_force.m
plot_traction_profiles.m
plot_traction_change_profiles.m
plot_traction_paper_version.m
plot_traction_phase_diagrams.m
plot_phase_diagram_Tedge.m
plot_phase_diagram_dT_traction.m
Traction_force_Ani_SImpl*.m
postprocess_traction_gif.m
```

Port status:

```text
single edge traction force: converted
traction phase maps: next target
animations/GIF postprocess: not for initial open-source release
```

### phase_diagrams

Keep parameter scans and phase-map generation:

```text
run_phase_diagram.m
run_phase_diagram_Em_vs_rho.m
run_phase_diagram_rho_vs_Esf.m
run_phase_diagram_MAx.m
Find_parameter_scan.m
E_influence_Stable.m
test_em_effect.m
test_lambda_effect.m
test_rho_effect.m
Paiout_dT_paper/PhaseDiagram_E_SF_Xi_TwoViews.m
Paiout_dT_paper/BWR_E_SF_Xi_TwoViews.m
```

Port status:

```text
not converted
```

These scripts should be ported after the lower-level stable-state and traction
functions are stable, because scans multiply any solver cost.

### energy_landscape

Keep static/dynamic energy landscape analysis:

```text
analyze_F_landscape*.m
analyze_residual_landscape.m
make_landscape_animation.m
EnergyTest.m
run_dynamics_landscape.m
Absort/run_energy_landscape.m
Absort/run_energy_profile_test.m
Absort/run_reference_landscape_only.m
```

Port status:

```text
not converted as separate CLIs
core Bessel and macro energy functions already exist in dynamics
```

### em_recovery

Keep recovery-time and stiffness-scan analysis:

```text
analyze_Em_vs_RecoveryTime.m
analyze_Em_vs_Recovery_Normalized.m
find_optimal_k_rates.m
Em_Scan_Data_*/
```

Port status:

```text
not converted
```

For the open-source version, prefer a post-processing CLI that reads saved CSV
or MAT outputs first.  Re-running every Em simulation should be a separate,
explicit command because it is expensive.

## Excluded From Initial Release

The following should remain archival unless a specific workflow requires them:

```text
Temporary/
渗透压重构版本/
静态情况下和季保华的对比/
*.asv
*.fig
*.avi
*.mp4
*.gif
generated result folders except small regression fixtures
zero-byte MATLAB placeholders
```

## Next Porting Order

1. Finish the dynamics regression tooling and document accepted tolerances.
2. Convert the paper figure export scripts, because they validate data layout.
3. Convert traction single-point/profile tools.
4. Convert phase diagrams using cached stable-state solves and explicit scan
   resolution controls.
5. Convert Em recovery analysis as a post-processing workflow first, then add
   optional re-simulation commands.
6. Convert energy-landscape scripts once the core Bessel variants have tests.

## Performance Notes

The current Python dynamics bottleneck is not the directory structure.  A short
profile shows most time is spent inside the per-step root search, where bracket
scanning repeatedly calls the Bessel energy integral.  Future acceleration
should focus on:

```text
reuse previous-step root brackets
reduce unnecessary objective evaluations
cache or vectorize local Bessel mechanics
separate dynamics-only runs from expensive energy bookkeeping
optionally use numba for hot scalar kernels after tests are fixed
```
