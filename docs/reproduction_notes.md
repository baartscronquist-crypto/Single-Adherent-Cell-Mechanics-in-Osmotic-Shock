# Reproduction Notes

## Scope

This package is limited to the current revised manuscript and Supplementary Information. It does not include internal drafting material, old marked manuscripts, intermediate logs, or obsolete exploratory analyses.

## Removed Obsolete Material

The public package keeps only the analyses that correspond to the current clean manuscript and Supplementary Information. Exploratory folders, run logs, draft TeX exports, and superseded figure/data products were removed.

## Final Focused Sensitivity/Uncertainty Analysis

The final SI reports a focused hypotonic analysis using the manuscript logistic shock protocol. The retained parameter set is:

- `v_p`
- `epsilon_a(0)`
- `tau`
- `Pi_target`

The final analysis excludes `rho_0` and `gamma`. Poisson-ratio effects are treated separately as an elastic-control analysis.

## Replotting

The scripts under `code/scripts/` are designed to regenerate figure panels from the processed CSV files in `data/`. They do not require the old temporary folders.
