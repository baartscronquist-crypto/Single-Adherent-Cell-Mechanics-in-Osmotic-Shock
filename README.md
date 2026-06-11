# Osmotic Cell Dynamics — Python Reference Implementation

Python port of the computational model from:

> **"Osmotic Pressure-Driven Cell Migration: A Multiscale Model of
> Mechanochemical Coupling"**  
> *Biophysical Journal*, under revision (BIOPHYSICAL-JOURNAL-S-26-00314)  
> First author: Jiarui Gan (甘嘉瑞 https://www.researchgate.net/profile/Jiarui-Gan-3)

## Overview

This repository contains the **core simulation engine** and **phase-diagram
tools** for studying how osmotic pressure couples with cortical tension and
stress-fibre mechanics to drive cell adhesion and migration.

### Modules

```text
dynamics/osmotic_cell_dynamics/    Core engine: parameters, Bessel mechanics,
                                   geometry, solvers, energy functions, plotting

phase_diagrams/bwr_1to1.py        η–v* traction phase diagram (1:1 port of the
                                   MATLAB BWR phase-diagram script)
phase_diagrams/output/            Generated phase diagrams and CSV data
```

## Quick Start

```bash
pip install numpy scipy matplotlib

# Run the BWR phase diagram
python phase_diagrams/bwr_1to1.py --em 1230 --dt 0.10 --n-points 80

# Or from Python
from dynamics.osmotic_cell_dynamics import setup_parameters_2d, solve_reference_state
params = setup_parameters_2d(rho_initial=2e16, E_SF_fixed=1e4,
                              lambda_sf_fixed=0.95, Em_fixed=1230.0)
```

## License

MIT — see the paper for the scientific model.
