from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osmotic_cell_dynamics import run_dynamics_simulation
from osmotic_cell_dynamics.bessel_model import active_strain
from osmotic_cell_dynamics.parameters import setup_parameters_2d


def test_short_hypotonic_run_outputs_finite_arrays() -> None:
    with tempfile.TemporaryDirectory(prefix="osmotic_smoke_") as tmp:
        out_dir = Path(tmp)
        artifacts = run_dynamics_simulation(
            output_dir=out_dir,
            time_total=0.08,
            dt=0.02,
            progress=False,
        )
        result = artifacts.results_storage["hypotonic"]

        assert artifacts.t.shape == (4,)
        for key in [
            "R",
            "h",
            "r",
            "sigma",
            "n",
            "volume",
            "pai_in",
            "pai_out",
            "delta_pai",
            "delta_dP",
            "Pi_total",
            "U_SF",
            "phi_k",
            "phi_gamma",
            "phi_m",
        ]:
            arr = np.asarray(result[key])
            assert arr.shape == artifacts.t.shape
            assert np.all(np.isfinite(arr)), key

        assert (out_dir / "dynamic_data.mat").stat().st_size > 0
        assert (out_dir / "dynamic_data.npz").stat().st_size > 0
        assert (out_dir / "hypotonic_timeseries.csv").stat().st_size > 0
        assert (out_dir / "dynamics_comparison_plot.png").stat().st_size > 0


def test_named_parameter_set_and_overrides_refresh_derived_values() -> None:
    params = setup_parameters_2d(overrides={"v_max": 250e-9, "active_strain_scale": 1.25})

    assert params.parameter_set_name == "bm"
    assert params.Em == 1230.0
    assert params.v_max == 250e-9
    assert params.active_strain_scale == 1.25
    assert params.lambda_value == params.lambda_sf
    assert params.K == params.Em / (2.0 * (1.0 - params.mu))
    assert params.hypotonic["pai_final"] == params.pai_out0 * params.hypotonic_final_fraction


def test_active_strain_modes_are_explicit() -> None:
    params = setup_parameters_2d(
        overrides={
            "lambda_sf": 0.95,
            "active_strain_scale": 2.0,
            "active_strain_mode": "constant",
        }
    )

    expected = (params.lambda_sf - 1.0) * params.active_strain_scale
    assert active_strain(100e-9, params) == expected

    off_params = setup_parameters_2d(overrides={"active_strain_mode": "off"})
    assert active_strain(100e-9, off_params) == 0.0
