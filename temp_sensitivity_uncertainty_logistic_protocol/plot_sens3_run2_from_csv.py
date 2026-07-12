from pathlib import Path
import importlib.util
import shutil

ROOT = Path(__file__).resolve().parents[1]
plot_path = ROOT / "paper_reproducibility" / "figure_generation" / "BJ_final_submission_20260628_tools" / "plot_hypotonic_no_rho0_from_csv.py"
base = ROOT / "temp_sensitivity_uncertainty_logistic_protocol" / "outputs" / "hypotonic_tau15_25_window5_no_rho0_dt001_n10_sens3_run2"
sens = base / "sensitivity"
unc = base / "uncertainty"
out = ROOT / "temp_sensitivity_uncertainty_logistic_protocol" / "panels_from_csv_tau15_25_window5_no_rho0_dt001_n10_sens3_run2"

# The plotting helper expects this display filename; keep a local copy beside the raw results.
shutil.copyfile(sens / "sensitivity_rank.csv", sens / "sensitivity_rank_no_rho0_display.csv")

spec = importlib.util.spec_from_file_location("plot_hypotonic_no_rho0_from_csv", plot_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.SENSITIVITY_DIR = sens
mod.UNCERTAINTY_DIR = unc
mod.plot_sensitivity(out)
mod.plot_uncertainty_trajectory(out, show_samples=False, sample_limit=80)
mod.plot_uncertainty_distributions(out)
print(out)
for p in sorted(out.glob("*")):
    print(p.name, p.stat().st_size)
