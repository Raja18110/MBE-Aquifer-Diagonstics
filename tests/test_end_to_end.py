"""
End-to-end integration tests for the full MBE & Aquifer Diagnostics pipeline (Day 10).

Forces Matplotlib's headless ``Agg`` backend before importing pyplot and verifies:
1. Running ``scripts.generate_report_artifacts.main`` / ``generate_report_artifacts``
   into ``tmp_path`` completes cleanly with zero leaked open figures.
2. All expected artifacts are generated and valid:
   - ``metrics_summary.json``
   - ``volve_mbe_report.xlsx`` (all 4 formatted worksheets populated)
   - All 6 300 DPI diagnostic ``.png`` files (non-empty with PNG magic bytes)
3. All expected keys in ``metrics_summary.json`` are finite and physically valid
   (positive OOIP, valid R^2, non-negative aquifer constants, consistent forecast metrics).
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import openpyxl
import pytest

from scripts.generate_report_artifacts import main as generate_artifacts_cli

EXPECTED_PNG_FILES: tuple[str, ...] = (
    "graph1_havlena_odeh_gas_cap.png",
    "graph2_havlena_odeh_water_drive.png",
    "graph3_campbell.png",
    "graph4_drive_indices.png",
    "graph5_aquifer_comparison.png",
    "graph6_pressure_forecast.png",
)


def _assert_finite_number(val: object, *, label: str) -> float:
    """Assert ``val`` is a finite int/float (excluding bool) and return as float."""
    assert not isinstance(val, bool) and isinstance(val, (int, float)), (
        f"Expected numeric value for '{label}', got {type(val).__name__}."
    )
    fval = float(val)
    assert math.isfinite(fval), f"Expected finite value for '{label}', got {fval}."
    return fval


def _assert_valid_fit_metrics(
    entry: dict,
    *,
    label: str,
    min_r2: float = 0.0,
) -> None:
    """Validate finiteness and physical bounds of a serialized MBE fit summary."""
    for key in (
        "aquifer_model",
        "ooip_stb",
        "ooip_mmstb",
        "m",
        "aquifer_constant",
        "r2",
        "rmse_rb",
        "terminal_drive_indices",
    ):
        assert key in entry, f"Missing '{key}' in {label}."

    ooip_stb = _assert_finite_number(entry["ooip_stb"], label=f"{label}.ooip_stb")
    ooip_mmstb = _assert_finite_number(entry["ooip_mmstb"], label=f"{label}.ooip_mmstb")
    m_val = _assert_finite_number(entry["m"], label=f"{label}.m")
    aq_const = _assert_finite_number(
        entry["aquifer_constant"], label=f"{label}.aquifer_constant"
    )
    r2_val = _assert_finite_number(entry["r2"], label=f"{label}.r2")
    rmse_val = _assert_finite_number(entry["rmse_rb"], label=f"{label}.rmse_rb")

    assert ooip_stb > 0.0
    assert ooip_mmstb == pytest.approx(ooip_stb / 1.0e6, rel=1e-12)
    assert m_val >= 0.0
    assert aq_const >= 0.0
    assert min_r2 < r2_val <= 1.0
    assert rmse_val >= 0.0

    di = entry["terminal_drive_indices"]
    di_sum = sum(_assert_finite_number(di[k], label=f"{label}.di.{k}") for k in ("DDI", "SDI", "WDI", "CDI"))
    assert di_sum == pytest.approx(1.0, abs=1e-6)


def test_end_to_end_report_artifact_pipeline(tmp_path: Path) -> None:
    """
    Execute the complete CLI artifact pipeline into ``tmp_path`` and verify all
    generated files, Excel sheets, PNG binaries, and JSON summary metrics.
    """
    plt.close("all")

    exit_code = generate_artifacts_cli(["--output-dir", str(tmp_path), "--quiet"])
    assert exit_code == 0
    assert plt.get_fignums() == []

    # 1. Verify all 6 non-empty PNG plots
    for png_name in EXPECTED_PNG_FILES:
        png_path = tmp_path / png_name
        assert png_path.is_file(), f"Missing generated plot: {png_name}"
        raw_bytes = png_path.read_bytes()
        assert len(raw_bytes) > 1024, f"PNG file '{png_name}' unexpectedly small."
        assert raw_bytes[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header in '{png_name}'."

    # 2. Verify multi-sheet Excel report
    xlsx_path = tmp_path / "volve_mbe_report.xlsx"
    assert xlsx_path.is_file()
    assert xlsx_path.stat().st_size > 1024
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    assert wb.sheetnames == [
        "Summary KPIs",
        "MBE & Diagnostics",
        "Drive Indices",
        "Pressure Forecast",
    ]
    assert wb["Summary KPIs"].max_row >= 10
    assert wb["MBE & Diagnostics"].max_row >= 100
    assert wb["Drive Indices"].max_row == wb["MBE & Diagnostics"].max_row
    assert wb["Pressure Forecast"].max_row == 37  # 1 header + 36 forecast months

    # 3. Verify metrics_summary.json structure, finiteness, and physical validity
    summary_path = tmp_path / "metrics_summary.json"
    assert summary_path.is_file()
    assert summary_path.stat().st_size > 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for top_key in (
        "volumetric_oil_benchmark",
        "water_drive_benchmark",
        "volve_field",
        "volve_forecast",
        "artifacts",
    ):
        assert top_key in summary, f"Missing top-level key '{top_key}' in metrics_summary.json."

    # Volumetric Oil Benchmark (~50 MMSTB, R^2 > 0.99)
    vol = summary["volumetric_oil_benchmark"]
    _assert_valid_fit_metrics(vol, label="volumetric_oil_benchmark", min_r2=0.99)
    assert vol["aquifer_model"] == "none"
    assert vol["ooip_mmstb"] == pytest.approx(50.0, rel=0.01)

    # Water-Drive Benchmark (schilthuis, carter_tracy, veh evaluated; best selected)
    wd = summary["water_drive_benchmark"]
    _assert_valid_fit_metrics(wd, label="water_drive_benchmark", min_r2=0.99)
    assert wd["best_model"] in {"schilthuis", "carter_tracy", "veh"}
    assert wd["aquifer_constant"] > 0.0
    for wd_mode in ("schilthuis", "carter_tracy", "veh"):
        assert wd_mode in wd["models"]
        _assert_valid_fit_metrics(wd["models"][wd_mode], label=f"water_drive.{wd_mode}", min_r2=0.99)

    # Equinor Volve Field (all 5 modes)
    volve = summary["volve_field"]
    assert volve["n_months_active"] >= 100
    assert volve["best_unsteady_model"] in {"carter_tracy", "veh"}
    assert len(volve["comparison_table"]) == 5
    for mode in ("none", "pot", "schilthuis", "carter_tracy", "veh"):
        assert mode in volve["models"]
        _assert_valid_fit_metrics(volve["models"][mode], label=f"volve.{mode}", min_r2=0.0)

    # Unsteady-state Volve models must show active water influx and outperform volumetric fit
    assert volve["models"]["veh"]["r2"] > volve["models"]["none"]["r2"]
    assert volve["models"]["veh"]["aquifer_constant"] > 0.0

    # Volve Forecast Summary (36 months, finite monotonically declining pressure)
    fc = summary["volve_forecast"]
    assert fc["horizon_months"] == 36
    assert _assert_finite_number(fc["oil_rate_stb_day"], label="fc.oil_rate") > 0.0
    p_init = _assert_finite_number(fc["initial_forecast_pressure_psi"], label="fc.p_init")
    p_final = _assert_finite_number(fc["final_forecast_pressure_psi"], label="fc.p_final")
    p_min = _assert_finite_number(fc["p_min_psi"], label="fc.p_min")
    rf_final = _assert_finite_number(fc["final_recovery_factor_pct"], label="fc.rf_final")
    max_res = _assert_finite_number(fc["max_abs_residual_rb"], label="fc.max_res")

    assert p_init > p_final >= p_min
    assert rf_final > 0.0
    assert max_res < 1.0e-2
