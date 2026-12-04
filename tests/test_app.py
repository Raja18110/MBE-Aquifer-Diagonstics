"""
Unit and integration tests for app.py (Day 9 Milestone).

Forces Matplotlib's headless ``Agg`` backend before importing pyplot and verifies:
1. Dataset loading helpers (Volve field/well, benchmarks, custom CSV uploads).
2. PVT preparation (provided benchmark PVT vs. correlation recalculation).
3. Aquifer kwargs builder and 5-model comparison DataFrame generation.
4. Live Monthly Replay slicing across early, mid, and full field timesteps.
5. 300 DPI PNG byte export and memory-leak-free figure cleanup.
6. Multi-sheet Excel workbook byte export via ``export_mbe_report_to_excel``.
7. Headless Streamlit ``AppTest`` smoke checks across datasets and replay controls.
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app as dashboard
from data.loader import BAR_TO_PSI, SM3_TO_STB
from engine.forecast import forecast_pressure
from engine.mbe import fit_mbe_model
from utils.plots import (
    plot_aquifer_comparison,
    plot_campbell,
    plot_drive_indices,
    plot_havlena_odeh_gas_cap,
    plot_havlena_odeh_water_drive,
    plot_pressure_forecast,
)


@pytest.fixture(autouse=True)
def _clean_matplotlib_figures():
    """Ensure every test starts and ends with zero leaked Matplotlib figures."""
    plt.close("all")
    yield
    plt.close("all")


def test_matplotlib_backend_is_agg():
    """Verify headless Agg backend is active."""
    assert matplotlib.get_backend().lower() == "agg"


# ============================================================================
# 1. DATASET LOADING & PVT PREPARATION HELPERS
# ============================================================================
def test_load_selected_dataset_volve_and_wells():
    """Verify Volve field total and individual well loading with clean finite pressures."""
    wells = dashboard.list_volve_wells()
    assert wells[0] == "Field Total"
    assert len(wells) >= 2

    df_field = dashboard.load_selected_dataset("Equinor Volve Field", well_filter="Field Total")
    assert not df_field.empty
    assert len(df_field) >= 100
    assert np.all(np.isfinite(df_field["pressure_psi"].to_numpy(dtype=np.float64)))
    assert df_field["time_days"].iloc[0] == pytest.approx(0.0)
    assert (np.diff(df_field["time_days"]) >= 0.0).all()
    assert not dashboard.has_provided_pvt_columns(df_field)

    # Individual producing well must have smaller cumulative oil than Field Total
    sample_well = wells[1]
    df_well = dashboard.load_selected_dataset("Equinor Volve Field", well_filter=sample_well)
    assert len(df_well) >= 3
    assert np.all(np.isfinite(df_well["pressure_psi"].to_numpy(dtype=np.float64)))
    assert df_well["Np_STB"].iloc[-1] < df_field["Np_STB"].iloc[-1]


def test_load_selected_dataset_benchmarks_and_pvt_toggle():
    """Verify benchmark loading and toggling provided PVT vs. correlation recalculation."""
    df_vol = dashboard.load_selected_dataset("Volumetric Oil Benchmark")
    assert len(df_vol) == 8
    assert dashboard.has_provided_pvt_columns(df_vol)

    # Branch 1: Use provided PVT columns -> recovers ~50 MMSTB
    prep_prov, pvt_prov, ref_prov = dashboard.prepare_pvt_and_mbe_inputs(
        df=df_vol,
        temp_f=200.0,
        api=35.0,
        gas_gravity=0.75,
        pi=4000.0,
        rsi=600.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        z_method="papay",
        use_provided_pvt=True,
    )
    assert ref_prov == {"pi": None, "boi": None, "bgi": None, "rsi": None}
    np.testing.assert_allclose(prep_prov["Bo_rb_STB"], df_vol["Bo_rb_STB"], rtol=1e-12)
    assert list(pvt_prov.columns) == ["P", "Rs", "Bo", "Bg", "Bt", "Eo", "Eg", "Ef,w"]

    res_prov = fit_mbe_model(prep_prov, aquifer_model="none", cw=3.0e-6, cf=4.0e-6, swi=0.20)
    assert res_prov.N_mmstb == pytest.approx(50.0, rel=0.01)

    # Branch 2: Recalculate via correlations (Hall-Yarborough)
    prep_corr, pvt_corr, ref_corr = dashboard.prepare_pvt_and_mbe_inputs(
        df=df_vol,
        temp_f=200.0,
        api=35.0,
        gas_gravity=0.75,
        pi=4000.0,
        rsi=600.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        z_method="hall_yarborough",
        use_provided_pvt=False,
    )
    assert ref_corr["pi"] == pytest.approx(4000.0)
    assert ref_corr["boi"] is not None and ref_corr["bgi"] is not None
    assert not np.allclose(prep_corr["Bo_rb_STB"], df_vol["Bo_rb_STB"])
    assert len(pvt_corr) == len(df_vol)


def test_load_selected_dataset_custom_csv_and_validation(tmp_path):
    """Verify custom CSV bytes ingestion (metric + optional PVT columns) and error handling."""
    csv_text = (
        "date,pressure,oil,gas,water,Bo,Rs,Bg\n"
        "2022-01-01,250.0,0.0,0.0,0.0,1.25,500.0,0.00090\n"
        "2022-02-01,245.0,12000.0,600000.0,500.0,1.254,500.0,0.00093\n"
        "2022-03-01,240.0,15000.0,750000.0,900.0,1.258,500.0,0.00096\n"
        "2022-04-01,234.0,18000.0,900000.0,1400.0,1.262,500.0,0.00100\n"
    )
    df_custom = dashboard.load_selected_dataset(
        dataset_name="Upload Custom CSV",
        uploaded_csv_bytes=csv_text.encode("utf-8"),
        is_metric=True,
        is_cumulative=False,
    )
    assert len(df_custom) == 4
    assert df_custom["pressure_psi"].iloc[0] == pytest.approx(250.0 * BAR_TO_PSI)
    assert df_custom["Np_STB"].iloc[1] == pytest.approx(12000.0 * SM3_TO_STB)
    assert dashboard.has_provided_pvt_columns(df_custom)

    with pytest.raises(ValueError):
        dashboard.load_selected_dataset("Upload Custom CSV", uploaded_csv_bytes=None)

    with pytest.raises(ValueError):
        dashboard.load_selected_dataset("Nonexistent Dataset")


def test_build_aquifer_kwargs_per_model():
    """Verify allowed keys per aquifer model and radial_finite radius validation."""
    assert dashboard.build_aquifer_kwargs("none") == {}

    kw_pot = dashboard.build_aquifer_kwargs("pot", pi=3500.0, cw=3e-6, cf=4e-6, theta=180.0)
    assert set(kw_pot.keys()) == {"pi", "cw", "cf", "theta"}

    kw_sch = dashboard.build_aquifer_kwargs("schilthuis", pi=3500.0)
    assert kw_sch == {"pi": 3500.0}

    kw_ct = dashboard.build_aquifer_kwargs("carter_tracy", pi=3500.0, cw=3e-6, cf=4e-6, k=50.0, phi=0.2, mu_w=0.5, re=3000.0)
    assert set(kw_ct.keys()) == {"pi", "k", "phi", "mu_w", "ct", "re"}

    kw_veh_fin = dashboard.build_aquifer_kwargs(
        "veh", pi=3500.0, k=50.0, phi=0.2, mu_w=0.5, re=3000.0, ra=4500.0, veh_geometry="radial_finite"
    )
    assert kw_veh_fin["geometry"] == "radial_finite"
    assert kw_veh_fin["ra"] == 4500.0

    with pytest.raises(ValueError, match="r_a"):
        dashboard.build_aquifer_kwargs("veh", re=3000.0, ra=2500.0, veh_geometry="radial_finite")


# ============================================================================
# 2. AQUIFER COMPARISON TABLE & DIAGNOSTIC NOTE
# ============================================================================
def test_run_aquifer_comparison_all_five_models():
    """Verify 5-mode aquifer comparison DataFrame and influx curve dict on Water-Drive Benchmark."""
    df_wd = dashboard.load_selected_dataset("Water-Drive Benchmark")
    prep_df, _, ref_kw = dashboard.prepare_pvt_and_mbe_inputs(
        df=df_wd,
        temp_f=195.0,
        api=34.0,
        gas_gravity=0.72,
        pi=3500.0,
        rsi=500.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        use_provided_pvt=True,
    )

    comp_df, influx_map = dashboard.run_aquifer_comparison(
        df=prep_df,
        fit_m=False,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        k=50.0,
        phi=0.20,
        mu_w=0.50,
        re=3000.0,
        ra=4500.0,
        theta=360.0,
        veh_geometry="radial_finite",
        **ref_kw,
    )

    assert len(comp_df) == 5
    assert list(comp_df["Aquifer Mode"]) == ["none", "pot", "schilthuis", "carter_tracy", "veh"]
    for col in ("Model", "OOIP (MMSTB)", "Gas Cap Ratio (m)", "Aquifer Constant", "Unit", "R²", "RMSE"):
        assert col in comp_df.columns
    assert np.all(np.isfinite(comp_df[["OOIP (MMSTB)", "Aquifer Constant", "R²", "RMSE"]].to_numpy(dtype=np.float64)))
    assert (comp_df["OOIP (MMSTB)"] > 0.0).all()

    # Unsteady-state VEH fit should match water-drive benchmark much better than volumetric
    r2_by_mode = dict(zip(comp_df["Aquifer Mode"], comp_df["R²"]))
    assert r2_by_mode["veh"] > 0.99
    assert r2_by_mode["veh"] > r2_by_mode["none"]

    # Influx dictionary matches all 5 modes and row count
    assert len(influx_map) == 5
    for name, we_arr in influx_map.items():
        assert len(we_arr) == len(prep_df), f"Unexpected We length for {name}"
    np.testing.assert_allclose(influx_map["None (Volumetric)"], 0.0, atol=1e-12)
    assert influx_map["Van Everdingen-Hurst"][-1] > 0.0

    # Automated diagnostic note check
    res_veh = fit_mbe_model(
        prep_df,
        aquifer_model="veh",
        aquifer_kwargs={"k": 50.0, "phi": 0.20, "mu_w": 0.50, "ct": 7.0e-6, "re": 3000.0, "geometry": "radial_finite", "ra": 4500.0},
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )
    note = dashboard.generate_diagnostic_note(res_veh)
    assert "Diagnostic Summary" in note
    assert "MMSTB" in note


# ============================================================================
# 3. LIVE MONTHLY REPLAY SLICING (EARLY / MID / FULL)
# ============================================================================
def test_build_replay_slice_early_mid_full_months():
    """Verify progressive replay slicing across early, mid, and full months on Water-Drive and Volve."""
    # 1. Water-Drive Benchmark (11 timesteps)
    df_wd = dashboard.load_selected_dataset("Water-Drive Benchmark")
    aq_kw = dashboard.build_aquifer_kwargs(
        "veh", k=50.0, phi=0.20, mu_w=0.50, cw=3e-6, cf=4e-6, re=3000.0, ra=4500.0, veh_geometry="radial_finite"
    )
    mid_wd = len(df_wd) // 2
    snaps = [
        dashboard.build_replay_slice(df_wd, m_idx, aquifer_model="veh", aquifer_kwargs=aq_kw, cw=3e-6, cf=4e-6, swi=0.20)
        for m_idx in (3, mid_wd, len(df_wd))
    ]
    assert [s.month for s in snaps] == [3, mid_wd, len(df_wd)]
    assert [len(s.df_slice) for s in snaps] == [3, mid_wd, len(df_wd)]
    assert snaps[0].np_mmstb < snaps[1].np_mmstb < snaps[2].np_mmstb
    for s in snaps:
        assert s.ooip_mmstb > 0.0
        assert 0.0 <= s.wdi <= 1.0
        assert s.ddi + s.sdi + s.wdi + s.cdi == pytest.approx(1.0, abs=1e-6)
        assert s["mbe_result"] is s.mbe_result
        assert "wdi" in s

    # 2. Volve Field Total (early=3, mid, full) with PVT correlation & t_d slicing check
    df_volve = dashboard.load_selected_dataset("Equinor Volve Field", well_filter="Field Total")
    prep_volve, _, ref_volve = dashboard.prepare_pvt_and_mbe_inputs(
        df=df_volve,
        temp_f=220.0,
        api=29.5,
        gas_gravity=0.78,
        pi=4780.0,
        rsi=380.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        use_provided_pvt=False,
    )
    aq_volve = dashboard.build_aquifer_kwargs(
        "carter_tracy", pi=ref_volve["pi"], cw=3e-6, cf=4e-6, k=250.0, phi=0.21, mu_w=0.35, re=3000.0
    )
    mid_v = len(prep_volve) // 2
    snap_early = dashboard.build_replay_slice(
        prep_volve, 3, aquifer_model="carter_tracy", aquifer_kwargs=aq_volve, cw=3e-6, cf=4e-6, swi=0.20, **ref_volve
    )
    snap_mid = dashboard.build_replay_slice(
        prep_volve, mid_v, aquifer_model="carter_tracy", aquifer_kwargs=aq_volve, cw=3e-6, cf=4e-6, swi=0.20, **ref_volve
    )
    snap_full = dashboard.build_replay_slice(
        prep_volve, len(prep_volve), aquifer_model="carter_tracy", aquifer_kwargs=aq_volve, cw=3e-6, cf=4e-6, swi=0.20, **ref_volve
    )
    assert snap_early.np_mmstb < snap_mid.np_mmstb < snap_full.np_mmstb
    assert snap_full.month == len(prep_volve)

    # Validation errors on out-of-range month indices
    with pytest.raises(ValueError):
        dashboard.build_replay_slice(df_wd, 2)
    with pytest.raises(ValueError):
        dashboard.build_replay_slice(df_wd, len(df_wd) + 1)
    with pytest.raises(TypeError):
        dashboard.build_replay_slice(df_wd, True)  # type: ignore[arg-type]


# ============================================================================
# 4. PNG BYTE EXPORT & EXCEL BYTE EXPORT
# ============================================================================
def test_figure_to_png_bytes_and_no_figure_leaks():
    """Verify 300 DPI PNG export bytes across diagnostic & overview plots with zero open figures left."""
    df_wd = dashboard.load_selected_dataset("Water-Drive Benchmark")
    prep_df, pvt_df, _ = dashboard.prepare_pvt_and_mbe_inputs(
        df_wd, temp_f=195.0, api=34.0, gas_gravity=0.72, pi=3500.0, rsi=500.0, cw=3e-6, cf=4e-6, swi=0.20, use_provided_pvt=True
    )
    aq_kw = dashboard.build_aquifer_kwargs("schilthuis")
    res = fit_mbe_model(prep_df, aquifer_model="schilthuis", aquifer_kwargs=aq_kw, cw=3e-6, cf=4e-6, swi=0.20)
    fc = forecast_pressure(
        prep_df, res, temp_f=195.0, api=34.0, gas_gravity=0.72, pi=3500.0, rsi=500.0,
        cw=3e-6, cf=4e-6, swi=0.20, oil_rate_stb_day=6000.0, n_months=12, aquifer_kwargs=aq_kw,
    )
    _, influx_map = dashboard.run_aquifer_comparison(prep_df, cw=3e-6, cf=4e-6, swi=0.20)

    figs = [
        dashboard.plot_production_pressure_overview(prep_df),
        dashboard.plot_pvt_overview(pvt_df),
        plot_havlena_odeh_gas_cap(res),
        plot_havlena_odeh_water_drive(res),
        plot_campbell(res),
        plot_drive_indices(res),
        plot_aquifer_comparison(prep_df["time_days"], influx_map),
        plot_pressure_forecast(prep_df, fc, pb_psi=2200.0, p_min_psi=1000.0),
    ]
    for fig in figs:
        png_bytes = dashboard.figure_to_png_bytes(fig, dpi=300, close_fig=True)
        assert isinstance(png_bytes, bytes)
        assert len(png_bytes) > 1024
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    assert plt.get_fignums() == []


def test_build_excel_report_bytes():
    """Verify multi-sheet Excel byte export contains all 4 formatted sheets and valid KPIs."""
    df_vol = dashboard.load_selected_dataset("Volumetric Oil Benchmark")
    res = fit_mbe_model(df_vol, aquifer_model="none", cw=3e-6, cf=4e-6, swi=0.20)
    fc = forecast_pressure(
        df_vol, res, temp_f=200.0, api=35.0, gas_gravity=0.75, pi=4000.0, rsi=600.0,
        cw=3e-6, cf=4e-6, swi=0.20, oil_rate_stb_day=3500.0, n_months=12, p_min_psi=500.0,
    )

    xlsx_bytes = dashboard.build_excel_report_bytes(
        mbe_result=res,
        production_df=df_vol,
        forecast_df=fc,
        metadata={"dataset_name": "Volumetric Oil Benchmark", "temp_f": 200.0},
    )
    assert isinstance(xlsx_bytes, bytes)
    assert xlsx_bytes[:2] == b"PK"

    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Summary KPIs", "MBE & Diagnostics", "Drive Indices", "Pressure Forecast"]
    ws_sum = wb["Summary KPIs"]
    summary_text = "\n".join(str(cell.value) for row in ws_sum.iter_rows() for cell in row if cell.value is not None)
    assert "Volumetric Oil Benchmark" in summary_text
    assert len(list(wb["Pressure Forecast"].iter_rows())) == 13  # 1 header + 12 forecast months


# ============================================================================
# 5. STREAMLIT APPTEST HEADLESS SMOKE CHECK
# ============================================================================
def test_streamlit_apptest_smoke_check():
    """Verify full Streamlit app runs cleanly across datasets and Tab 5 replay controls."""
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=60).run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert len(at.tabs) == 5
    assert "Material Balance & Analytical Aquifer Diagnostics" in [t.value for t in at.title]

    # Switch to Volumetric Oil Benchmark and verify KPI recovery (~49.98 MMSTB)
    at.sidebar.selectbox[0].set_value("Volumetric Oil Benchmark").run()
    assert len(at.exception) == 0
    metrics_vol = {m.label: m.value for m in at.metric}
    assert metrics_vol["Fitted OOIP (MMSTB)"] == "49.98"
    assert metrics_vol["Fit R²"] == "0.9997"

    # Switch to Water-Drive Benchmark and verify KPIs & replay controls
    at.sidebar.selectbox[0].set_value("Water-Drive Benchmark").run()
    assert len(at.exception) == 0
    metrics_wd = {m.label: m.value for m in at.metric}
    assert metrics_wd["Fitted OOIP (MMSTB)"] == "83.68"

    # Exercise Tab 5 Reset (Month 3) and Step +1 buttons
    reset_btn = [b for b in at.button if b.key == "btn_replay_reset"][0]
    reset_btn.click().run()
    assert len(at.exception) == 0
    assert [s.value for s in at.slider if s.key == "replay_slider"] == [3]

    step_btn = [b for b in at.button if b.key == "btn_replay_step_plus"][0]
    step_btn.click().run()
    assert len(at.exception) == 0
    assert [s.value for s in at.slider if s.key == "replay_slider"] == [4]
    assert plt.get_fignums() == []
