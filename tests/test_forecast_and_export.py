"""
Unit tests for engine/forecast.py and utils/export.py (Day 7 Milestone).

Verifies:
1. Monotonic pressure depletion under constant positive oil withdrawal with zero injection.
2. Sensitivity to oil withdrawal rate (higher rate -> faster decline) and aquifer
   support (pot/schilthuis/carter_tracy/veh maintain higher pressure than volumetric).
3. Continuous time/pressure superposition across all 5 aquifer models with near-zero
   Material Balance residuals |F - (N * Et + We)| at every converged step.
4. Forecast controls: GOR override/fallback, water cut, water rate, water injection,
   and abandonment floor (p_min_psi) clamping without solver crashes.
5. Multi-sheet Excel report export via export_mbe_report_to_excel() verifying sheets,
   KPI cell contents, matching row counts, number formatting, borders, fill, frozen panes.
"""

import numpy as np
import openpyxl
import pandas as pd
import pytest

from data.loader import load_benchmark_data
from engine import (
    DAYS_PER_MONTH,
    ForecastResult,
    calculate_total_expansion,
    carter_tracy_aquifer_influx,
    fit_mbe_model,
    forecast_pressure,
    generate_pvt_table,
    pot_aquifer_influx,
    radial_aquifer_constant,
    schilthuis_aquifer_influx,
    veh_aquifer_influx,
)
from utils import export_mbe_report_to_excel


# ============================================================================
# SHARED SYNTHETIC FIXTURE HELPERS
# ============================================================================
def _build_synthetic_history(
    aquifer_model: str = "none",
    n_true: float = 60_000_000.0,
    m_true: float = 0.15,
    pi: float = 3600.0,
    pb: float = 3600.0,
) -> tuple[pd.DataFrame, dict, dict]:
    """Generate exact synthetic monthly reservoir history compatible with Standing/Papay PVT."""
    time_days = np.arange(0, 12, dtype=np.float64) * DAYS_PER_MONTH
    pressures = pi - 40.0 * np.arange(12, dtype=np.float64)
    pvt_params = {
        "temp_f": 195.0,
        "api": 34.0,
        "gas_gravity": 0.72,
        "pi": pi,
        "pb": pb,
        "cw": 3.0e-6,
        "cf": 4.0e-6,
        "swi": 0.20,
    }
    pvt = generate_pvt_table(
        pressures=pressures,
        m=m_true,
        **pvt_params,
    )

    aq_props = {"k": 50.0, "phi": 0.20, "mu_w": 0.5, "ct": 7.0e-6, "re": 3000.0}
    if aquifer_model == "none":
        we_true = np.zeros_like(pressures)
        aq_kwargs: dict = {}
    elif aquifer_model == "pot":
        we_true = pot_aquifer_influx(pressures, pi=pi, cw=1.0, cf=0.0, wi_aquifer=15_000.0)
        aq_kwargs = {}
    elif aquifer_model == "schilthuis":
        we_true = schilthuis_aquifer_influx(time_days, pressures, c=15.0, pi=pi)
        aq_kwargs = {}
    elif aquifer_model == "carter_tracy":
        b_val = radial_aquifer_constant(phi=0.20, ct=7.0e-6, re=3000.0, h=60.0)
        we_true = carter_tracy_aquifer_influx(time_days, pressures, b=b_val, pi=pi, **aq_props)
        aq_kwargs = dict(aq_props)
    elif aquifer_model == "veh":
        b_val = radial_aquifer_constant(phi=0.20, ct=7.0e-6, re=3000.0, h=60.0)
        we_true = veh_aquifer_influx(
            time_days, pressures, b=b_val, pi=pi, geometry="radial_infinite", **aq_props
        )
        aq_kwargs = {**aq_props, "geometry": "radial_infinite"}
    else:
        raise ValueError(f"Unsupported test model: {aquifer_model}")

    et = calculate_total_expansion(pvt["Eo"], pvt["Eg"], pvt["Ef,w"], m=m_true)
    f_exact = n_true * et + we_true
    bt = pvt["Bo"] + (pvt["Rs"].iloc[0] - pvt["Rs"]) * pvt["Bg"]
    np_stb = f_exact / bt
    rp = np.where(np_stb > 0.0, pvt["Rs"].iloc[0], 0.0)

    df = pd.DataFrame(
        {
            "time_days": time_days,
            "pressure_psi": pressures,
            "Np_STB": np_stb,
            "Gp_SCF": np_stb * rp,
            "Wp_STB": np.zeros_like(np_stb),
            "Wi_STB": np.zeros_like(np_stb),
            "Rp_SCF_STB": rp,
            "Bo_rb_STB": pvt["Bo"],
            "Rs_SCF_STB": pvt["Rs"],
            "Bg_rb_SCF": pvt["Bg"],
            "Bw_rb_STB": np.full_like(np_stb, 1.02),
        }
    )
    return df, pvt_params, aq_kwargs


# ============================================================================
# 1. FORECAST MONOTONICITY, RATE SENSITIVITY & RESIDUAL CONVERGENCE
# ============================================================================
def test_forecast_monotonic_decline_and_mbe_residuals():
    """
    Verify forecast pressure declines monotonically under constant positive oil
    withdrawal with zero injection, and |F - (N*Et + We)| is near zero at all steps.
    """
    df_hist, pvt_params, _ = _build_synthetic_history(aquifer_model="none")
    mbe_res = fit_mbe_model(
        df_hist, aquifer_model="none", fit_m=True, cw=3.0e-6, cf=4.0e-6, swi=0.20
    )

    n_months = 36
    oil_rate = 5_000.0
    fc = forecast_pressure(
        df=df_hist,
        mbe_result=mbe_res,
        oil_rate_stb_day=oil_rate,
        n_months=n_months,
        **pvt_params,
    )

    assert isinstance(fc, ForecastResult)
    assert len(fc.forecast_df) == n_months
    assert fc.abandonment_reached is False
    assert fc.abandonment_month is None

    df_fc = fc.forecast_df
    assert list(df_fc["month_index"]) == list(range(1, n_months + 1))
    expected_times = df_hist["time_days"].iloc[-1] + np.arange(1, n_months + 1) * DAYS_PER_MONTH
    np.testing.assert_allclose(df_fc["time_days"], expected_times, rtol=1e-12)

    expected_np = df_hist["Np_STB"].iloc[-1] + np.arange(1, n_months + 1) * oil_rate * DAYS_PER_MONTH
    np.testing.assert_allclose(df_fc["Np_STB"], expected_np, rtol=1e-12)
    np.testing.assert_allclose(df_fc["We_rb"], 0.0, atol=1e-12)

    # Pressure must decline strictly monotonically from last historical pressure
    assert df_fc["pressure_psi"].iloc[0] < df_hist["pressure_psi"].iloc[-1]
    assert (np.diff(df_fc["pressure_psi"]) < 0.0).all()

    # Recovery factor matches 100 * Np / N
    np.testing.assert_allclose(
        df_fc["recovery_factor_pct"], 100.0 * df_fc["Np_STB"] / mbe_res.N, rtol=1e-12
    )

    # Material balance residual |F - (N*Et + We)| must be near zero at every step
    residuals = np.abs(df_fc["F_rb"] - (mbe_res.N * df_fc["Et_rb_STB"] + df_fc["We_rb"]))
    assert (residuals < 1.0e-2).all()
    assert fc.max_abs_residual_rb < 1.0e-2


def test_higher_oil_rate_produces_faster_pressure_decline():
    """Verify higher constant oil withdrawal rate produces lower pressure at every step."""
    df_hist, pvt_params, _ = _build_synthetic_history(aquifer_model="none")
    mbe_res = fit_mbe_model(
        df_hist, aquifer_model="none", fit_m=True, cw=3.0e-6, cf=4.0e-6, swi=0.20
    )

    fc_low = forecast_pressure(
        df_hist, mbe_res, oil_rate_stb_day=3_000.0, n_months=24, **pvt_params
    )
    fc_high = forecast_pressure(
        df_hist, mbe_res, oil_rate_stb_day=8_000.0, n_months=24, **pvt_params
    )

    assert (fc_high.pressure_psi < fc_low.pressure_psi).all()
    assert fc_high.final_pressure_psi < fc_low.final_pressure_psi
    assert fc_high.final_recovery_factor_pct > fc_low.final_recovery_factor_pct


# ============================================================================
# 2. ALL FIVE AQUIFER MODES & WATER DRIVE VS VOLUMETRIC SUPPORT
# ============================================================================
@pytest.mark.parametrize(
    "aquifer_model", ["pot", "schilthuis", "carter_tracy", "veh"]
)
def test_water_drive_maintains_higher_pressure_than_volumetric(aquifer_model):
    """
    Verify all analytical aquifer models maintain higher reservoir pressure than a
    volumetric ('none') reservoir at the same constant oil rate, and maintain exact
    continuity of We and near-zero MBE residuals.
    """
    n_true = 60_000_000.0
    m_true = 0.15
    oil_rate = 25_000.0
    n_months = 24

    # Volumetric baseline
    df_vol, pvt_params, _ = _build_synthetic_history("none", n_true=n_true, m_true=m_true)
    res_vol = fit_mbe_model(df_vol, aquifer_model="none", fit_m=True, cw=3.0e-6, cf=4.0e-6, swi=0.20)
    fc_vol = forecast_pressure(
        df_vol, res_vol, oil_rate_stb_day=oil_rate, n_months=n_months, **pvt_params
    )

    # Active aquifer case with identical N, m, and PVT
    df_aq, _, aq_kwargs = _build_synthetic_history(aquifer_model, n_true=n_true, m_true=m_true)
    res_aq = fit_mbe_model(
        df_aq,
        aquifer_model=aquifer_model,
        fit_m=True,
        aquifer_kwargs=aq_kwargs,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )
    fc_aq = forecast_pressure(
        df_aq,
        res_aq,
        oil_rate_stb_day=oil_rate,
        n_months=n_months,
        aquifer_kwargs=aq_kwargs,
        **pvt_params,
    )

    assert (np.diff(fc_aq.pressure_psi) < 0.0).all()
    assert fc_aq.max_abs_residual_rb < 1.0e-2
    residuals = np.abs(
        fc_aq.forecast_df["F_rb"]
        - (res_aq.N * fc_aq.forecast_df["Et_rb_STB"] + fc_aq.forecast_df["We_rb"])
    )
    assert (residuals < 1.0e-2).all()

    # Aquifer pressure support keeps future reservoir pressure strictly higher than volumetric
    assert (fc_aq.pressure_psi > fc_vol.pressure_psi).all()
    assert fc_aq.final_pressure_psi > fc_vol.final_pressure_psi

    # Verify continuous history We matches full-history aquifer solver call
    t_combined = np.concatenate([df_aq["time_days"].to_numpy(), fc_aq.time_days])
    p_combined = np.concatenate([df_aq["pressure_psi"].to_numpy(), fc_aq.pressure_psi])
    n_hist = len(df_aq)
    if aquifer_model == "schilthuis":
        we_full = schilthuis_aquifer_influx(t_combined, p_combined, c=res_aq.aquifer_constant, pi=3600.0)
        np.testing.assert_allclose(fc_aq.We_rb, we_full[n_hist:], rtol=1e-10)
    elif aquifer_model == "carter_tracy":
        we_full = carter_tracy_aquifer_influx(
            t_combined, p_combined, b=res_aq.aquifer_constant, pi=3600.0, **aq_kwargs
        )
        np.testing.assert_allclose(fc_aq.We_rb, we_full[n_hist:], rtol=1e-10)
    elif aquifer_model == "veh":
        we_full = veh_aquifer_influx(
            t_combined, p_combined, b=res_aq.aquifer_constant, pi=3600.0, **aq_kwargs
        )
        np.testing.assert_allclose(fc_aq.We_rb, we_full[n_hist:], rtol=1e-9)


def test_veh_with_precomputed_td_and_radial_finite():
    """Verify VEH forecasting works when precomputed historical 't_d' is passed."""
    df_wd = load_benchmark_data("water_drive")
    t_days = df_wd["time_days"].to_numpy(dtype=np.float64)
    veh_kw = {"t_d": 0.001 * t_days, "geometry": "radial_finite", "rD": 1.5}

    res_veh = fit_mbe_model(
        df_wd,
        aquifer_model="veh",
        aquifer_kwargs=veh_kw,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )
    fc_veh = forecast_pressure(
        df_wd,
        res_veh,
        temp_f=195.0,
        api=34.0,
        gas_gravity=0.72,
        pi=3500.0,
        rsi=500.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        oil_rate_stb_day=6_000.0,
        n_months=24,
        aquifer_kwargs=veh_kw,
    )

    assert len(fc_veh) == 24
    assert fc_veh.max_abs_residual_rb < 1.0e-2
    assert (fc_veh.We_rb > res_veh.We[-1]).all()


# ============================================================================
# 3. FORECAST CONTROLS, ABANDONMENT EDGE CASE & VALIDATION
# ============================================================================
def test_forecast_controls_water_injection_water_cut_gor_and_abandonment():
    """
    Verify water cut, water injection, GOR controls, and clean abandonment clamping
    when reservoir pressure reaches p_min_psi.
    """
    df_hist, pvt_params, _ = _build_synthetic_history(aquifer_model="none", n_true=40_000_000.0)
    mbe_res = fit_mbe_model(
        df_hist, aquifer_model="none", fit_m=True, cw=3.0e-6, cf=4.0e-6, swi=0.20
    )

    # 1. Water injection slows pressure decline relative to zero injection
    fc_base = forecast_pressure(
        df_hist, mbe_res, oil_rate_stb_day=6_000.0, n_months=18, **pvt_params
    )
    fc_inj = forecast_pressure(
        df_hist,
        mbe_res,
        oil_rate_stb_day=6_000.0,
        water_injection_rate_stb_day=5_000.0,
        n_months=18,
        **pvt_params,
    )
    assert (fc_inj.pressure_psi > fc_base.pressure_psi).all()
    assert fc_inj.forecast_df["Wi_STB"].iloc[-1] == pytest.approx(5_000.0 * 18 * DAYS_PER_MONTH)

    # 2. Positive water cut increases F and accelerates pressure decline
    fc_wc = forecast_pressure(
        df_hist,
        mbe_res,
        oil_rate_stb_day=6_000.0,
        water_cut=0.50,
        n_months=18,
        **pvt_params,
    )
    assert (fc_wc.pressure_psi < fc_base.pressure_psi).all()
    assert fc_wc.water_rate_stb_day == pytest.approx(6_000.0)

    # Explicit water_rate_stb_day matches equivalent water_cut=0.50
    fc_wrate = forecast_pressure(
        df_hist,
        mbe_res,
        oil_rate_stb_day=6_000.0,
        water_rate_stb_day=6_000.0,
        n_months=18,
        **pvt_params,
    )
    np.testing.assert_allclose(fc_wrate.pressure_psi, fc_wc.pressure_psi, rtol=1e-12)

    # 3. Higher producing GOR increases gas withdrawal and accelerates depletion
    fc_high_gor = forecast_pressure(
        df_hist,
        mbe_res,
        oil_rate_stb_day=6_000.0,
        forecast_gor_scf_stb=1_800.0,
        n_months=18,
        **pvt_params,
    )
    assert (fc_high_gor.pressure_psi < fc_base.pressure_psi).all()

    # 4. Very aggressive withdrawal triggers abandonment floor p_min_psi cleanly
    p_floor = 800.0
    fc_abnd = forecast_pressure(
        df_hist,
        mbe_res,
        oil_rate_stb_day=30_000.0,
        n_months=48,
        p_min_psi=p_floor,
        **pvt_params,
    )
    assert fc_abnd.abandonment_reached is True
    assert fc_abnd.abandonment_month is not None
    assert 1 <= fc_abnd.abandonment_month < 48
    assert fc_abnd.final_pressure_psi == pytest.approx(p_floor)
    assert (fc_abnd.pressure_psi >= p_floor).all()
    assert bool(fc_abnd.forecast_df["abandonment_reached"].iloc[-1]) is True

    # Non-clamped steps before abandonment still have near-zero MBE residuals
    assert fc_abnd.max_abs_residual_rb < 1.0e-2

    # 5. Fallback to current Rs(P) when historical DataFrame has no Rp/Gp columns
    df_no_gor = df_hist.drop(columns=["Gp_SCF", "Rp_SCF_STB"]).assign(
        F=mbe_res.F_observed
    )
    fc_rs_fallback = forecast_pressure(
        df_no_gor,
        mbe_res,
        oil_rate_stb_day=6_000.0,
        n_months=12,
        **pvt_params,
    )
    assert len(fc_rs_fallback) == 12
    assert (np.diff(fc_rs_fallback.pressure_psi) < 0.0).all()
    assert fc_rs_fallback.max_abs_residual_rb < 1.0e-2
    assert "pressure_psi" in fc_rs_fallback
    assert fc_rs_fallback["N"] == mbe_res.N


def test_forecast_validation_errors():
    """Verify invalid forecast arguments raise explicit ValueError/TypeError."""
    df_hist, pvt_params, _ = _build_synthetic_history(aquifer_model="none")
    mbe_res = fit_mbe_model(df_hist, aquifer_model="none", cw=3.0e-6, cf=4.0e-6, swi=0.20)

    with pytest.raises(ValueError):
        forecast_pressure(df_hist, mbe_res, oil_rate_stb_day=-100.0, n_months=12, **pvt_params)
    with pytest.raises(ValueError):
        forecast_pressure(df_hist, mbe_res, oil_rate_stb_day=1000.0, n_months=0, **pvt_params)
    with pytest.raises(ValueError):
        forecast_pressure(df_hist, mbe_res, oil_rate_stb_day=1000.0, water_cut=1.0, **pvt_params)
    with pytest.raises(ValueError):
        forecast_pressure(
            df_hist,
            mbe_res,
            oil_rate_stb_day=1000.0,
            water_cut=0.2,
            water_rate_stb_day=500.0,
            **pvt_params,
        )
    with pytest.raises(ValueError):
        forecast_pressure(df_hist, mbe_res, oil_rate_stb_day=1000.0, p_min_psi=0.0, **pvt_params)
    with pytest.raises(TypeError):
        forecast_pressure(df_hist, "not_an_mbe_result", oil_rate_stb_day=1000.0, **pvt_params)  # type: ignore[arg-type]


# ============================================================================
# 4. EXCEL REPORT GENERATION TESTS (utils/export.py)
# ============================================================================
def test_export_mbe_report_to_excel_with_forecast(tmp_path):
    """
    Verify export_mbe_report_to_excel creates a valid styled 4-sheet .xlsx workbook
    with non-empty KPI cells and matching row counts across all sheets.
    """
    df_vol = load_benchmark_data("volumetric_oil")
    mbe_res = fit_mbe_model(
        df_vol, aquifer_model="none", fit_m=False, cw=3.0e-6, cf=4.0e-6, swi=0.20
    )
    fc_res = forecast_pressure(
        df=df_vol,
        mbe_result=mbe_res,
        temp_f=200.0,
        api=35.0,
        gas_gravity=0.75,
        pi=4000.0,
        rsi=600.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        oil_rate_stb_day=3_000.0,
        n_months=24,
    )

    out_file = tmp_path / "reports" / "mbe_diagnostic_report.xlsx"
    returned_path = export_mbe_report_to_excel(
        output_path=out_file,
        mbe_result=mbe_res,
        production_df=df_vol,
        forecast_df=fc_res,
        metadata={"dataset_name": "Volumetric Oil Benchmark", "Reservoir Temp (°F)": 200.0},
    )

    assert returned_path == out_file
    assert out_file.is_file()
    assert out_file.stat().st_size > 0

    wb = openpyxl.load_workbook(out_file, data_only=True)
    assert wb.sheetnames == [
        "Summary KPIs",
        "MBE & Diagnostics",
        "Drive Indices",
        "Pressure Forecast",
    ]

    # Sheet 1: Summary KPIs checks
    ws_kpi = wb["Summary KPIs"]
    assert ws_kpi.freeze_panes == "A2"
    kpi_map = {ws_kpi.cell(row=r, column=1).value: ws_kpi.cell(row=r, column=2).value for r in range(2, ws_kpi.max_row + 1)}
    assert kpi_map["Dataset Name"] == "Volumetric Oil Benchmark"
    assert kpi_map["Aquifer Model"] == "none"
    assert kpi_map["Fitted OOIP (N) [STB]"] == pytest.approx(mbe_res.N, rel=1e-12)
    assert kpi_map["Fitted OOIP (N) [MMSTB]"] == pytest.approx(mbe_res.N_mmstb, rel=1e-12)
    assert kpi_map["Gas Cap Ratio (m)"] == pytest.approx(mbe_res.m, abs=1e-12)
    assert kpi_map["Aquifer Constant"] == pytest.approx(mbe_res.aquifer_constant, abs=1e-12)
    assert kpi_map["R² (Coefficient of Determination)"] == pytest.approx(mbe_res.R2, rel=1e-12)
    assert kpi_map["RMSE"] == pytest.approx(mbe_res.RMSE, rel=1e-12)
    assert kpi_map["Final Recovery Factor (%)"] == pytest.approx(fc_res.final_recovery_factor_pct, rel=1e-12)
    assert kpi_map["Abandonment / Final Forecast Pressure"] == pytest.approx(fc_res.final_pressure_psi, rel=1e-12)

    # Every cell in Summary KPIs value column must be populated (non-None)
    for r in range(1, ws_kpi.max_row + 1):
        assert ws_kpi.cell(row=r, column=1).value is not None
        assert ws_kpi.cell(row=r, column=2).value is not None

    # Verify styling: bold header with fill, thin border, frozen header, number formats
    hdr_cell = ws_kpi.cell(row=1, column=1)
    assert hdr_cell.font.bold is True
    assert hdr_cell.fill.fill_type == "solid"
    assert hdr_cell.border.top.style == "thin"
    assert ws_kpi.column_dimensions["A"].width >= 14

    ooip_stb_cell = ws_kpi.cell(row=4, column=2)
    ooip_mm_cell = ws_kpi.cell(row=5, column=2)
    r2_cell = ws_kpi.cell(row=8, column=2)
    assert ooip_stb_cell.number_format == "#,##0"
    assert ooip_mm_cell.number_format == "0.00"
    assert r2_cell.number_format == "0.0000"

    # Sheet 2: MBE & Diagnostics row count + headers
    ws_diag = wb["MBE & Diagnostics"]
    assert ws_diag.freeze_panes == "A2"
    assert ws_diag.max_row == len(df_vol) + 1
    diag_headers = [ws_diag.cell(row=1, column=c).value for c in range(1, ws_diag.max_column + 1)]
    for expected_sub in ("Pressure (psi)", "Np (STB)", "F (rb)", "Eo (rb/STB)", "Et (rb/STB)", "We (rb)"):
        assert expected_sub in diag_headers

    # Sheet 3: Drive Indices row count + sum check == 1.0 on active rows
    ws_di = wb["Drive Indices"]
    assert ws_di.freeze_panes == "A2"
    assert ws_di.max_row == len(df_vol) + 1
    di_headers = [ws_di.cell(row=1, column=c).value for c in range(1, ws_di.max_column + 1)]
    sum_col_idx = di_headers.index("Sum Check") + 1
    # Row 2 corresponds to initial P=Pi zero-withdrawal row (masked to None)
    assert ws_di.cell(row=2, column=sum_col_idx).value is None
    for r in range(3, ws_di.max_row + 1):
        assert ws_di.cell(row=r, column=sum_col_idx).value == pytest.approx(1.0, rel=1e-9)

    # Sheet 4: Pressure Forecast row count + values
    ws_fc = wb["Pressure Forecast"]
    assert ws_fc.freeze_panes == "A2"
    assert ws_fc.max_row == len(fc_res.forecast_df) + 1
    fc_headers = [ws_fc.cell(row=1, column=c).value for c in range(1, ws_fc.max_column + 1)]
    for expected_col in ("Month", "Time (days)", "Pressure (psi)", "Np (STB)", "We (rb)", "Recovery Factor (%)"):
        assert expected_col in fc_headers


def test_export_mbe_report_to_excel_without_forecast(tmp_path):
    """Verify export_mbe_report_to_excel produces 3 sheets cleanly when forecast_df is None."""
    df_wd = load_benchmark_data("water_drive")
    mbe_res = fit_mbe_model(df_wd, aquifer_model="schilthuis", cw=3.0e-6, cf=4.0e-6, swi=0.20)

    out_file = tmp_path / "water_drive_no_forecast.xlsx"
    export_mbe_report_to_excel(
        output_path=out_file,
        mbe_result=mbe_res,
        production_df=df_wd,
        forecast_df=None,
    )

    wb = openpyxl.load_workbook(out_file, data_only=True)
    assert wb.sheetnames == ["Summary KPIs", "MBE & Diagnostics", "Drive Indices"]
    assert wb["MBE & Diagnostics"].max_row == len(df_wd) + 1
    assert wb["Drive Indices"].max_row == len(df_wd) + 1
