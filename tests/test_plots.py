"""
Unit tests for utils/plots.py (Day 8 Milestone).

Explicitly forces Matplotlib's headless ``Agg`` backend before importing pyplot
and verifies all six diagnostic plotting functions:
1. Return valid ``matplotlib.figure.Figure`` objects with non-empty axes and artists.
2. Produce accurate diagnostic curves/annotations on real benchmarks and MBE/forecast outputs.
3. Handle edge cases gracefully (``m = 0``, volumetric ``We = 0``, NaN initial rows,
   ``pb_psi=None`` / ``p_min_psi=None``, single/zero active rows).
4. Support optional ``ax`` injection, ``save_path`` / ``save_figure`` at 300 DPI,
   and clean ``plt.close(fig)`` lifecycle with zero leaked open figures.
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from data.loader import load_benchmark_data
from engine import (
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
from utils import (
    plot_aquifer_comparison,
    plot_campbell,
    plot_drive_indices,
    plot_havlena_odeh_gas_cap,
    plot_havlena_odeh_water_drive,
    plot_pressure_forecast,
    save_figure,
)


@pytest.fixture(autouse=True)
def _clean_matplotlib_figures():
    """Ensure every test starts and ends with zero leaked open Matplotlib figures."""
    plt.close("all")
    yield
    plt.close("all")


def _assert_valid_figure(fig: Figure) -> plt.Axes:
    """Assert basic structural validity and non-empty plotted artists on ``fig``."""
    assert isinstance(fig, Figure)
    assert len(fig.axes) >= 1
    ax = fig.axes[0]
    n_artists = len(ax.lines) + len(ax.collections) + len(ax.patches)
    assert n_artists > 0
    assert ax.get_title().strip() != ""
    assert ax.get_xlabel().strip() != ""
    assert ax.get_ylabel().strip() != ""
    return ax


def _assert_valid_png(path) -> None:
    """Assert file exists, is non-empty, and starts with PNG signature."""
    assert path.is_file()
    data = path.read_bytes()
    assert len(data) > 512
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_matplotlib_backend_is_agg():
    """Verify headless Agg backend is active for fast, non-interactive test runs."""
    assert matplotlib.get_backend().lower() == "agg"


# ============================================================================
# 1. BENCHMARK INTEGRATION TESTS ACROSS ALL 6 PLOTS
# ============================================================================
def test_havlena_odeh_gas_cap_volumetric_and_gas_cap_trends():
    """
    Verify Graph 1 (F/Eo vs. Eg/Eo) on volumetric_oil (m=0) and synthetic gas-cap (m>0),
    filtering NaN/inf rows and displaying N (MMSTB) and m in annotation box.
    """
    # Volumetric benchmark: m = 0, initial row has NaN in X1/Y1
    df_vol = load_benchmark_data("volumetric_oil")
    res_vol = fit_mbe_model(
        df_vol, aquifer_model="none", fit_m=False, cw=3.0e-6, cf=4.0e-6, swi=0.20
    )

    fig_vol = plot_havlena_odeh_gas_cap(res_vol)
    ax_vol = _assert_valid_figure(fig_vol)
    assert len(ax_vol.collections) == 1  # scatter points
    assert len(ax_vol.lines) == 1        # horizontal fitted trend line for m=0
    trend_y = ax_vol.lines[0].get_ydata()
    np.testing.assert_allclose(trend_y, res_vol.N_mmstb, rtol=1e-12)
    ann_texts = "\n".join(t.get_text() for t in ax_vol.texts)
    assert f"{res_vol.N_mmstb:,.2f}" in ann_texts
    assert "0.0000" in ann_texts
    plt.close(fig_vol)

    # Synthetic gas-cap drive (m = 0.35): positive slope (m * N)
    pressures = np.array([3600.0, 3200.0, 2800.0, 2400.0, 2000.0])
    pvt = generate_pvt_table(
        pressures=pressures,
        temp_f=195.0,
        api=34.0,
        gas_gravity=0.72,
        pi=3600.0,
        pb=3600.0,
        m=0.35,
    )
    n_true = 80_000_000.0
    m_true = 0.35
    et = calculate_total_expansion(pvt["Eo"], pvt["Eg"], pvt["Ef,w"], m=m_true)
    df_gc = pd.DataFrame(
        {
            "pressure_psi": pressures,
            "Np_STB": np.array([0.0, 1.5e6, 3.8e6, 6.9e6, 10.4e6]),
            "F": n_true * et,
            "Bo_rb_STB": pvt["Bo"],
            "Rs_SCF_STB": pvt["Rs"],
            "Bg_rb_SCF": pvt["Bg"],
            "Eo": pvt["Eo"],
            "Eg": pvt["Eg"],
            "Ef,w": pvt["Ef,w"],
        }
    )
    res_gc = fit_mbe_model(df_gc, aquifer_model="none", fit_m=True)
    # Inject an inf row into diagnostic_table copy to ensure inf filtering works cleanly
    diag_with_inf = res_gc.diagnostic_table.copy()
    diag_with_inf.loc[0, "X1"] = np.inf
    res_gc_inf = replace(res_gc, diagnostic_table=diag_with_inf)

    fig_gc = plot_havlena_odeh_gas_cap(res_gc_inf, title="Custom Gas-Cap Title")
    ax_gc = _assert_valid_figure(fig_gc)
    assert ax_gc.get_title() == "Custom Gas-Cap Title"
    x_line = ax_gc.lines[0].get_xdata()
    y_line = ax_gc.lines[0].get_ydata()
    expected_y = res_gc.N_mmstb + (res_gc.m * res_gc.N_mmstb) * x_line
    np.testing.assert_allclose(y_line, expected_y, rtol=1e-12)
    plt.close(fig_gc)
    assert plt.get_fignums() == []


def test_havlena_odeh_water_drive_and_zero_we_edge_case():
    """
    Verify Graph 2 (F/Et vs. We/Et) on water_drive (VEH) and volumetric edge case (We=0),
    checking unit-slope line Y = N + X and annotation box (N, aquifer model, R²).
    """
    df_wd = load_benchmark_data("water_drive")
    t_days = df_wd["time_days"].to_numpy(dtype=np.float64)
    res_veh = fit_mbe_model(
        df_wd,
        aquifer_model="veh",
        aquifer_kwargs={"t_d": 0.001 * t_days, "geometry": "radial_finite", "rD": 1.5},
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )

    fig_wd = plot_havlena_odeh_water_drive(res_veh)
    ax_wd = _assert_valid_figure(fig_wd)
    assert len(ax_wd.collections) == 1
    assert len(ax_wd.lines) == 1
    x_line = ax_wd.lines[0].get_xdata()
    y_line = ax_wd.lines[0].get_ydata()
    np.testing.assert_allclose(y_line, res_veh.N_mmstb + x_line, rtol=1e-12)
    ann_texts = "\n".join(t.get_text() for t in ax_wd.texts)
    assert f"{res_veh.N_mmstb:,.2f}" in ann_texts
    assert "Van Everdingen-Hurst" in ann_texts
    assert f"{res_veh.R2:.4f}" in ann_texts
    plt.close(fig_wd)

    # Edge case: volumetric reservoir with We = 0 everywhere (X2 == 0)
    df_vol = load_benchmark_data("volumetric_oil")
    res_vol = fit_mbe_model(df_vol, aquifer_model="none", cw=3.0e-6, cf=4.0e-6, swi=0.20)
    fig_vol = plot_havlena_odeh_water_drive(res_vol)
    ax_vol = _assert_valid_figure(fig_vol)
    scatter_offsets = ax_vol.collections[0].get_offsets()
    np.testing.assert_allclose(scatter_offsets[:, 0], 0.0, atol=1e-12)
    plt.close(fig_vol)
    assert plt.get_fignums() == []


def test_campbell_diagnostic_volumetric_and_water_drive():
    """
    Verify Graph 3 (F/Et vs. Np in MMSTB) on volumetric_oil and water_drive benchmarks,
    including horizontal dashed reference line at fitted N (MMSTB).
    """
    df_vol = load_benchmark_data("volumetric_oil")
    res_vol = fit_mbe_model(df_vol, aquifer_model="none", cw=3.0e-6, cf=4.0e-6, swi=0.20)
    fig_vol = plot_campbell(res_vol)
    ax_vol = _assert_valid_figure(fig_vol)
    assert len(ax_vol.lines) == 2
    ref_y = ax_vol.lines[1].get_ydata()
    np.testing.assert_allclose(ref_y, res_vol.N_mmstb, rtol=1e-12)
    assert ax_vol.lines[1].get_linestyle() == "--"
    plt.close(fig_vol)

    df_wd = load_benchmark_data("water_drive")
    t_days = df_wd["time_days"].to_numpy(dtype=np.float64)
    res_wd = fit_mbe_model(
        df_wd,
        aquifer_model="veh",
        aquifer_kwargs={"t_d": 0.001 * t_days, "geometry": "radial_finite", "rD": 1.5},
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )
    fig_wd = plot_campbell(res_wd)
    ax_wd = _assert_valid_figure(fig_wd)
    obs_y = ax_wd.lines[0].get_ydata()
    assert np.all(obs_y > res_wd.N_mmstb)
    plt.close(fig_wd)
    assert plt.get_fignums() == []


def test_drive_indices_stacked_area_and_zero_withdrawal_edge_cases():
    """
    Verify Graph 4 (DDI, SDI, WDI, CDI stacked area) over time_days and Np_MMSTB,
    safely dropping F == 0 / NaN initial rows and handling single/zero active rows.
    """
    df_wd = load_benchmark_data("water_drive")
    t_days = df_wd["time_days"].to_numpy(dtype=np.float64)
    # Include multiple leading zero-withdrawal rows
    df_multi_zero = pd.concat([df_wd.iloc[[0]], df_wd], ignore_index=True)
    t_multi = df_multi_zero["time_days"].to_numpy(dtype=np.float64)
    res_veh = fit_mbe_model(
        df_multi_zero,
        aquifer_model="veh",
        aquifer_kwargs={"t_d": 0.001 * t_multi, "geometry": "radial_finite", "rD": 1.5},
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )

    # Default x_col="time_days"
    fig_t = plot_drive_indices(res_veh)
    ax_t = _assert_valid_figure(fig_t)
    assert ax_t.get_ylim() == pytest.approx((0.0, 1.0))
    assert len(ax_t.collections) == 4  # DDI, SDI, WDI, CDI stacked polygons
    legend_labels = [txt.get_text() for txt in ax_t.get_legend().get_texts()]
    assert len(legend_labels) == 4
    plt.close(fig_t)

    # Alternate x_col="Np_MMSTB"
    fig_np = plot_drive_indices(res_veh, x_col="Np_MMSTB")
    ax_np = _assert_valid_figure(fig_np)
    assert "MMSTB" in ax_np.get_xlabel()
    assert len(ax_np.collections) == 4
    plt.close(fig_np)

    # Edge case: single active row (stackplot fallback to stacked bars)
    res_single = replace(
        res_veh,
        diagnostic_table=res_veh.diagnostic_table.iloc[[0, 2]].reset_index(drop=True),
        drive_indices=res_veh.drive_indices.iloc[[0, 2]].reset_index(drop=True),
        F_observed=res_veh.F_observed[[0, 2]],
    )
    fig_single = plot_drive_indices(res_single)
    _assert_valid_figure(fig_single)
    plt.close(fig_single)

    # Edge case: zero active rows (all F == 0 in custom result)
    res_empty = replace(
        res_veh,
        diagnostic_table=res_veh.diagnostic_table.iloc[[0]].reset_index(drop=True),
        drive_indices=res_veh.drive_indices.iloc[[0]].reset_index(drop=True),
        F_observed=res_veh.F_observed[[0]],
    )
    fig_empty = plot_drive_indices(res_empty)
    assert isinstance(fig_empty, Figure)
    assert len(fig_empty.axes[0].texts) >= 1
    plt.close(fig_empty)
    assert plt.get_fignums() == []


def test_aquifer_comparison_all_four_models():
    """
    Verify Graph 5 comparing Pot, Schilthuis, Carter-Tracy, and Van Everdingen-Hurst
    cumulative water influx We (MMrb) vs. time (days and months).
    """
    df_wd = load_benchmark_data("water_drive")
    t_days = df_wd["time_days"].to_numpy(dtype=np.float64)
    p_psi = df_wd["pressure_psi"].to_numpy(dtype=np.float64)
    pi = float(p_psi[0])
    aq_props = {"k": 40.0, "phi": 0.20, "mu_w": 0.5, "ct": 7.0e-6, "re": 3000.0}
    b_val = radial_aquifer_constant(phi=0.20, ct=7.0e-6, re=3000.0, h=60.0)

    influx_by_model = {
        "Pot": pot_aquifer_influx(p_psi, pi=pi, cw=1.0, cf=0.0, wi_aquifer=12_000.0),
        "Schilthuis": schilthuis_aquifer_influx(t_days, p_psi, c=15.0, pi=pi),
        "Carter-Tracy": carter_tracy_aquifer_influx(t_days, p_psi, b=b_val, pi=pi, **aq_props),
        "Van Everdingen-Hurst": veh_aquifer_influx(
            t_days, p_psi, b=b_val, pi=pi, geometry="radial_infinite", **aq_props
        ),
    }

    fig_days = plot_aquifer_comparison(t_days, influx_by_model)
    ax_days = _assert_valid_figure(fig_days)
    assert len(ax_days.lines) == 4
    linestyles = {line.get_linestyle() for line in ax_days.lines}
    markers = {line.get_marker() for line in ax_days.lines}
    assert len(linestyles) == 4
    assert len(markers) == 4
    # Verify MMrb scaling matches We / 1e6
    np.testing.assert_allclose(
        ax_days.lines[1].get_ydata(), influx_by_model["Schilthuis"] / 1.0e6, rtol=1e-12
    )
    plt.close(fig_days)

    # Also verify months mode
    fig_months = plot_aquifer_comparison(t_days, influx_by_model, time_unit="months")
    ax_months = _assert_valid_figure(fig_months)
    assert "months" in ax_months.get_xlabel().lower()
    plt.close(fig_months)
    assert plt.get_fignums() == []


def test_pressure_forecast_with_and_without_reference_lines():
    """
    Verify Graph 6 on volumetric_oil and water_drive benchmarks with forecast_pressure:
    - Seamless join between historical and forecasted pressure curves
    - Vertical divider at forecast start
    - Optional Pb and P_min lines (and clean handling when both are None)
    """
    df_vol = load_benchmark_data("volumetric_oil")
    res_vol = fit_mbe_model(
        df_vol, aquifer_model="none", fit_m=False, cw=3.0e-6, cf=4.0e-6, swi=0.20
    )
    fc_vol = forecast_pressure(
        df=df_vol,
        mbe_result=res_vol,
        temp_f=200.0,
        api=35.0,
        gas_gravity=0.75,
        pi=4000.0,
        rsi=600.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        oil_rate_stb_day=3_500.0,
        n_months=24,
        p_min_psi=600.0,
    )

    # With Pb and P_min reference lines
    fig_ref = plot_pressure_forecast(
        df_vol, fc_vol, pb_psi=2600.0, p_min_psi=fc_vol.p_min_psi
    )
    ax_ref = _assert_valid_figure(fig_ref)
    # Historical + Forecast + Forecast Start axvline + Pb axhline + P_min axhline = 5 lines
    assert len(ax_ref.lines) == 5
    hist_line, fc_line = ax_ref.lines[0], ax_ref.lines[1]
    assert fc_line.get_xdata()[0] == pytest.approx(hist_line.get_xdata()[-1])
    assert fc_line.get_ydata()[0] == pytest.approx(hist_line.get_ydata()[-1])
    assert fc_line.get_linestyle() == "--"
    plt.close(fig_ref)

    # Edge case: empty optional reference lines (pb_psi=None, p_min_psi=None)
    # Also pass raw DataFrame for forecast_result and test water_drive
    df_wd = load_benchmark_data("water_drive")
    res_wd = fit_mbe_model(df_wd, aquifer_model="schilthuis", cw=3.0e-6, cf=4.0e-6, swi=0.20)
    fc_wd = forecast_pressure(
        df=df_wd,
        mbe_result=res_wd,
        temp_f=195.0,
        api=34.0,
        gas_gravity=0.72,
        pi=3500.0,
        rsi=500.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        oil_rate_stb_day=6_000.0,
        n_months=18,
    )
    fig_no_ref = plot_pressure_forecast(
        df_wd, fc_wd.forecast_df, pb_psi=None, p_min_psi=None, time_unit="months"
    )
    ax_no_ref = _assert_valid_figure(fig_no_ref)
    assert len(ax_no_ref.lines) == 3  # Historical + Forecast + Forecast Start axvline only
    assert "months" in ax_no_ref.get_xlabel().lower()
    plt.close(fig_no_ref)
    assert plt.get_fignums() == []


# ============================================================================
# 2. AXES INJECTION, PNG EXPORT & VALIDATION TESTS
# ============================================================================
def test_ax_injection_and_save_figure_png_export(tmp_path):
    """
    Verify all 6 plotting functions support custom ``ax`` subplots, ``save_path``
    writes valid 300 DPI PNG files into ``tmp_path`` (creating parent dirs), and
    figures close cleanly with zero leaks.
    """
    df_wd = load_benchmark_data("water_drive")
    t_days = df_wd["time_days"].to_numpy(dtype=np.float64)
    p_psi = df_wd["pressure_psi"].to_numpy(dtype=np.float64)
    res_sch = fit_mbe_model(df_wd, aquifer_model="schilthuis", cw=3.0e-6, cf=4.0e-6, swi=0.20)
    fc_sch = forecast_pressure(
        df=df_wd,
        mbe_result=res_sch,
        temp_f=195.0,
        api=34.0,
        gas_gravity=0.72,
        pi=3500.0,
        rsi=500.0,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
        oil_rate_stb_day=6_000.0,
        n_months=12,
    )
    influx_map = {
        "Pot": pot_aquifer_influx(p_psi, pi=3500.0, cw=1.0, cf=0.0, wi_aquifer=10_000.0),
        "Schilthuis": res_sch.We,
    }

    # Test ax= injection on a 2x3 multi-panel figure
    fig_grid, axes = plt.subplots(2, 3, figsize=(16, 9))
    assert plot_havlena_odeh_gas_cap(res_sch, ax=axes[0, 0]) is fig_grid
    assert plot_havlena_odeh_water_drive(res_sch, ax=axes[0, 1]) is fig_grid
    assert plot_campbell(res_sch, ax=axes[0, 2]) is fig_grid
    assert plot_drive_indices(res_sch, ax=axes[1, 0]) is fig_grid
    assert plot_aquifer_comparison(t_days, influx_map, ax=axes[1, 1]) is fig_grid
    assert plot_pressure_forecast(df_wd, fc_sch, ax=axes[1, 2]) is fig_grid

    grid_out = tmp_path / "nested" / "sub" / "diagnostic_panel.png"
    saved = save_figure(fig_grid, grid_out, dpi=300)
    assert saved == grid_out
    _assert_valid_png(grid_out)
    plt.close(fig_grid)
    assert plt.get_fignums() == []

    # Test save_path parameter directly on every single plotting function
    calls = [
        ("ho1.png", lambda p: plot_havlena_odeh_gas_cap(res_sch, save_path=p)),
        ("ho2.png", lambda p: plot_havlena_odeh_water_drive(res_sch, save_path=p)),
        ("campbell.png", lambda p: plot_campbell(res_sch, save_path=p)),
        ("drives.png", lambda p: plot_drive_indices(res_sch, save_path=p)),
        ("aquifers.png", lambda p: plot_aquifer_comparison(t_days, influx_map, save_path=p)),
        ("forecast.png", lambda p: plot_pressure_forecast(df_wd, fc_sch, pb_psi=2500.0, p_min_psi=500.0, save_path=p)),
    ]
    for fname, fn in calls:
        out_png = tmp_path / "individual" / fname
        fig = fn(out_png)
        _assert_valid_figure(fig)
        _assert_valid_png(out_png)
        plt.close(fig)

    assert plt.get_fignums() == []


def test_plot_validation_errors(tmp_path):
    """Verify clear TypeError/ValueError messages on invalid plotting or export arguments."""
    df_vol = load_benchmark_data("volumetric_oil")
    res_vol = fit_mbe_model(df_vol, aquifer_model="none")

    with pytest.raises(TypeError):
        plot_havlena_odeh_gas_cap("invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        plot_havlena_odeh_water_drive(res_vol, ax="not_axes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        plot_drive_indices(res_vol, x_col="unknown_column")
    with pytest.raises(ValueError):
        plot_aquifer_comparison([], {"Pot": []})
    with pytest.raises(ValueError):
        plot_aquifer_comparison([0.0, 30.0], {})
    with pytest.raises(ValueError):
        plot_aquifer_comparison([0.0, 30.0], {"Pot": [0.0]})
    with pytest.raises(ValueError):
        plot_pressure_forecast(pd.DataFrame(), pd.DataFrame())
    with pytest.raises(TypeError):
        save_figure("not_a_figure", tmp_path / "bad.png")  # type: ignore[arg-type]

    fig = plot_campbell(res_vol)
    with pytest.raises(ValueError):
        save_figure(fig, tmp_path / "bad_dpi.png", dpi=0)
    plt.close(fig)
    with pytest.raises(ValueError):
        plot_havlena_odeh_gas_cap(res_vol, save_path="   ")
    assert plt.get_fignums() == []
