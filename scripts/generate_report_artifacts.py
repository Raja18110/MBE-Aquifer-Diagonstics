"""
Reproducible CLI pipeline to generate MBE diagnostics, figures, Excel report,
and JSON KPI summary into ``reports/artifacts/`` (or a custom ``--output-dir``).

Runs:
1. ``volumetric_oil`` benchmark (``aquifer_model="none"``)
2. ``water_drive`` benchmark across ``schilthuis``, ``carter_tracy``, and ``veh``
3. ``Equinor Volve Field`` across all 5 modes (``none``, ``pot``, ``schilthuis``,
   ``carter_tracy``, ``veh``) using Black-Oil PVT correlations aligned with ``app.py``
4. 36-month constant-rate pressure forecast on the best-fitting Volve unsteady-state model
5. Exports all six 300 DPI PNG diagnostic figures, ``volve_mbe_report.xlsx``,
   and ``metrics_summary.json``.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from data.loader import load_benchmark_data, load_volve_production
from engine.forecast import DAYS_PER_MONTH, ForecastResult, forecast_pressure
from engine.mbe import MBEResult, fit_mbe_model
from engine.pvt import (
    gas_fvf,
    generate_pvt_table,
    standing_bubble_point_pressure,
    standing_oil_fvf,
)
from utils.export import export_mbe_report_to_excel
from utils.plots import (
    plot_aquifer_comparison,
    plot_campbell,
    plot_drive_indices,
    plot_havlena_odeh_gas_cap,
    plot_havlena_odeh_water_drive,
    plot_pressure_forecast,
)

DEFAULT_OUTPUT_DIR: Path = _PROJECT_ROOT / "reports" / "artifacts"

_AQUIFER_MODES_ALL: tuple[str, ...] = (
    "none",
    "pot",
    "schilthuis",
    "carter_tracy",
    "veh",
)

_DISPLAY_LABELS: dict[str, str] = {
    "none": "None (Volumetric)",
    "pot": "Pot",
    "schilthuis": "Schilthuis",
    "carter_tracy": "Carter-Tracy",
    "veh": "Van Everdingen-Hurst",
}


def _summarize_mbe_fit(result: MBEResult) -> dict[str, Any]:
    """Extract JSON-serializable fit KPIs from an ``MBEResult`` instance."""
    di_active = result.drive_indices.dropna(subset=["DDI", "SDI", "WDI", "CDI"])
    if di_active.empty:
        terminal_drives = {"DDI": 0.0, "SDI": 0.0, "WDI": 0.0, "CDI": 0.0}
    else:
        last_di = di_active.iloc[-1]
        terminal_drives = {
            "DDI": float(last_di["DDI"]),
            "SDI": float(last_di["SDI"]),
            "WDI": float(last_di["WDI"]),
            "CDI": float(last_di["CDI"]),
        }

    return {
        "aquifer_model": str(result.aquifer_model),
        "display_name": _DISPLAY_LABELS.get(result.aquifer_model, result.aquifer_model),
        "ooip_stb": float(result.N),
        "ooip_mmstb": float(result.N_mmstb),
        "m": float(result.m),
        "aquifer_constant": float(result.aquifer_constant),
        "aquifer_constant_name": str(result.aquifer_constant_name),
        "aquifer_constant_unit": str(result.aquifer_constant_unit),
        "r2": float(result.R2),
        "rmse_rb": float(result.RMSE),
        "final_we_rb": float(result.We[-1]),
        "terminal_drive_indices": terminal_drives,
        "success": bool(result.success),
    }


def _prepare_volve_dataset(
    temp_f: float = 220.0,
    api: float = 29.5,
    gas_gravity: float = 0.78,
    pi_psi: float = 4780.0,
    rsi_scf_stb: float = 380.0,
    cw_psi_inv: float = 3.0e-6,
    cf_psi_inv: float = 4.0e-6,
    swi: float = 0.20,
    z_method: str = "papay",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Load Equinor Volve monthly production (STB, SCF, psi) and append Black-Oil PVT columns.

    Drops pre-production zero-Np months and trailing shut-in months lacking valid gauge
    pressure, normalizes ``time_days`` (days), and populates ``Bo_rb_STB`` (rb/STB),
    ``Rs_SCF_STB`` (SCF/STB), ``Bg_rb_SCF`` (rb/SCF), and ``Bw_rb_STB`` (rb/STB).
    """
    df_raw = load_volve_production(drop_pre_production=True)
    df_clean = df_raw[np.isfinite(df_raw["pressure_psi"].to_numpy(dtype=np.float64))].reset_index(
        drop=True
    )
    days_arr = df_clean["days"].to_numpy(dtype=np.float64)
    df_clean["time_days"] = days_arr - float(days_arr[0])

    p_arr = df_clean["pressure_psi"].to_numpy(dtype=np.float64)
    pb_psi = float(standing_bubble_point_pressure(rsi_scf_stb, temp_f, api, gas_gravity))
    pvt_df = generate_pvt_table(
        pressures=p_arr,
        temp_f=temp_f,
        api=api,
        gas_gravity=gas_gravity,
        pi=pi_psi,
        pb=pb_psi,
        rsi=rsi_scf_stb,
        m=0.0,
        cw=cw_psi_inv,
        cf=cf_psi_inv,
        swi=swi,
        z_method=z_method,
    )

    df_clean["Bo_rb_STB"] = pvt_df["Bo"].to_numpy(dtype=np.float64)
    df_clean["Rs_SCF_STB"] = pvt_df["Rs"].to_numpy(dtype=np.float64)
    df_clean["Bg_rb_SCF"] = pvt_df["Bg"].to_numpy(dtype=np.float64)
    df_clean["Bw_rb_STB"] = 1.02

    boi_rb_stb = float(
        standing_oil_fvf(pi_psi, pb_psi, rsi_scf_stb, temp_f, api, gas_gravity)
    )
    bgi_rb_scf = float(
        gas_fvf(pi_psi, temp_f, gas_gravity=gas_gravity, z_method=z_method)
    )

    pvt_meta = {
        "temp_f": float(temp_f),
        "api": float(api),
        "gas_gravity": float(gas_gravity),
        "pi_psi": float(pi_psi),
        "pb_psi": float(pb_psi),
        "rsi_scf_stb": float(rsi_scf_stb),
        "boi_rb_stb": boi_rb_stb,
        "bgi_rb_scf": bgi_rb_scf,
        "cw_psi_inv": float(cw_psi_inv),
        "cf_psi_inv": float(cf_psi_inv),
        "swi": float(swi),
    }
    return df_clean, pvt_meta


def _format_console_summary(summary: dict[str, Any], out_dir: Path) -> str:
    """Build a clean, readable console report from ``summary``."""
    vol = summary["volumetric_oil_benchmark"]
    wd = summary["water_drive_benchmark"]
    volve = summary["volve_field"]
    fc = summary["volve_forecast"]

    lines: list[str] = [
        "=" * 78,
        "MBE & ANALYTICAL AQUIFER DIAGNOSTICS - REPORT ARTIFACT SUMMARY",
        "=" * 78,
        f"Output Directory : {out_dir}",
        "",
        "1) Volumetric Oil Benchmark (aquifer_model='none')",
        f"   Fitted OOIP   : {vol['ooip_mmstb']:,.2f} MMSTB ({vol['ooip_stb']:,.0f} STB)",
        f"   Fit Metrics   : R^2 = {vol['r2']:.4f} | RMSE = {vol['rmse_rb']:,.1f} rb",
        "",
        "2) Water-Drive Benchmark (Best Match across Schilthuis / Carter-Tracy / VEH)",
        f"   Best Model    : {wd['display_name']} ({wd['best_model']})",
        f"   Fitted OOIP   : {wd['ooip_mmstb']:,.2f} MMSTB ({wd['ooip_stb']:,.0f} STB)",
        (
            f"   Aquifer Const : {wd['aquifer_constant_name']} = "
            f"{wd['aquifer_constant']:,.4f} {wd['aquifer_constant_unit']}"
        ),
        f"   Fit Metrics   : R^2 = {wd['r2']:.4f} | RMSE = {wd['rmse_rb']:,.1f} rb",
        "",
        "3) Equinor Volve Field - 5-Model Comparison",
        (
            f"   {'Model':<22} | {'OOIP (MMSTB)':>12} | {'Aquifer Const':>15} | "
            f"{'Unit':<12} | {'R^2':>7} | {'RMSE (rb)':>12}"
        ),
        "   " + "-" * 91,
    ]

    for row in volve["comparison_table"]:
        unit_str = row["aquifer_constant_unit"] if row["aquifer_constant_unit"] else "-"
        lines.append(
            f"   {row['display_name']:<22} | {row['ooip_mmstb']:>12,.2f} | "
            f"{row['aquifer_constant']:>15,.4f} | {unit_str:<12} | "
            f"{row['r2']:>7.4f} | {row['rmse_rb']:>12,.1f}"
        )

    abnd_text = (
        f"Reached at Month {fc['abandonment_month']}"
        if fc["abandonment_reached"]
        else "Not Reached"
    )
    lines.extend(
        [
            "",
            f"4) Volve Pressure Forecast ({fc['display_name']})",
            f"   Horizon           : {fc['horizon_months']} months",
            (
                f"   Operating Rates   : qo = {fc['oil_rate_stb_day']:,.0f} STB/day | "
                f"wc = {fc['water_cut'] * 100:.0f}% | "
                f"qwi = {fc['water_injection_rate_stb_day']:,.0f} STB/day"
            ),
            (
                f"   Forecast Pressure : Initial (M1) = {fc['initial_forecast_pressure_psi']:,.2f} psi "
                f"-> Final (M{fc['horizon_months']}) = {fc['final_forecast_pressure_psi']:,.2f} psi"
            ),
            f"   Final Recovery    : {fc['final_recovery_factor_pct']:.2f}% (Np = {fc['final_np_mmstb']:.2f} MMSTB)",
            f"   Abandonment (Pmin): {abnd_text} (floor = {fc['p_min_psi']:,.1f} psi)",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def generate_report_artifacts(
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    quiet: bool = False,
) -> dict[str, Any]:
    """
    Execute the end-to-end MBE diagnostic, forecasting, plotting, and Excel export pipeline.

    Parameters
    ----------
    output_dir : Union[str, Path], default reports/artifacts
        Target directory for the six 300 DPI PNGs, ``volve_mbe_report.xlsx``,
        and ``metrics_summary.json``.
    quiet : bool, default False
        When True, suppresses printing the formatted summary to stdout.

    Returns
    -------
    dict[str, Any]
        Structured dictionary containing all benchmark, Volve 5-model, and forecast KPIs
        written to ``metrics_summary.json``.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------
    # 1. Volumetric Oil Benchmark (aquifer_model="none")
    # ------------------------------------------------------------------------
    df_vol = load_benchmark_data("volumetric_oil")
    res_vol = fit_mbe_model(
        df=df_vol,
        aquifer_model="none",
        fit_m=False,
        cw=3.0e-6,
        cf=4.0e-6,
        swi=0.20,
    )

    # ------------------------------------------------------------------------
    # 2. Water-Drive Benchmark (schilthuis, carter_tracy, veh)
    # ------------------------------------------------------------------------
    df_wd = load_benchmark_data("water_drive")
    wd_cw, wd_cf, wd_swi = 3.0e-6, 4.0e-6, 0.20
    wd_kwargs_by_model: dict[str, dict[str, Any]] = {
        "schilthuis": {},
        "carter_tracy": {
            "k": 50.0,
            "phi": 0.20,
            "mu_w": 0.50,
            "ct": wd_cw + wd_cf,
            "re": 3000.0,
        },
        "veh": {
            "k": 50.0,
            "phi": 0.20,
            "mu_w": 0.50,
            "ct": wd_cw + wd_cf,
            "re": 3000.0,
            "geometry": "radial_finite",
            "ra": 4500.0,
        },
    }
    wd_results: dict[str, MBEResult] = {}
    for mode, aq_kw in wd_kwargs_by_model.items():
        wd_results[mode] = fit_mbe_model(
            df=df_wd,
            aquifer_model=mode,
            fit_m=False,
            aquifer_kwargs=aq_kw,
            cw=wd_cw,
            cf=wd_cf,
            swi=wd_swi,
        )

    best_wd_mode = max(
        wd_results.keys(),
        key=lambda m: (wd_results[m].R2, -wd_results[m].RMSE),
    )
    best_wd_res = wd_results[best_wd_mode]

    # ------------------------------------------------------------------------
    # 3. Equinor Volve Field (all 5 modes)
    # ------------------------------------------------------------------------
    volve_df, pvt_meta = _prepare_volve_dataset()
    pi_volve = pvt_meta["pi_psi"]
    cw_v = pvt_meta["cw_psi_inv"]
    cf_v = pvt_meta["cf_psi_inv"]
    swi_v = pvt_meta["swi"]
    ct_v = cw_v + cf_v

    volve_kwargs_by_model: dict[str, dict[str, Any]] = {
        "none": {},
        "pot": {"pi": pi_volve, "cw": cw_v, "cf": cf_v, "theta": 360.0},
        "schilthuis": {"pi": pi_volve},
        "carter_tracy": {
            "pi": pi_volve,
            "k": 250.0,
            "phi": 0.21,
            "mu_w": 0.35,
            "ct": ct_v,
            "re": 3000.0,
        },
        "veh": {
            "pi": pi_volve,
            "k": 250.0,
            "phi": 0.21,
            "mu_w": 0.35,
            "ct": ct_v,
            "re": 3000.0,
            "geometry": "radial_infinite",
        },
    }

    volve_results: dict[str, MBEResult] = {}
    volve_influx_by_model: dict[str, np.ndarray] = {}
    volve_comparison_rows: list[dict[str, Any]] = []

    for mode in _AQUIFER_MODES_ALL:
        res_mode = fit_mbe_model(
            df=volve_df,
            aquifer_model=mode,
            fit_m=False,
            aquifer_kwargs=volve_kwargs_by_model[mode],
            cw=cw_v,
            cf=cf_v,
            swi=swi_v,
            pi=pi_volve,
            boi=pvt_meta["boi_rb_stb"],
            bgi=pvt_meta["bgi_rb_scf"],
            rsi=pvt_meta["rsi_scf_stb"],
        )
        volve_results[mode] = res_mode
        volve_influx_by_model[_DISPLAY_LABELS[mode]] = np.asarray(res_mode.We, dtype=np.float64)
        volve_comparison_rows.append(_summarize_mbe_fit(res_mode))

    # Best unsteady-state model on Volve ('carter_tracy' vs 'veh')
    best_unsteady_mode = max(
        ("carter_tracy", "veh"),
        key=lambda m: (volve_results[m].R2, -volve_results[m].RMSE),
    )
    best_volve_res = volve_results[best_unsteady_mode]
    best_volve_aq_kwargs = volve_kwargs_by_model[best_unsteady_mode]

    # ------------------------------------------------------------------------
    # 4. 36-Month Pressure Forecast on Best Volve Unsteady-State Model
    # ------------------------------------------------------------------------
    recent_active = volve_df[volve_df["oil_vol_STB"] > 0.0].tail(12)
    recent_oil_rate_stb_day = float(
        recent_active["oil_vol_STB"].sum() / (max(len(recent_active), 1) * DAYS_PER_MONTH)
    )
    forecast_months = 36
    forecast_oil_rate_stb_day = 10_000.0
    forecast_water_cut = 0.50
    forecast_water_inj_stb_day = 28_000.0
    p_min_psi = 500.0

    volve_forecast: ForecastResult = forecast_pressure(
        df=volve_df,
        mbe_result=best_volve_res,
        temp_f=pvt_meta["temp_f"],
        api=pvt_meta["api"],
        gas_gravity=pvt_meta["gas_gravity"],
        oil_rate_stb_day=forecast_oil_rate_stb_day,
        n_months=forecast_months,
        pi=pi_volve,
        pb=pvt_meta["pb_psi"],
        rsi=pvt_meta["rsi_scf_stb"],
        cw=cw_v,
        cf=cf_v,
        swi=swi_v,
        z_method="papay",
        water_cut=forecast_water_cut,
        water_injection_rate_stb_day=forecast_water_inj_stb_day,
        bw=1.02,
        p_min_psi=p_min_psi,
        aquifer_kwargs=best_volve_aq_kwargs,
    )

    # ------------------------------------------------------------------------
    # 5. Export All 6 Publication-Quality 300 DPI PNG Plots
    # ------------------------------------------------------------------------
    plot_jobs = [
        (
            "graph1_havlena_odeh_gas_cap.png",
            lambda p: plot_havlena_odeh_gas_cap(
                best_volve_res,
                title="Volve Field — Havlena-Odeh Plot 1: Gas-Cap Diagnostic",
                save_path=p,
            ),
        ),
        (
            "graph2_havlena_odeh_water_drive.png",
            lambda p: plot_havlena_odeh_water_drive(
                best_volve_res,
                title="Volve Field — Havlena-Odeh Plot 2: Water-Drive Diagnostic",
                save_path=p,
            ),
        ),
        (
            "graph3_campbell.png",
            lambda p: plot_campbell(
                best_volve_res,
                title="Volve Field — Campbell Diagnostic Curve (F/Et vs. Np)",
                save_path=p,
            ),
        ),
        (
            "graph4_drive_indices.png",
            lambda p: plot_drive_indices(
                best_volve_res,
                x_col="time_days",
                title="Volve Field — Dynamic Reservoir Drive Indices",
                save_path=p,
            ),
        ),
        (
            "graph5_aquifer_comparison.png",
            lambda p: plot_aquifer_comparison(
                volve_df["time_days"],
                volve_influx_by_model,
                title="Volve Field — Aquifer Model Comparison (Cumulative We)",
                save_path=p,
            ),
        ),
        (
            "graph6_pressure_forecast.png",
            lambda p: plot_pressure_forecast(
                volve_df,
                volve_forecast,
                pb_psi=pvt_meta["pb_psi"],
                p_min_psi=p_min_psi,
                title="Volve Field — Reservoir Pressure History & 36-Month Forecast",
                save_path=p,
                time_unit="months",
            ),
        ),
    ]

    artifact_paths: dict[str, str] = {}
    for filename, plot_fn in plot_jobs:
        png_path = out_dir / filename
        fig = plot_fn(png_path)
        try:
            artifact_paths[filename] = str(png_path)
        finally:
            plt.close(fig)

    # ------------------------------------------------------------------------
    # 6. Export Multi-Sheet Excel Report
    # ------------------------------------------------------------------------
    excel_path = out_dir / "volve_mbe_report.xlsx"
    export_mbe_report_to_excel(
        output_path=excel_path,
        mbe_result=best_volve_res,
        production_df=volve_df,
        forecast_df=volve_forecast,
        metadata={
            "dataset_name": "Equinor Volve Field (Monthly Total)",
            "temp_f": pvt_meta["temp_f"],
            "api": pvt_meta["api"],
            "gas_gravity": pvt_meta["gas_gravity"],
            "pi_psi": pvt_meta["pi_psi"],
            "pb_psi": pvt_meta["pb_psi"],
            "rsi_scf_stb": pvt_meta["rsi_scf_stb"],
            "oil_rate_stb_day": forecast_oil_rate_stb_day,
            "water_cut": forecast_water_cut,
            "water_injection_rate_stb_day": forecast_water_inj_stb_day,
            "p_min_psi": p_min_psi,
        },
    )
    artifact_paths["volve_mbe_report.xlsx"] = str(excel_path)

    # ------------------------------------------------------------------------
    # 7. Write metrics_summary.json & Print Console Summary
    # ------------------------------------------------------------------------
    wd_summary = _summarize_mbe_fit(best_wd_res)
    wd_summary["best_model"] = best_wd_mode
    wd_summary["models"] = {
        mode: _summarize_mbe_fit(res) for mode, res in wd_results.items()
    }

    summary: dict[str, Any] = {
        "volumetric_oil_benchmark": _summarize_mbe_fit(res_vol),
        "water_drive_benchmark": wd_summary,
        "volve_field": {
            "n_months_active": int(len(volve_df)),
            "recent_12m_oil_rate_stb_day": recent_oil_rate_stb_day,
            "pvt_inputs": pvt_meta,
            "best_unsteady_model": best_unsteady_mode,
            "models": {
                mode: _summarize_mbe_fit(res) for mode, res in volve_results.items()
            },
            "comparison_table": volve_comparison_rows,
        },
        "volve_forecast": {
            "aquifer_model": best_unsteady_mode,
            "display_name": _DISPLAY_LABELS[best_unsteady_mode],
            "horizon_months": forecast_months,
            "oil_rate_stb_day": forecast_oil_rate_stb_day,
            "water_cut": forecast_water_cut,
            "water_rate_stb_day": float(volve_forecast.water_rate_stb_day),
            "water_injection_rate_stb_day": forecast_water_inj_stb_day,
            "p_min_psi": p_min_psi,
            "initial_forecast_pressure_psi": float(volve_forecast.pressure_psi[0]),
            "final_forecast_pressure_psi": float(volve_forecast.final_pressure_psi),
            "final_np_stb": float(volve_forecast.final_np_stb),
            "final_np_mmstb": float(volve_forecast.final_np_stb / 1.0e6),
            "final_recovery_factor_pct": float(volve_forecast.final_recovery_factor_pct),
            "abandonment_reached": bool(volve_forecast.abandonment_reached),
            "abandonment_month": volve_forecast.abandonment_month,
            "max_abs_residual_rb": float(volve_forecast.max_abs_residual_rb),
        },
        "artifacts": artifact_paths,
    }

    metrics_path = out_dir / "metrics_summary.json"
    summary["artifacts"]["metrics_summary.json"] = str(metrics_path)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not quiet:
        print(_format_console_summary(summary, out_dir))

    return summary


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the report artifact generation script."""
    parser = argparse.ArgumentParser(
        description=(
            "Run MBE benchmarks, Volve field 5-model diagnostics, 36-month forecast, "
            "and export PNG charts, Excel workbook, and JSON summary."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for generated artifacts (default: reports/artifacts/).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress console summary output.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for generating report artifacts."""
    args = _parse_args(argv)
    generate_report_artifacts(output_dir=args.output_dir, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
