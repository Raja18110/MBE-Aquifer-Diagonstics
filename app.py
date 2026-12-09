"""
Interactive Streamlit Dashboard for Material Balance Equation (MBE) & Analytical Aquifer Diagnostics.

Connects the modular analytical suite across all project layers:
- ``data/loader.py``      : Volve field ingestion, benchmark datasets, and custom CSV uploads
- ``engine/pvt.py``       : Black-oil PVT correlations & expansion terms (Eo, Eg, Ef,w)
- ``engine/aquifer.py``   : Analytical water influx models (Pot, Schilthuis, Carter-Tracy, VEH)
- ``engine/mbe.py``       : General MBE history-matching optimizer & dynamic drive indices
- ``engine/forecast.py``  : Constant-rate reservoir pressure depletion forecaster
- ``utils/plots.py``      : Publication-quality Havlena-Odeh, Campbell, Drive, Aquifer & Forecast plots
- ``utils/export.py``     : Multi-sheet formatted OpenPyXL Excel report generator

All volumes, pressures, and fluid properties strictly use oilfield units:
STB, MMSTB, SCF, psi, rb/STB, rb/SCF, cp, md, ft, and days.
"""

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, fields
import hashlib
import io
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Optional, Union

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data.loader import (
    DEFAULT_VOLVE_PATH,
    _resolve_file_path,
    load_benchmark_data,
    load_custom_production_csv,
    load_volve_production,
    load_volve_raw_data,
)
from engine.aquifer import pot_aquifer_initial_water, radial_aquifer_constant
from engine.forecast import DAYS_PER_MONTH, ForecastResult, forecast_pressure
from engine.mbe import MBEResult, _resolve_column, fit_mbe_model
from engine.pvt import (
    expansion_gas,
    expansion_oil,
    expansion_rock_water,
    gas_fvf,
    generate_pvt_table,
    standing_bubble_point_pressure,
    standing_oil_fvf,
    two_phase_fvf,
)
from utils.export import export_mbe_report_to_excel
from utils.plots import (
    EXPORT_DPI,
    SCREEN_DPI,
    plot_aquifer_comparison,
    plot_campbell,
    plot_drive_indices,
    plot_havlena_odeh_gas_cap,
    plot_havlena_odeh_water_drive,
    plot_pressure_forecast,
)

# ============================================================================
# CONSTANTS & DATASET PRESETS
# ============================================================================
DATASET_OPTIONS: tuple[str, ...] = (
    "Equinor Volve Field",
    "Volumetric Oil Benchmark",
    "Water-Drive Benchmark",
    "Upload Custom CSV",
)

AQUIFER_MODELS: tuple[str, ...] = (
    "none",
    "pot",
    "schilthuis",
    "carter_tracy",
    "veh",
)

AQUIFER_MODEL_LABELS: dict[str, str] = {
    "none": "None (Volumetric)",
    "pot": "Pot Aquifer",
    "schilthuis": "Schilthuis Steady-State",
    "carter_tracy": "Carter-Tracy Unsteady-State",
    "veh": "Van Everdingen-Hurst (VEH)",
}

AQUIFER_SHORT_LABELS: dict[str, str] = {
    "none": "None (Volumetric)",
    "pot": "Pot",
    "schilthuis": "Schilthuis",
    "carter_tracy": "Carter-Tracy",
    "veh": "Van Everdingen-Hurst",
}

VEH_GEOMETRIES: tuple[str, ...] = (
    "radial_infinite",
    "radial_finite",
    "linear_infinite",
)

Z_METHODS: tuple[str, ...] = ("papay", "hall_yarborough")

DEFAULT_FALLBACK_OIL_RATE: float = 5000.0
DEFAULT_REPLAY_DELAY_SEC: float = 0.50
REPLAY_SPEED_OPTIONS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
REPLAY_STEP_SIZE_OPTIONS: tuple[int, ...] = (1, 2, 4)

_MPL_RENDER_LOCK = threading.RLock()


def get_dataset_defaults(dataset_name: str) -> dict[str, Any]:
    """
    Return default PVT, aquifer, and forecast parameters in oilfield units for a dataset.

    Parameters
    ----------
    dataset_name : str
        Dataset option name from ``DATASET_OPTIONS``.

    Returns
    -------
    dict[str, Any]
        Default configuration values (T in °F, Pi in psi, Rsi in SCF/STB,
        compressibilities in 10^-6 psi^-1, k in md, thickness/radii in ft,
        rates in STB/day).
    """
    if dataset_name == "Volumetric Oil Benchmark":
        return {
            "temp_f": 200.0,
            "api": 35.0,
            "gas_gravity": 0.75,
            "pi": 4000.0,
            "rsi": 600.0,
            "cw_e6": 3.0,
            "cf_e6": 4.0,
            "swi": 0.20,
            "z_method": "papay",
            "use_provided_pvt": True,
            "aquifer_model": "none",
            "fit_m": False,
            "k": 50.0,
            "phi": 0.20,
            "h": 50.0,
            "mu_w": 0.50,
            "re": 3000.0,
            "ra": 10000.0,
            "theta": 360.0,
            "veh_geometry": "radial_infinite",
            "oil_rate": 3500.0,
            "n_months": 36,
            "water_cut": 0.00,
            "water_inj_rate": 0.0,
            "p_min_psi": 500.0,
        }
    if dataset_name == "Water-Drive Benchmark":
        return {
            "temp_f": 195.0,
            "api": 34.0,
            "gas_gravity": 0.72,
            "pi": 3500.0,
            "rsi": 500.0,
            "cw_e6": 3.0,
            "cf_e6": 4.0,
            "swi": 0.20,
            "z_method": "papay",
            "use_provided_pvt": True,
            "aquifer_model": "veh",
            "fit_m": False,
            "k": 50.0,
            "phi": 0.20,
            "h": 60.0,
            "mu_w": 0.50,
            "re": 3000.0,
            "ra": 4500.0,
            "theta": 360.0,
            "veh_geometry": "radial_finite",
            "oil_rate": 6000.0,
            "n_months": 36,
            "water_cut": 0.20,
            "water_inj_rate": 0.0,
            "p_min_psi": 1000.0,
        }
    if dataset_name == "Equinor Volve Field":
        return {
            "temp_f": 220.0,
            "api": 29.5,
            "gas_gravity": 0.78,
            "pi": 4780.0,
            "rsi": 380.0,
            "cw_e6": 3.0,
            "cf_e6": 4.0,
            "swi": 0.20,
            "z_method": "papay",
            "use_provided_pvt": False,
            "aquifer_model": "veh",
            "fit_m": False,
            "k": 250.0,
            "phi": 0.21,
            "h": 80.0,
            "mu_w": 0.35,
            "re": 3000.0,
            "ra": 12000.0,
            "theta": 360.0,
            "veh_geometry": "radial_infinite",
            "oil_rate": DEFAULT_FALLBACK_OIL_RATE,
            "n_months": 36,
            "water_cut": 0.00,
            "water_inj_rate": 0.0,
            "p_min_psi": 1500.0,
        }
    return {
        "temp_f": 200.0,
        "api": 35.0,
        "gas_gravity": 0.75,
        "pi": 3500.0,
        "rsi": 500.0,
        "cw_e6": 3.0,
        "cf_e6": 4.0,
        "swi": 0.20,
        "z_method": "papay",
        "use_provided_pvt": True,
        "aquifer_model": "none",
        "fit_m": False,
        "k": 50.0,
        "phi": 0.20,
        "h": 50.0,
        "mu_w": 0.50,
        "re": 3000.0,
        "ra": 10000.0,
        "theta": 360.0,
        "veh_geometry": "radial_infinite",
        "oil_rate": 3000.0,
        "n_months": 36,
        "water_cut": 0.00,
        "water_inj_rate": 0.0,
        "p_min_psi": 500.0,
    }


# ============================================================================
# DATA LOADING & PVT PREPARATION HELPERS
# ============================================================================
@st.cache_data(show_spinner=False)
def load_volve_raw_cached(
    file_path: Union[str, Path] = DEFAULT_VOLVE_PATH,
    sheet_name: str = "Daily Production Data",
) -> pd.DataFrame:
    """
    Cache raw Equinor Volve Excel/CSV table so switching wells never re-reads disk.
    """
    return load_volve_raw_data(file_path=file_path, sheet_name=sheet_name)


@st.cache_data(show_spinner=False)
def list_volve_wells(file_path: Union[str, Path] = DEFAULT_VOLVE_PATH) -> list[str]:
    """
    Return available Volve filter selections: ``["Field Total", ...]``.

    Discovers individual wellbores from the Volve production file that have at
    least 3 positive oil-producing months with valid downhole gauge pressure.
    """
    raw = load_volve_raw_cached(file_path=file_path).copy()

    if "WELL_BORE_CODE" not in raw.columns:
        return ["Field Total"]

    raw["DATEPRD"] = pd.to_datetime(raw["DATEPRD"])
    raw["YEAR_MONTH"] = raw["DATEPRD"].dt.to_period("M")
    raw["P_POS"] = raw["AVG_DOWNHOLE_PRESSURE"].where(raw["AVG_DOWNHOLE_PRESSURE"] > 0)
    raw["OIL_POS"] = raw["BORE_OIL_VOL"].fillna(0.0)

    monthly_well = (
        raw.groupby(["WELL_BORE_CODE", "YEAR_MONTH"], as_index=False)
        .agg(oil=("OIL_POS", "sum"), p=("P_POS", "mean"))
    )
    valid_wells: list[str] = []
    for well_code, grp in monthly_well.groupby("WELL_BORE_CODE"):
        grp_sorted = grp.sort_values("YEAR_MONTH").copy()
        grp_sorted["cum_oil"] = grp_sorted["oil"].cumsum()
        active_valid = grp_sorted[(grp_sorted["cum_oil"] > 0.0) & grp_sorted["p"].notna()]
        if len(active_valid) >= 3:
            valid_wells.append(str(well_code))

    return ["Field Total"] + sorted(valid_wells)


def _finalize_time_and_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Filter non-finite pressure rows and guarantee a non-negative ``time_days`` column."""
    clean = df.copy()
    p_col = _resolve_column(clean, ("pressure_psi", "P", "pressure"))
    if p_col is None:
        raise ValueError("Dataset must contain a reservoir pressure column ('pressure_psi').")
    if p_col != "pressure_psi":
        clean["pressure_psi"] = clean[p_col].to_numpy(dtype=np.float64)

    clean = clean[np.isfinite(clean["pressure_psi"].to_numpy(dtype=np.float64))].reset_index(drop=True)
    if len(clean) < 3:
        raise ValueError(
            f"At least 3 valid pressure timesteps are required for MBE analysis, got {len(clean)}."
        )

    if "time_days" in clean.columns:
        t_arr = clean["time_days"].to_numpy(dtype=np.float64)
        clean["time_days"] = t_arr - float(t_arr[0])
    elif "date" in clean.columns:
        dates = pd.to_datetime(clean["date"])
        clean["date"] = dates
        clean["time_days"] = (dates - dates.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
        clean["days"] = clean["time_days"].astype(np.int64)
    elif "days" in clean.columns:
        d_arr = clean["days"].to_numpy(dtype=np.float64)
        clean["time_days"] = d_arr - float(d_arr[0])
    else:
        clean["time_days"] = np.arange(len(clean), dtype=np.float64) * DAYS_PER_MONTH

    return clean


@st.cache_data(show_spinner=False)
def load_selected_dataset(
    dataset_name: str,
    well_filter: str = "Field Total",
    uploaded_csv_bytes: Optional[bytes] = None,
    is_metric: bool = False,
    is_cumulative: bool = False,
    date_col: str = "date",
    pressure_col: str = "pressure",
    oil_col: str = "oil",
    gas_col: str = "gas",
    water_col: str = "water",
    wi_col: Optional[str] = None,
    volve_path: Union[str, Path] = DEFAULT_VOLVE_PATH,
) -> pd.DataFrame:
    """
    Load and standardize the selected production/pressure dataset in oilfield units.

    Parameters
    ----------
    dataset_name : str
        One of ``"Equinor Volve Field"``, ``"Volumetric Oil Benchmark"``,
        ``"Water-Drive Benchmark"``, or ``"Upload Custom CSV"``.
    well_filter : str, default "Field Total"
        Wellbore code filter when ``dataset_name == "Equinor Volve Field"``.
    uploaded_csv_bytes : Optional[bytes], optional
        Raw CSV bytes uploaded by the user when ``dataset_name == "Upload Custom CSV"``.
    is_metric : bool, default False
        Whether uploaded CSV volumes are metric (Sm3) and pressures are bar.
    is_cumulative : bool, default False
        Whether uploaded CSV volume columns are already cumulative (Np, Gp, Wp, Wi).
    date_col, pressure_col, oil_col, gas_col, water_col : str
        Column mapping names for custom CSV ingestion.
    wi_col : Optional[str], optional
        Optional water injection column name for custom CSV ingestion.
    volve_path : Union[str, Path], default DEFAULT_VOLVE_PATH
        Path to the Volve production dataset.

    Returns
    -------
    pd.DataFrame
        Clean monthly/timestep DataFrame in oilfield units (STB, SCF, psi, days).
    """
    if dataset_name == "Equinor Volve Field":
        well_code = None if not well_filter or well_filter == "Field Total" else well_filter
        raw_volve = load_volve_raw_cached(file_path=volve_path)
        df = load_volve_production(
            file_path=volve_path,
            well_bore_code=well_code,
            exclude_zero_pressure=True,
            drop_pre_production=True,
            raw_df=raw_volve,
        )
        return _finalize_time_and_pressure(df)

    if dataset_name == "Volumetric Oil Benchmark":
        df = load_benchmark_data("volumetric_oil")
        return _finalize_time_and_pressure(df)

    if dataset_name == "Water-Drive Benchmark":
        df = load_benchmark_data("water_drive")
        return _finalize_time_and_pressure(df)

    if dataset_name == "Upload Custom CSV":
        if not uploaded_csv_bytes:
            raise ValueError("Please upload a CSV file to analyze custom production data.")

        raw_preview = pd.read_csv(io.BytesIO(uploaded_csv_bytes))
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp.write(uploaded_csv_bytes)
            tmp_path = Path(tmp.name)

        try:
            df = load_custom_production_csv(
                file_path=tmp_path,
                is_metric=is_metric,
                date_col=date_col,
                pressure_col=pressure_col,
                oil_col=oil_col,
                gas_col=gas_col,
                water_col=water_col,
                wi_col=wi_col if wi_col and wi_col != "<None>" else None,
                is_cumulative=is_cumulative,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        # Preserve optional time_days and PVT columns if supplied in custom CSV
        if "time_days" in raw_preview.columns and len(raw_preview) == len(df):
            df["time_days"] = raw_preview["time_days"].to_numpy(dtype=np.float64)

        optional_pvt_cols = (
            ("Bo_rb_STB", "Bo"),
            ("Rs_SCF_STB", "Rs"),
            ("Bg_rb_SCF", "Bg"),
            ("Bw_rb_STB", "Bw"),
        )
        if len(raw_preview) == len(df):
            for canonical_col, alt_col in optional_pvt_cols:
                if canonical_col in raw_preview.columns:
                    df[canonical_col] = raw_preview[canonical_col].to_numpy(dtype=np.float64)
                elif alt_col in raw_preview.columns:
                    df[canonical_col] = raw_preview[alt_col].to_numpy(dtype=np.float64)

        return _finalize_time_and_pressure(df)

    raise ValueError(f"Unknown dataset selection: {dataset_name!r}. Expected one of {DATASET_OPTIONS}.")


def has_provided_pvt_columns(df: pd.DataFrame) -> bool:
    """Return True when ``df`` includes Oil FVF (Bo), Gas FVF (Bg), and Solution GOR (Rs)."""
    has_bo = _resolve_column(df, ("Bo_rb_STB", "Bo")) is not None
    has_bg = _resolve_column(df, ("Bg_rb_SCF", "Bg")) is not None
    has_rs = _resolve_column(df, ("Rs_SCF_STB", "Rs")) is not None
    return bool(has_bo and has_bg and has_rs)


@st.cache_data(show_spinner=False)
def prepare_pvt_and_mbe_inputs(
    df: pd.DataFrame,
    temp_f: float,
    api: float,
    gas_gravity: float,
    pi: float,
    rsi: float,
    cw: float,
    cf: float,
    swi: float,
    z_method: str = "papay",
    use_provided_pvt: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Optional[float]]]:
    """
    Prepare production DataFrame, PVT summary table, and MBE reference state.

    When ``use_provided_pvt=True`` and ``df`` already contains ``Bo``, ``Bg``, and ``Rs``
    columns, preserves those lab/benchmark PVT values and builds the corresponding
    expansion table from row 0 initial conditions. Otherwise calculates black-oil PVT
    properties via Standing / Papay / Hall-Yarborough correlations.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict[str, Optional[float]]]
        ``(mbe_df, pvt_table_df, pvt_ref_kwargs)`` where ``pvt_ref_kwargs`` holds
        ``pi``, ``boi``, ``bgi``, and ``rsi`` for ``fit_mbe_model``.
    """
    clean_df = df.copy().reset_index(drop=True)
    # Remove any precomputed expansion columns so fit_mbe_model dynamically accounts for m in Ef,w
    for col in ("Eo", "Eg", "Efw", "Ef,w", "Efw_rb_STB", "F", "F_rb"):
        if col in clean_df.columns:
            clean_df = clean_df.drop(columns=[col])

    p_arr = clean_df["pressure_psi"].to_numpy(dtype=np.float64)

    if use_provided_pvt and has_provided_pvt_columns(clean_df):
        bo_col = _resolve_column(clean_df, ("Bo_rb_STB", "Bo"))
        rs_col = _resolve_column(clean_df, ("Rs_SCF_STB", "Rs"))
        bg_col = _resolve_column(clean_df, ("Bg_rb_SCF", "Bg"))
        assert bo_col is not None and rs_col is not None and bg_col is not None

        bo_arr = clean_df[bo_col].to_numpy(dtype=np.float64)
        rs_arr = clean_df[rs_col].to_numpy(dtype=np.float64)
        bg_arr = clean_df[bg_col].to_numpy(dtype=np.float64)

        clean_df["Bo_rb_STB"] = bo_arr
        clean_df["Rs_SCF_STB"] = rs_arr
        clean_df["Bg_rb_SCF"] = bg_arr
        if "Bw_rb_STB" not in clean_df.columns:
            clean_df["Bw_rb_STB"] = clean_df["Bw"] if "Bw" in clean_df.columns else 1.02

        pi_ref = float(p_arr[0])
        boi_ref = float(bo_arr[0])
        bgi_ref = float(bg_arr[0])
        rsi_ref = float(rs_arr[0])

        bt_arr = np.asarray(two_phase_fvf(bo_arr, bg_arr, rs_arr, rsi=rsi_ref), dtype=np.float64)
        eo_arr = np.asarray(expansion_oil(bo_arr, bg_arr, rs_arr, boi=boi_ref, rsi=rsi_ref), dtype=np.float64)
        eg_arr = np.asarray(expansion_gas(bg_arr, bgi=bgi_ref, boi=boi_ref), dtype=np.float64)
        efw_arr = np.asarray(
            expansion_rock_water(p_arr, pi=pi_ref, boi=boi_ref, cw=cw, cf=cf, swi=swi, m=0.0),
            dtype=np.float64,
        )

        pvt_df = pd.DataFrame(
            {
                "P": p_arr,
                "Rs": rs_arr,
                "Bo": bo_arr,
                "Bg": bg_arr,
                "Bt": bt_arr,
                "Eo": eo_arr,
                "Eg": eg_arr,
                "Ef,w": efw_arr,
            }
        )
        pvt_ref_kwargs: dict[str, Optional[float]] = {
            "pi": None,
            "boi": None,
            "bgi": None,
            "rsi": None,
        }
        return clean_df, pvt_df, pvt_ref_kwargs

    pb_val = float(standing_bubble_point_pressure(rsi, temp_f, api, gas_gravity))
    pvt_df = generate_pvt_table(
        pressures=p_arr,
        temp_f=temp_f,
        api=api,
        gas_gravity=gas_gravity,
        pi=float(pi),
        pb=pb_val,
        rsi=float(rsi),
        m=0.0,
        cw=float(cw),
        cf=float(cf),
        swi=float(swi),
        z_method=z_method,
    )
    clean_df["Bo_rb_STB"] = pvt_df["Bo"].to_numpy(dtype=np.float64)
    clean_df["Rs_SCF_STB"] = pvt_df["Rs"].to_numpy(dtype=np.float64)
    clean_df["Bg_rb_SCF"] = pvt_df["Bg"].to_numpy(dtype=np.float64)
    if "Bw_rb_STB" not in clean_df.columns:
        clean_df["Bw_rb_STB"] = clean_df["Bw"] if "Bw" in clean_df.columns else 1.02

    boi_val = float(standing_oil_fvf(float(pi), pb_val, float(rsi), temp_f, api, gas_gravity))
    bgi_val = float(gas_fvf(float(pi), temp_f, gas_gravity=gas_gravity, z_method=z_method))
    pvt_ref_kwargs = {
        "pi": float(pi),
        "boi": boi_val,
        "bgi": bgi_val,
        "rsi": float(rsi),
    }
    return clean_df, pvt_df, pvt_ref_kwargs


# ============================================================================
# AQUIFER PARAMETER BUILDER, MBE FITTING & COMPARISON HELPERS
# ============================================================================
def build_aquifer_kwargs(
    aquifer_model: str,
    *,
    pi: Optional[float] = None,
    cw: float = 3.0e-6,
    cf: float = 4.0e-6,
    k: float = 50.0,
    phi: float = 0.20,
    mu_w: float = 0.50,
    re: float = 3000.0,
    ra: float = 10000.0,
    theta: float = 360.0,
    veh_geometry: str = "radial_infinite",
) -> dict[str, Any]:
    """
    Construct validated model-specific ``aquifer_kwargs`` for ``fit_mbe_model`` and ``forecast_pressure``.

    Units: ``pi`` (psi), ``cw``/``cf`` (psi^-1), ``k`` (md), ``phi`` (fraction),
    ``mu_w`` (cp), ``re``/``ra`` (ft), ``theta`` (degrees).
    """
    model = aquifer_model.strip().lower()
    ct = float(cw) + float(cf)

    if model == "none":
        return {}

    if model == "pot":
        kwargs: dict[str, Any] = {
            "cw": float(cw),
            "cf": float(cf),
            "theta": float(theta),
        }
        if pi is not None:
            kwargs["pi"] = float(pi)
        return kwargs

    if model == "schilthuis":
        return {"pi": float(pi)} if pi is not None else {}

    if model == "carter_tracy":
        kwargs = {
            "k": float(k),
            "phi": float(phi),
            "mu_w": float(mu_w),
            "ct": ct,
            "re": float(re),
        }
        if pi is not None:
            kwargs["pi"] = float(pi)
        return kwargs

    if model == "veh":
        geom = veh_geometry.strip().lower()
        kwargs = {
            "k": float(k),
            "phi": float(phi),
            "mu_w": float(mu_w),
            "ct": ct,
            "re": float(re),
            "geometry": geom,
        }
        if geom == "radial_finite":
            if float(ra) <= float(re):
                raise ValueError(
                    f"Aquifer outer radius r_a ({ra:.1f} ft) must be > reservoir radius r_e ({re:.1f} ft) "
                    "for 'radial_finite' VEH geometry."
                )
            kwargs["ra"] = float(ra)
        if pi is not None:
            kwargs["pi"] = float(pi)
        return kwargs

    raise ValueError(f"Unsupported aquifer_model: {aquifer_model!r}.")


@st.cache_data(show_spinner=False)
def fit_selected_mbe_model(
    df: pd.DataFrame,
    aquifer_model: str,
    fit_m: bool,
    aquifer_kwargs: dict[str, Any],
    cw: float,
    cf: float,
    swi: float,
    pi: Optional[float] = None,
    boi: Optional[float] = None,
    bgi: Optional[float] = None,
    rsi: Optional[float] = None,
) -> MBEResult:
    """Cached wrapper around ``engine.mbe.fit_mbe_model``."""
    return fit_mbe_model(
        df=df,
        aquifer_model=aquifer_model,
        fit_m=fit_m,
        aquifer_kwargs=aquifer_kwargs,
        cw=cw,
        cf=cf,
        swi=swi,
        pi=pi,
        boi=boi,
        bgi=bgi,
        rsi=rsi,
    )


@st.cache_data(show_spinner=False)
def run_aquifer_comparison(
    df: pd.DataFrame,
    fit_m: bool = False,
    cw: float = 3.0e-6,
    cf: float = 4.0e-6,
    swi: float = 0.20,
    k: float = 50.0,
    phi: float = 0.20,
    mu_w: float = 0.50,
    re: float = 3000.0,
    ra: float = 10000.0,
    theta: float = 360.0,
    veh_geometry: str = "radial_infinite",
    pi: Optional[float] = None,
    boi: Optional[float] = None,
    bgi: Optional[float] = None,
    rsi: Optional[float] = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Fit and compare all 5 MBE aquifer modes (``none``, ``pot``, ``schilthuis``, ``carter_tracy``, ``veh``).

    Parameters
    ----------
    df : pd.DataFrame
        Prepared production and PVT DataFrame.
    fit_m : bool, default False
        Whether to jointly optimize gas-cap ratio ``m``.
    cw, cf : float
        Connate water and formation rock compressibilities in psi^-1.
    swi : float
        Initial connate water saturation (fraction).
    k, phi, mu_w, re, ra, theta, veh_geometry
        Analytical aquifer rock, fluid, and geometry parameters.
    pi, boi, bgi, rsi : Optional[float], optional
        Optional initial state overrides passed to ``fit_mbe_model``.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, np.ndarray]]
        - ``comparison_df``: Summary table with columns ``['Aquifer Mode', 'Model',
          'OOIP (MMSTB)', 'Gas Cap Ratio (m)', 'Aquifer Constant', 'Unit', 'R²', 'RMSE']``.
        - ``influx_by_model``: Mapping of display model name to cumulative water influx
          ``We`` array (rb) across timesteps, ready for ``plot_aquifer_comparison``.
    """
    rows: list[dict[str, Any]] = []
    influx_by_model: dict[str, np.ndarray] = {}

    for mode in AQUIFER_MODELS:
        kwargs = build_aquifer_kwargs(
            mode,
            pi=pi,
            cw=cw,
            cf=cf,
            k=k,
            phi=phi,
            mu_w=mu_w,
            re=re,
            ra=ra,
            theta=theta,
            veh_geometry=veh_geometry,
        )
        res = fit_mbe_model(
            df=df,
            aquifer_model=mode,
            fit_m=fit_m,
            aquifer_kwargs=kwargs,
            cw=cw,
            cf=cf,
            swi=swi,
            pi=pi,
            boi=boi,
            bgi=bgi,
            rsi=rsi,
        )
        rows.append(
            {
                "Aquifer Mode": mode,
                "Model": AQUIFER_MODEL_LABELS[mode],
                "OOIP (MMSTB)": float(res.N_mmstb),
                "Gas Cap Ratio (m)": float(res.m),
                "Aquifer Constant": float(res.aquifer_constant),
                "Unit": res.aquifer_constant_unit if res.aquifer_constant_unit else "—",
                "R²": float(res.R2),
                "RMSE": float(res.RMSE),
            }
        )
        influx_by_model[AQUIFER_SHORT_LABELS[mode]] = np.asarray(res.We, dtype=np.float64)

    comparison_df = pd.DataFrame(rows)
    return comparison_df, influx_by_model


# ============================================================================
# DIAGNOSTICS, REPLAY & EXPORT HELPERS
# ============================================================================
def _extract_terminal_drive_shares(mbe_result: MBEResult) -> tuple[float, float, float, float]:
    """Return the final active timestep (DDI, SDI, WDI, CDI) fractions."""
    di = mbe_result.drive_indices.dropna(subset=["DDI", "SDI", "WDI", "CDI"])
    if di.empty:
        return 0.0, 0.0, 0.0, 0.0
    last = di.iloc[-1]
    return (
        float(last["DDI"]),
        float(last["SDI"]),
        float(last["WDI"]),
        float(last["CDI"]),
    )


def compute_dataset_forecast_defaults(
    df: Optional[pd.DataFrame],
    *,
    fallback_oil_rate: float = DEFAULT_FALLBACK_OIL_RATE,
    fallback_water_cut: float = 0.0,
    fallback_water_inj_rate: float = 0.0,
    max_rate: float = 500000.0,
    max_water_cut: float = 0.95,
) -> dict[str, float]:
    """
    Compute dataset-aware default forecast rates (STB/day) and water cut (fraction).

    Derives trailing 12-month (or trailing active) average oil production rate,
    producing water cut, and water injection rate from ``df``, falling back to
    ``fallback_oil_rate`` (5,000 STB/day) when rates are unavailable.
    """
    fallback = {
        "oil_rate": float(min(max(fallback_oil_rate, 0.0), max_rate)),
        "water_cut": float(min(max(fallback_water_cut, 0.0), max_water_cut)),
        "water_inj_rate": float(min(max(fallback_water_inj_rate, 0.0), max_rate)),
    }
    if df is None or df.empty:
        return fallback

    if "oil_vol_STB" in df.columns:
        tail = df.tail(min(12, len(df)))
        oil_sum = float(np.nansum(tail["oil_vol_STB"].to_numpy(dtype=np.float64)))
        if oil_sum <= 0.0:
            oil_series = df["oil_vol_STB"].fillna(0.0)
            active = df[oil_series > 0.0]
            if not active.empty:
                tail = active.tail(min(12, len(active)))
                oil_sum = float(np.nansum(tail["oil_vol_STB"].to_numpy(dtype=np.float64)))

        if oil_sum > 0.0 and len(tail) > 0:
            elapsed_days = float(len(tail)) * DAYS_PER_MONTH
            qo = oil_sum / elapsed_days
            wat_sum = (
                float(np.nansum(tail["water_vol_STB"].to_numpy(dtype=np.float64)))
                if "water_vol_STB" in tail.columns
                else 0.0
            )
            wi_sum = (
                float(np.nansum(tail["water_inj_STB"].to_numpy(dtype=np.float64)))
                if "water_inj_STB" in tail.columns
                else 0.0
            )
            wat_pos = max(wat_sum, 0.0)
            wi_pos = max(wi_sum, 0.0)
            total_liq = oil_sum + wat_pos
            wc = wat_pos / total_liq if total_liq > 0.0 else 0.0
            qwi = wi_pos / elapsed_days
            return {
                "oil_rate": float(round(min(max(qo, 0.0), max_rate), 1)),
                "water_cut": float(round(min(max(wc, 0.0), max_water_cut), 2)),
                "water_inj_rate": float(round(min(max(qwi, 0.0), max_rate), 1)),
            }

    if "Np_STB" in df.columns and len(df) >= 2:
        np_arr = df["Np_STB"].to_numpy(dtype=np.float64)
        t_arr = (
            df["time_days"].to_numpy(dtype=np.float64)
            if "time_days" in df.columns
            else np.arange(len(df), dtype=np.float64) * DAYS_PER_MONTH
        )
        wp_arr = (
            df["Wp_STB"].to_numpy(dtype=np.float64)
            if "Wp_STB" in df.columns
            else np.zeros_like(np_arr)
        )
        wi_arr = (
            df["Wi_STB"].to_numpy(dtype=np.float64)
            if "Wi_STB" in df.columns
            else np.zeros_like(np_arr)
        )

        # Locate latest active interval with positive oil production and elapsed time
        end_idx = len(df) - 1
        while end_idx > 0:
            dt_step = float(t_arr[end_idx] - t_arr[end_idx - 1])
            dnp_step = float(np_arr[end_idx] - np_arr[end_idx - 1])
            if np.isfinite(dt_step) and np.isfinite(dnp_step) and dt_step > 0.0 and dnp_step > 0.0:
                break
            end_idx -= 1

        if end_idx > 0:
            start_idx = 0
            for idx in range(end_idx - 1, -1, -1):
                if (t_arr[end_idx] - t_arr[idx]) >= 365.0:
                    start_idx = idx
                    break

            dt = float(t_arr[end_idx] - t_arr[start_idx])
            dnp = float(np_arr[end_idx] - np_arr[start_idx])
            dwp = float(wp_arr[end_idx] - wp_arr[start_idx])
            dwi = float(wi_arr[end_idx] - wi_arr[start_idx])
            if np.isfinite(dt) and np.isfinite(dnp) and dt > 0.0 and dnp > 0.0:
                qo = dnp / dt
                qw = max(dwp, 0.0) / dt if np.isfinite(dwp) else 0.0
                qwi = max(dwi, 0.0) / dt if np.isfinite(dwi) else 0.0
                wc = qw / (qo + qw) if (qo + qw) > 0.0 else 0.0
                return {
                    "oil_rate": float(round(min(max(qo, 0.0), max_rate), 1)),
                    "water_cut": float(round(min(max(wc, 0.0), max_water_cut), 2)),
                    "water_inj_rate": float(round(min(max(qwi, 0.0), max_rate), 1)),
                }

    return fallback


def prepare_diagnostic_preview_df(mbe_result: MBEResult) -> pd.DataFrame:
    """
    Extract Tab 2 Diagnostic Table Preview columns and enforce ``We = 0.0`` (non-NaN) at ``t = 0``.
    """
    diag = mbe_result.diagnostic_table
    preview_cols = [
        c
        for c in ("time_days", "pressure_psi", "Np_STB", "F", "Et", "We", "X1", "Y1", "X2", "Y2")
        if c in diag.columns
    ]
    preview = diag[preview_cols].copy()
    if "We" in preview.columns:
        we_vals = preview["We"].to_numpy(dtype=np.float64)
        we_vals = np.where(np.isfinite(we_vals), we_vals, 0.0)
        if "time_days" in preview.columns:
            t_vals = preview["time_days"].to_numpy(dtype=np.float64)
            we_vals = np.where((t_vals == 0.0) & (np.abs(we_vals) < 1.0e-12), 0.0, we_vals)
        we_vals = np.where(we_vals == 0.0, 0.0, we_vals)
        preview["We"] = we_vals
    return preview


def sync_replay_state(
    state: MutableMapping[str, Any],
    dataset_name: str,
    well_filter: str,
    max_months: int,
) -> int:
    """
    Synchronize Live Monthly Replay session state when switching datasets or well filters.

    Tracks the active ``(dataset_name, well_filter)`` tuple in ``state["active_dataset"]``.
    When the tuple changes, resets ``state["replay_playing"] = False`` and defaults
    ``state["replay_month"]`` (along with ``replay_step`` and ``replay_slider``) to
    ``max_months``. On subsequent runs, clamps ``replay_month`` into ``[3, max_months]``
    so ``st.slider`` never raises ``StreamlitAPIException (value > max_value)``.
    """
    max_m = max(3, int(max_months))
    active_key = (str(dataset_name), str(well_filter))

    if state.get("active_dataset") != active_key:
        state["active_dataset"] = active_key
        state["replay_playing"] = False
        state["_replay_advance_pending"] = False
        state["_replay_max_months"] = max_m
        state["replay_month"] = max_m
        state["replay_step"] = max_m
        state["replay_slider"] = max_m
        state["replay_dataset_sig"] = f"{dataset_name}::{well_filter}::{max_m}"
        return max_m

    if state.get("_replay_max_months") != max_m:
        state["replay_playing"] = False
        state["_replay_advance_pending"] = False
        state["_replay_max_months"] = max_m

    raw_val = state.get("replay_month", state.get("replay_step", max_m))
    try:
        current_val = int(raw_val)
    except (TypeError, ValueError):
        current_val = max_m

    clamped = min(max(3, current_val), max_m)
    state["replay_month"] = clamped
    state["replay_step"] = clamped
    state["replay_slider"] = clamped
    state["replay_dataset_sig"] = f"{dataset_name}::{well_filter}::{max_m}"
    return clamped


def generate_diagnostic_note(mbe_result: MBEResult) -> str:
    """
    Generate an automated reservoir drive-mechanism diagnostic note from ``mbe_result``.

    Evaluates dynamic drive index shares (DDI, SDI, WDI, CDI), Campbell curve
    slope/trend (F/Et vs. Np), fitted gas-cap ratio ``m``, and goodness of fit ``R²``.
    """
    ddi, sdi, wdi, cdi = _extract_terminal_drive_shares(mbe_result)
    shares = {
        "Solution-Gas / Fluid Expansion (DDI)": ddi,
        "Gas-Cap Segregation (SDI)": sdi,
        "Natural / Injected Water Drive (WDI)": wdi,
        "Pore & Connate Water Compaction (CDI)": cdi,
    }
    ordered = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)
    dominant_name, dominant_val = ordered[0]
    secondary = [f"{name} ({val * 100:.1f}%)" for name, val in ordered[1:] if val >= 0.05]

    diag = mbe_result.diagnostic_table
    y_camp = diag["Y_campbell"].to_numpy(dtype=np.float64) / 1.0e6 if "Y_campbell" in diag.columns else np.array([])
    y_valid = y_camp[np.isfinite(y_camp)]
    campbell_note = ""
    if y_valid.size >= 3:
        if y_valid[-1] > 1.15 * y_valid[0] and wdi >= 0.10:
            campbell_note = (
                " The Campbell curve (F/Et vs. Np) trends upward above fitted N, "
                "confirming active external aquifer influx."
            )
        elif mbe_result.m <= 0.05 and wdi < 0.05:
            campbell_note = (
                " The Campbell curve stays nearly flat around fitted OOIP, "
                "consistent with closed volumetric depletion."
            )

    sec_text = f" Secondary support: {', '.join(secondary)}." if secondary else ""
    return (
        f"**Diagnostic Summary:** Dominant mechanism is **{dominant_name}** at "
        f"**{dominant_val * 100:.1f}%** of terminal reservoir energy "
        f"(fitted OOIP **N = {mbe_result.N_mmstb:,.2f} MMSTB**, gas-cap ratio **m = {mbe_result.m:.4f}**, "
        f"**R² = {mbe_result.R2:.4f}**).{sec_text}{campbell_note}"
    )


@dataclass
class ReplaySlice:
    """
    Snapshot of progressive MBE history matching at a given monthly replay timestep.
    """

    month: int
    total_months: int
    date_label: str
    time_days: float
    np_stb: float
    np_mmstb: float
    pressure_psi: float
    ooip_mmstb: float
    m: float
    r2: float
    ddi: float
    sdi: float
    wdi: float
    cdi: float
    df_slice: pd.DataFrame
    mbe_result: MBEResult

    def to_dict(self) -> dict[str, Any]:
        """Return replay snapshot fields as a dictionary."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def keys(self) -> list[str]:
        """Return dictionary-style keys supported by ``ReplaySlice``."""
        return [f.name for f in fields(self)]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def __getitem__(self, key: str) -> Any:
        if not isinstance(key, str) or not hasattr(self, key):
            raise KeyError(f"Unknown ReplaySlice key: {key!r}")
        return getattr(self, key)


def build_replay_slice(
    df: pd.DataFrame,
    month_idx: int,
    aquifer_model: str = "none",
    fit_m: bool = False,
    aquifer_kwargs: Optional[dict[str, Any]] = None,
    cw: float = 3.0e-6,
    cf: float = 4.0e-6,
    swi: float = 0.20,
    pi: Optional[float] = None,
    boi: Optional[float] = None,
    bgi: Optional[float] = None,
    rsi: Optional[float] = None,
) -> ReplaySlice:
    """
    Slice historical DataFrame to ``month_idx`` months and re-fit the MBE model.

    Used by Live Monthly Replay Mode to watch OOIP convergence and dynamic drive
    indices (DDI, SDI, WDI, CDI) evolve progressively across production history.

    Parameters
    ----------
    df : pd.DataFrame
        Full prepared production + PVT DataFrame.
    month_idx : int
        Replay horizon in months (must satisfy ``3 <= month_idx <= len(df)``).
    aquifer_model : str, default "none"
        Analytical aquifer model identifier.
    fit_m : bool, default False
        Whether to jointly fit gas-cap ratio ``m``.
    aquifer_kwargs : Optional[dict[str, Any]], optional
        Model-specific aquifer parameters. Any array-valued ``t_d`` is sliced to ``month_idx``.
    cw, cf, swi, pi, boi, bgi, rsi
        Compressibilities (psi^-1), saturation, and initial PVT state.

    Returns
    -------
    ReplaySlice
        Structured snapshot containing sliced data, ``MBEResult``, and running KPIs.
    """
    total_months = len(df)
    if total_months < 3:
        raise ValueError(f"At least 3 months are required for replay mode, got {total_months}.")
    if isinstance(month_idx, bool) or not isinstance(month_idx, (int, np.integer)):
        raise TypeError(f"month_idx must be an integer, got {type(month_idx).__name__}.")

    m_idx = int(month_idx)
    if m_idx < 3 or m_idx > total_months:
        raise ValueError(f"month_idx must be between 3 and {total_months}, got {m_idx}.")

    df_slice = df.iloc[:m_idx].copy().reset_index(drop=True)

    sliced_kwargs = dict(aquifer_kwargs) if aquifer_kwargs is not None else {}
    if "t_d" in sliced_kwargs and sliced_kwargs["t_d"] is not None:
        td_full = np.asarray(sliced_kwargs["t_d"], dtype=np.float64)
        sliced_kwargs["t_d"] = td_full[:m_idx]

    mbe_res = fit_mbe_model(
        df=df_slice,
        aquifer_model=aquifer_model,
        fit_m=fit_m,
        aquifer_kwargs=sliced_kwargs,
        cw=cw,
        cf=cf,
        swi=swi,
        pi=pi,
        boi=boi,
        bgi=bgi,
        rsi=rsi,
    )

    np_stb = float(df_slice["Np_STB"].iloc[-1])
    pressure_psi = float(df_slice["pressure_psi"].iloc[-1])
    time_days = float(df_slice["time_days"].iloc[-1]) if "time_days" in df_slice.columns else 0.0

    if "year_month" in df_slice.columns:
        date_label = str(df_slice["year_month"].iloc[-1])
    elif "date" in df_slice.columns:
        dt_val = pd.to_datetime(df_slice["date"].iloc[-1], errors="coerce")
        date_label = dt_val.strftime("%Y-%m-%d") if pd.notna(dt_val) else str(df_slice["date"].iloc[-1])
    else:
        date_label = f"Month {m_idx}"

    ddi, sdi, wdi, cdi = _extract_terminal_drive_shares(mbe_res)

    return ReplaySlice(
        month=m_idx,
        total_months=total_months,
        date_label=date_label,
        time_days=time_days,
        np_stb=np_stb,
        np_mmstb=np_stb / 1.0e6,
        pressure_psi=pressure_psi,
        ooip_mmstb=float(mbe_res.N_mmstb),
        m=float(mbe_res.m),
        r2=float(mbe_res.R2),
        ddi=ddi,
        sdi=sdi,
        wdi=wdi,
        cdi=cdi,
        df_slice=df_slice,
        mbe_result=mbe_res,
    )


def figure_to_png_bytes(
    fig: Figure,
    dpi: int = 300,
    close_fig: bool = True,
) -> bytes:
    """
    Render a Matplotlib ``Figure`` to in-memory 300 DPI PNG bytes.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to serialize.
    dpi : int, default 300
        Output PNG resolution in dots per inch.
    close_fig : bool, default True
        Whether to call ``plt.close(fig)`` inside ``finally`` after rendering.

    Returns
    -------
    bytes
        Raw PNG file bytes suitable for ``st.download_button``.
    """
    if not isinstance(fig, Figure):
        raise TypeError(f"Expected matplotlib.figure.Figure, got {type(fig).__name__}.")
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or dpi <= 0:
        raise ValueError(f"dpi must be a positive number, got {dpi}.")

    buf = io.BytesIO()
    with _MPL_RENDER_LOCK:
        try:
            fig.savefig(
                buf,
                format="png",
                dpi=dpi,
                bbox_inches="tight",
                facecolor=fig.get_facecolor(),
                edgecolor="none",
            )
            return buf.getvalue()
        finally:
            if close_fig:
                plt.close(fig)


def build_excel_report_bytes(
    mbe_result: MBEResult,
    production_df: pd.DataFrame,
    forecast_df: Optional[Union[pd.DataFrame, ForecastResult]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> bytes:
    """
    Generate an in-memory multi-sheet ``.xlsx`` diagnostic workbook via ``export_mbe_report_to_excel``.

    Returns
    -------
    bytes
        Complete Excel workbook bytes ready for ``st.download_button``.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "mbe_diagnostic_report.xlsx"
        saved_path = export_mbe_report_to_excel(
            output_path=out_path,
            mbe_result=mbe_result,
            production_df=production_df,
            forecast_df=forecast_df,
            metadata=metadata,
        )
        return saved_path.read_bytes()


# ============================================================================
# TAB 1 OVERVIEW MATPLOTLIB PLOTS (HEADLESS-SAFE)
# ============================================================================
def plot_production_pressure_overview(df: pd.DataFrame) -> Figure:
    """
    Plot historical cumulative production/injection (MMSTB) and reservoir pressure (psi).
    """
    t_days = df["time_days"].to_numpy(dtype=np.float64)
    p_psi = df["pressure_psi"].to_numpy(dtype=np.float64)
    np_mmstb = df["Np_STB"].to_numpy(dtype=np.float64) / 1.0e6
    wp_mmstb = (
        df["Wp_STB"].to_numpy(dtype=np.float64) / 1.0e6
        if "Wp_STB" in df.columns
        else np.zeros_like(np_mmstb)
    )
    wi_mmstb = (
        df["Wi_STB"].to_numpy(dtype=np.float64) / 1.0e6
        if "Wi_STB" in df.columns
        else np.zeros_like(np_mmstb)
    )

    fig, (ax_vol, ax_p) = plt.subplots(2, 1, figsize=(9.2, 6.0), sharex=True, dpi=SCREEN_DPI)
    fig.patch.set_facecolor("white")

    # Top panel: Cumulative volumes
    ax_vol.plot(t_days, np_mmstb, color="#0072B2", linewidth=2.1, label="Cumulative Oil, Np (MMSTB)")
    if np.any(wp_mmstb > 0.0):
        ax_vol.plot(t_days, wp_mmstb, color="#009E73", linewidth=1.8, linestyle="--", label="Cumulative Water Prod, Wp (MMSTB)")
    if np.any(wi_mmstb > 0.0):
        ax_vol.plot(t_days, wi_mmstb, color="#CC79A7", linewidth=1.8, linestyle="-.", label="Cumulative Water Inj, Wi (MMSTB)")
    ax_vol.set_title("Historical Cumulative Production, Injection & Reservoir Pressure", fontsize=11.5, fontweight="bold", color="#111827")
    ax_vol.set_ylabel("Cumulative Volume (MMSTB)", fontsize=10.0, color="#1F2937")
    ax_vol.grid(True, linestyle="--", linewidth=0.7, color="#D1D5DB", alpha=0.85)
    ax_vol.spines["top"].set_visible(False)
    ax_vol.spines["right"].set_visible(False)
    ax_vol.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Bottom panel: Average reservoir pressure
    mark_step = max(1, t_days.size // 18)
    ax_p.plot(
        t_days,
        p_psi,
        color="#D55E00",
        linewidth=2.1,
        marker="o",
        markersize=4.5,
        markevery=mark_step,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="Reservoir Pressure (psi)",
    )
    ax_p.set_xlabel("Elapsed Production Time (days)", fontsize=10.0, color="#1F2937")
    ax_p.set_ylabel("Pressure (psi)", fontsize=10.0, color="#1F2937")
    ax_p.grid(True, linestyle="--", linewidth=0.7, color="#D1D5DB", alpha=0.85)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.legend(loc="best", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout()
    return fig


def plot_pvt_overview(pvt_df: pd.DataFrame) -> Figure:
    """
    Plot Black-Oil PVT curves (Bo in rb/STB, Rs in SCF/STB, Bg in rb/SCF) vs. Pressure (psi).
    """
    order = np.argsort(pvt_df["P"].to_numpy(dtype=np.float64))
    p_sorted = pvt_df["P"].to_numpy(dtype=np.float64)[order]
    bo_sorted = pvt_df["Bo"].to_numpy(dtype=np.float64)[order]
    rs_sorted = pvt_df["Rs"].to_numpy(dtype=np.float64)[order]
    bg_sorted = pvt_df["Bg"].to_numpy(dtype=np.float64)[order]

    fig, (ax_oil, ax_gas) = plt.subplots(2, 1, figsize=(9.2, 6.0), sharex=True, dpi=SCREEN_DPI)
    fig.patch.set_facecolor("white")

    ax_oil.plot(p_sorted, bo_sorted, color="#1F4E78", linewidth=2.1, label="Oil FVF, Bo (rb/STB)")
    ax_oil.set_title("Black-Oil PVT Behavior vs. Reservoir Pressure", fontsize=11.5, fontweight="bold", color="#111827")
    ax_oil.set_ylabel("Bo (rb/STB)", fontsize=10.0, color="#1F4E78")
    ax_oil.grid(True, linestyle="--", linewidth=0.7, color="#D1D5DB", alpha=0.85)
    ax_oil.spines["top"].set_visible(False)

    ax_rs = ax_oil.twinx()
    ax_rs.plot(p_sorted, rs_sorted, color="#E69F00", linewidth=1.9, linestyle="--", label="Solution GOR, Rs (SCF/STB)")
    ax_rs.set_ylabel("Rs (SCF/STB)", fontsize=10.0, color="#B45309")
    ax_rs.spines["top"].set_visible(False)

    h1, l1 = ax_oil.get_legend_handles_labels()
    h2, l2 = ax_rs.get_legend_handles_labels()
    ax_oil.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    ax_gas.plot(p_sorted, bg_sorted * 1000.0, color="#009E73", linewidth=2.1, label="Gas FVF, Bg (rb/MSCF)")
    ax_gas.set_xlabel("Reservoir Pressure (psi)", fontsize=10.0, color="#1F2937")
    ax_gas.set_ylabel("Bg (rb / 1,000 SCF)", fontsize=10.0, color="#1F2937")
    ax_gas.grid(True, linestyle="--", linewidth=0.7, color="#D1D5DB", alpha=0.85)
    ax_gas.spines["top"].set_visible(False)
    ax_gas.spines["right"].set_visible(False)
    ax_gas.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout()
    return fig


# ============================================================================
# STREAMLIT UI RENDERING HELPERS
# ============================================================================
@st.cache_data(show_spinner=False, max_entries=64)
def _render_cached_screen_png(
    cache_key: tuple[Any, ...],
    _fig_builder: Callable[[], Figure],
) -> bytes:
    """Render and cache lightweight 115 DPI PNG bytes keyed by ``cache_key``."""
    _ = cache_key
    with _MPL_RENDER_LOCK:
        fig = _fig_builder()
        return figure_to_png_bytes(fig, dpi=SCREEN_DPI, close_fig=True)


def _render_figure_with_download(
    fig_or_builder: Union[Figure, Callable[[], Figure]],
    file_name: str,
    button_label: str,
    button_key: str,
    screen_cache_key: Optional[tuple[Any, ...]] = None,
) -> None:
    """
    Display a Matplotlib figure in Streamlit at screen DPI (115), close it immediately,
    and attach a 300 DPI PNG download button.
    """
    if callable(fig_or_builder):
        if screen_cache_key is not None:
            screen_png = _render_cached_screen_png(screen_cache_key, fig_or_builder)
        else:
            with _MPL_RENDER_LOCK:
                fig = fig_or_builder()
                try:
                    screen_png = figure_to_png_bytes(fig, dpi=SCREEN_DPI, close_fig=False)
                finally:
                    plt.close(fig)
        st.image(screen_png, width="stretch")

        def _export_png_bytes() -> bytes:
            with _MPL_RENDER_LOCK:
                export_fig = fig_or_builder()
                return figure_to_png_bytes(export_fig, dpi=EXPORT_DPI, close_fig=True)

        download_data: Union[bytes, Callable[[], bytes]] = _export_png_bytes
    else:
        fig = fig_or_builder
        with _MPL_RENDER_LOCK:
            try:
                screen_png = figure_to_png_bytes(fig, dpi=SCREEN_DPI, close_fig=False)
                download_data = figure_to_png_bytes(fig, dpi=EXPORT_DPI, close_fig=False)
            finally:
                plt.close(fig)
        st.image(screen_png, width="stretch")

    st.download_button(
        label=button_label,
        data=download_data,
        file_name=file_name,
        mime="image/png",
        key=button_key,
        on_click="ignore",
        width="stretch",
    )


def _apply_dataset_defaults_to_state(dataset_name: str) -> None:
    """Update sidebar widget session-state defaults whenever the active dataset changes."""
    if st.session_state.get("_loaded_dataset_defaults") == dataset_name:
        return

    defaults = get_dataset_defaults(dataset_name)
    mapping = {
        "sb_temp_f": defaults["temp_f"],
        "sb_api": defaults["api"],
        "sb_gas_gravity": defaults["gas_gravity"],
        "sb_pi": defaults["pi"],
        "sb_rsi": defaults["rsi"],
        "sb_cw_e6": defaults["cw_e6"],
        "sb_cf_e6": defaults["cf_e6"],
        "sb_swi": defaults["swi"],
        "sb_z_method": defaults["z_method"],
        "sb_use_provided_pvt": defaults["use_provided_pvt"],
        "sb_aquifer_model": defaults["aquifer_model"],
        "sb_fit_m": defaults["fit_m"],
        "sb_k": defaults["k"],
        "sb_phi": defaults["phi"],
        "sb_h": defaults["h"],
        "sb_mu_w": defaults["mu_w"],
        "sb_re": defaults["re"],
        "sb_ra": defaults["ra"],
        "sb_theta": defaults["theta"],
        "sb_veh_geometry": defaults["veh_geometry"],
        "_last_veh_geometry": defaults["veh_geometry"],
        "sb_oil_rate": defaults["oil_rate"],
        "sb_n_months": defaults["n_months"],
        "sb_water_cut": defaults["water_cut"],
        "sb_water_inj_rate": defaults["water_inj_rate"],
        "sb_p_min_psi": defaults["p_min_psi"],
    }
    for key, val in mapping.items():
        st.session_state[key] = val
    st.session_state["_loaded_dataset_defaults"] = dataset_name


def _apply_forecast_defaults_to_state(
    dataset_name: str,
    well_filter: str,
    raw_df: Optional[pd.DataFrame],
    csv_digest: Optional[str] = None,
) -> None:
    """
    Re-initialize Forecast Controls defaults from active dataset rates when
    ``(dataset_name, well_filter)`` or uploaded custom CSV data changes.
    """
    ctx = (str(dataset_name), str(well_filter), csv_digest)
    if st.session_state.get("_loaded_forecast_context") == ctx:
        return

    preset = get_dataset_defaults(dataset_name)
    fc_defaults = compute_dataset_forecast_defaults(
        raw_df,
        fallback_oil_rate=DEFAULT_FALLBACK_OIL_RATE,
        fallback_water_cut=float(preset["water_cut"]),
        fallback_water_inj_rate=float(preset["water_inj_rate"]),
    )
    st.session_state["sb_oil_rate"] = fc_defaults["oil_rate"]
    st.session_state["sb_water_cut"] = fc_defaults["water_cut"]
    st.session_state["sb_water_inj_rate"] = fc_defaults["water_inj_rate"]
    st.session_state["_loaded_forecast_context"] = ctx


def _detect_col(columns: list[str], candidates: tuple[str, ...], fallback_idx: int = 0) -> str:
    """Find the first matching column name (case-insensitive) from ``candidates``."""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return columns[min(fallback_idx, len(columns) - 1)]


def _render_sidebar() -> dict[str, Any]:
    """Render sidebar controls and return the active configuration dictionary."""
    with st.sidebar:
        st.header("Reservoir Configuration")

        dataset_name = st.selectbox(
            "Dataset Selector",
            options=list(DATASET_OPTIONS),
            index=0,
            key="sb_dataset_name",
        )
        _apply_dataset_defaults_to_state(dataset_name)

        well_filter = "Field Total"
        uploaded_csv_bytes: Optional[bytes] = None
        custom_cfg: dict[str, Any] = {
            "is_metric": False,
            "is_cumulative": False,
            "date_col": "date",
            "pressure_col": "pressure",
            "oil_col": "oil",
            "gas_col": "gas",
            "water_col": "water",
            "wi_col": None,
        }

        if dataset_name == "Equinor Volve Field":
            try:
                wells = list_volve_wells()
            except FileNotFoundError:
                wells = ["Field Total"]
            well_filter = st.selectbox(
                "Volve Well Filter",
                options=wells,
                index=0,
                key="sb_volve_well",
                help="Select 'Field Total' or an individual producing wellbore with gauge data.",
            )
        elif dataset_name == "Upload Custom CSV":
            uploaded_file = st.file_uploader(
                "Upload Production CSV",
                type=["csv"],
                key="sb_custom_csv",
                help="CSV containing date, reservoir pressure, and oil/gas/water production volumes.",
            )
            if uploaded_file is not None:
                uploaded_csv_bytes = uploaded_file.getvalue()
                preview_df = pd.read_csv(io.BytesIO(uploaded_csv_bytes), nrows=2)
                cols = list(preview_df.columns)
                with st.expander("Custom CSV Column Mapping", expanded=True):
                    custom_cfg["is_metric"] = st.checkbox("Metric inputs (Sm³, bar)", value=False, key="sb_csv_metric")
                    custom_cfg["is_cumulative"] = st.checkbox("Volumes are cumulative (Np, Gp, Wp)", value=False, key="sb_csv_cum")
                    custom_cfg["date_col"] = st.selectbox(
                        "Date column",
                        cols,
                        index=cols.index(_detect_col(cols, ("date", "DATEPRD", "timestamp"))),
                        key="sb_csv_date",
                    )
                    custom_cfg["pressure_col"] = st.selectbox(
                        "Pressure column",
                        cols,
                        index=cols.index(_detect_col(cols, ("pressure_psi", "pressure", "P"))),
                        key="sb_csv_press",
                    )
                    custom_cfg["oil_col"] = st.selectbox(
                        "Oil column",
                        cols,
                        index=cols.index(_detect_col(cols, ("Np_STB", "oil_vol_STB", "oil", "Np"))),
                        key="sb_csv_oil",
                    )
                    custom_cfg["gas_col"] = st.selectbox(
                        "Gas column",
                        cols,
                        index=cols.index(_detect_col(cols, ("Gp_SCF", "gas_vol_SCF", "gas", "Gp"))),
                        key="sb_csv_gas",
                    )
                    custom_cfg["water_col"] = st.selectbox(
                        "Water prod column",
                        cols,
                        index=cols.index(_detect_col(cols, ("Wp_STB", "water_vol_STB", "water", "Wp"))),
                        key="sb_csv_water",
                    )
                    wi_options = ["<None>"] + cols
                    detected_wi = _detect_col(cols, ("Wi_STB", "water_inj_STB", "wi", "Wi"))
                    wi_default_idx = wi_options.index(detected_wi) if any(
                        c.lower() in {"wi_stb", "water_inj_stb", "wi"} for c in cols
                    ) else 0
                    selected_wi = st.selectbox("Water inj column (optional)", wi_options, index=wi_default_idx, key="sb_csv_wi")
                    custom_cfg["wi_col"] = None if selected_wi == "<None>" else selected_wi

        # Load dataset early so we know if benchmark/CSV PVT columns exist
        raw_df: Optional[pd.DataFrame] = None
        load_error: Optional[str] = None
        try:
            raw_df = load_selected_dataset(
                dataset_name=dataset_name,
                well_filter=well_filter,
                uploaded_csv_bytes=uploaded_csv_bytes,
                **custom_cfg,
            )
        except Exception as exc:
            load_error = str(exc)

        csv_digest = (
            hashlib.sha1(uploaded_csv_bytes).hexdigest()[:12]
            if uploaded_csv_bytes is not None
            else None
        )
        _apply_forecast_defaults_to_state(
            dataset_name=dataset_name,
            well_filter=well_filter,
            raw_df=raw_df,
            csv_digest=csv_digest,
        )
        if raw_df is None and st.session_state.get("active_dataset") != (dataset_name, well_filter):
            st.session_state["replay_playing"] = False
            st.session_state["_replay_advance_pending"] = False
            st.session_state["active_dataset"] = None

        st.divider()
        st.subheader("PVT Parameters")

        pvt_available = raw_df is not None and has_provided_pvt_columns(raw_df)
        if pvt_available:
            use_provided_pvt = st.checkbox(
                "Use provided PVT columns (Bo, Bg, Rs)",
                key="sb_use_provided_pvt",
                help="Uncheck to recalculate Bo, Bg, and Rs using black-oil correlations.",
            )
        else:
            use_provided_pvt = False

        c_pvt1, c_pvt2 = st.columns(2)
        with c_pvt1:
            temp_f = st.number_input("Temp (°F)", min_value=60.0, max_value=450.0, step=5.0, key="sb_temp_f")
            gas_gravity = st.number_input("Gas Gravity γg", min_value=0.50, max_value=1.60, step=0.01, format="%.2f", key="sb_gas_gravity")
            rsi = st.number_input("Initial Rsi (SCF/STB)", min_value=0.0, max_value=5000.0, step=25.0, key="sb_rsi")
            cf_e6 = st.number_input("cf (×10⁻⁶ psi⁻¹)", min_value=0.0, max_value=100.0, step=0.5, key="sb_cf_e6")
        with c_pvt2:
            api = st.number_input("Oil Gravity (°API)", min_value=10.0, max_value=65.0, step=0.5, key="sb_api")
            pi = st.number_input("Initial Pi (psi)", min_value=100.0, max_value=20000.0, step=50.0, key="sb_pi")
            cw_e6 = st.number_input("cw (×10⁻⁶ psi⁻¹)", min_value=0.0, max_value=100.0, step=0.5, key="sb_cw_e6")
            swi = st.number_input("Connate Swi", min_value=0.0, max_value=0.90, step=0.02, format="%.2f", key="sb_swi")

        z_method = st.selectbox(
            "Gas Z-Factor Correlation",
            options=list(Z_METHODS),
            format_func=lambda z: "Papay (Explicit)" if z == "papay" else "Hall-Yarborough (EOS)",
            key="sb_z_method",
        )

        st.divider()
        st.subheader("MBE & Aquifer Controls")

        aquifer_model = st.selectbox(
            "Aquifer Model",
            options=list(AQUIFER_MODELS),
            format_func=lambda m: AQUIFER_MODEL_LABELS[m],
            key="sb_aquifer_model",
        )
        fit_m = st.toggle(
            "Fit Gas Cap Ratio (m)",
            key="sb_fit_m",
            help="Jointly optimize initial gas-cap size ratio m = Vgi / Voi alongside OOIP.",
        )

        veh_geometry = st.session_state.get(
            "sb_veh_geometry",
            st.session_state.get("_last_veh_geometry", "radial_infinite"),
        )
        if aquifer_model == "veh":
            if "sb_veh_geometry" not in st.session_state:
                st.session_state["sb_veh_geometry"] = veh_geometry
            veh_geometry = st.selectbox(
                "VEH Geometry",
                options=list(VEH_GEOMETRIES),
                key="sb_veh_geometry",
            )
            st.session_state["_last_veh_geometry"] = veh_geometry

        show_primary_aq = aquifer_model in {"pot", "carter_tracy", "veh"}
        if show_primary_aq:
            c_aq1, c_aq2 = st.columns(2)
            with c_aq1:
                k = st.number_input("Perm k (md)", min_value=0.1, max_value=20000.0, step=10.0, key="sb_k")
                h = st.number_input("Thickness h (ft)", min_value=1.0, max_value=2000.0, step=5.0, key="sb_h")
                re = st.number_input("Radius r_e (ft)", min_value=50.0, max_value=100000.0, step=100.0, key="sb_re")
                theta = st.number_input("Angle θ (°)", min_value=1.0, max_value=360.0, step=15.0, key="sb_theta")
            with c_aq2:
                phi = st.number_input("Porosity φ", min_value=0.01, max_value=0.50, step=0.01, format="%.2f", key="sb_phi")
                mu_w = st.number_input("Water μw (cp)", min_value=0.05, max_value=20.0, step=0.05, format="%.2f", key="sb_mu_w")
                ra = st.number_input(
                    "Outer r_a (ft)",
                    min_value=100.0,
                    max_value=500000.0,
                    step=250.0,
                    key="sb_ra",
                )
        else:
            with st.expander("Aquifer Diffusivity & Geometry (for Tab 3 Comparison)", expanded=False):
                c_aq1, c_aq2 = st.columns(2)
                with c_aq1:
                    k = st.number_input("Perm k (md)", min_value=0.1, max_value=20000.0, step=10.0, key="sb_k")
                    h = st.number_input("Thickness h (ft)", min_value=1.0, max_value=2000.0, step=5.0, key="sb_h")
                    re = st.number_input("Radius r_e (ft)", min_value=50.0, max_value=100000.0, step=100.0, key="sb_re")
                    theta = st.number_input("Angle θ (°)", min_value=1.0, max_value=360.0, step=15.0, key="sb_theta")
                with c_aq2:
                    phi = st.number_input("Porosity φ", min_value=0.01, max_value=0.50, step=0.01, format="%.2f", key="sb_phi")
                    mu_w = st.number_input("Water μw (cp)", min_value=0.05, max_value=20.0, step=0.05, format="%.2f", key="sb_mu_w")
                    ra = st.number_input("Outer r_a (ft)", min_value=100.0, max_value=500000.0, step=250.0, key="sb_ra")
                    if "sb_veh_geometry" not in st.session_state:
                        st.session_state["sb_veh_geometry"] = veh_geometry
                    veh_geometry = st.selectbox("Comparison VEH Geometry", options=list(VEH_GEOMETRIES), key="sb_veh_geometry")
                    st.session_state["_last_veh_geometry"] = veh_geometry

        # Display theoretical analytical aquifer constants for reference
        ct_val = (cw_e6 + cf_e6) * 1.0e-6
        if ct_val > 0.0:
            b_theo = radial_aquifer_constant(phi=phi, ct=ct_val, re=re, h=h, theta=theta)
            if ra >= re:
                wi_aq = pot_aquifer_initial_water(ra=ra, re=re, h=h, phi=phi)
                st.caption(f"Theoretical B ≈ {b_theo:,.1f} rb/psi | Aquifer Wi ≈ {wi_aq / 1e6:,.2f} MMrb")
            else:
                st.caption(f"Theoretical B ≈ {b_theo:,.1f} rb/psi")
        st.caption(
            "Geometric inputs (k, φ, μw, ct, re) govern dimensionless time tD; "
            "the history-matching optimizer fits effective B freely from production history."
        )

        st.divider()
        st.subheader("Forecast Controls")

        oil_rate = st.number_input("Constant Oil Rate (STB/day)", min_value=0.0, max_value=500000.0, step=250.0, key="sb_oil_rate")
        n_months = st.slider("Forecast Horizon (months)", min_value=12, max_value=60, step=1, key="sb_n_months")
        c_fc1, c_fc2 = st.columns(2)
        with c_fc1:
            water_cut = st.number_input("Water Cut (frac)", min_value=0.0, max_value=0.95, step=0.05, format="%.2f", key="sb_water_cut")
        with c_fc2:
            water_inj_rate = st.number_input("Water Inj (STB/day)", min_value=0.0, max_value=500000.0, step=250.0, key="sb_water_inj_rate")
        p_min_psi = st.number_input("Abandonment Floor P_min (psi)", min_value=50.0, max_value=10000.0, step=50.0, key="sb_p_min_psi")

    return {
        "dataset_name": dataset_name,
        "well_filter": well_filter,
        "csv_digest": csv_digest,
        "raw_df": raw_df,
        "load_error": load_error,
        "use_provided_pvt": use_provided_pvt,
        "temp_f": float(temp_f),
        "api": float(api),
        "gas_gravity": float(gas_gravity),
        "pi": float(pi),
        "rsi": float(rsi),
        "cw": float(cw_e6) * 1.0e-6,
        "cf": float(cf_e6) * 1.0e-6,
        "swi": float(swi),
        "z_method": z_method,
        "aquifer_model": aquifer_model,
        "fit_m": bool(fit_m),
        "k": float(k),
        "phi": float(phi),
        "h": float(h),
        "mu_w": float(mu_w),
        "re": float(re),
        "ra": float(ra),
        "theta": float(theta),
        "veh_geometry": veh_geometry,
        "oil_rate": float(oil_rate),
        "n_months": int(n_months),
        "water_cut": float(water_cut),
        "water_inj_rate": float(water_inj_rate),
        "p_min_psi": float(p_min_psi),
    }


def _render_kpi_strip(mbe_result: MBEResult, prod_df: pd.DataFrame) -> None:
    """Render the two-row, 3-column KPI metric grid."""
    np_last = float(prod_df["Np_STB"].iloc[-1])
    rf_pct = 100.0 * np_last / mbe_result.N if mbe_result.N > 0.0 else 0.0

    aq_display = (
        f"{mbe_result.aquifer_constant:,.2f} {mbe_result.aquifer_constant_unit}".strip()
        if mbe_result.aquifer_model != "none"
        else "0.00 (Volumetric)"
    )
    rmse_display = f"{mbe_result.RMSE:,.0f}" if mbe_result.RMSE >= 1000.0 else f"{mbe_result.RMSE:,.2f}"
    rf_display = f"{rf_pct:.2f}%" if (mbe_result.N >= 1.0 and rf_pct <= 200.0) else "N/A (Aq-Dominated)"

    row1 = st.columns(3)
    row1[0].metric("Fitted OOIP (MMSTB)", f"{mbe_result.N_mmstb:,.2f}", border=True)
    row1[1].metric("Gas Cap Ratio (m)", f"{mbe_result.m:.4f}", border=True)
    row1[2].metric("Aquifer Constant", aq_display, border=True)

    row2 = st.columns(3)
    row2[0].metric("Fit R²", f"{mbe_result.R2:.4f}", border=True)
    row2[1].metric("RMSE (rb)", rmse_display, border=True)
    row2[2].metric("Recovery Factor (%)", rf_display, border=True)


def _render_tab1_overview(
    prod_df: pd.DataFrame,
    pvt_df: pd.DataFrame,
    analysis_sig: tuple[Any, ...],
) -> None:
    """Tab 1 — Production & PVT Overview."""
    col1, col2 = st.columns(2)
    with col1:
        _render_figure_with_download(
            lambda: plot_production_pressure_overview(prod_df),
            file_name="production_pressure_overview.png",
            button_label="Download Overview (PNG)",
            button_key="dl_tab1_prod",
            screen_cache_key=("tab1_prod", analysis_sig[0]),
        )
    with col2:
        _render_figure_with_download(
            lambda: plot_pvt_overview(pvt_df),
            file_name="pvt_overview.png",
            button_label="Download PVT (PNG)",
            button_key="dl_tab1_pvt",
            screen_cache_key=("tab1_pvt", analysis_sig[:2]),
        )

    with st.expander("Monthly Production & Pressure DataFrame", expanded=False):
        st.dataframe(prod_df, width="stretch", hide_index=True)

    with st.expander("Black-Oil PVT & Expansion Table (Eo, Eg, Ef,w)", expanded=False):
        st.dataframe(pvt_df, width="stretch", hide_index=True)


def _render_tab2_diagnostics(
    mbe_result: MBEResult,
    analysis_sig: tuple[Any, ...],
) -> None:
    """Tab 2 — Havlena-Odeh & Campbell Diagnostics."""
    st.info(generate_diagnostic_note(mbe_result))

    col1, col2 = st.columns(2)
    with col1:
        _render_figure_with_download(
            lambda: plot_havlena_odeh_gas_cap(mbe_result),
            file_name="havlena_odeh_gas_cap.png",
            button_label="Download Plot 1 (PNG)",
            button_key="dl_tab2_ho1",
            screen_cache_key=("tab2_ho1", analysis_sig),
        )
    with col2:
        _render_figure_with_download(
            lambda: plot_havlena_odeh_water_drive(mbe_result),
            file_name="havlena_odeh_water_drive.png",
            button_label="Download Plot 2 (PNG)",
            button_key="dl_tab2_ho2",
            screen_cache_key=("tab2_ho2", analysis_sig),
        )

    col3, col4 = st.columns([2, 1])
    with col3:
        _render_figure_with_download(
            lambda: plot_campbell(mbe_result),
            file_name="campbell_diagnostic.png",
            button_label="Download Campbell (PNG)",
            button_key="dl_tab2_campbell",
            screen_cache_key=("tab2_campbell", analysis_sig),
        )
    with col4:
        st.markdown("#### Diagnostic Table Preview")
        preview_df = prepare_diagnostic_preview_df(mbe_result)
        st.dataframe(
            preview_df,
            width="stretch",
            hide_index=True,
            height=340,
            column_config=(
                {"We": st.column_config.NumberColumn("We", format="%,.1f")}
                if "We" in preview_df.columns
                else None
            ),
        )


def _render_tab3_drives_and_aquifers(
    mbe_result: MBEResult,
    prepared_df: pd.DataFrame,
    cfg: dict[str, Any],
    pvt_ref_kwargs: dict[str, Optional[float]],
    analysis_sig: tuple[Any, ...],
) -> None:
    """Tab 3 — Dynamic Drive Indices & Aquifer Comparison."""
    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        x_choice = st.radio(
            "Drive Indices Horizontal Axis",
            options=["time_days", "Np_MMSTB"],
            horizontal=True,
            key="tab3_di_xcol",
        )
        _render_figure_with_download(
            lambda: plot_drive_indices(mbe_result, x_col=x_choice),
            file_name="dynamic_drive_indices.png",
            button_label="Download Drive Indices (PNG)",
            button_key="dl_tab3_di",
            screen_cache_key=("tab3_di", analysis_sig, x_choice),
        )

    comparison_df, influx_by_model = run_aquifer_comparison(
        df=prepared_df,
        fit_m=cfg["fit_m"],
        cw=cfg["cw"],
        cf=cfg["cf"],
        swi=cfg["swi"],
        k=cfg["k"],
        phi=cfg["phi"],
        mu_w=cfg["mu_w"],
        re=cfg["re"],
        ra=cfg["ra"],
        theta=cfg["theta"],
        veh_geometry=cfg["veh_geometry"],
        pi=pvt_ref_kwargs["pi"],
        boi=pvt_ref_kwargs["boi"],
        bgi=pvt_ref_kwargs["bgi"],
        rsi=pvt_ref_kwargs["rsi"],
    )

    with col_right:
        t_days = prepared_df["time_days"].to_numpy(dtype=np.float64)
        _render_figure_with_download(
            lambda: plot_aquifer_comparison(t_days, influx_by_model),
            file_name="aquifer_model_comparison.png",
            button_label="Download Aquifer Plot (PNG)",
            button_key="dl_tab3_aq",
            screen_cache_key=("tab3_aq", analysis_sig),
        )

    st.markdown("#### Multi-Model MBE & Aquifer Fit Comparison")
    display_cols = ["Model", "OOIP (MMSTB)", "Gas Cap Ratio (m)", "Aquifer Constant", "Unit", "R²", "RMSE"]
    st.dataframe(
        comparison_df[display_cols].style.format(
            {
                "OOIP (MMSTB)": "{:,.2f}",
                "Gas Cap Ratio (m)": "{:.4f}",
                "Aquifer Constant": "{:,.4f}",
                "R²": "{:.4f}",
                "RMSE": "{:,.1f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


@st.cache_data(show_spinner=False)
def _cached_forecast_pressure(
    df: pd.DataFrame,
    _mbe_result: MBEResult,
    mbe_sig: tuple[float, float, str, float],
    temp_f: float,
    api: float,
    gas_gravity: float,
    oil_rate_stb_day: float,
    n_months: int,
    pi: float,
    pb: float,
    rsi: float,
    cw: float,
    cf: float,
    swi: float,
    z_method: str,
    water_cut: float,
    water_injection_rate_stb_day: float,
    p_min_psi: float,
    aquifer_kwargs: dict[str, Any],
) -> ForecastResult:
    """Cached forecast wrapper keyed by MBE fit signature and forecast parameters."""
    _ = mbe_sig
    return forecast_pressure(
        df=df,
        mbe_result=_mbe_result,
        temp_f=temp_f,
        api=api,
        gas_gravity=gas_gravity,
        oil_rate_stb_day=oil_rate_stb_day,
        n_months=n_months,
        pi=pi,
        pb=pb,
        rsi=rsi,
        cw=cw,
        cf=cf,
        swi=swi,
        z_method=z_method,
        water_cut=water_cut,
        water_injection_rate_stb_day=water_injection_rate_stb_day,
        p_min_psi=p_min_psi,
        aquifer_kwargs=aquifer_kwargs,
    )


@st.cache_data(show_spinner=False)
def _cached_replay_slice(
    df: pd.DataFrame,
    month_idx: int,
    aquifer_model: str,
    fit_m: bool,
    aquifer_kwargs: dict[str, Any],
    cw: float,
    cf: float,
    swi: float,
    pi: Optional[float],
    boi: Optional[float],
    bgi: Optional[float],
    rsi: Optional[float],
) -> ReplaySlice:
    """Cached wrapper around ``build_replay_slice`` for smooth interactive replay."""
    return build_replay_slice(
        df=df,
        month_idx=month_idx,
        aquifer_model=aquifer_model,
        fit_m=fit_m,
        aquifer_kwargs=aquifer_kwargs,
        cw=cw,
        cf=cf,
        swi=swi,
        pi=pi,
        boi=boi,
        bgi=bgi,
        rsi=rsi,
    )


def _render_tab4_forecast_and_export(
    mbe_result: MBEResult,
    prepared_df: pd.DataFrame,
    cfg: dict[str, Any],
    aq_kwargs: dict[str, Any],
    pvt_ref_kwargs: dict[str, Optional[float]],
    analysis_sig: tuple[Any, ...],
) -> None:
    """Tab 4 — Pressure Forecast & Multi-Sheet Excel Export."""
    pi_fc = pvt_ref_kwargs["pi"] if pvt_ref_kwargs["pi"] is not None else float(prepared_df["pressure_psi"].iloc[0])
    rsi_fc = pvt_ref_kwargs["rsi"] if pvt_ref_kwargs["rsi"] is not None else float(prepared_df["Rs_SCF_STB"].iloc[0])
    pb_val = float(standing_bubble_point_pressure(rsi_fc, cfg["temp_f"], cfg["api"], cfg["gas_gravity"]))

    forecast_res: Optional[ForecastResult] = None
    try:
        mbe_sig = (
            float(mbe_result.N),
            float(mbe_result.m),
            str(mbe_result.aquifer_model),
            float(mbe_result.aquifer_constant),
        )
        forecast_res = _cached_forecast_pressure(
            df=prepared_df,
            _mbe_result=mbe_result,
            mbe_sig=mbe_sig,
            temp_f=cfg["temp_f"],
            api=cfg["api"],
            gas_gravity=cfg["gas_gravity"],
            oil_rate_stb_day=cfg["oil_rate"],
            n_months=cfg["n_months"],
            pi=pi_fc,
            pb=pb_val,
            rsi=rsi_fc,
            cw=cfg["cw"],
            cf=cfg["cf"],
            swi=cfg["swi"],
            z_method=cfg["z_method"],
            water_cut=cfg["water_cut"],
            water_injection_rate_stb_day=cfg["water_inj_rate"],
            p_min_psi=cfg["p_min_psi"],
            aquifer_kwargs=aq_kwargs,
        )
    except ValueError as exc:
        st.warning(f"Pressure forecast could not converge with current settings: {exc}")

    if forecast_res is not None:
        fc_kpis = st.columns(4)
        fc_kpis[0].metric("Final Forecast Pressure", f"{forecast_res.final_pressure_psi:,.1f} psi", border=True)
        fc_kpis[1].metric("Final Cumulative Oil", f"{forecast_res.final_np_stb / 1e6:,.2f} MMSTB", border=True)
        fc_rf_str = (
            f"{forecast_res.final_recovery_factor_pct:.2f}%"
            if (forecast_res.N >= 1.0 and forecast_res.final_recovery_factor_pct <= 200.0)
            else "N/A"
        )
        fc_kpis[2].metric("Final Recovery Factor", fc_rf_str, border=True)
        aband_str = (
            f"Month {forecast_res.abandonment_month}"
            if forecast_res.abandonment_reached
            else "Not Reached"
        )
        fc_kpis[3].metric("Abandonment Floor", aband_str, border=True)

        _render_figure_with_download(
            lambda: plot_pressure_forecast(
                history_df=prepared_df,
                forecast_result=forecast_res,
                pb_psi=pb_val if pb_val > 0.0 else None,
                p_min_psi=cfg["p_min_psi"],
                time_unit="months",
            ),
            file_name="pressure_depletion_forecast.png",
            button_label="Download Forecast (PNG)",
            button_key="dl_tab4_forecast",
            screen_cache_key=(
                "tab4_fc",
                analysis_sig,
                cfg["oil_rate"],
                cfg["n_months"],
                cfg["water_cut"],
                cfg["water_inj_rate"],
                cfg["p_min_psi"],
            ),
        )

        with st.expander("Monthly Pressure Forecast Table", expanded=True):
            st.dataframe(forecast_res.forecast_df, width="stretch", hide_index=True)

    metadata = {
        "dataset_name": (
            f"{cfg['dataset_name']} ({cfg['well_filter']})"
            if cfg["dataset_name"] == "Equinor Volve Field"
            else cfg["dataset_name"]
        ),
        "temp_f": cfg["temp_f"],
        "api": cfg["api"],
        "gas_gravity": cfg["gas_gravity"],
        "pi_psi": pi_fc,
        "rsi_scf_stb": rsi_fc,
        "z_method": cfg["z_method"],
        "oil_rate_stb_day": cfg["oil_rate"],
        "forecast_months": cfg["n_months"],
        "water_cut": cfg["water_cut"],
        "water_injection_rate_stb_day": cfg["water_inj_rate"],
        "p_min_psi": cfg["p_min_psi"],
    }
    st.download_button(
        label="Download Excel Report (.xlsx)",
        data=lambda: build_excel_report_bytes(
            mbe_result=mbe_result,
            production_df=prepared_df,
            forecast_df=forecast_res,
            metadata=metadata,
        ),
        file_name="mbe_aquifer_diagnostic_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="dl_tab4_excel",
        on_click="ignore",
        type="primary",
        width="stretch",
    )


def _start_replay(total_months: int) -> None:
    """Callback to start/resume progressive monthly replay."""
    current = int(st.session_state.get("replay_month", total_months))
    if current >= total_months:
        st.session_state["replay_month"] = 3
        st.session_state["replay_step"] = 3
        st.session_state["replay_slider"] = 3
    st.session_state["replay_playing"] = True
    st.session_state["_replay_advance_pending"] = False


def _pause_replay() -> None:
    """Callback to pause monthly replay."""
    st.session_state["replay_playing"] = False
    st.session_state["_replay_advance_pending"] = False


def _reset_replay() -> None:
    """Callback to reset replay back to Month 3."""
    st.session_state["replay_playing"] = False
    st.session_state["_replay_advance_pending"] = False
    st.session_state["replay_month"] = 3
    st.session_state["replay_step"] = 3
    st.session_state["replay_slider"] = 3


def _step_replay(total_months: int, step_size: int) -> None:
    """Callback to advance replay by ``step_size`` months in a single rerun."""
    current = int(st.session_state.get("replay_month", 3))
    new_step = min(total_months, current + int(step_size))
    st.session_state["replay_playing"] = False
    st.session_state["_replay_advance_pending"] = False
    st.session_state["replay_month"] = new_step
    st.session_state["replay_step"] = new_step
    st.session_state["replay_slider"] = new_step


def _on_replay_slider_change() -> None:
    """Callback when user manually drags the replay timestep slider."""
    val = int(st.session_state["replay_slider"])
    st.session_state["replay_playing"] = False
    st.session_state["_replay_advance_pending"] = False
    st.session_state["replay_month"] = val
    st.session_state["replay_step"] = val


def _render_tab5_replay(
    prepared_df: pd.DataFrame,
    cfg: dict[str, Any],
    aq_kwargs: dict[str, Any],
    pvt_ref_kwargs: dict[str, Optional[float]],
    analysis_sig: tuple[Any, ...],
) -> None:
    """Tab 5 — Live Monthly Replay Mode."""
    total_months = len(prepared_df)
    sync_replay_state(st.session_state, cfg["dataset_name"], cfg["well_filter"], total_months)

    ctrl_cols = st.columns([1.0, 1.0, 1.0, 1.3, 1.4], vertical_alignment="bottom")
    with ctrl_cols[3]:
        replay_delay = st.selectbox(
            "Step Speed",
            options=list(REPLAY_SPEED_OPTIONS),
            index=REPLAY_SPEED_OPTIONS.index(DEFAULT_REPLAY_DELAY_SEC),
            format_func=lambda s: f"{s:.2f} s/month",
            key="sb_replay_speed",
        )
    with ctrl_cols[4]:
        step_size = int(
            st.selectbox(
                "Step Size (months)",
                options=list(REPLAY_STEP_SIZE_OPTIONS),
                index=0,
                key="sb_replay_step_size",
            )
        )

    if st.session_state.get("_replay_advance_pending", False):
        st.session_state["_replay_advance_pending"] = False
        next_step = int(st.session_state["replay_month"]) + step_size
        if next_step >= total_months:
            st.session_state["replay_month"] = total_months
            st.session_state["replay_step"] = total_months
            st.session_state["replay_playing"] = False
        else:
            st.session_state["replay_month"] = next_step
            st.session_state["replay_step"] = next_step

    current_step = sync_replay_state(st.session_state, cfg["dataset_name"], cfg["well_filter"], total_months)

    with ctrl_cols[0]:
        if st.session_state["replay_playing"]:
            st.button("⏸ Pause", on_click=_pause_replay, key="btn_replay_pause", width="stretch")
        else:
            st.button("▶ Play", on_click=_start_replay, args=(total_months,), key="btn_replay_play", type="primary", width="stretch")
    with ctrl_cols[1]:
        st.button("↺ Reset", on_click=_reset_replay, key="btn_replay_reset", width="stretch")
    with ctrl_cols[2]:
        step_inc_disabled = current_step >= total_months
        st.button(
            f"Step +{step_size}",
            on_click=_step_replay,
            args=(total_months, step_size),
            disabled=step_inc_disabled,
            key="btn_replay_step_plus",
            width="stretch",
        )

    if total_months > 3:
        st.session_state["replay_slider"] = current_step
        st.slider(
            "Replay Timestep (Month)",
            min_value=3,
            max_value=total_months,
            key="replay_slider",
            on_change=_on_replay_slider_change,
        )
    else:
        st.info("Dataset has 3 timesteps (Month 3 of 3).")

    snap = _cached_replay_slice(
        df=prepared_df,
        month_idx=current_step,
        aquifer_model=cfg["aquifer_model"],
        fit_m=cfg["fit_m"],
        aquifer_kwargs=aq_kwargs,
        cw=cfg["cw"],
        cf=cfg["cf"],
        swi=cfg["swi"],
        pi=pvt_ref_kwargs["pi"],
        boi=pvt_ref_kwargs["boi"],
        bgi=pvt_ref_kwargs["bgi"],
        rsi=pvt_ref_kwargs["rsi"],
    )

    st.caption(f"Replaying **Month {snap.month} / {snap.total_months}** ({snap.date_label} | t = {snap.time_days:,.0f} days)")

    rk = st.columns(4)
    rk[0].metric("Running Np (MMSTB)", f"{snap.np_mmstb:,.2f}", border=True)
    rk[1].metric("Reservoir Pressure (psi)", f"{snap.pressure_psi:,.1f}", border=True)
    rk[2].metric("Running Fitted OOIP (MMSTB)", f"{snap.ooip_mmstb:,.2f}", border=True)
    rk[3].metric("Water Drive Index (WDI)", f"{snap.wdi * 100:.1f}%", border=True)

    c_r1, c_r2 = st.columns(2)
    with c_r1:
        _render_figure_with_download(
            (
                (lambda: plot_havlena_odeh_water_drive(snap.mbe_result, title=f"Replay Month {snap.month}: Havlena-Odeh Water-Drive"))
                if cfg["aquifer_model"] != "none"
                else (lambda: plot_havlena_odeh_gas_cap(snap.mbe_result, title=f"Replay Month {snap.month}: Havlena-Odeh Gas-Cap"))
            ),
            file_name=f"replay_month_{snap.month}_havlena_odeh.png",
            button_label="Download Plot 2 (PNG)" if cfg["aquifer_model"] != "none" else "Download Plot 1 (PNG)",
            button_key="dl_tab5_ho",
            screen_cache_key=("tab5_ho", analysis_sig, snap.month),
        )
    with c_r2:
        _render_figure_with_download(
            lambda: plot_campbell(snap.mbe_result, title=f"Replay Month {snap.month}: Campbell Curve"),
            file_name=f"replay_month_{snap.month}_campbell.png",
            button_label="Download Campbell (PNG)",
            button_key="dl_tab5_campbell",
            screen_cache_key=("tab5_campbell", analysis_sig, snap.month),
        )

    _render_figure_with_download(
        lambda: plot_drive_indices(snap.mbe_result, title=f"Replay Month {snap.month}: Dynamic Drive Indices"),
        file_name=f"replay_month_{snap.month}_drive_indices.png",
        button_label="Download Drive Indices (PNG)",
        button_key="dl_tab5_di",
        screen_cache_key=("tab5_di", analysis_sig, snap.month),
    )

    if st.session_state["replay_playing"] and current_step < total_months:
        time.sleep(float(replay_delay))
        st.session_state["_replay_advance_pending"] = True
        st.rerun()


# ============================================================================
# APPLICATION ENTRYPOINT
# ============================================================================
def main() -> None:
    """Render the Material Balance & Analytical Aquifer Diagnostics Streamlit dashboard."""
    st.set_page_config(
        page_title="MBE & Aquifer Diagnostics",
        page_icon="🛢️",
        layout="wide",
    )

    st.title("Material Balance & Analytical Aquifer Diagnostics")
    st.caption(
        "Havlena-Odeh reservoir diagnostics, unsteady-state aquifer influx modeling "
        "(Pot, Schilthuis, Carter-Tracy, Van Everdingen-Hurst), dynamic drive indices, and pressure forecasting."
    )

    cfg = _render_sidebar()

    if cfg["load_error"] is not None or cfg["raw_df"] is None:
        st.info(cfg["load_error"] or "Select a valid dataset in the sidebar to begin analysis.")
        return

    raw_df = cfg["raw_df"]

    try:
        prepared_df, pvt_df, pvt_ref_kwargs = prepare_pvt_and_mbe_inputs(
            df=raw_df,
            temp_f=cfg["temp_f"],
            api=cfg["api"],
            gas_gravity=cfg["gas_gravity"],
            pi=cfg["pi"],
            rsi=cfg["rsi"],
            cw=cfg["cw"],
            cf=cfg["cf"],
            swi=cfg["swi"],
            z_method=cfg["z_method"],
            use_provided_pvt=cfg["use_provided_pvt"],
        )
        aq_kwargs = build_aquifer_kwargs(
            cfg["aquifer_model"],
            pi=pvt_ref_kwargs["pi"],
            cw=cfg["cw"],
            cf=cfg["cf"],
            k=cfg["k"],
            phi=cfg["phi"],
            mu_w=cfg["mu_w"],
            re=cfg["re"],
            ra=cfg["ra"],
            theta=cfg["theta"],
            veh_geometry=cfg["veh_geometry"],
        )
        mbe_result = fit_selected_mbe_model(
            df=prepared_df,
            aquifer_model=cfg["aquifer_model"],
            fit_m=cfg["fit_m"],
            aquifer_kwargs=aq_kwargs,
            cw=cfg["cw"],
            cf=cfg["cf"],
            swi=cfg["swi"],
            pi=pvt_ref_kwargs["pi"],
            boi=pvt_ref_kwargs["boi"],
            bgi=pvt_ref_kwargs["bgi"],
            rsi=pvt_ref_kwargs["rsi"],
        )
    except Exception as exc:
        st.error(f"MBE calculation error: {exc}")
        return

    sync_replay_state(st.session_state, cfg["dataset_name"], cfg["well_filter"], len(prepared_df))

    dataset_sig = (
        cfg["dataset_name"],
        cfg["well_filter"],
        cfg.get("csv_digest"),
        len(prepared_df),
        float(prepared_df["Np_STB"].iloc[-1]),
        float(prepared_df["Np_STB"].sum()),
        float(prepared_df["pressure_psi"].mean()),
    )
    pvt_sig = (
        cfg["use_provided_pvt"],
        cfg["temp_f"],
        cfg["api"],
        cfg["gas_gravity"],
        cfg["pi"],
        cfg["rsi"],
        cfg["cw"],
        cfg["cf"],
        cfg["swi"],
        cfg["z_method"],
    )
    analysis_sig: tuple[Any, ...] = (
        dataset_sig,
        pvt_sig,
        cfg["aquifer_model"],
        cfg["fit_m"],
        cfg["k"],
        cfg["phi"],
        cfg["mu_w"],
        cfg["re"],
        cfg["ra"],
        cfg["theta"],
        cfg["veh_geometry"],
    )

    _render_kpi_strip(mbe_result, prepared_df)
    st.divider()

    tabs = st.tabs(
        [
            "Overview",
            "Havlena–Odeh & Campbell",
            "Drive & Aquifers",
            "Forecast & Export",
            "Live Replay",
        ]
    )

    with tabs[0]:
        _render_tab1_overview(prepared_df, pvt_df, analysis_sig)
    with tabs[1]:
        _render_tab2_diagnostics(mbe_result, analysis_sig)
    with tabs[2]:
        _render_tab3_drives_and_aquifers(mbe_result, prepared_df, cfg, pvt_ref_kwargs, analysis_sig)
    with tabs[3]:
        _render_tab4_forecast_and_export(mbe_result, prepared_df, cfg, aq_kwargs, pvt_ref_kwargs, analysis_sig)
    with tabs[4]:
        _render_tab5_replay(prepared_df, cfg, aq_kwargs, pvt_ref_kwargs, analysis_sig)


if __name__ == "__main__":
    main()
