"""
Automated Multi-Sheet Excel Report Generator for Material Balance & Forecasting.

Exports formatted diagnostic workbooks (``.xlsx``) via ``openpyxl`` containing:
1. ``Summary KPIs``       : Dataset metadata, fitted OOIP (STB & MMSTB), m, aquifer constant, R², RMSE, RF%, and final/abandonment pressure.
2. ``MBE & Diagnostics``  : Timestep pressure, Np, F, F_model, Eo, Eg, Ef,w, Et, We, Havlena-Odeh, and Campbell diagnostics.
3. ``Drive Indices``      : Dynamic drive indices (DDI, SDI, WDI, CDI) and unity sum check.
4. ``Pressure Forecast``  : Optional future monthly pressure depletion forecast table.
"""

from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet
import pandas as pd

from engine.forecast import ForecastResult
from engine.mbe import MBEResult, _resolve_column, _resolve_time_days

# Styling palette
_HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
_ZEBRA_FILL = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_BODY_FONT = Font(name="Calibri", size=10, color="111827")
_BOLD_BODY_FONT = Font(name="Calibri", size=10, bold=True, color="111827")
_THIN_SIDE = Side(border_style="thin", color="D1D5DB")
_CELL_BORDER = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)

_ALIGN_HEADER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_ALIGN_LEFT = Alignment(horizontal="left", vertical="center")
_ALIGN_RIGHT = Alignment(horizontal="right", vertical="center")
_ALIGN_CENTER = Alignment(horizontal="center", vertical="center")

# Standard Excel number formats
FMT_INT = "#,##0"
FMT_DEC2 = "0.00"
FMT_DEC4 = "0.0000"


def _clean_cell_value(val: Any) -> Any:
    """Convert NumPy/pandas values into OpenPyXL-safe Python primitives (NaN -> None)."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if np.isfinite(fval) else None
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.strftime("%Y-%m-%d")
    if isinstance(val, str):
        return val
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return str(val)


def _format_display_len(val: Any, num_format: Optional[str]) -> int:
    """Estimate rendered character width for auto-sizing worksheet columns."""
    if val is None:
        return 0
    if isinstance(val, bool):
        return 5
    if isinstance(val, (int, float)):
        if num_format == FMT_INT:
            return len(f"{val:,.0f}")
        if num_format == FMT_DEC2:
            return len(f"{val:.2f}")
        if num_format == FMT_DEC4:
            return len(f"{val:.4f}")
        return len(str(val))
    return len(str(val))


def _style_and_write_table(
    ws: Worksheet,
    headers: list[str],
    rows: list[list[Any]],
    col_formats: list[Optional[str]],
    col_alignments: Optional[list[Alignment]] = None,
    bold_first_col: bool = False,
) -> None:
    """Write header + data rows to ``ws`` with borders, number formats, frozen header, and auto-widths."""
    ws.append(headers)
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.border = _CELL_BORDER
        cell.alignment = _ALIGN_HEADER

    max_widths = [len(str(h)) for h in headers]

    for row_offset, row_vals in enumerate(rows, start=2):
        cleaned_row = [_clean_cell_value(v) for v in row_vals]
        ws.append(cleaned_row)
        use_zebra = (row_offset % 2) == 1

        for col_idx, val in enumerate(cleaned_row, start=1):
            cell = ws.cell(row=row_offset, column=col_idx)
            cell.font = _BOLD_BODY_FONT if (bold_first_col and col_idx == 1) else _BODY_FONT
            cell.border = _CELL_BORDER
            if use_zebra:
                cell.fill = _ZEBRA_FILL

            fmt = col_formats[col_idx - 1]
            if fmt is not None and isinstance(val, (int, float)) and not isinstance(val, bool):
                cell.number_format = fmt

            if col_alignments is not None:
                cell.alignment = col_alignments[col_idx - 1]
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                cell.alignment = _ALIGN_RIGHT
            elif isinstance(val, bool):
                cell.alignment = _ALIGN_CENTER
            else:
                cell.alignment = _ALIGN_LEFT

            disp_len = _format_display_len(val, fmt)
            if disp_len > max_widths[col_idx - 1]:
                max_widths[col_idx - 1] = disp_len

    for col_idx, width in enumerate(max_widths, start=1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = min(max(width + 4, 12), 42)


def _extract_optional_series(df: pd.DataFrame, candidates: tuple[str, ...]) -> Optional[np.ndarray]:
    """Extract a 1D float64 array for the first matching column name, or None."""
    col = _resolve_column(df, candidates)
    if col is None:
        return None
    return df[col].to_numpy(dtype=np.float64)


def _build_summary_kpis_sheet(
    ws: Worksheet,
    mbe_result: MBEResult,
    production_df: pd.DataFrame,
    forecast_table: Optional[pd.DataFrame],
    forecast_obj: Optional[ForecastResult],
    metadata: dict[str, Any],
) -> None:
    """Populate Sheet 1: ``Summary KPIs``."""
    dataset_name = str(
        metadata.get("dataset_name")
        or metadata.get("dataset")
        or "Reservoir MBE Diagnostic Dataset"
    )

    np_arr = _extract_optional_series(production_df, ("Np_STB", "Np"))
    hist_np_final = float(np_arr[-1]) if np_arr is not None and np_arr.size > 0 else None
    hist_rf_pct = (
        100.0 * hist_np_final / float(mbe_result.N)
        if hist_np_final is not None and mbe_result.N > 0.0
        else None
    )

    p_arr = _extract_optional_series(production_df, ("pressure_psi", "P", "pressure"))
    hist_p_final = float(p_arr[-1]) if p_arr is not None and p_arr.size > 0 else None

    if forecast_table is not None and not forecast_table.empty:
        fc_np_final = (
            float(forecast_table["Np_STB"].iloc[-1])
            if "Np_STB" in forecast_table.columns
            else hist_np_final
        )
        if "recovery_factor_pct" in forecast_table.columns:
            final_rf_pct = float(forecast_table["recovery_factor_pct"].iloc[-1])
        elif fc_np_final is not None and mbe_result.N > 0.0:
            final_rf_pct = 100.0 * fc_np_final / float(mbe_result.N)
        else:
            final_rf_pct = hist_rf_pct

        final_p_forecast = (
            float(forecast_table["pressure_psi"].iloc[-1])
            if "pressure_psi" in forecast_table.columns
            else hist_p_final
        )
        p_unit_note = "psi (forecast end / abandonment)"
        if forecast_obj is not None:
            abandonment_str = "Yes" if forecast_obj.abandonment_reached else "No"
        elif "abandonment_reached" in forecast_table.columns:
            abandonment_str = "Yes" if bool(forecast_table["abandonment_reached"].any()) else "No"
        else:
            abandonment_str = "No"
    else:
        fc_np_final = None
        final_rf_pct = hist_rf_pct
        final_p_forecast = hist_p_final
        p_unit_note = "psi (final historical pressure)"
        abandonment_str = "N/A (no forecast)"

    aq_const_unit = (
        f"{mbe_result.aquifer_constant_name} ({mbe_result.aquifer_constant_unit})"
        if mbe_result.aquifer_constant_unit
        else mbe_result.aquifer_constant_name
    )

    rows: list[list[Any]] = [
        ["Dataset Name", dataset_name, "Input dataset identifier"],
        ["Aquifer Model", mbe_result.aquifer_model, "Analytical aquifer model"],
        ["Fitted OOIP (N) [STB]", float(mbe_result.N), "STB"],
        ["Fitted OOIP (N) [MMSTB]", float(mbe_result.N_mmstb), "MMSTB"],
        ["Gas Cap Ratio (m)", float(mbe_result.m), "dimensionless (Vgi / Voi)"],
        ["Aquifer Constant", float(mbe_result.aquifer_constant), aq_const_unit],
        ["R² (Coefficient of Determination)", float(mbe_result.R2), "dimensionless"],
        ["RMSE", float(mbe_result.RMSE), "rb"],
        [
            "Historical Cumulative Oil (Np)",
            hist_np_final if hist_np_final is not None else "N/A",
            "STB",
        ],
        [
            "Historical Recovery Factor (%)",
            hist_rf_pct if hist_rf_pct is not None else "N/A",
            "%",
        ],
        [
            "Final Recovery Factor (%)",
            final_rf_pct if final_rf_pct is not None else "N/A",
            "% (forecast final)" if forecast_table is not None else "% (historical final)",
        ],
        [
            "Abandonment / Final Forecast Pressure",
            final_p_forecast if final_p_forecast is not None else "N/A",
            p_unit_note,
        ],
        ["Abandonment Floor Reached", abandonment_str, "Forecast abandonment indicator"],
    ]

    if fc_np_final is not None:
        rows.append(["Forecast Final Cumulative Oil (Np)", fc_np_final, "STB"])

    # Append additional user metadata entries cleanly
    reserved_keys = {"dataset_name", "dataset"}
    for key, val in metadata.items():
        if key in reserved_keys:
            continue
        rows.append([str(key), val, "Metadata parameter"])

    # Write row-by-row with per-KPI number formatting
    headers = ["Metric", "Value", "Units / Notes"]
    ws.append(headers)
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"

    for col_idx in range(1, 4):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.border = _CELL_BORDER
        cell.alignment = _ALIGN_HEADER

    value_formats: dict[str, str] = {
        "Fitted OOIP (N) [STB]": FMT_INT,
        "Fitted OOIP (N) [MMSTB]": FMT_DEC2,
        "Gas Cap Ratio (m)": FMT_DEC4,
        "Aquifer Constant": FMT_DEC4,
        "R² (Coefficient of Determination)": FMT_DEC4,
        "RMSE": FMT_INT,
        "Historical Cumulative Oil (Np)": FMT_INT,
        "Historical Recovery Factor (%)": FMT_DEC2,
        "Final Recovery Factor (%)": FMT_DEC2,
        "Abandonment / Final Forecast Pressure": FMT_DEC2,
        "Forecast Final Cumulative Oil (Np)": FMT_INT,
    }

    max_widths = [len(h) for h in headers]
    for row_offset, row_vals in enumerate(rows, start=2):
        metric, raw_val, note = row_vals
        clean_val = _clean_cell_value(raw_val)
        ws.append([metric, clean_val, str(note)])
        use_zebra = (row_offset % 2) == 1

        fmt = value_formats.get(str(metric))
        if fmt is None and isinstance(clean_val, float):
            fmt = FMT_DEC4 if abs(clean_val) < 10.0 else FMT_DEC2
        elif fmt is None and isinstance(clean_val, int) and not isinstance(clean_val, bool):
            fmt = FMT_INT

        for col_idx, cell_val in enumerate((metric, clean_val, str(note)), start=1):
            cell = ws.cell(row=row_offset, column=col_idx)
            cell.font = _BOLD_BODY_FONT if col_idx == 1 else _BODY_FONT
            cell.border = _CELL_BORDER
            if use_zebra:
                cell.fill = _ZEBRA_FILL

            if col_idx == 2 and isinstance(cell_val, (int, float)) and not isinstance(cell_val, bool):
                cell.alignment = _ALIGN_RIGHT
                if fmt is not None:
                    cell.number_format = fmt
            else:
                cell.alignment = _ALIGN_LEFT

            disp_len = _format_display_len(cell_val, fmt if col_idx == 2 else None)
            if disp_len > max_widths[col_idx - 1]:
                max_widths[col_idx - 1] = disp_len

    for col_idx, width in enumerate(max_widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(width + 4, 14), 48)


def _build_mbe_diagnostics_sheet(
    ws: Worksheet,
    mbe_result: MBEResult,
    production_df: pd.DataFrame,
) -> None:
    """Populate Sheet 2: ``MBE & Diagnostics``."""
    diag = mbe_result.diagnostic_table.reset_index(drop=True)
    prod = production_df.reset_index(drop=True)
    n_rows = len(diag)

    headers: list[str] = []
    formats: list[Optional[str]] = []
    alignments: list[Alignment] = []
    columns_data: list[list[Any]] = []

    date_col = _resolve_column(prod, ("date", "year_month"))
    if date_col is not None:
        headers.append("Date")
        formats.append(None)
        alignments.append(_ALIGN_CENTER)
        columns_data.append(prod[date_col].tolist())

    time_series = (
        diag["time_days"].to_numpy(dtype=np.float64)
        if "time_days" in diag.columns
        else _resolve_time_days(prod)
    )
    if time_series is not None:
        headers.append("Time (days)")
        formats.append(FMT_DEC2)
        alignments.append(_ALIGN_RIGHT)
        columns_data.append(time_series.tolist())

    p_series = (
        diag["pressure_psi"].to_numpy(dtype=np.float64)
        if "pressure_psi" in diag.columns
        else _extract_optional_series(prod, ("pressure_psi", "P", "pressure"))
    )
    if p_series is not None:
        headers.append("Pressure (psi)")
        formats.append(FMT_DEC2)
        alignments.append(_ALIGN_RIGHT)
        columns_data.append(p_series.tolist())

    np_series = (
        diag["Np_STB"].to_numpy(dtype=np.float64)
        if "Np_STB" in diag.columns
        else _extract_optional_series(prod, ("Np_STB", "Np"))
    )
    if np_series is not None:
        headers.append("Np (STB)")
        formats.append(FMT_INT)
        alignments.append(_ALIGN_RIGHT)
        columns_data.append(np_series.tolist())

    diag_specs: list[tuple[str, str, str]] = [
        ("F", "F (rb)", FMT_INT),
        ("F_model", "F_model (rb)", FMT_INT),
        ("Eo", "Eo (rb/STB)", FMT_DEC4),
        ("Eg", "Eg (rb/STB)", FMT_DEC4),
        ("Efw", "Ef,w (rb/STB)", FMT_DEC4),
        ("Et", "Et (rb/STB)", FMT_DEC4),
        ("We", "We (rb)", FMT_INT),
        ("X1", "HO X1 (Eg/Eo)", FMT_DEC4),
        ("Y1", "HO Y1 (F/Eo, STB)", FMT_INT),
        ("X2", "HO X2 (We/Et, STB)", FMT_INT),
        ("Y2", "HO Y2 (F/Et, STB)", FMT_INT),
        ("X_campbell", "Campbell X (Np, STB)", FMT_INT),
        ("Y_campbell", "Campbell Y (F/Et, STB)", FMT_INT),
    ]
    for col_key, header_label, num_fmt in diag_specs:
        if col_key in diag.columns:
            headers.append(header_label)
            formats.append(num_fmt)
            alignments.append(_ALIGN_RIGHT)
            columns_data.append(diag[col_key].to_numpy(dtype=np.float64).tolist())

    rows = [[col[row_idx] for col in columns_data] for row_idx in range(n_rows)]
    _style_and_write_table(ws, headers, rows, formats, alignments)


def _build_drive_indices_sheet(
    ws: Worksheet,
    mbe_result: MBEResult,
    production_df: pd.DataFrame,
) -> None:
    """Populate Sheet 3: ``Drive Indices``."""
    di = mbe_result.drive_indices.reset_index(drop=True)
    diag = mbe_result.diagnostic_table.reset_index(drop=True)
    prod = production_df.reset_index(drop=True)
    n_rows = len(di)

    headers: list[str] = []
    formats: list[Optional[str]] = []
    alignments: list[Alignment] = []
    columns_data: list[list[Any]] = []

    time_series = (
        diag["time_days"].to_numpy(dtype=np.float64)
        if "time_days" in diag.columns
        else _resolve_time_days(prod)
    )
    if time_series is not None:
        headers.append("Time (days)")
        formats.append(FMT_DEC2)
        alignments.append(_ALIGN_RIGHT)
        columns_data.append(time_series.tolist())

    p_series = (
        diag["pressure_psi"].to_numpy(dtype=np.float64)
        if "pressure_psi" in diag.columns
        else _extract_optional_series(prod, ("pressure_psi", "P", "pressure"))
    )
    if p_series is not None:
        headers.append("Pressure (psi)")
        formats.append(FMT_DEC2)
        alignments.append(_ALIGN_RIGHT)
        columns_data.append(p_series.tolist())

    ddi = di["DDI"].to_numpy(dtype=np.float64)
    sdi = di["SDI"].to_numpy(dtype=np.float64)
    wdi = di["WDI"].to_numpy(dtype=np.float64)
    cdi = di["CDI"].to_numpy(dtype=np.float64)
    sum_check = ddi + sdi + wdi + cdi

    for label, arr in (
        ("DDI", ddi),
        ("SDI", sdi),
        ("WDI", wdi),
        ("CDI", cdi),
        ("Sum Check", sum_check),
    ):
        headers.append(label)
        formats.append(FMT_DEC4)
        alignments.append(_ALIGN_RIGHT)
        columns_data.append(arr.tolist())

    rows = [[col[row_idx] for col in columns_data] for row_idx in range(n_rows)]
    _style_and_write_table(ws, headers, rows, formats, alignments)


def _build_pressure_forecast_sheet(
    ws: Worksheet,
    forecast_table: pd.DataFrame,
) -> None:
    """Populate Sheet 4: ``Pressure Forecast``."""
    fc = forecast_table.reset_index(drop=True)
    n_rows = len(fc)

    forecast_specs: list[tuple[str, str, Optional[str], Alignment]] = [
        ("month_index", "Month", FMT_INT, _ALIGN_CENTER),
        ("time_days", "Time (days)", FMT_DEC2, _ALIGN_RIGHT),
        ("pressure_psi", "Pressure (psi)", FMT_DEC2, _ALIGN_RIGHT),
        ("Np_STB", "Np (STB)", FMT_INT, _ALIGN_RIGHT),
        ("Gp_SCF", "Gp (SCF)", FMT_INT, _ALIGN_RIGHT),
        ("Wp_STB", "Wp (STB)", FMT_INT, _ALIGN_RIGHT),
        ("Wi_STB", "Wi (STB)", FMT_INT, _ALIGN_RIGHT),
        ("F_rb", "F (rb)", FMT_INT, _ALIGN_RIGHT),
        ("We_rb", "We (rb)", FMT_INT, _ALIGN_RIGHT),
        ("Et_rb_STB", "Et (rb/STB)", FMT_DEC4, _ALIGN_RIGHT),
        ("recovery_factor_pct", "Recovery Factor (%)", FMT_DEC2, _ALIGN_RIGHT),
        ("abandonment_reached", "Abandonment Reached", None, _ALIGN_CENTER),
    ]

    headers: list[str] = []
    formats: list[Optional[str]] = []
    alignments: list[Alignment] = []
    columns_data: list[list[Any]] = []

    for col_key, header_label, num_fmt, align in forecast_specs:
        if col_key in fc.columns:
            headers.append(header_label)
            formats.append(num_fmt)
            alignments.append(align)
            columns_data.append(fc[col_key].tolist())

    if not headers:
        raise ValueError("forecast_df contains no recognized forecast columns to export.")

    rows = [[col[row_idx] for col in columns_data] for row_idx in range(n_rows)]
    _style_and_write_table(ws, headers, rows, formats, alignments)


def export_mbe_report_to_excel(
    output_path: Union[str, Path],
    mbe_result: MBEResult,
    production_df: pd.DataFrame,
    forecast_df: Optional[Union[pd.DataFrame, ForecastResult]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """
    Export Material Balance diagnostics, Drive Indices, and optional Pressure Forecast
    into a formatted multi-sheet Excel (``.xlsx``) workbook.

    Worksheets generated:
    1. ``Summary KPIs``
    2. ``MBE & Diagnostics``
    3. ``Drive Indices``
    4. ``Pressure Forecast`` (included when ``forecast_df`` is provided)

    Parameters
    ----------
    output_path : Union[str, Path]
        Destination file path for the ``.xlsx`` report.
    mbe_result : MBEResult
        Fitted MBE result returned by ``engine.mbe.fit_mbe_model``.
    production_df : pd.DataFrame
        Historical production and pressure DataFrame used to fit ``mbe_result``.
    forecast_df : Optional[Union[pd.DataFrame, ForecastResult]], optional
        Forecast DataFrame (or ``ForecastResult``) returned by ``engine.forecast.forecast_pressure``.
    metadata : Optional[dict[str, Any]], optional
        Optional metadata dictionary (e.g., ``{"dataset_name": "Volve Field", "temp_f": 220.0}``).

    Returns
    -------
    Path
        Resolved path to the saved Excel workbook.

    Raises
    ------
    TypeError
        If ``mbe_result`` is not an ``MBEResult`` or ``forecast_df`` has an invalid type.
    ValueError
        If ``production_df`` is empty or mismatched with ``mbe_result``.
    """
    if not isinstance(mbe_result, MBEResult):
        raise TypeError(f"Expected MBEResult, got {type(mbe_result).__name__}.")
    if not isinstance(production_df, pd.DataFrame) or production_df.empty:
        raise ValueError("production_df must be a non-empty pandas DataFrame.")
    if len(mbe_result.diagnostic_table) != len(production_df):
        raise ValueError(
            f"production_df length ({len(production_df)}) does not match "
            f"mbe_result.diagnostic_table length ({len(mbe_result.diagnostic_table)})."
        )

    forecast_obj: Optional[ForecastResult] = None
    forecast_table: Optional[pd.DataFrame] = None
    if forecast_df is not None:
        if isinstance(forecast_df, ForecastResult):
            forecast_obj = forecast_df
            forecast_table = forecast_df.forecast_df
        elif isinstance(forecast_df, pd.DataFrame):
            forecast_table = forecast_df
        else:
            raise TypeError(
                "forecast_df must be a pandas DataFrame, ForecastResult, or None; "
                f"got {type(forecast_df).__name__}."
            )
        if forecast_table.empty:
            raise ValueError("forecast_df must not be empty when provided.")

    meta_dict = dict(metadata) if metadata is not None else {}

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()
    ws_summary = wb.active
    assert ws_summary is not None
    ws_summary.title = "Summary KPIs"
    _build_summary_kpis_sheet(
        ws_summary,
        mbe_result=mbe_result,
        production_df=production_df,
        forecast_table=forecast_table,
        forecast_obj=forecast_obj,
        metadata=meta_dict,
    )

    ws_diag = wb.create_sheet(title="MBE & Diagnostics")
    _build_mbe_diagnostics_sheet(ws_diag, mbe_result=mbe_result, production_df=production_df)

    ws_di = wb.create_sheet(title="Drive Indices")
    _build_drive_indices_sheet(ws_di, mbe_result=mbe_result, production_df=production_df)

    if forecast_table is not None:
        ws_fc = wb.create_sheet(title="Pressure Forecast")
        _build_pressure_forecast_sheet(ws_fc, forecast_table=forecast_table)

    wb.save(out_path)
    return out_path


__all__ = ["export_mbe_report_to_excel"]
