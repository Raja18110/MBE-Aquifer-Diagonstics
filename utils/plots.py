"""
Publication-Quality Diagnostic Plotting Module for Material Balance & Forecasting.

Generates all six non-interactive Matplotlib diagnostic figures used by automated
reports and the Streamlit dashboard:
1. ``plot_havlena_odeh_gas_cap``   : Havlena-Odeh Plot 1 (F/Eo vs. Eg/Eo)
2. ``plot_havlena_odeh_water_drive``: Havlena-Odeh Plot 2 (F/Et vs. We/Et)
3. ``plot_campbell``                : Campbell Diagnostic Curve (F/Et vs. Np)
4. ``plot_drive_indices``           : Stacked Area Chart of DDI, SDI, WDI, CDI
5. ``plot_aquifer_comparison``      : Multi-model We comparison (MMrb vs. time)
6. ``plot_pressure_forecast``       : Historical + Forecasted Reservoir Pressure

All plotting functions are headless-safe (never call ``plt.show()``), accept optional
``ax`` and ``save_path`` parameters, apply consistent clean engineering styling,
and return ``matplotlib.figure.Figure`` instances.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from engine.forecast import DAYS_PER_MONTH, ForecastResult
from engine.mbe import MBEResult, _resolve_column, _resolve_time_days

ArrayLike = Union[list[float], tuple[float, ...], np.ndarray, pd.Series]

# Separate lightweight screen rendering DPI from high-resolution export DPI
SCREEN_DPI: int = 115
EXPORT_DPI: int = 300

# ============================================================================
# CONSISTENT COLORBLIND-FRIENDLY STYLING & PALETTE
# ============================================================================
_PALETTE: dict[str, str] = {
    "navy": "#1F4E78",
    "blue": "#0072B2",
    "orange": "#D55E00",
    "teal": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "slate": "#4B5563",
    "dark_text": "#111827",
    "body_text": "#1F2937",
    "tick_text": "#374151",
    "spine": "#6B7280",
    "grid": "#D1D5DB",
    "box_bg": "#F8FAFC",
    "box_edge": "#CBD5E1",
}

_AQUIFER_DISPLAY_NAMES: dict[str, str] = {
    "none": "None (Volumetric)",
    "volumetric": "None (Volumetric)",
    "pot": "Pot Aquifer",
    "schilthuis": "Schilthuis Steady-State",
    "carter_tracy": "Carter-Tracy",
    "carter-tracy": "Carter-Tracy",
    "cartertracy": "Carter-Tracy",
    "veh": "Van Everdingen-Hurst (VEH)",
    "van_everdingen_hurst": "Van Everdingen-Hurst (VEH)",
    "van-everdingen-hurst": "Van Everdingen-Hurst (VEH)",
}

_AQUIFER_CURVE_STYLES: dict[str, dict[str, Any]] = {
    "pot": {"label": "Pot", "color": _PALETTE["amber"], "linestyle": ":", "marker": "^"},
    "schilthuis": {
        "label": "Schilthuis",
        "color": _PALETTE["blue"],
        "linestyle": "--",
        "marker": "s",
    },
    "carter_tracy": {
        "label": "Carter-Tracy",
        "color": _PALETTE["teal"],
        "linestyle": "-.",
        "marker": "D",
    },
    "veh": {
        "label": "Van Everdingen-Hurst",
        "color": _PALETTE["orange"],
        "linestyle": "-",
        "marker": "o",
    },
    "none": {
        "label": "None (Volumetric)",
        "color": _PALETTE["slate"],
        "linestyle": ":",
        "marker": "x",
    },
}

_FALLBACK_STYLES: tuple[dict[str, Any], ...] = (
    {"color": _PALETTE["navy"], "linestyle": "-", "marker": "o"},
    {"color": _PALETTE["purple"], "linestyle": "--", "marker": "v"},
    {"color": _PALETTE["blue"], "linestyle": "-.", "marker": "P"},
    {"color": _PALETTE["teal"], "linestyle": ":", "marker": "*"},
    {"color": _PALETTE["orange"], "linestyle": "-", "marker": "X"},
)


# ============================================================================
# SHARED FIGURE, FORMATTING & EXPORT HELPERS
# ============================================================================
def save_figure(
    fig: Figure,
    output_path: Union[str, Path],
    dpi: int = EXPORT_DPI,
) -> Path:
    """
    Save a Matplotlib figure cleanly to disk, creating parent directories if needed.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure instance to export.
    output_path : Union[str, Path]
        Destination file path (e.g., ``reports/havlena_odeh.png``).
    dpi : int, default 300
        Output resolution in dots per inch (> 0).

    Returns
    -------
    Path
        Path to the saved image file.
    """
    if not isinstance(fig, Figure):
        raise TypeError(f"Expected matplotlib.figure.Figure, got {type(fig).__name__}.")
    if isinstance(dpi, bool) or not isinstance(dpi, (int, float)) or not np.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi must be a positive number, got {dpi}.")
    if output_path is None or str(output_path).strip() == "":
        raise ValueError("output_path must be a non-empty path.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )
    return out_path


def _smart_tick_formatter(val: float, _pos: Any) -> str:
    """Format axis tick numbers cleanly without scientific offset clutter."""
    if not np.isfinite(val):
        return ""
    if abs(val) < 1e-12:
        return "0"
    aval = abs(val)
    if aval >= 1000.0:
        if np.isclose(val, round(val), atol=1e-6):
            return f"{val:,.0f}"
        return f"{val:,.2f}".rstrip("0").rstrip(".")
    if aval >= 1.0:
        return f"{val:,.2f}".rstrip("0").rstrip(".")
    if aval >= 1e-3:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    return f"{val:.2e}"


def _resolve_figure_and_axes(
    ax: Optional[Axes],
    figsize: tuple[float, float] = (8.5, 5.2),
    dpi: Optional[float] = SCREEN_DPI,
) -> tuple[Figure, Axes, bool]:
    """
    Resolve ``(Figure, Axes, created_new)`` from an optional Matplotlib ``Axes``.
    """
    if ax is None:
        fig, out_ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor("white")
        return fig, out_ax, True

    if not isinstance(ax, Axes):
        raise TypeError(f"Expected matplotlib.axes.Axes or None, got {type(ax).__name__}.")

    fig_obj = ax.get_figure()
    while not isinstance(fig_obj, Figure) and hasattr(fig_obj, "figure"):
        fig_obj = fig_obj.figure
    if not isinstance(fig_obj, Figure):
        raise TypeError("Provided Axes is not attached to a valid matplotlib.figure.Figure.")

    fig_obj.patch.set_facecolor("white")
    return fig_obj, ax, False


@contextmanager
def _figure_session(
    ax: Optional[Axes],
    figsize: tuple[float, float] = (8.5, 5.2),
    dpi: Optional[float] = SCREEN_DPI,
) -> Iterator[tuple[Figure, Axes, bool]]:
    """
    Create or reuse a Matplotlib figure/axes and close newly created figures on error.
    """
    fig, out_ax, created_new = _resolve_figure_and_axes(ax, figsize=figsize, dpi=dpi)
    try:
        yield fig, out_ax, created_new
    except Exception:
        if created_new:
            plt.close(fig)
        raise


def _apply_engineering_style(
    ax: Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    format_x: bool = True,
    format_y: bool = True,
) -> None:
    """Apply consistent clean white-background reservoir engineering styling."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_PALETTE["spine"])
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_color(_PALETTE["spine"])
    ax.spines["bottom"].set_linewidth(0.9)

    ax.grid(
        True,
        which="major",
        linestyle="--",
        linewidth=0.7,
        color=_PALETTE["grid"],
        alpha=0.85,
    )
    ax.set_axisbelow(True)

    ax.set_title(
        title,
        fontsize=11.5,
        fontweight="bold",
        color=_PALETTE["dark_text"],
        pad=10,
    )
    ax.set_xlabel(
        xlabel,
        fontsize=10.0,
        fontweight="normal",
        color=_PALETTE["body_text"],
        labelpad=7,
    )
    ax.set_ylabel(
        ylabel,
        fontsize=10.0,
        fontweight="normal",
        color=_PALETTE["body_text"],
        labelpad=7,
    )
    ax.tick_params(axis="both", which="major", labelsize=9.5, colors=_PALETTE["tick_text"])

    formatter = FuncFormatter(_smart_tick_formatter)
    if format_x:
        ax.xaxis.set_major_formatter(formatter)
    if format_y:
        ax.yaxis.set_major_formatter(formatter)


def _add_annotation_box(
    ax: Axes,
    text: str,
    loc: str = "upper left",
) -> None:
    """Render a clean rounded callout annotation box inside ``ax``."""
    loc_coords: dict[str, tuple[float, float, str, str]] = {
        "upper left": (0.03, 0.95, "left", "top"),
        "upper right": (0.97, 0.95, "right", "top"),
        "lower left": (0.03, 0.05, "left", "bottom"),
        "lower right": (0.97, 0.05, "right", "bottom"),
    }
    x_pos, y_pos, ha, va = loc_coords.get(loc, loc_coords["upper left"])
    ax.text(
        x_pos,
        y_pos,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=9.5,
        color=_PALETTE["dark_text"],
        linespacing=1.4,
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor=_PALETTE["box_bg"],
            edgecolor=_PALETTE["box_edge"],
            linewidth=0.9,
            alpha=0.95,
        ),
        zorder=6,
    )


def _add_styled_legend(ax: Axes, loc: str = "best", ncol: int = 1) -> None:
    """Add a readable framed legend if labeled artists are present."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    ax.legend(
        handles,
        labels,
        loc=loc,
        ncol=ncol,
        fontsize=9.0,
        frameon=True,
        facecolor="white",
        edgecolor=_PALETTE["box_edge"],
        framealpha=0.94,
    )


def _finalize_figure(
    fig: Figure,
    created_new: bool,
    save_path: Optional[Union[str, Path]],
) -> Figure:
    """Apply tight layout on newly created figures and save at 300 DPI if requested."""
    if created_new:
        fig.tight_layout()
    if save_path is not None:
        save_figure(fig, save_path, dpi=EXPORT_DPI)
    return fig


def _validate_mbe_result(mbe_result: MBEResult) -> None:
    """Validate that ``mbe_result`` is a valid ``MBEResult`` object."""
    if not isinstance(mbe_result, MBEResult):
        raise TypeError(f"Expected MBEResult, got {type(mbe_result).__name__}.")


def _pad_flat_ylim(ax: Axes, y_values: np.ndarray, ref_value: float) -> None:
    """Prevent degenerate zero-span y-limits on exact/flat synthetic curves."""
    if y_values.size == 0:
        span = 0.0
        y_min = ref_value
        y_max = ref_value
    else:
        y_min = min(float(np.min(y_values)), ref_value)
        y_max = max(float(np.max(y_values)), ref_value)
        span = y_max - y_min

    scale_ref = max(abs(ref_value), abs(y_max), 1.0)
    if span <= 1e-6 * scale_ref:
        pad = 0.15 * scale_ref
        low = max(0.0, y_min - pad) if y_min >= 0.0 else y_min - pad
        ax.set_ylim(low, y_max + pad)
    else:
        pad = 0.12 * span
        low = max(0.0, y_min - pad) if (y_min >= 0.0 and y_min - pad < 0.0) else y_min - pad
        ax.set_ylim(low, y_max + pad)


# ============================================================================
# GRAPH 1: HAVLENA-ODEH PLOT 1 (GAS-CAP DIAGNOSTIC: F/Eo vs Eg/Eo)
# ============================================================================
def plot_havlena_odeh_gas_cap(
    mbe_result: MBEResult,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Plot Havlena-Odeh Plot 1: ``F / Eo`` (MMSTB) vs. ``Eg / Eo`` (dimensionless).

    Filters ``NaN``/``inf`` diagnostic rows safely, overlays observed scatter points
    with the fitted straight-line trend ``Y = N + (m * N) * X``, and displays an
    annotation box with fitted OOIP ``N`` (MMSTB) and gas-cap ratio ``m``.

    Parameters
    ----------
    mbe_result : MBEResult
        History-matching result returned by ``engine.mbe.fit_mbe_model``.
    title : Optional[str], optional
        Custom plot title. Defaults to a descriptive Havlena-Odeh Plot 1 title.
    ax : Optional[matplotlib.axes.Axes], optional
        Existing Matplotlib axes to draw into. Creates a new figure when None.
    save_path : Optional[Union[str, Path]], optional
        Destination path to save the figure at 300 DPI.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the Havlena-Odeh Gas-Cap diagnostic plot.
    """
    _validate_mbe_result(mbe_result)
    diag = mbe_result.diagnostic_table
    if "X1" not in diag.columns or "Y1" not in diag.columns:
        raise ValueError("mbe_result.diagnostic_table must contain 'X1' and 'Y1' columns.")

    x_raw = diag["X1"].to_numpy(dtype=np.float64)
    y_raw = diag["Y1"].to_numpy(dtype=np.float64) / 1.0e6
    valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    x_valid = x_raw[valid]
    y_valid = y_raw[valid]

    n_mmstb = float(mbe_result.N_mmstb)
    m_val = float(mbe_result.m)
    slope_mmstb = m_val * n_mmstb

    with _figure_session(ax) as (fig, out_ax, created_new):
        if x_valid.size > 0:
            out_ax.scatter(
                x_valid,
                y_valid,
                color=_PALETTE["blue"],
                edgecolor="white",
                linewidth=0.7,
                s=58,
                zorder=4,
                label="Observed (F / Eo)",
            )
            x_data_min = float(np.min(x_valid))
            x_data_max = float(np.max(x_valid))
            x_start = min(0.0, x_data_min)
            x_end = x_data_max
            if x_end <= x_start:
                x_end = x_start + 1.0
            else:
                x_end = x_end + 0.05 * (x_end - x_start)
            x_pad_left = 0.03 * (x_end - x_start)
        else:
            x_start, x_end, x_pad_left = 0.0, 1.0, 0.03

        x_line = np.linspace(x_start, x_end, 100)
        y_line = n_mmstb + slope_mmstb * x_line
        out_ax.plot(
            x_line,
            y_line,
            color=_PALETTE["orange"],
            linestyle="-",
            linewidth=2.0,
            zorder=3,
            label=f"Fitted Line: Y = {n_mmstb:,.2f} + {slope_mmstb:,.2f}·X",
        )

        out_ax.set_xlim(x_start - x_pad_left, x_end)
        all_y = np.concatenate([y_valid, y_line]) if y_valid.size > 0 else y_line
        _pad_flat_ylim(out_ax, all_y, n_mmstb)

        _apply_engineering_style(
            out_ax,
            title=title or "Havlena-Odeh Plot 1: Gas-Cap Diagnostic",
            xlabel="Eg / Eo (dimensionless)",
            ylabel="F / Eo (MMSTB)",
        )
        _add_annotation_box(
            out_ax,
            f"Fitted OOIP (N) = {n_mmstb:,.2f} MMSTB\nGas-Cap Ratio (m) = {m_val:.4f}",
            loc="upper left",
        )
        _add_styled_legend(out_ax, loc="lower right")
        return _finalize_figure(fig, created_new, save_path)


# ============================================================================
# GRAPH 2: HAVLENA-ODEH PLOT 2 (WATER-DRIVE DIAGNOSTIC: F/Et vs We/Et)
# ============================================================================
def plot_havlena_odeh_water_drive(
    mbe_result: MBEResult,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Plot Havlena-Odeh Plot 2: ``F / Et`` (MMSTB) vs. ``We / Et`` (MMSTB).

    Plots observed scatter points alongside the theoretical unit-slope diagnostic line
    ``Y = N + X`` and annotates fitted ``N`` (MMSTB), aquifer model name, and ``R²``.

    Parameters
    ----------
    mbe_result : MBEResult
        History-matching result returned by ``engine.mbe.fit_mbe_model``.
    title : Optional[str], optional
        Custom plot title. Defaults to a descriptive Havlena-Odeh Plot 2 title.
    ax : Optional[matplotlib.axes.Axes], optional
        Existing Matplotlib axes to draw into. Creates a new figure when None.
    save_path : Optional[Union[str, Path]], optional
        Destination path to save the figure at 300 DPI.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the Havlena-Odeh Water-Drive diagnostic plot.
    """
    _validate_mbe_result(mbe_result)
    diag = mbe_result.diagnostic_table
    if "X2" not in diag.columns or "Y2" not in diag.columns:
        raise ValueError("mbe_result.diagnostic_table must contain 'X2' and 'Y2' columns.")

    x_raw = diag["X2"].to_numpy(dtype=np.float64) / 1.0e6
    y_raw = diag["Y2"].to_numpy(dtype=np.float64) / 1.0e6
    valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    x_valid = x_raw[valid]
    y_valid = y_raw[valid]

    n_mmstb = float(mbe_result.N_mmstb)
    r2_val = float(mbe_result.R2)
    aq_label = _AQUIFER_DISPLAY_NAMES.get(
        str(mbe_result.aquifer_model).strip().lower(),
        str(mbe_result.aquifer_model),
    )

    with _figure_session(ax) as (fig, out_ax, created_new):
        if x_valid.size > 0:
            out_ax.scatter(
                x_valid,
                y_valid,
                color=_PALETTE["blue"],
                edgecolor="white",
                linewidth=0.7,
                s=58,
                zorder=4,
                label="Observed (F / Et)",
            )
            x_start = min(0.0, float(np.min(x_valid)))
            x_data_max = float(np.max(x_valid))
            if x_data_max <= x_start + 1e-12:
                # Handle volumetric (We == 0) cleanly with visible unit-slope reference span
                x_end = x_start + max(0.25 * abs(n_mmstb), 1.0)
            else:
                x_end = x_data_max + 0.06 * (x_data_max - x_start)
        else:
            x_start = 0.0
            x_end = max(0.25 * abs(n_mmstb), 1.0)

        x_line = np.linspace(x_start, x_end, 100)
        y_line = n_mmstb + x_line
        out_ax.plot(
            x_line,
            y_line,
            color=_PALETTE["teal"],
            linestyle="-",
            linewidth=2.0,
            zorder=3,
            label=f"Theoretical Unit-Slope: Y = {n_mmstb:,.2f} + X",
        )

        x_pad_left = 0.04 * (x_end - x_start)
        out_ax.set_xlim(x_start - x_pad_left, x_end)
        all_y = np.concatenate([y_valid, y_line]) if y_valid.size > 0 else y_line
        _pad_flat_ylim(out_ax, all_y, n_mmstb)

        _apply_engineering_style(
            out_ax,
            title=title or "Havlena-Odeh Plot 2: Water-Drive Diagnostic",
            xlabel="We / Et (MMSTB)",
            ylabel="F / Et (MMSTB)",
        )
        _add_annotation_box(
            out_ax,
            (
                f"Fitted OOIP (N) = {n_mmstb:,.2f} MMSTB\n"
                f"Aquifer Model: {aq_label}\n"
                f"R² = {r2_val:.4f}"
            ),
            loc="upper left",
        )
        _add_styled_legend(out_ax, loc="lower right")
        return _finalize_figure(fig, created_new, save_path)


# ============================================================================
# GRAPH 3: CAMPBELL DIAGNOSTIC CURVE (F/Et vs Np)
# ============================================================================
def plot_campbell(
    mbe_result: MBEResult,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Plot Campbell Diagnostic Curve: ``F / Et`` (MMSTB) vs. cumulative oil ``Np`` (MMSTB).

    Overlays observed ``F / Et`` points/curve against a horizontal dashed reference line
    at fitted ``N`` (MMSTB) so upward deviation immediately highlights aquifer support.

    Parameters
    ----------
    mbe_result : MBEResult
        History-matching result returned by ``engine.mbe.fit_mbe_model``.
    title : Optional[str], optional
        Custom plot title. Defaults to a descriptive Campbell Diagnostic title.
    ax : Optional[matplotlib.axes.Axes], optional
        Existing Matplotlib axes to draw into. Creates a new figure when None.
    save_path : Optional[Union[str, Path]], optional
        Destination path to save the figure at 300 DPI.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the Campbell diagnostic plot.
    """
    _validate_mbe_result(mbe_result)
    diag = mbe_result.diagnostic_table
    if "X_campbell" not in diag.columns or "Y_campbell" not in diag.columns:
        raise ValueError(
            "mbe_result.diagnostic_table must contain 'X_campbell' and 'Y_campbell' columns."
        )

    x_raw = diag["X_campbell"].to_numpy(dtype=np.float64) / 1.0e6
    y_raw = diag["Y_campbell"].to_numpy(dtype=np.float64) / 1.0e6
    valid = np.isfinite(x_raw) & np.isfinite(y_raw)
    x_valid = x_raw[valid]
    y_valid = y_raw[valid]

    n_mmstb = float(mbe_result.N_mmstb)

    with _figure_session(ax) as (fig, out_ax, created_new):
        if x_valid.size > 0:
            out_ax.plot(
                x_valid,
                y_valid,
                color=_PALETTE["blue"],
                linestyle="-",
                linewidth=1.8,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.7,
                zorder=4,
                label="Observed F / Et",
            )
            x_min = min(0.0, float(np.min(x_valid)))
            x_max = float(np.max(x_valid))
            span_x = max(x_max - x_min, 1.0)
            out_ax.set_xlim(x_min - 0.03 * span_x, x_max + 0.05 * span_x)
        else:
            out_ax.set_xlim(0.0, 1.0)

        out_ax.axhline(
            y=n_mmstb,
            color=_PALETTE["orange"],
            linestyle="--",
            linewidth=1.9,
            zorder=3,
            label=f"Fitted OOIP Reference (N = {n_mmstb:,.2f} MMSTB)",
        )

        _pad_flat_ylim(out_ax, y_valid, n_mmstb)

        _apply_engineering_style(
            out_ax,
            title=title or "Campbell Diagnostic Curve (F/Et vs. Np)",
            xlabel="Cumulative Oil Production, Np (MMSTB)",
            ylabel="F / Et (MMSTB)",
        )
        _add_styled_legend(out_ax, loc="best")
        return _finalize_figure(fig, created_new, save_path)


# ============================================================================
# GRAPH 4: DYNAMIC DRIVE INDICES STACKED AREA CHART
# ============================================================================
def _resolve_drive_x_axis(
    mbe_result: MBEResult,
    x_col: str,
) -> tuple[np.ndarray, str]:
    """Resolve the horizontal axis array and formatted label for ``plot_drive_indices``."""
    di = mbe_result.drive_indices
    diag = mbe_result.diagnostic_table
    key = x_col.strip()
    key_lower = key.lower()

    if key in ("Np_MMSTB", "np_mmstb"):
        if "Np_MMSTB" in di.columns:
            return di["Np_MMSTB"].to_numpy(dtype=np.float64), "Cumulative Oil Production, Np (MMSTB)"
        if "Np_MMSTB" in diag.columns:
            return diag["Np_MMSTB"].to_numpy(dtype=np.float64), "Cumulative Oil Production, Np (MMSTB)"
        np_col = _resolve_column(diag, ("Np_STB", "Np"))
        if np_col is None:
            raise ValueError("Cannot derive 'Np_MMSTB': 'Np_STB' not found in diagnostic_table.")
        return (
            diag[np_col].to_numpy(dtype=np.float64) / 1.0e6,
            "Cumulative Oil Production, Np (MMSTB)",
        )

    if key_lower in ("np_stb", "np"):
        np_col = _resolve_column(diag, ("Np_STB", "Np"))
        if np_col is None:
            raise ValueError(f"Column '{x_col}' not found in diagnostic_table or drive_indices.")
        return diag[np_col].to_numpy(dtype=np.float64), "Cumulative Oil Production, Np (STB)"

    if key_lower in ("time_days", "days", "t"):
        if "time_days" in di.columns:
            return di["time_days"].to_numpy(dtype=np.float64), "Time (days)"
        if "time_days" in diag.columns:
            return diag["time_days"].to_numpy(dtype=np.float64), "Time (days)"
        # Fallback cleanly if historical input had no time/date column
        return np.arange(len(di), dtype=np.float64), "Timestep Index"

    if key_lower in ("time_months", "months"):
        if "time_days" in diag.columns:
            return diag["time_days"].to_numpy(dtype=np.float64) / DAYS_PER_MONTH, "Time (months)"
        raise ValueError("Cannot derive 'time_months': 'time_days' not found in diagnostic_table.")

    if key in di.columns:
        return di[key].to_numpy(dtype=np.float64), key
    if key in diag.columns:
        label_map = {"pressure_psi": "Average Reservoir Pressure (psi)"}
        return diag[key].to_numpy(dtype=np.float64), label_map.get(key, key)

    raise ValueError(
        f"Unsupported x_col '{x_col}'. Use 'time_days', 'Np_MMSTB', 'Np_STB', "
        f"'time_months', or a valid diagnostic column."
    )


def plot_drive_indices(
    mbe_result: MBEResult,
    x_col: str = "time_days",
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Plot Dynamic Drive Indices (``DDI``, ``SDI``, ``WDI``, ``CDI``) as a stacked area chart.

    Safely drops initial zero-withdrawal rows (``F == 0`` or ``NaN``), renders the
    four drive indices from ``0.0`` to ``1.0`` using distinct colorblind-friendly colors,
    and attaches a clear legend.

    Parameters
    ----------
    mbe_result : MBEResult
        History-matching result returned by ``engine.mbe.fit_mbe_model``.
    x_col : str, default "time_days"
        Horizontal axis variable: ``"time_days"``, ``"Np_MMSTB"``, ``"Np_STB"``,
        ``"time_months"``, or another numeric column in ``diagnostic_table``.
    title : Optional[str], optional
        Custom plot title. Defaults to a descriptive Drive Indices title.
    ax : Optional[matplotlib.axes.Axes], optional
        Existing Matplotlib axes to draw into. Creates a new figure when None.
    save_path : Optional[Union[str, Path]], optional
        Destination path to save the figure at 300 DPI.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the dynamic drive indices stacked area chart.
    """
    _validate_mbe_result(mbe_result)
    di = mbe_result.drive_indices
    diag = mbe_result.diagnostic_table
    required_di = ("DDI", "SDI", "WDI", "CDI")
    missing_di = [col for col in required_di if col not in di.columns]
    if missing_di:
        raise ValueError(f"mbe_result.drive_indices is missing columns: {missing_di}.")

    x_arr, x_label = _resolve_drive_x_axis(mbe_result, x_col)
    if "F" in diag.columns:
        f_arr = diag["F"].to_numpy(dtype=np.float64)
    else:
        f_arr = np.asarray(mbe_result.F_observed, dtype=np.float64)

    ddi = di["DDI"].to_numpy(dtype=np.float64)
    sdi = di["SDI"].to_numpy(dtype=np.float64)
    wdi = di["WDI"].to_numpy(dtype=np.float64)
    cdi = di["CDI"].to_numpy(dtype=np.float64)

    active_mask = (
        np.isfinite(f_arr)
        & (np.abs(f_arr) > 0.0)
        & np.isfinite(x_arr)
        & np.isfinite(ddi)
        & np.isfinite(sdi)
        & np.isfinite(wdi)
        & np.isfinite(cdi)
    )

    x_act = x_arr[active_mask]
    series_list = [
        np.maximum(ddi[active_mask], 0.0),
        np.maximum(sdi[active_mask], 0.0),
        np.maximum(wdi[active_mask], 0.0),
        np.maximum(cdi[active_mask], 0.0),
    ]

    # Guard against slight numerical drift so stacked indices remain in [0.0, 1.0]
    if x_act.size > 0:
        totals = series_list[0] + series_list[1] + series_list[2] + series_list[3]
        pos_mask = totals > 0.0
        for idx in range(4):
            series_list[idx] = np.where(pos_mask, series_list[idx] / np.where(pos_mask, totals, 1.0), 0.0)

    labels = [
        "DDI (Depletion Drive)",
        "SDI (Gas-Cap Segregation)",
        "WDI (Water Drive)",
        "CDI (Compaction / Pore & Water)",
    ]
    colors = [
        _PALETTE["teal"],
        _PALETTE["amber"],
        _PALETTE["blue"],
        _PALETTE["purple"],
    ]

    with _figure_session(ax) as (fig, out_ax, created_new):
        if x_act.size >= 2:
            order = np.argsort(x_act, kind="mergesort")
            x_sorted = x_act[order]
            y_sorted = [arr[order] for arr in series_list]

            out_ax.stackplot(
                x_sorted,
                *y_sorted,
                labels=labels,
                colors=colors,
                alpha=0.88,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )
            if x_sorted[-1] > x_sorted[0]:
                out_ax.set_xlim(float(x_sorted[0]), float(x_sorted[-1]))
        elif x_act.size == 1:
            bottom = 0.0
            for arr, lbl, col in zip(series_list, labels, colors):
                val = float(arr[0])
                out_ax.bar(
                    float(x_act[0]),
                    val,
                    bottom=bottom,
                    width=0.6,
                    color=col,
                    alpha=0.88,
                    edgecolor="white",
                    label=lbl,
                    zorder=3,
                )
                bottom += val
        else:
            out_ax.text(
                0.5,
                0.5,
                "No active withdrawal timesteps (F > 0)",
                transform=out_ax.transAxes,
                ha="center",
                va="center",
                fontsize=10.5,
                color=_PALETTE["slate"],
            )

        out_ax.set_ylim(0.0, 1.0)
        out_ax.set_yticks(np.linspace(0.0, 1.0, 6))

        _apply_engineering_style(
            out_ax,
            title=title or "Dynamic Reservoir Drive Indices Over Production",
            xlabel=x_label,
            ylabel="Drive Index Contribution (Fraction)",
        )
        _add_styled_legend(out_ax, loc="upper right", ncol=2)
        return _finalize_figure(fig, created_new, save_path)


# ============================================================================
# GRAPH 5: AQUIFER MODEL COMPARISON (We vs TIME)
# ============================================================================
def plot_aquifer_comparison(
    time_days: ArrayLike,
    influx_by_model: Mapping[str, ArrayLike],
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
    time_unit: str = "days",
) -> Figure:
    """
    Compare cumulative water influx ``We`` (MMrb) across multiple analytical aquifer models.

    Parameters
    ----------
    time_days : Union[list[float], np.ndarray, pd.Series]
        Elapsed time array in days (>= 0).
    influx_by_model : Mapping[str, ArrayLike]
        Mapping of aquifer model name (e.g., ``"Pot"``, ``"Schilthuis"``,
        ``"Carter-Tracy"``, ``"Van Everdingen-Hurst"``) to cumulative water influx ``We`` in rb.
    title : Optional[str], optional
        Custom plot title. Defaults to a descriptive Aquifer Comparison title.
    ax : Optional[matplotlib.axes.Axes], optional
        Existing Matplotlib axes to draw into. Creates a new figure when None.
    save_path : Optional[Union[str, Path]], optional
        Destination path to save the figure at 300 DPI.
    time_unit : str, default "days"
        Horizontal axis time unit: ``"days"`` or ``"months"``.

    Returns
    -------
    matplotlib.figure.Figure
        Figure comparing cumulative water influx curves across aquifer models.
    """
    t_arr = np.asarray(time_days, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("time_days must be a non-empty 1D sequence.")
    if not isinstance(influx_by_model, Mapping) or len(influx_by_model) == 0:
        raise ValueError("influx_by_model must be a non-empty mapping of model name to We array.")

    unit_norm = time_unit.strip().lower()
    if unit_norm == "days":
        x_vals = t_arr
        x_label = "Time (days)"
    elif unit_norm == "months":
        x_vals = t_arr / DAYS_PER_MONTH
        x_label = "Time (months)"
    else:
        raise ValueError(f"time_unit must be 'days' or 'months', got {time_unit!r}.")

    prepared_curves: list[tuple[str, dict[str, Any], np.ndarray, np.ndarray]] = []
    all_y_vals: list[np.ndarray] = []
    fallback_idx = 0

    for raw_name, we_seq in influx_by_model.items():
        we_arr = np.asarray(we_seq, dtype=np.float64)
        if we_arr.ndim != 1 or we_arr.size != t_arr.size:
            raise ValueError(
                f"Influx series for '{raw_name}' has length {we_arr.size}, "
                f"expected {t_arr.size} to match time_days."
            )

        we_mmrb = we_arr / 1.0e6
        valid = np.isfinite(x_vals) & np.isfinite(we_mmrb)
        x_clean = x_vals[valid]
        y_clean = we_mmrb[valid]

        norm_key = str(raw_name).strip().lower().replace("-", "_").replace(" ", "_")
        canonical_aliases = {
            "volumetric": "none",
            "pot_aquifer": "pot",
            "schilthuis_steady_state": "schilthuis",
            "cartertracy": "carter_tracy",
            "van_everdingen_hurst": "veh",
            "van_everdingen_hurst_(veh)": "veh",
        }
        style_key = canonical_aliases.get(norm_key, norm_key)
        if style_key in _AQUIFER_CURVE_STYLES:
            style = _AQUIFER_CURVE_STYLES[style_key]
            display_label = (
                style["label"] if str(raw_name).strip().lower() == style_key else str(raw_name)
            )
        else:
            style = _FALLBACK_STYLES[fallback_idx % len(_FALLBACK_STYLES)]
            display_label = str(raw_name)
            fallback_idx += 1

        prepared_curves.append((display_label, style, x_clean, y_clean))
        if x_clean.size > 0:
            all_y_vals.append(y_clean)

    with _figure_session(ax) as (fig, out_ax, created_new):
        for display_label, style, x_clean, y_clean in prepared_curves:
            if x_clean.size > 0:
                mark_step = max(1, x_clean.size // 15)
                out_ax.plot(
                    x_clean,
                    y_clean,
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    markersize=5.5,
                    markevery=mark_step,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    linewidth=2.0,
                    zorder=3,
                    label=display_label,
                )

        if all_y_vals:
            concat_y = np.concatenate(all_y_vals)
            _pad_flat_ylim(out_ax, concat_y, float(np.min(concat_y)))
            finite_x = x_vals[np.isfinite(x_vals)]
            if finite_x.size > 1 and np.max(finite_x) > np.min(finite_x):
                span_x = float(np.max(finite_x) - np.min(finite_x))
                out_ax.set_xlim(
                    float(np.min(finite_x)) - 0.02 * span_x,
                    float(np.max(finite_x)) + 0.02 * span_x,
                )

        _apply_engineering_style(
            out_ax,
            title=title or "Aquifer Model Comparison (Cumulative We)",
            xlabel=x_label,
            ylabel="Cumulative Water Influx, We (MMrb)",
        )
        _add_styled_legend(out_ax, loc="upper left")
        return _finalize_figure(fig, created_new, save_path)


# ============================================================================
# GRAPH 6: HISTORICAL & FORECASTED RESERVOIR PRESSURE DEPLETION
# ============================================================================
def plot_pressure_forecast(
    history_df: pd.DataFrame,
    forecast_result: Union[ForecastResult, pd.DataFrame],
    pb_psi: Optional[float] = None,
    p_min_psi: Optional[float] = None,
    title: Optional[str] = None,
    ax: Optional[Axes] = None,
    save_path: Optional[Union[str, Path]] = None,
    time_unit: str = "days",
) -> Figure:
    """
    Plot historical reservoir pressure seamlessly joined to the depletion forecast.

    Shows historical pressure as a solid line with markers, forecasted pressure as
    a dashed continuation from the final historical point, a vertical dotted divider
    marking forecast start, and optional horizontal reference lines for bubble point
    pressure ``Pb`` and abandonment pressure ``P_min``.

    Parameters
    ----------
    history_df : pd.DataFrame
        Historical production DataFrame containing pressure and time/date columns.
    forecast_result : Union[ForecastResult, pd.DataFrame]
        Forecast output returned by ``engine.forecast.forecast_pressure`` (or its DataFrame).
    pb_psi : Optional[float], optional
        Bubble point pressure in psi. Draws horizontal reference line when provided.
    p_min_psi : Optional[float], optional
        Abandonment pressure limit in psi. Draws horizontal reference line when provided.
    title : Optional[str], optional
        Custom plot title. Defaults to a descriptive Pressure Forecast title.
    ax : Optional[matplotlib.axes.Axes], optional
        Existing Matplotlib axes to draw into. Creates a new figure when None.
    save_path : Optional[Union[str, Path]], optional
        Destination path to save the figure at 300 DPI.
    time_unit : str, default "days"
        Horizontal axis time unit: ``"days"`` or ``"months"``.

    Returns
    -------
    matplotlib.figure.Figure
        Figure displaying historical and forecasted reservoir pressure.
    """
    if not isinstance(history_df, pd.DataFrame) or history_df.empty:
        raise ValueError("history_df must be a non-empty pandas DataFrame.")

    if isinstance(forecast_result, ForecastResult):
        fc_df = forecast_result.forecast_df
    elif isinstance(forecast_result, pd.DataFrame):
        fc_df = forecast_result
    else:
        raise TypeError(
            "forecast_result must be a ForecastResult or pandas DataFrame, "
            f"got {type(forecast_result).__name__}."
        )
    if fc_df.empty:
        raise ValueError("forecast_result DataFrame must not be empty.")

    unit_norm = time_unit.strip().lower()
    if unit_norm == "days":
        t_scale = 1.0
        x_label = "Time (days)"
    elif unit_norm == "months":
        t_scale = 1.0 / DAYS_PER_MONTH
        x_label = "Time (months)"
    else:
        raise ValueError(f"time_unit must be 'days' or 'months', got {time_unit!r}.")

    # Extract historical time & pressure safely (filtering non-finite rows)
    p_hist_col = _resolve_column(history_df, ("pressure_psi", "P", "pressure"))
    if p_hist_col is None:
        raise ValueError("history_df must contain a pressure column ('pressure_psi', 'P', or 'pressure').")
    p_hist_raw = history_df[p_hist_col].to_numpy(dtype=np.float64)

    t_hist_col = _resolve_column(history_df, ("time_days", "days", "t"))
    if t_hist_col is not None:
        t_hist_raw = history_df[t_hist_col].to_numpy(dtype=np.float64)
    elif "date" in history_df.columns:
        t_hist_raw = _resolve_time_days(history_df)
        assert t_hist_raw is not None
    else:
        t_hist_raw = np.zeros(len(history_df), dtype=np.float64)

    hist_valid = np.isfinite(t_hist_raw) & np.isfinite(p_hist_raw)
    if not np.any(hist_valid):
        raise ValueError("history_df contains no finite time/pressure pairs.")
    t_hist = t_hist_raw[hist_valid] * t_scale
    p_hist = p_hist_raw[hist_valid]

    # Extract forecast time & pressure
    p_fc_col = _resolve_column(fc_df, ("pressure_psi", "P", "pressure"))
    t_fc_col = _resolve_column(fc_df, ("time_days", "days", "t"))
    if p_fc_col is None or t_fc_col is None:
        raise ValueError("forecast_result must contain 'time_days' and 'pressure_psi' columns.")
    t_fc_raw = fc_df[t_fc_col].to_numpy(dtype=np.float64)
    p_fc_raw = fc_df[p_fc_col].to_numpy(dtype=np.float64)
    fc_valid = np.isfinite(t_fc_raw) & np.isfinite(p_fc_raw)
    if not np.any(fc_valid):
        raise ValueError("forecast_result contains no finite time/pressure pairs.")
    t_fc = t_fc_raw[fc_valid] * t_scale
    p_fc = p_fc_raw[fc_valid]

    pb_val: Optional[float] = None
    if pb_psi is not None:
        pb_val = float(pb_psi)
        if not np.isfinite(pb_val) or pb_val <= 0.0:
            raise ValueError(f"pb_psi must be finite and positive, got {pb_psi}.")

    pmin_val: Optional[float] = None
    if p_min_psi is not None:
        pmin_val = float(p_min_psi)
        if not np.isfinite(pmin_val) or pmin_val <= 0.0:
            raise ValueError(f"p_min_psi must be finite and positive, got {p_min_psi}.")

    with _figure_session(ax) as (fig, out_ax, created_new):
        # Historical curve
        hist_mark = max(1, t_hist.size // 15)
        out_ax.plot(
            t_hist,
            p_hist,
            color=_PALETTE["navy"],
            linestyle="-",
            marker="o",
            markersize=5.2,
            markevery=hist_mark,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=2.1,
            zorder=4,
            label="Historical Pressure",
        )

        # Seamlessly joined forecast curve (prepend last historical point)
        t_fc_joined = np.concatenate([[t_hist[-1]], t_fc])
        p_fc_joined = np.concatenate([[p_hist[-1]], p_fc])
        fc_step = max(1, t_fc.size // 12)
        fc_mark_indices = list(range(1, t_fc_joined.size, fc_step))
        out_ax.plot(
            t_fc_joined,
            p_fc_joined,
            color=_PALETTE["orange"],
            linestyle="--",
            marker="o",
            markersize=4.5,
            markevery=fc_mark_indices if fc_mark_indices else None,
            markeredgecolor="white",
            markeredgewidth=0.6,
            linewidth=2.1,
            zorder=4,
            label="Forecasted Pressure",
        )

        # Vertical divider at forecast start
        t_split = float(t_hist[-1])
        out_ax.axvline(
            x=t_split,
            color=_PALETTE["slate"],
            linestyle=":",
            linewidth=1.5,
            zorder=2,
            label="Forecast Start",
        )

        y_refs: list[float] = []
        if pb_val is not None:
            out_ax.axhline(
                y=pb_val,
                color=_PALETTE["amber"],
                linestyle="-.",
                linewidth=1.6,
                zorder=3,
                label=f"Bubble Point Pb ({pb_val:,.0f} psi)",
            )
            y_refs.append(pb_val)

        if pmin_val is not None:
            out_ax.axhline(
                y=pmin_val,
                color=_PALETTE["purple"],
                linestyle=":",
                linewidth=1.7,
                zorder=3,
                label=f"Abandonment P_min ({pmin_val:,.0f} psi)",
            )
            y_refs.append(pmin_val)

        all_t = np.concatenate([t_hist, t_fc])
        span_t = float(np.max(all_t) - np.min(all_t))
        if span_t > 0.0:
            out_ax.set_xlim(
                float(np.min(all_t)) - 0.02 * span_t,
                float(np.max(all_t)) + 0.03 * span_t,
            )

        all_p = np.concatenate([p_hist, p_fc, np.asarray(y_refs, dtype=np.float64)])
        _pad_flat_ylim(out_ax, all_p, float(p_hist[0]))

        _apply_engineering_style(
            out_ax,
            title=title or "Reservoir Pressure History & Forecast",
            xlabel=x_label,
            ylabel="Average Reservoir Pressure (psi)",
        )
        _add_styled_legend(out_ax, loc="best")
        return _finalize_figure(fig, created_new, save_path)


__all__ = [
    "SCREEN_DPI",
    "EXPORT_DPI",
    "save_figure",
    "plot_havlena_odeh_gas_cap",
    "plot_havlena_odeh_water_drive",
    "plot_campbell",
    "plot_drive_indices",
    "plot_aquifer_comparison",
    "plot_pressure_forecast",
]
