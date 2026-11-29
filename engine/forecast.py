"""
Constant-Rate Reservoir Pressure Depletion Forecaster.

This module implements future reservoir pressure forecasting in standard oilfield
units by coupling the fitted Material Balance Equation (MBE) parameters from
``engine.mbe.fit_mbe_model`` with black-oil PVT correlations (``engine.pvt``) and
analytical aquifer influx models (``engine.aquifer``):

- Pressure (P, Pi, Pb, P_min): psi
- Temperature (T): °F
- Oil / Water Rates (qo, qw, qwi): STB/day
- Cumulative Oil / Water Production & Injection (Np, Wp, Wi): STB
- Cumulative Gas Production (Gp): SCF
- Producing & Solution Gas-Oil Ratios (Rp, Rs, Rsi, GOR): SCF/STB
- Formation Volume Factors (Bo, Boi, Bw): rb/STB
- Gas Formation Volume Factor (Bg, Bgi): rb/SCF
- Underground Fluid Withdrawal (F): reservoir barrels (rb)
- Cumulative Aquifer Water Influx (We): reservoir barrels (rb)
- Expansion Terms (Eo, Eg, Efw, Et): rb/STB
- Original Oil in Place (N): STB
- Time (t, dt): days
"""

from dataclasses import dataclass, fields
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from engine.aquifer import (
    _validate_veh_geometry,
    carter_tracy_aquifer_influx,
    dimensionless_pressure,
    dimensionless_pressure_derivative,
    dimensionless_time,
    pot_aquifer_influx,
    schilthuis_aquifer_influx,
    stehfest_weights,
    veh_aquifer_influx,
    veh_dimensionless_influx,
)
from engine.mbe import (
    _ALLOWED_AQUIFER_KWARGS,
    MBEResult,
    _normalize_aquifer_model,
    _read_numeric_column,
    _resolve_column,
    _resolve_time_days,
    _validate_scalar_non_negative,
    _validate_scalar_positive,
    calculate_total_expansion,
    calculate_underground_withdrawal,
)
from engine.pvt import (
    expansion_gas,
    expansion_oil,
    expansion_rock_water,
    gas_fvf,
    standing_bubble_point_pressure,
    standing_oil_fvf,
    standing_solution_gor,
)

# Mean Gregorian calendar month length in days (365.25 / 12)
DAYS_PER_MONTH: float = 30.4375


@dataclass
class ForecastResult:
    """
    Structured reservoir pressure depletion forecast returned by ``forecast_pressure``.

    Attributes
    ----------
    forecast_df : pd.DataFrame
        Future monthly forecast table with columns:
        ``month_index``, ``time_days``, ``pressure_psi``, ``Np_STB``, ``Gp_SCF``,
        ``Wp_STB``, ``Wi_STB``, ``Rp_SCF_STB``, ``Bo_rb_STB``, ``Rs_SCF_STB``,
        ``Bg_rb_SCF``, ``Eo_rb_STB``, ``Eg_rb_STB``, ``Efw_rb_STB``, ``Et_rb_STB``,
        ``F_rb``, ``We_rb``, ``mbe_residual_rb``, ``recovery_factor_pct``,
        and ``abandonment_reached``.
    N : float
        Fitted Original Oil in Place (OOIP) in stock-tank barrels (STB).
    m : float
        Gas-cap ratio (dimensionless, V_gi / V_oi).
    aquifer_model : str
        Canonical aquifer model identifier (``"none"``, ``"pot"``, ``"schilthuis"``,
        ``"carter_tracy"``, or ``"veh"``).
    aquifer_constant : float
        Fitted aquifer influx constant (``0.0``, ``pot_coeff`` in rb/psi, ``C`` in
        rb/(day*psi), or ``B`` in rb/psi).
    oil_rate_stb_day : float
        Constant forecast oil production rate in STB/day.
    water_cut : float
        Forecast producing water cut fraction (0.0 to < 1.0).
    water_rate_stb_day : float
        Constant forecast water production rate in STB/day.
    water_injection_rate_stb_day : float
        Constant forecast water injection rate in STB/day.
    p_min_psi : float
        Minimum abandonment / solver floor pressure in psi.
    n_months : int
        Number of forecasted monthly steps.
    abandonment_reached : bool
        True if any forecast step reached or clamped at ``p_min_psi``.
    abandonment_month : Optional[int]
        First forecast ``month_index`` at which ``p_min_psi`` was reached, or ``None``.
    final_pressure_psi : float
        Forecasted reservoir pressure at the final month in psi.
    final_np_stb : float
        Forecasted cumulative oil production at the final month in STB.
    final_recovery_factor_pct : float
        Final forecasted oil recovery factor (100 * Np / N) in percent (%).
    max_abs_residual_rb : float
        Maximum absolute MBE residual |F - (N * Et + We)| across non-clamped
        converged forecast steps in reservoir barrels (rb).
    """

    forecast_df: pd.DataFrame
    N: float
    m: float
    aquifer_model: str
    aquifer_constant: float
    oil_rate_stb_day: float
    water_cut: float
    water_rate_stb_day: float
    water_injection_rate_stb_day: float
    p_min_psi: float
    n_months: int
    abandonment_reached: bool
    abandonment_month: Optional[int]
    final_pressure_psi: float
    final_np_stb: float
    final_recovery_factor_pct: float
    max_abs_residual_rb: float

    @property
    def df(self) -> pd.DataFrame:
        """Alias for ``forecast_df``."""
        return self.forecast_df

    @property
    def month_index(self) -> np.ndarray:
        """Forecast month indices (1 .. n_months)."""
        return self.forecast_df["month_index"].to_numpy(dtype=np.int64)

    @property
    def time_days(self) -> np.ndarray:
        """Elapsed forecast time in days."""
        return self.forecast_df["time_days"].to_numpy(dtype=np.float64)

    @property
    def pressure_psi(self) -> np.ndarray:
        """Forecasted reservoir pressure in psi."""
        return self.forecast_df["pressure_psi"].to_numpy(dtype=np.float64)

    @property
    def Np_STB(self) -> np.ndarray:
        """Forecasted cumulative oil production in STB."""
        return self.forecast_df["Np_STB"].to_numpy(dtype=np.float64)

    @property
    def F_rb(self) -> np.ndarray:
        """Forecasted underground fluid withdrawal in rb."""
        return self.forecast_df["F_rb"].to_numpy(dtype=np.float64)

    @property
    def We_rb(self) -> np.ndarray:
        """Forecasted cumulative aquifer water influx in rb."""
        return self.forecast_df["We_rb"].to_numpy(dtype=np.float64)

    @property
    def recovery_factor_pct(self) -> np.ndarray:
        """Forecasted oil recovery factor in percent (%)."""
        return self.forecast_df["recovery_factor_pct"].to_numpy(dtype=np.float64)

    def to_dataframe(self) -> pd.DataFrame:
        """Return a copy of the forecast DataFrame."""
        return self.forecast_df.copy()

    def to_dict(self) -> dict[str, Any]:
        """Return result fields as a dictionary."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def keys(self) -> list[str]:
        """Return dictionary-style keys supported by ``ForecastResult``."""
        return list(self.to_dict().keys())

    def __len__(self) -> int:
        return len(self.forecast_df)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (hasattr(self, key) or key in self.forecast_df.columns)

    def __getitem__(self, key: str) -> Any:
        if not isinstance(key, str):
            raise KeyError(f"Unknown ForecastResult key: {key!r}")
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.forecast_df.columns:
            return self.forecast_df[key]
        raise KeyError(f"Unknown ForecastResult key: {key!r}")


class _AquiferStepEvaluator:
    """
    Incremental / history-continuous aquifer influx evaluator for monthly forecasting.

    Maintains historical time and pressure arrays and evaluates cumulative water
    influx We (rb) at each trial pressure without redundant recomputation across
    ``brentq`` iterations, while remaining mathematically identical to appending
    the trial step to ``engine.aquifer`` full-history solvers.
    """

    def __init__(
        self,
        aquifer_model: str,
        aquifer_constant: float,
        t_hist: np.ndarray,
        p_hist: np.ndarray,
        pi_default: float,
        aquifer_kwargs: Optional[dict[str, Any]],
    ) -> None:
        self.model = aquifer_model
        self.coeff = _validate_scalar_non_negative(aquifer_constant, "Aquifer constant")

        kwargs = dict(aquifer_kwargs) if aquifer_kwargs is not None else {}
        unknown = set(kwargs.keys()) - _ALLOWED_AQUIFER_KWARGS[self.model]
        if unknown:
            raise ValueError(
                f"Unsupported aquifer_kwargs {sorted(unknown)} for aquifer_model='{self.model}'. "
                f"Allowed keys: {sorted(_ALLOWED_AQUIFER_KWARGS[self.model])}."
            )

        self.aq_pi = float(kwargs.pop("pi", pi_default))
        if not np.isfinite(self.aq_pi):
            raise ValueError(f"Initial aquifer pressure Pi must be finite, got {self.aq_pi}.")

        self.t_list: list[float] = t_hist.astype(np.float64).tolist()
        self.p_list: list[float] = p_hist.astype(np.float64).tolist()

        # Model-specific state
        self.we_prev: float = 0.0
        self.td_list: list[float] = []
        self.td_slope: Optional[float] = None
        self.diffusivity_params: Optional[dict[str, float]] = None
        self.geom: str = "radial_infinite"
        self.rd_val: Optional[float] = None
        self.stehfest_n: int = 12
        self.dp_prefix: list[float] = []

        # Per-step precomputed trial state
        self._step_t_prev: float = float(t_hist[-1])
        self._step_p_prev: float = float(p_hist[-1])
        self._step_dt: float = 0.0
        self._step_td_k: float = 0.0
        self._step_td_prev: float = 0.0
        self._step_pd_k: float = 0.0
        self._step_dpd_k: float = 0.0
        self._step_veh_base_we: float = 0.0
        self._step_veh_wed_last: float = 0.0

        self._initialize_history(t_hist, p_hist, kwargs)

    def _resolve_td_history(
        self,
        t_hist: np.ndarray,
        kwargs: dict[str, Any],
    ) -> np.ndarray:
        """Resolve dimensionless time history and future tD extrapolation parameters."""
        if "t_d" in kwargs and kwargs["t_d"] is not None:
            td_hist = np.asarray(kwargs["t_d"], dtype=np.float64)
            if td_hist.ndim != 1 or td_hist.size != t_hist.size:
                raise ValueError("t_d must be a 1D array matching historical DataFrame length.")
            if not np.all(np.isfinite(td_hist)) or np.any(td_hist < 0.0):
                raise ValueError("t_d must contain finite, non-negative values.")
            if np.any(np.diff(td_hist) < 0.0):
                raise ValueError("t_d must be monotonically non-decreasing.")

            dt_span = float(t_hist[-1] - t_hist[0])
            if dt_span > 0.0:
                self.td_slope = float((td_hist[-1] - td_hist[0]) / dt_span)
            elif t_hist[0] > 0.0:
                self.td_slope = float(td_hist[0] / t_hist[0])
            else:
                raise ValueError(
                    "Cannot extrapolate precomputed 't_d' to future steps when historical "
                    "time span is zero; provide diffusivity parameters (k, phi, mu_w, ct, re)."
                )
            return td_hist

        req_keys = ("k", "phi", "mu_w", "ct", "re")
        missing = [key for key in req_keys if kwargs.get(key) is None]
        if missing:
            raise ValueError(
                f"Provide 't_d' or all diffusivity parameters for aquifer_model='{self.model}'; "
                f"missing: {missing}."
            )
        self.diffusivity_params = {key: float(kwargs[key]) for key in req_keys}
        return np.asarray(
            dimensionless_time(t_hist, **self.diffusivity_params),
            dtype=np.float64,
        )

    def _compute_td_at_time(self, t_days: float) -> float:
        """Compute dimensionless time tD at elapsed time ``t_days``."""
        if self.diffusivity_params is not None:
            return float(dimensionless_time(t_days, **self.diffusivity_params))
        assert self.td_slope is not None
        return float(self.td_list[-1] + self.td_slope * (t_days - self.t_list[-1]))

    def _initialize_history(
        self,
        t_hist: np.ndarray,
        p_hist: np.ndarray,
        kwargs: dict[str, Any],
    ) -> None:
        """Validate model-specific kwargs and compute cumulative We at end of history."""
        if self.model == "none":
            return

        if self.model == "pot":
            if "cw" in kwargs:
                _validate_scalar_non_negative(kwargs["cw"], "Aquifer cw")
            if "cf" in kwargs:
                _validate_scalar_non_negative(kwargs["cf"], "Aquifer cf")
            if "theta" in kwargs:
                theta_val = float(kwargs["theta"])
                if not np.isfinite(theta_val) or theta_val <= 0.0 or theta_val > 360.0:
                    raise ValueError(
                        f"Encroachment angle theta must be in (0.0, 360.0] degrees, got {theta_val}."
                    )
            self.we_prev = float(
                pot_aquifer_influx(
                    p=float(p_hist[-1]),
                    pi=self.aq_pi,
                    cw=1.0,
                    cf=0.0,
                    wi_aquifer=self.coeff,
                    theta=360.0,
                )
            )
            return

        if self.model == "schilthuis":
            we_hist = schilthuis_aquifer_influx(
                time_days=t_hist,
                pressures=p_hist,
                c=self.coeff,
                pi=self.aq_pi,
            )
            self.we_prev = float(we_hist[-1])
            return

        td_hist = self._resolve_td_history(t_hist, kwargs)
        self.td_list = td_hist.astype(np.float64).tolist()

        if self.model == "carter_tracy":
            we_hist = carter_tracy_aquifer_influx(
                time_days=t_hist,
                pressures=p_hist,
                b=self.coeff,
                pi=self.aq_pi,
                t_d=td_hist,
            )
            self.we_prev = float(we_hist[-1])
            return

        # self.model == "veh"
        r_d = kwargs.get("rD")
        ra = kwargs.get("ra")
        re_val = kwargs.get("re")
        if r_d is None and ra is not None and re_val is not None:
            ra_pos = _validate_scalar_positive(float(ra), "Aquifer radius ra")
            re_pos = _validate_scalar_positive(float(re_val), "Reservoir radius re")
            r_d = ra_pos / re_pos

        geometry = str(kwargs.get("geometry", "radial_infinite"))
        self.geom, self.rd_val = _validate_veh_geometry(geometry, r_d)
        self.stehfest_n = int(kwargs.get("n", 12))
        stehfest_weights(self.stehfest_n)

        we_hist = veh_aquifer_influx(
            time_days=t_hist,
            pressures=p_hist,
            b=self.coeff,
            pi=self.aq_pi,
            t_d=td_hist,
            geometry=self.geom,
            rD=self.rd_val,
            n=self.stehfest_n,
        )
        self.we_prev = float(we_hist[-1])

        m_steps = p_hist.size
        if m_steps >= 2:
            if p_hist[0] == self.aq_pi:
                self.dp_prefix.append(float(0.5 * (self.aq_pi - p_hist[1])))
            else:
                self.dp_prefix.append(float(self.aq_pi - 0.5 * (p_hist[0] + p_hist[1])))
            for idx in range(2, m_steps):
                self.dp_prefix.append(float(0.5 * (p_hist[idx - 2] - p_hist[idx])))

    def prepare_step(self, t_k: float) -> None:
        """Precompute time-dependent aquifer kernel values for forecast step at ``t_k``."""
        self._step_t_prev = self.t_list[-1]
        self._step_p_prev = self.p_list[-1]
        self._step_dt = t_k - self._step_t_prev

        if self.model in ("none", "pot", "schilthuis") or self.coeff == 0.0:
            return

        self._step_td_prev = self.td_list[-1]
        self._step_td_k = self._compute_td_at_time(t_k)

        if self.model == "carter_tracy":
            if self._step_td_k > self._step_td_prev:
                self._step_pd_k = float(dimensionless_pressure(self._step_td_k))
                self._step_dpd_k = float(dimensionless_pressure_derivative(self._step_td_k))
            return

        # self.model == "veh"
        dt_d_vec = self._step_td_k - np.asarray(self.td_list, dtype=np.float64)
        wed_vec = np.asarray(
            veh_dimensionless_influx(
                dt_d_vec,
                geometry=self.geom,
                rD=self.rd_val,
                n=self.stehfest_n,
            ),
            dtype=np.float64,
        )
        if self.dp_prefix:
            dp_arr = np.asarray(self.dp_prefix, dtype=np.float64)
            self._step_veh_base_we = self.coeff * float(np.dot(wed_vec[:-1], dp_arr))
        else:
            self._step_veh_base_we = 0.0
        self._step_veh_wed_last = float(wed_vec[-1])

    def eval_we(self, p_trial: float) -> float:
        """Evaluate cumulative water influx We (rb) at the prepared time and trial pressure."""
        if self.model == "none" or self.coeff == 0.0:
            return 0.0

        if self.model == "pot":
            return float(
                pot_aquifer_influx(
                    p=p_trial,
                    pi=self.aq_pi,
                    cw=1.0,
                    cf=0.0,
                    wi_aquifer=self.coeff,
                    theta=360.0,
                )
            )

        if self.model == "schilthuis":
            avg_dp = 0.5 * ((self.aq_pi - self._step_p_prev) + (self.aq_pi - p_trial))
            return float(self.we_prev + self.coeff * avg_dp * self._step_dt)

        if self.model == "carter_tracy":
            dt_d = self._step_td_k - self._step_td_prev
            if dt_d <= 0.0:
                return float(self.we_prev)
            denom = self._step_pd_k - self._step_td_prev * self._step_dpd_k
            numer = self.coeff * (self.aq_pi - p_trial) - self.we_prev * self._step_dpd_k
            return float(self.we_prev + (numer / denom) * dt_d)

        # self.model == "veh"
        if len(self.p_list) == 1:
            if self.p_list[0] == self.aq_pi:
                dp_last = 0.5 * (self.aq_pi - p_trial)
            else:
                dp_last = self.aq_pi - 0.5 * (self.p_list[0] + p_trial)
        else:
            dp_last = 0.5 * (self.p_list[-2] - p_trial)
        return float(self._step_veh_base_we + self.coeff * self._step_veh_wed_last * dp_last)

    def commit_step(self, t_k: float, p_k: float) -> float:
        """Commit converged step ``(t_k, p_k)`` to continuous aquifer history and return We."""
        we_k = self.eval_we(p_k)
        if self.model == "veh":
            if len(self.p_list) == 1:
                if self.p_list[0] == self.aq_pi:
                    dp_last = 0.5 * (self.aq_pi - p_k)
                else:
                    dp_last = self.aq_pi - 0.5 * (self.p_list[0] + p_k)
            else:
                dp_last = 0.5 * (self.p_list[-2] - p_k)
            self.dp_prefix.append(float(dp_last))

        self.t_list.append(float(t_k))
        self.p_list.append(float(p_k))
        if self.model in ("carter_tracy", "veh"):
            self.td_list.append(float(self._step_td_k))
        self.we_prev = we_k
        return we_k


def _solve_pressure_step(
    residual_fn: Any,
    p_min_psi: float,
    p_prev: float,
    pi_val: float,
) -> tuple[float, bool]:
    """
    Solve g(P) = F(P) - [N * Et(P) + We(P)] = 0 using ``scipy.optimize.brentq``.

    Brackets primarily between ``p_min_psi`` and ``p_prev`` (or ``pi_val`` / upper bound
    if water injection or aquifer support causes pressure rise), and cleanly clamps to
    ``p_min_psi`` with ``reached_p_min=True`` when reservoir energy cannot support
    withdrawal above ``p_min_psi``.
    """
    g_min = float(residual_fn(p_min_psi))
    if abs(g_min) <= 1e-7:
        return p_min_psi, True

    if p_prev <= p_min_psi:
        if g_min > 0.0:
            return p_min_psi, True
        p_low = p_min_psi
    else:
        g_prev = float(residual_fn(p_prev))
        if abs(g_prev) <= 1e-7:
            return p_prev, False

        # Standard depletion root bracketed in [p_min_psi, p_prev]
        if (g_min < 0.0 < g_prev) or (g_min > 0.0 > g_prev):
            p_sol = float(
                brentq(residual_fn, p_min_psi, p_prev, xtol=1e-9, rtol=1e-12, maxiter=200)
            )
            return p_sol, False

        # Both endpoints > 0: withdrawal exceeds expansion/influx even at p_min_psi
        if g_min > 0.0 and g_prev > 0.0:
            return p_min_psi, True

        p_low = p_prev

    # Both endpoints < 0: repressurization (water injection / aquifer buildup) pushes P > p_low
    p_max_cap = max(5.0 * pi_val, p_low * 3.0, 25000.0)
    candidates = [max(pi_val, p_low * 1.1)]
    curr = candidates[0]
    while curr < p_max_cap:
        curr = min(p_max_cap, max(curr * 1.5, curr + 500.0))
        candidates.append(curr)

    for p_high in candidates:
        if p_high <= p_low:
            continue
        g_high = float(residual_fn(p_high))
        if abs(g_high) <= 1e-7:
            return p_high, False
        if g_high > 0.0:
            p_sol = float(
                brentq(residual_fn, p_low, p_high, xtol=1e-9, rtol=1e-12, maxiter=200)
            )
            return p_sol, False
        p_low = p_high

    if p_prev <= p_min_psi:
        return p_min_psi, True

    raise ValueError(
        "Failed to bracket material balance root within physical pressure bounds "
        f"[{p_min_psi:.2f}, {p_max_cap:.2f}] psi."
    )


def forecast_pressure(
    df: pd.DataFrame,
    mbe_result: MBEResult,
    temp_f: float,
    api: float,
    gas_gravity: float,
    oil_rate_stb_day: float,
    n_months: int = 36,
    pi: Optional[float] = None,
    pb: Optional[float] = None,
    rsi: Optional[float] = None,
    cw: float = 3.0e-6,
    cf: float = 4.0e-6,
    swi: float = 0.20,
    co: Optional[float] = None,
    z_method: str = "papay",
    forecast_gor_scf_stb: Optional[float] = None,
    water_cut: float = 0.0,
    water_rate_stb_day: Optional[float] = None,
    water_injection_rate_stb_day: float = 0.0,
    bw: Optional[float] = None,
    p_min_psi: float = 100.0,
    aquifer_kwargs: Optional[dict[str, Any]] = None,
    dt_days: float = DAYS_PER_MONTH,
) -> ForecastResult:
    """
    Forecast future monthly reservoir pressure depletion at constant withdrawal rates.

    Advances cumulative oil (``Np``), water production (``Wp``), and water injection
    (``Wi``) in steps of ``dt_days`` (default ``30.4375`` days/month) and solves the
    Material Balance residual ``g(P) = F(P) - [N * Et(P) + We(P)] = 0`` using
    ``scipy.optimize.brentq`` while maintaining continuous time/pressure history for
    all five aquifer modes (``none``, ``pot``, ``schilthuis``, ``carter_tracy``, ``veh``).

    Parameters
    ----------
    df : pd.DataFrame
        Historical production and pressure DataFrame.
    mbe_result : MBEResult
        Fitted MBE result from ``engine.mbe.fit_mbe_model``.
    temp_f : float
        Reservoir temperature in °F.
    api : float
        Stock-tank oil gravity in °API.
    gas_gravity : float
        Separator gas specific gravity (air = 1.0).
    oil_rate_stb_day : float
        Constant future oil production rate in STB/day (>= 0).
    n_months : int, default 36
        Number of future monthly steps to forecast (>= 1).
    pi : Optional[float], optional
        Initial reservoir pressure in psi. Defaults to ``df`` initial pressure.
    pb : Optional[float], optional
        Bubble point pressure in psi. Derived from ``rsi`` or ``df`` if None.
    rsi : Optional[float], optional
        Initial solution GOR in SCF/STB. Derived from ``pb`` or ``df`` if None.
    cw : float, default 3.0e-6
        Connate water compressibility in psi^-1 (>= 0).
    cf : float, default 4.0e-6
        Formation rock compressibility in psi^-1 (>= 0).
    swi : float, default 0.20
        Initial connate water saturation (fraction in [0.0, 1.0)).
    co : Optional[float], optional
        Undersaturated oil compressibility in psi^-1. If None, estimated via Vasquez-Beggs.
    z_method : str, default "papay"
        Gas Z-factor correlation method (``"papay"`` or ``"hall_yarborough"``).
    forecast_gor_scf_stb : Optional[float], optional
        Constant incremental producing GOR during forecast in SCF/STB.
        Defaults to last historical ``Rp`` if positive, otherwise current ``Rs(P)``.
    water_cut : float, default 0.0
        Producing water cut fraction in [0.0, 1.0), used if ``water_rate_stb_day`` is None.
    water_rate_stb_day : Optional[float], optional
        Constant future water production rate in STB/day (>= 0). Overrides ``water_cut``.
    water_injection_rate_stb_day : float, default 0.0
        Constant future water injection rate in STB/day (>= 0).
    bw : Optional[float], optional
        Water formation volume factor in rb/STB (> 0). Defaults to last historical ``Bw``
        if present in ``df``, otherwise ``1.0``.
    p_min_psi : float, default 100.0
        Minimum abandonment / solver pressure floor in psi (> 0).
    aquifer_kwargs : Optional[dict[str, Any]], optional
        Aquifer diffusivity/geometry parameters matching ``mbe_result.aquifer_model``.
    dt_days : float, default 30.4375
        Duration of each monthly forecast step in days (> 0).

    Returns
    -------
    ForecastResult
        Structured forecast object containing the monthly DataFrame and summary metrics.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Historical production DataFrame 'df' must be a non-empty DataFrame.")
    if not isinstance(mbe_result, MBEResult):
        raise TypeError(f"Expected MBEResult, got {type(mbe_result).__name__}.")
    if isinstance(n_months, bool) or not isinstance(n_months, (int, np.integer)) or int(n_months) < 1:
        raise ValueError(f"n_months must be an integer >= 1, got {n_months}.")
    n_steps = int(n_months)

    qo_rate = _validate_scalar_non_negative(oil_rate_stb_day, "oil_rate_stb_day")
    qwi_rate = _validate_scalar_non_negative(
        water_injection_rate_stb_day, "water_injection_rate_stb_day"
    )
    dt_step = _validate_scalar_positive(dt_days, "dt_days")
    p_floor = _validate_scalar_positive(p_min_psi, "p_min_psi")
    cw_val = _validate_scalar_non_negative(cw, "cw")
    cf_val = _validate_scalar_non_negative(cf, "cf")

    swi_val = float(swi)
    if not np.isfinite(swi_val) or swi_val < 0.0 or swi_val >= 1.0:
        raise ValueError(f"swi must be in [0.0, 1.0), got {swi}.")

    wc_val = float(water_cut)
    if not np.isfinite(wc_val) or wc_val < 0.0 or wc_val >= 1.0:
        raise ValueError(f"water_cut must be in [0.0, 1.0), got {water_cut}.")

    if water_rate_stb_day is not None:
        if wc_val != 0.0:
            raise ValueError("Specify either 'water_cut' or 'water_rate_stb_day', not both.")
        qw_rate = _validate_scalar_non_negative(water_rate_stb_day, "water_rate_stb_day")
        effective_wc = qw_rate / (qo_rate + qw_rate) if (qo_rate + qw_rate) > 0.0 else 0.0
    else:
        qw_rate = qo_rate * (wc_val / (1.0 - wc_val)) if wc_val > 0.0 else 0.0
        effective_wc = wc_val

    if forecast_gor_scf_stb is not None:
        gor_fixed: Optional[float] = _validate_scalar_non_negative(
            forecast_gor_scf_stb, "forecast_gor_scf_stb"
        )
    else:
        gor_fixed = None

    # Extract historical state arrays
    p_col = _resolve_column(df, ("pressure_psi", "P", "pressure"))
    if p_col is None:
        raise ValueError("Historical DataFrame must contain a pressure column ('pressure_psi', 'P', or 'pressure').")
    p_hist = _read_numeric_column(df, p_col)

    np_col = _resolve_column(df, ("Np_STB", "Np"))
    if np_col is None:
        raise ValueError("Historical DataFrame must contain cumulative oil ('Np_STB' or 'Np').")
    np_hist = _read_numeric_column(df, np_col)
    if np.any(np_hist < 0.0):
        raise ValueError("Historical cumulative oil Np must be non-negative.")

    t_hist_opt = _resolve_time_days(df)
    if t_hist_opt is None:
        t_hist = np.zeros(len(df), dtype=np.float64)
    else:
        t_hist = t_hist_opt

    wp_col = _resolve_column(df, ("Wp_STB", "Wp"))
    wi_col = _resolve_column(df, ("Wi_STB", "Wi"))
    wp_prev = float(_read_numeric_column(df, wp_col)[-1]) if wp_col is not None else 0.0
    wi_prev = float(_read_numeric_column(df, wi_col)[-1]) if wi_col is not None else 0.0

    if bw is not None:
        bw_val = _validate_scalar_positive(bw, "bw")
    else:
        bw_col = _resolve_column(df, ("Bw_rb_STB", "Bw"))
        bw_val = float(_read_numeric_column(df, bw_col)[-1]) if bw_col is not None else 1.0
        _validate_scalar_positive(bw_val, "Bw")

    gp_col = _resolve_column(df, ("Gp_SCF", "Gp"))
    rp_col = _resolve_column(df, ("Rp_SCF_STB", "Rp"))
    np_prev = float(np_hist[-1])
    if gp_col is not None:
        gp_prev = float(_read_numeric_column(df, gp_col)[-1])
        rp_last = gp_prev / np_prev if np_prev > 0.0 else 0.0
    elif rp_col is not None:
        rp_last = float(_read_numeric_column(df, rp_col)[-1])
        gp_prev = rp_last * np_prev
    else:
        rp_last = 0.0
        gp_prev = 0.0

    # Resolve PVT reference state (Pi, Pb, Rsi, Boi, Bgi)
    pi_val = float(pi) if pi is not None else float(p_hist[0])
    if not np.isfinite(pi_val) or pi_val <= 0.0:
        raise ValueError(f"Initial pressure pi must be strictly positive, got {pi_val}.")

    rs_col = _resolve_column(df, ("Rs_SCF_STB", "Rs"))
    if pb is None and rsi is None:
        if rs_col is not None:
            rsi_val = float(_read_numeric_column(df, rs_col)[0])
            pb_val = float(standing_bubble_point_pressure(rsi_val, temp_f, api, gas_gravity))
        else:
            pb_val = pi_val
            rsi_val = float(standing_solution_gor(pb_val, temp_f, api, gas_gravity, pb=pb_val))
    elif pb is None:
        rsi_val = _validate_scalar_non_negative(float(rsi), "rsi")
        pb_val = float(standing_bubble_point_pressure(rsi_val, temp_f, api, gas_gravity))
    elif rsi is None:
        pb_val = _validate_scalar_non_negative(float(pb), "pb")
        rsi_val = float(standing_solution_gor(pb_val, temp_f, api, gas_gravity, pb=pb_val))
    else:
        pb_val = _validate_scalar_non_negative(float(pb), "pb")
        rsi_val = _validate_scalar_non_negative(float(rsi), "rsi")

    boi_val = float(standing_oil_fvf(pi_val, pb_val, rsi_val, temp_f, api, gas_gravity, co=co))
    bgi_val = float(gas_fvf(pi_val, temp_f, gas_gravity=gas_gravity, z_method=z_method))

    n_ooip = _validate_scalar_positive(mbe_result.N, "mbe_result.N")
    m_ratio = _validate_scalar_non_negative(mbe_result.m, "mbe_result.m")
    model_name = _normalize_aquifer_model(mbe_result.aquifer_model)

    aq_eval = _AquiferStepEvaluator(
        aquifer_model=model_name,
        aquifer_constant=mbe_result.aquifer_constant,
        t_hist=t_hist,
        p_hist=p_hist,
        pi_default=pi_val,
        aquifer_kwargs=aquifer_kwargs,
    )

    # Determine incremental GOR mode: explicit value -> historical Rp (if > 0) -> current Rs(P)
    gor_const: Optional[float] = gor_fixed if gor_fixed is not None else (rp_last if rp_last > 0.0 else None)

    d_np = qo_rate * dt_step
    d_wp = qw_rate * dt_step
    d_wi = qwi_rate * dt_step

    t_curr = float(t_hist[-1])
    p_curr = float(p_hist[-1])

    records: list[dict[str, Any]] = []
    any_abandonment = False
    abandonment_month: Optional[int] = None
    non_clamped_residuals: list[float] = []

    def _eval_state(p_psi: float, np_val: float, wp_val: float, wi_val: float) -> tuple[
        float, float, float, float, float, float, float, float, float, float, float
    ]:
        rs_p = float(standing_solution_gor(p_psi, temp_f, api, gas_gravity, pb=pb_val, rsi=rsi_val))
        bo_p = float(standing_oil_fvf(p_psi, pb_val, rsi_val, temp_f, api, gas_gravity, co=co, rs=rs_p))
        bg_p = float(gas_fvf(p_psi, temp_f, gas_gravity=gas_gravity, z_method=z_method))

        gor_step = gor_const if gor_const is not None else rs_p
        gp_val = gp_prev + gor_step * d_np
        rp_val = gp_val / np_val if np_val > 0.0 else 0.0

        f_val = float(
            calculate_underground_withdrawal(
                Np=np_val,
                Rp=rp_val,
                Bo=bo_p,
                Rs=rs_p,
                Bg=bg_p,
                Wp=wp_val,
                Wi=wi_val,
                Bw=bw_val,
            )
        )
        eo_p = float(expansion_oil(bo_p, bg_p, rs_p, boi=boi_val, rsi=rsi_val))
        eg_p = float(expansion_gas(bg_p, bgi=bgi_val, boi=boi_val))
        efw_p = float(
            expansion_rock_water(
                p_psi, pi=pi_val, boi=boi_val, cw=cw_val, cf=cf_val, swi=swi_val, m=m_ratio
            )
        )
        et_p = float(calculate_total_expansion(eo_p, eg_p, efw_p, m=m_ratio))
        we_p = aq_eval.eval_we(p_psi)
        return gp_val, rp_val, bo_p, rs_p, bg_p, eo_p, eg_p, efw_p, et_p, f_val, we_p

    for month_idx in range(1, n_steps + 1):
        t_curr += dt_step
        np_curr = np_prev + d_np
        wp_curr = wp_prev + d_wp
        wi_curr = wi_prev + d_wi

        aq_eval.prepare_step(t_curr)

        def _residual(p_trial: float) -> float:
            _, _, _, _, _, _, _, _, et_p, f_val, we_p = _eval_state(
                p_trial, np_curr, wp_curr, wi_curr
            )
            return f_val - (n_ooip * et_p + we_p)

        p_solved, step_abandoned = _solve_pressure_step(
            _residual,
            p_min_psi=p_floor,
            p_prev=p_curr,
            pi_val=pi_val,
        )

        gp_curr, rp_curr, bo_curr, rs_curr, bg_curr, eo_curr, eg_curr, efw_curr, et_curr, f_curr, _ = _eval_state(
            p_solved, np_curr, wp_curr, wi_curr
        )
        we_curr = aq_eval.commit_step(t_curr, p_solved)
        mbe_resid = f_curr - (n_ooip * et_curr + we_curr)

        if step_abandoned:
            any_abandonment = True
            if abandonment_month is None:
                abandonment_month = month_idx
        else:
            non_clamped_residuals.append(abs(mbe_resid))

        rf_pct = 100.0 * np_curr / n_ooip

        records.append(
            {
                "month_index": month_idx,
                "time_days": t_curr,
                "pressure_psi": p_solved,
                "Np_STB": np_curr,
                "Gp_SCF": gp_curr,
                "Wp_STB": wp_curr,
                "Wi_STB": wi_curr,
                "Rp_SCF_STB": rp_curr,
                "Bo_rb_STB": bo_curr,
                "Rs_SCF_STB": rs_curr,
                "Bg_rb_SCF": bg_curr,
                "Eo_rb_STB": eo_curr,
                "Eg_rb_STB": eg_curr,
                "Efw_rb_STB": efw_curr,
                "Et_rb_STB": et_curr,
                "F_rb": f_curr,
                "We_rb": we_curr,
                "mbe_residual_rb": mbe_resid,
                "recovery_factor_pct": rf_pct,
                "abandonment_reached": bool(step_abandoned),
            }
        )

        # Advance cumulative state to next month
        p_curr = p_solved
        np_prev = np_curr
        gp_prev = gp_curr
        wp_prev = wp_curr
        wi_prev = wi_curr

    forecast_df = pd.DataFrame(records)
    max_abs_res = max(non_clamped_residuals) if non_clamped_residuals else 0.0

    return ForecastResult(
        forecast_df=forecast_df,
        N=n_ooip,
        m=m_ratio,
        aquifer_model=model_name,
        aquifer_constant=float(mbe_result.aquifer_constant),
        oil_rate_stb_day=qo_rate,
        water_cut=effective_wc,
        water_rate_stb_day=qw_rate,
        water_injection_rate_stb_day=qwi_rate,
        p_min_psi=p_floor,
        n_months=n_steps,
        abandonment_reached=any_abandonment,
        abandonment_month=abandonment_month,
        final_pressure_psi=float(forecast_df["pressure_psi"].iloc[-1]),
        final_np_stb=float(forecast_df["Np_STB"].iloc[-1]),
        final_recovery_factor_pct=float(forecast_df["recovery_factor_pct"].iloc[-1]),
        max_abs_residual_rb=float(max_abs_res),
    )


__all__ = [
    "DAYS_PER_MONTH",
    "ForecastResult",
    "forecast_pressure",
]
