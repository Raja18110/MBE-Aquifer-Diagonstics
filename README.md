# Material Balance Equation (MBE) & Analytical Aquifer Influx Modeling for Reservoir Drive Diagnostics

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mbe-aquifer-diagnostics.streamlit.app/)

**Live Interactive Dashboard:** https://mbe-aquifer-diagnostics.streamlit.app/

A modular Python reservoir engineering suite for **Black-Oil PVT modeling**, **Havlena-Odeh & Campbell material balance diagnostics**, **analytical steady/unsteady-state aquifer influx modeling**, **dynamic drive-index partitioning**, **Brent-solver pressure depletion forecasting**, **automated OpenPyXL reporting**, and **interactive Streamlit analytics with Live Monthly Replay**.

All engineering calculations, unit conversions, diagnostic tables, and visualizations operate strictly in standard oilfield units (`STB`, `MMSTB`, `SCF`, `psi`, `rb/STB`, `rb/SCF`, `cp`, `md`, `ft`, `days`).

---

## Key Capabilities

- **Data Ingestion & Unit Standardization (`data/loader.py`)**
  - Parses Equinor Volve daily production Excel/CSV exports (`data/raw/Volve production data.xlsx`), aggregates daily volumes to monthly sums and gauge pressures to monthly means (ignoring offline/zero-pressure readings), and converts metric units (`Sm³`, `bar`) to oilfield units (`STB`, `SCF`, `psi`).
  - Built-in validation benchmarks (`volumetric_oil`, `water_drive`) and flexible custom CSV ingestion with wellbore filtering.
- **Black-Oil PVT & MBE Expansion Engine (`engine/pvt.py`)**
  - **Oil & Gas Correlations**: Standing's bubble-point pressure ($P_b$), solution GOR ($R_s$), and oil FVF ($B_o$); Vasquez-Beggs undersaturated oil compressibility ($c_o$); Sutton pseudo-critical properties ($P_{pc}, T_{pc}$); Papay explicit and Hall-Yarborough EOS real-gas $Z$-factors; gas FVF ($B_g$) and two-phase FVF ($B_t$).
  - **Expansion Terms**: Oil + dissolved gas expansion ($E_o$), gas-cap expansion ($E_g$), and formation pore/connate-water expansion ($E_{f,w}$).
- **Analytical Aquifer Influx Solvers (`engine/aquifer.py`)**
  - **Pot Aquifer**: Confined-volume instantaneous compressibility response.
  - **Schilthuis Steady-State**: Trapezoidal time-integral pressure-drop model ($C$ in $\text{rb}/(\text{day}\cdot\text{psi})$).
  - **Carter-Tracy Unsteady-State**: Non-iterative radial infinite-acting recurrence using Edwardson rational polynomial + logarithmic $p_D(t_D)$ and exact analytical derivative $p'_D(t_D)$.
  - **Van Everdingen-Hurst (VEH) Unsteady-State**: Numerical Laplace inversion via Stehfest Algorithm 368 ($n = 12$ default, exact rational weights + exponentially scaled Bessel functions `i0e`, `i1e`, `k0e`, `k1e`) across `radial_infinite`, `radial_finite` ($r_D = r_a / r_e$), and `linear_infinite` geometries with Duhamel midpoint superposition.
- **General MBE Core, Drive Indices & Optimizer (`engine/mbe.py`)**
  - Computes underground fluid withdrawal ($F$), total expansion ($E_t = E_o + m E_g + E_{f,w}$), Havlena-Odeh Plot 1 ($F/E_o$ vs. $E_g/E_o$) and Plot 2 ($F/E_t$ vs. $W_e/E_t$), and Campbell curve ($F/E_t$ vs. $N_p$).
  - Evaluates dynamic Drive Indices ($\text{DDI} + \text{SDI} + \text{WDI} + \text{CDI} = 1.0$) across active timesteps.
  - Constrained non-linear least-squares history matching (`scipy.optimize.least_squares` with NNLS initialization) solving for OOIP ($N$), optional gas-cap ratio ($m$), and aquifer constant ($C$ or $B$), returning $R^2$ and $\text{RMSE}$.
- **Pressure Depletion Forecaster (`engine/forecast.py`)**
  - Constant-rate monthly depletion forecasting coupled with `scipy.optimize.brentq` root-finding over continuous historical-plus-forecast aquifer superposition for all 5 aquifer modes (`none`, `pot`, `schilthuis`, `carter_tracy`, `veh`), supporting producing GOR, water cut / water rate, water injection, and abandonment pressure ($P_{\min}$) clamping.
- **Publication Plots, Excel Workbooks & Interactive Dashboard (`utils/plots.py`, `utils/export.py`, `scripts/generate_report_artifacts.py`, `app.py`)**
  - Six 300 DPI Matplotlib diagnostic figures (`graph1`–`graph6`) and styled 4-sheet `.xlsx` reports (`Summary KPIs`, `MBE & Diagnostics`, `Drive Indices`, `Pressure Forecast`).
  - Five-tab Streamlit UI featuring **Live Monthly Replay Mode** to stream monthly production step-by-step and watch fitted OOIP and drive mechanisms evolve in real time.

---

## Governing Equations

### General Material Balance Equation
$$F = N \left[ E_o + m E_g + E_{f,w} \right] + W_e$$

where:
- $F = N_p \left[ B_o + (R_p - R_s) B_g \right] + (W_p - W_i) B_w$ (rb)
- $E_o = (B_o - B_{oi}) + (R_{si} - R_s) B_g = B_t - B_{oi}$ (rb/STB)
- $E_g = B_{oi} \left( \frac{B_g}{B_{gi}} - 1 \right)$ (rb/STB)
- $E_{f,w} = (1 + m) B_{oi} \left( \frac{c_w S_{wi} + c_f}{1 - S_{wi}} \right) (P_i - P)$ (rb/STB)

### Dynamic Drive Indices
$$\text{DDI} + \text{SDI} + \text{WDI} + \text{CDI} = 1.0$$

---

## Verified Benchmark & Field Results

### 1. VEH Stehfest $W_{eD}(t_D)$ vs. Exact / Dake Reference Values ($n = 12$)

| Geometry | $t_D$ | Exact / Dake $W_{eD}$ | Stehfest $W_{eD}$ | Relative Error |
|---|---:|---:|---:|---:|
| `radial_infinite` | `0.01` | `0.117721` | `0.117750` | `0.0243%` |
| `radial_infinite` | `0.10` | `0.404310` | `0.404339` | `0.0071%` |
| `radial_infinite` | `1.00` | `1.568263` | `1.568292` | `0.0019%` |
| `radial_infinite` | `10.00` | `7.401495` | `7.401525` | `0.0004%` |
| `radial_infinite` | `100.00` | `43.025102` | `43.025131` | `0.0001%` |
| `radial_infinite` | `1000.00` | `292.611277` | `292.611262` | `< 0.0001%` |
| `radial_infinite` | `10000.00` | `2198.347055` | `2198.346324` | `< 0.0001%` |
| `radial_finite` ($r_D = 2.0$) | `0.10` | `0.404337` | `0.404335` | `0.0005%` |
| `radial_finite` ($r_D = 2.0$) | `1.00` | `1.295106` | `1.295051` | `0.0042%` |
| `radial_finite` ($r_D = 2.0$) | `10.00` | `1.500000` | `1.499947` | `0.0035%` |

### 2. Textbook Benchmarks & Equinor Volve Field History Matching

*(Generated via `python scripts/generate_report_artifacts.py`; Volve PVT aligned with `app.py` defaults: $T = 220\,^\circ\text{F}$, $29.5\,^\circ\text{API}$, $\gamma_g = 0.78$, $P_i = 4,780\text{ psi}$, $R_{si} = 380\text{ SCF/STB}$, $P_b = 2,074.9\text{ psi}$, $c_w = 3\times 10^{-6}\text{ psi}^{-1}$, $c_f = 4\times 10^{-6}\text{ psi}^{-1}$, $S_{wi} = 0.20$.)*

| Case / Dataset | Model | Fitted OOIP (MMSTB) | Aquifer Constant | $R^2$ | RMSE (rb) |
|---|---|---:|---:|---:|---:|
| Volumetric Oil Benchmark | `None (Volumetric)` | `49.98` | `—` | `0.9997` | `202,320.6` |
| Water-Drive Benchmark | `Schilthuis` | `302.46` | `C = 1.8573 rb/(day·psi)` | `0.9993` | `108,682.6` |
| Water-Drive Benchmark | `Carter-Tracy` | `287.24` | `B = 114.8223 rb/psi` | `0.9994` | `103,042.7` |
| **Water-Drive Benchmark (Best)** | **`Van Everdingen-Hurst`** | **`83.68`** | **`B = 20,839.6715 rb/psi`** | **`0.9996`** | **`86,054.2`** |
| Equinor Volve Field (104 mo) | `None (Volumetric)` | `105.93` | `—` | `0.4503` | `1,149,998.5` |
| Equinor Volve Field (104 mo) | `Pot` | `105.93` | `0.0000 rb/psi` | `0.4503` | `1,149,998.5` |
| Equinor Volve Field (104 mo) | `Schilthuis` | `67.06` | `C = 0.7281 rb/(day·psi)` | `0.7455` | `782,392.5` |
| Equinor Volve Field (104 mo) | `Carter-Tracy` | `64.19` | `B = 7.2078 rb/psi` | `0.7241` | `814,642.3` |
| **Equinor Volve Field (Best Unsteady)** | **`Van Everdingen-Hurst`** | **`63.91`** | **`B = 7.3204 rb/psi`** | **`0.7272`** | **`810,164.5`** |

- **Volve 36-Month Forecast (`Van Everdingen-Hurst`, $q_o = 10,000\text{ STB/day}$, $w_c = 50\%$, $q_{wi} = 28,000\text{ STB/day}$, $P_{\min} = 500\text{ psi}$)**:
  - Forecast pressure depletes smoothly from **3,721.37 psi** (Month 1) to **3,177.42 psi** (Month 36), with cumulative $N_p = 74.09\text{ MMSTB}$ (abandonment floor not reached; $\max |F - (N E_t + W_e)| = 4.00\times 10^{-6}\text{ rb}$). Because Volve had already produced $63.13\text{ MMSTB}$ prior to 2016 decommissioning against a fitted $N = 63.91\text{ MMSTB}$, extending an additional $10.96\text{ MMSTB}$ yields a nominal $N_p/N$ ratio of `115.93%`.

---

## Repository Structure

```text
mbe-aquifer-diagnostics/
├── data/
│   ├── __init__.py
│   ├── loader.py                          # Volve Excel/CSV ingestion, unit conversion, benchmarks
│   ├── raw/
│   │   ├── .gitkeep                       # Place 'Volve production data.xlsx' here locally
│   └── samples/
│       ├── __init__.py
│       ├── volumetric_oil_benchmark.csv   # Textbook volumetric oil depletion benchmark
│       └── water_drive_benchmark.csv      # Textbook water-drive reservoir benchmark
├── engine/
│   ├── __init__.py
│   ├── pvt.py                             # Black-oil PVT correlations & expansion terms (Eo, Eg, Ef,w)
│   ├── aquifer.py                         # Pot, Schilthuis, Carter-Tracy, VEH (Stehfest + superposition)
│   ├── mbe.py                             # General MBE, Havlena-Odeh/Campbell, Drive Indices, optimizer
│   └── forecast.py                        # Constant-rate Brent pressure depletion forecaster
├── utils/
│   ├── __init__.py
│   ├── export.py                          # Multi-sheet OpenPyXL diagnostic report generator
│   └── plots.py                           # Six 300 DPI Matplotlib diagnostic & forecast plots
├── scripts/
│   └── generate_report_artifacts.py       # Reproducible CLI pipeline (PNGs, Excel, metrics_summary.json)
├── reports/
│   └── artifacts/                         # Generated plots, volve_mbe_report.xlsx, metrics_summary.json
├── tests/
│   ├── __init__.py
│   ├── test_loader.py                     # Ingestion, unit conversions, Volve & benchmark loaders
│   ├── test_pvt.py                        # Standing, Vasquez-Beggs, Papay/HY, Bt, Eo/Eg/Efw tests
│   ├── test_aquifer.py                    # Pot, Schilthuis, Carter-Tracy, Stehfest & VEH tests
│   ├── test_mbe.py                        # Withdrawal F, Drive Indices unity, optimizer benchmarks
│   ├── test_forecast_and_export.py        # Brent forecaster convergence & OpenPyXL export tests
│   ├── test_plots.py                      # Headless Agg tests for all 6 diagnostic plots
│   ├── test_app.py                        # Dashboard helpers, Live Replay slicing & Streamlit AppTest
│   └── test_end_to_end.py                # Full artifact pipeline integration test
├── app.py                                 # Interactive 5-tab Streamlit diagnostic dashboard
├── requirements.txt                       # Runtime and test dependencies
├── .gitignore
└── README.md
```

---

## Setup & Usage

### 1. Environment Setup

```bash
# Clone repository and enter directory
git clone https://github.com/Raja18110/mbe-aquifer-diagnostics.git
cd mbe-aquifer-diagnostics

# Create and activate virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Note on Equinor Volve Data:** Place the Equinor Volve daily production workbook at `data/raw/Volve production data.xlsx` (sheet `Daily Production Data`). Excel binaries are git-ignored via `*.xlsx`.

### 2. Run Validation Test Suite

```bash
pytest -v
```

### 3. Generate Reproducible Report Artifacts

```bash
python scripts/generate_report_artifacts.py
# Or specify a custom destination directory:
python scripts/generate_report_artifacts.py --output-dir reports/artifacts
```

Generates six 300 DPI PNG figures (`graph1_havlena_odeh_gas_cap.png` through `graph6_pressure_forecast.png`), `volve_mbe_report.xlsx`, and `metrics_summary.json` into `reports/artifacts/`, and prints a formatted KPI summary to stdout.

### 4. Launch Interactive Streamlit Dashboard

```bash
streamlit run app.py
```

---

## Technical References

1. **Dake, L. P.** (1978). *Fundamentals of Reservoir Engineering* (Developments in Petroleum Science, Vol. 8). Elsevier.
2. **Dake, L. P.** (1994). *The Practice of Reservoir Engineering*. Elsevier.
3. **Ahmed, T.** (2018). *Reservoir Engineering Handbook* (5th ed.). Gulf Professional Publishing.
4. **Havlena, D., & Odeh, A. S.** (1963). "The Material Balance as an Equation of a Straight Line." *Journal of Petroleum Technology*, 15(8), 896–900; and Part II (1964), *JPT*, 16(7), 815–822.
5. **van Everdingen, A. F., & Hurst, W.** (1949). "The Application of the Laplace Transformation to Flow Problems in Reservoirs." *Transactions of AIME*, 186, 305–324.
6. **Carter, R. D., & Tracy, G. W.** (1960). "An Improved Method for Calculating Water Influx." *Transactions of AIME*, 219, 415–417.
7. **Stehfest, H.** (1970). "Algorithm 368: Numerical Inversion of Laplace Transforms." *Communications of the ACM*, 13(1), 47–49.
8. **Standing, M. B.** (1947); **Vasquez, M. E., & Beggs, H. D.** (1980); **Sutton, R. P.** (1985); **Hall, K. R., & Yarborough, L.** (1973); **Papay, J.** (1968). Black-oil and natural gas PVT correlations.
9. **Equinor ASA / Norwegian Offshore Directorate.** *Volve Field Open Production Dataset*.
