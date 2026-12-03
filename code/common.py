"""Shared settings, paths, feature sets and helpers for the DMV (deployment-matched
validation) reproduction.  Section numbers refer to the main text; S-numbers to the
Supplementary Materials (V3.0, 2025-12-02).

Directory layout (relative to the project root):
    data/              input CSVs (+ county / coastline GeoJSON)
    code/              this module and the section scripts 01_ ... 08_
    output/figures/    Figure 1-4 (PNG 300 dpi + PDF)
    output/tables/     Table 1-4 (CSV + XLSX)
    output/cache/      intermediate predictions shared between scripts
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
FIG = OUT / "figures"
TAB = OUT / "tables"
CACHE = OUT / "cache"
for p in (FIG, TAB, CACHE):
    p.mkdir(parents=True, exist_ok=True)

N_JOBS = max(1, os.cpu_count() or 1)

# --------------------------------------------------------------------------------------
# Station areas (Table S2a): corrected hub coordinates, hub type, region
# --------------------------------------------------------------------------------------
HUBS = pd.DataFrame(
    [
        # area,       lat,      lon,      type,             region
        ("Taipei",    25.0478, 121.5172, "Co-constructed", "North"),
        ("Nangang",   25.0523, 121.6065, "Co-constructed", "North"),
        ("Banqiao",   25.0143, 121.4637, "Co-constructed", "North"),
        ("Taichung",  24.1091, 120.6150, "Co-constructed", "Central"),
        ("Zuoying",   22.6870, 120.3076, "Co-constructed", "South"),
        ("Hsinchu",   24.8082, 121.0403, "Interchange",    "North"),
        ("Miaoli",    24.6058, 120.8253, "Interchange",    "Central"),
        ("Tainan",    22.9246, 120.2857, "Interchange",    "South"),
        ("Songshan",  25.0493, 121.5778, "TRA-metro",      "North"),
        ("Songzhu",   24.1801, 120.7019, "TRA-metro",      "Central"),
        ("Kaohsiung", 22.6394, 120.3028, "TRA-metro",      "South"),
        ("Gangshan",  22.7927, 120.3008, "TRA-metro",      "South"),
        ("Yingge",    24.9545, 121.3542, "TRA-only",       "North"),
        ("Taoyuan",   25.0132, 121.2149, "THSR-metro",     "North"),
        ("Changhua",  23.8743, 120.5746, "THSR-only",      "Central"),
        ("Yunlin",    23.7361, 120.4165, "THSR-only",      "Central"),
        ("Chiayi",    23.4595, 120.3233, "THSR-only",      "South"),
    ],
    columns=["area", "lat", "lon", "hub_type", "region"],
)
AREAS = HUBS["area"].tolist()
AREA_ORDER = ["Taipei", "Nangang", "Banqiao", "Hsinchu", "Miaoli", "Taichung", "Tainan",
              "Zuoying", "Songshan", "Songzhu", "Kaohsiung", "Gangshan", "Yingge",
              "Taoyuan", "Changhua", "Yunlin", "Chiayi"]  # order of Table S2b

# --------------------------------------------------------------------------------------
# Feature sets (Table S1a)
# --------------------------------------------------------------------------------------
CAT_ID = ["City", "District", "Station"]
DENS = ["dens500", "dens1000", "dens1500"]
BUILDING = ["land_area", "bldg_area", "floor", "bedrooms", "living", "age", "parking"]
F2 = BUILDING + ["dist", "t"]
F1 = DENS + F2
F0 = CAT_ID + F1
TARGET = "price"

# LightGBM (Section 3.6 / Table E1)
LGB_TW = dict(n_estimators=300, learning_rate=0.1, num_leaves=31, min_child_samples=20,
              verbose=-1, n_jobs=N_JOBS)
LGB_CA = dict(verbose=-1, n_jobs=N_JOBS)  # S10 reproduction: default hyper-parameters

# Gate parameters (Section 3.5 / Table E1)
TAU, C_WATCH, K_MIN, A_MIN, R_MAX, W_RETRAIN, M_VAL = 0.20, 0.75, 30, 0.90, 0.20, 10, 10
SPLIT_Q = 0.80  # main split: 80th percentile of dates (2023-05-26)

# California
CA_FEATS = ["housing_median_age", "rooms_per_hh", "bedrooms_per_room", "pop_per_hh",
            "population", "households", "median_income", "ocean_proximity", "county"]
CA_TARGET = "median_house_value"
COASTAL_CA = {"Alameda", "Contra Costa", "Marin", "San Francisco", "San Mateo",
              "Santa Clara", "Santa Cruz", "Monterey", "San Luis Obispo", "Santa Barbara",
              "Ventura", "Los Angeles", "Orange", "San Diego", "Sonoma", "Humboldt",
              "Solano"}  # Pacific coast + SF Bay Area (S13.2: 17 coastal/Bay Area counties)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_taiwan() -> pd.DataFrame:
    df = pd.read_pickle(CACHE / "taiwan_clean.pkl")
    for c in CAT_ID:
        df[c] = df[c].astype("category")
    return df


def load_california() -> pd.DataFrame:
    df = pd.read_pickle(CACHE / "california_clean.pkl")
    for c in ("ocean_proximity", "county"):
        df[c] = df[c].astype("category")
    return df


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - p) ** 2).sum() / ss if ss > 0 else np.nan


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(p - y) / y) * 100)


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p, float) - np.asarray(y, float))))


def rel_bias(y, p):
    """Mean signed relative error (ŷ - y)/y in %, the level bias b_g of Eq. (1)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) / y) * 100)


def unit_diag(y, p, y_train_mean):
    """Per-unit diagnostics used in Tables 2 / S6."""
    from scipy.stats import spearmanr
    y, p = np.asarray(y, float), np.asarray(p, float)
    res = y - p
    p_cal = p + res.mean()  # post-hoc level correction (oracle)
    mae0 = mae(y, p)
    return dict(
        R2=r2(y, p), MAPE=mape(y, p), MAPE_bench=mape(y, np.full_like(y, y_train_mean)),
        bias=rel_bias(y, p), MAE=mae0, MAE_cal=mae(y, p_cal),
        MAE_red=(1 - mae(y, p_cal) / mae0) * 100, rho=spearmanr(y, p).correlation,
    )


def is_fail(R2, MAPE, MAPE_bench):
    return (R2 <= 0) or (MAPE >= MAPE_bench)


def bootstrap_ci(values, n=10_000, seed=0, stat=np.mean):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n, len(v)))
    s = stat(v[idx], axis=1)
    return np.percentile(s, [2.5, 97.5])


def keff(k, rho):
    return k / (1 + (k - 1) * max(rho, 0.0))


def probe_rho(relerr, clusters):
    """Mean intra-cluster correlation ρ̄ of the probe from a cluster-robust variance
    (design effect = Var_CR / Var_iid = 1 + (k-1)ρ̄)."""
    e = np.asarray(relerr, float)
    k = len(e)
    if k < 3:
        return 0.0
    d = e - e.mean()
    var_iid = d.var(ddof=1) / k
    g = pd.Series(d).groupby(np.asarray(clusters)).sum().values
    var_cr = (g ** 2).sum() / k ** 2
    deff = var_cr / var_iid if var_iid > 0 else 1.0
    return float(max((deff - 1) / (k - 1), 0.0))


# --------------------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, note: str | None = None):
    df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(TAB / f"{name}.xlsx") as xw:
        df.to_excel(xw, index=False, sheet_name=name[:31])
        if note:
            pd.DataFrame({"Note": [note]}).to_excel(xw, index=False, sheet_name="Note")
    if note:
        (TAB / f"{name}_note.txt").write_text(note, encoding="utf-8")
    print(f"[table] {name}  ({len(df)} rows)")


def setup_mpl():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.7, "xtick.color": "#333333",
        "ytick.color": "#333333", "legend.frameon": False, "savefig.dpi": 300,
        "figure.dpi": 110,
    })


def save_fig(fig, name: str):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    print(f"[figure] {name}")


# Palette (colour-blind safe): fail / non-fail / neutral
C_FAIL, C_OK, C_GREY, C_ACC = "#C0392B", "#2E6FA7", "#8C8C8C", "#E59F00"
