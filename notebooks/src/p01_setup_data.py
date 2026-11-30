# %% [markdown]
# # Floods Without Relief: Why Pakistan Remains in Drought Despite Recurrent Floods
# ## A national, district-scale analysis of all 160 districts of Pakistan (all seven provinces and territories), 1981–2025
#
# **Paper 9 — single, end-to-end analysis notebook** (target journal: *Climate Risk Management*).
#
# It applies the methodology in `Paper9_Methodology_IEEE.pdf` exactly:
#
# | Part | Content | Notebook section |
# |---|---|---|
# | Data | download missing data, QA, district aggregation, FAO-56 Penman–Monteith ET0 | §0–§2 |
# | Indices | SPI, SPEI (log-logistic), SSI, SDI, TWS-DI; baseline 1985–2014 | §3 |
# | **A** Describe the paradox | flood-and-drought years (FDY), co-existence index (CoI), flood→drought transitions, LDFAI, trends (Poisson, MK-TFPW, FDR), block bootstrap | §4 |
# | Case | 2018–21 drought → 2022 flood → 2024–25 drought → 2025 flood | §5 |
# | **B** Five mechanisms | M1 concentration · M2 mismatch · M3 runoff not recharge · M4 evaporative demand · M5 storage | §6–§10 |
# | **C** Synthesis | propensity-score matching, random forest + SHAP "why" map, mixed-effects yield model, VCI, LISA | §11 |
# | Validation | 4 rainfall datasets, CSI vs flood maps, POD/FAR vs NDMC, sensitivity, leave-one-event-out, placebo, bootstrap | §12 |
# | National synthesis | provincial profiles, national flood exposure 2010/2022/2025, district atlas (Table S1) | §13 |
# | Outputs | all figures (`/figures`) and maps (`/maps`) at 300 dpi, tables and key numbers | §14 |
#
# **Reproducibility.** Project-relative paths (configured in `config/paths.json`) and a fixed random seed are used throughout. Every heavy step caches its output in `data/processed/`, and deleting that folder recomputes everything from `data/raw/` and the configured input folders. Run the notebook top to bottom with the `python3` kernel (Anaconda base, Python 3.12).

# %% [markdown]
# ## §0 Environment and requirements
# ```
# python 3.12 (Anaconda 2024.10 base)
# numpy 1.26.4, pandas 2.2.2, xarray 2023.6.0, scipy, statsmodels, scikit-learn, shap, geopandas, rasterio, shapely,
# esda/libpysal, pymannkendall, matplotlib, pyarrow, h5netcdf, pypdf, earthengine-api, requests, python-docx
# pip install earthengine-api pymannkendall      # only packages missing from the Anaconda base
# earthengine authenticate                        # once; set earth_engine_project in config/paths.json
# ```

# %%
import os, sys, glob, json, re, time, warnings, subprocess, itertools, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import scipy.sparse as sp
from scipy import stats, optimize
import geopandas as gpd
import rasterio
from rasterio import features
from shapely.geometry import box
import matplotlib as mpl
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 20261123
np.random.seed(SEED)
RNG = np.random.default_rng(SEED)

def _project_root():
    """Project root: $FWR_ROOT if set, otherwise the parent of notebooks/ (or the current folder)."""
    env = os.environ.get("FWR_ROOT")
    if env:
        return Path(env)
    here = Path.cwd()
    return here.parent if here.name == "notebooks" else here

ROOT = _project_root()
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIG, MAPS, TAB = ROOT / "figures", ROOT / "maps", ROOT / "data" / "processed" / "tables"
for d in (RAW, PROC, FIG, MAPS, TAB):
    d.mkdir(parents=True, exist_ok=True)
PY = sys.executable

# Input folders produced by companion projects are read in place. Their locations are set in config/paths.json
# (copy config/paths.example.json); data/README_data.md documents the content and original source of each input.
_cfg = ROOT / "config" / "paths.json"
CFG = json.loads((_cfg if _cfg.exists() else ROOT / "config" / "paths.example.json").read_text(encoding="utf-8"))
def _cfg_path(key):
    p = Path(CFG[key])
    return p if p.is_absolute() else ROOT / p
P3 = _cfg_path("seasonal_clock_data")            # ERA5-Land daily aggregates, census population, district elevation
P3S = _cfg_path("district_rainfall_series")      # district daily rainfall: CHIRPS, CPC, ERA5-Land, IMERG
P6 = _cfg_path("drought_bulletins_project")      # PMD-NDMC drought bulletins (PDF)
P7 = _cfg_path("open_hydrology_data")            # ERA5-Land soil moisture/runoff, GloFAS discharge
P8 = _cfg_path("boundaries_yield_ndvi_project")  # OCHA boundaries, dew point, MODIS NDVI, wheat-yield panel
CCI = _cfg_path("esa_cci_sm_global_zips")        # C3S/ESA CCI soil moisture v202505 (global monthly zips)

BASE = (1985, 2014)          # common index baseline (methodology §III-B)
YEARS = (1981, 2025)

mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "legend.frameon": False})

def savefig(fig, name, folder=FIG):
    """Export a figure at 300 dpi (PNG) plus a vector PDF copy."""
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", folder / f"{name}.png")

def cached(name, fn, kind="parquet"):
    """Compute once, then reload from data/processed."""
    f = PROC / f"{name}.{kind}"
    if f.exists():
        return pd.read_parquet(f) if kind == "parquet" else pd.read_csv(f, index_col=0, parse_dates=True)
    out = fn()
    out.to_parquet(f) if kind == "parquet" else out.to_csv(f)
    return out

KEY = {}   # key numbers quoted in the manuscript -> data/processed/key_numbers.json
print(sys.version.split()[0], np.__version__, pd.__version__, xr.__version__)

# %% [markdown]
# ## §1 Data: inventory of existing data, then download of everything missing
# Datasets produced by companion projects are read in place from the folders set in config/paths.json. Missing datasets are fetched by `scripts/01_download_all.py`, which uses Google Earth Engine plus NOAA for ONI and DMI. The script skips files that already exist, so this cell is fast on a rerun. Sources, resolutions and licences are listed in `data/README_data.md`.

# %%
INVENTORY = {
    "CHIRPS/CPC/ERA5-Land/IMERG district daily rain (160 districts)": P3S / "CHIRPS.parquet",
    "ERA5-Land daily Tmax/Tmin/T2m/P 0.1 deg": P3 / "era5land_daily",
    "ERA5-Land daily dew point + swvl1-2": P8 / "data_raw/02_climate/era5land_dewpoint_soilmoisture",
    "ERA5-Land swvl1-3 + runoff (00 UTC)": P7 / "era5land_sm_ro",
    "GloFAS v4 discharge, 8 barrages/rim stations": P7 / "glofas",
    "OCHA COD-AB admin boundaries": P8 / "data_raw/01_boundaries/pak_admin2.shp",
    "MODIS MOD13Q1 cropland NDVI per district": P8 / "data_raw/03_earth_observation/modis_mod13q1_ndvi_evi",
    "District wheat-yield panel 1982-2025": P8 / "data_processed/yield_panel/wheat_yield_district_panel_1982_2025.csv",
    "NDMC drought bulletins 2021-2026 (PDF)": P6 / "data_raw/pmd_bulletins/wayback",
    "Census 2023 district population": P3 / "population/district_population.csv",
    "District SRTM elevation": P3 / "elevation/district_elevation_srtm.csv",
    "ESA CCI SM combined monthly (global)": CCI,
}
inv = pd.DataFrame([(k, str(v), v.exists()) for k, v in INVENTORY.items()], columns=["dataset", "path", "present"])
print(inv.to_string(index=False))
assert inv.present.all(), "a source dataset is missing"

# Download missing datasets (idempotent). Set RUN_DOWNLOADS=False to skip the network check entirely.
RUN_DOWNLOADS = True
if RUN_DOWNLOADS:
    r = subprocess.run([PY, "-W", "ignore", str(ROOT / "scripts" / "01_download_all.py")], capture_output=True, text=True)
    print("\n".join([l for l in r.stdout.splitlines() if ("failed" in l or "FINISHED" in l)][-20:]))

dl = {p.name: sum(len(list(p.glob(f"*.{e}"))) for e in ("tif", "csv", "txt", "data", "nc", "parquet", "json"))
      for p in sorted(RAW.iterdir()) if p.is_dir() and not p.name.startswith("_")}
print(pd.Series(dl, name="files").to_string())
# every downloaded product required by the methodology (Tables I and II) must be present before the analysis runs
REQUIRED_RAW = {
    "ERA5-Land PM inputs (540 months)": (RAW / "era5land_pm", "*.tif", 540),
    "GRACE CSR RL06.3 mascons (primary)": (RAW / "grace_csr", "CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc", 1),
    "GRACE JPL RL06.3 mascons (cross-check)": (RAW / "grace", "*.tif", 1),
    "Sentinel-1 flood 2022, national": (RAW / "s1_flood_2022", "*.tif", 100),
    "Sentinel-1 flood 2025, national": (RAW / "s1_flood_2025", "*.tif", 100),
    "Global Flood Database": (RAW / "gfd", "*.csv", 1),
    "JRC surface water": (RAW / "jrc_occurrence", "*.tif", 1),
    "WorldPop 2020": (RAW / "worldpop2020", "*.tif", 1),
    "SoilGrids clay/sand": (RAW / "soilgrids", "*.tif", 1),
    "ESA WorldCover cropland": (RAW / "worldcover_cropland", "*.tif", 1),
    "TerraClimate PET": (RAW / "terraclimate", "*.tif", 40),
    "SPEIbase v2.11": (RAW / "speibase", "*.tif", 2),
    "CRU TS 4.10 PET/pre": (RAW / "cru_ts410", "*_PAK.nc", 2),
    "GHCN-Daily precipitation": (RAW / "ghcnd_prcp", "ghcnd_prcp_PK_1981_2025.parquet", 1),
    "NASA FLDAS soil moisture": (RAW / "fldas", "fldas_*.tif", 40),
    "SRTM DEM": (RAW / "dem", "srtm_dem_PAK_1km.tif", 1),
    "ONI / DMI": (RAW / "indices", "*", 2),
}
req = pd.DataFrame([(k, len(list(d.glob(g))), n) for k, (d, g, n) in REQUIRED_RAW.items()], columns=["product", "files", "required"])
req["ok"] = req.files >= req.required
print(req.to_string(index=False))
assert req.ok.all(), "missing downloaded products: run scripts/01_download_all.py"

# %% [markdown]
# ## §2 Districts, area weights, and district aggregation of gridded data
# Each grid cell's weight is the area of its intersection with the district polygon, times cos(latitude). This is computed once per grid: ERA5-Land and FLDAS 0.1°, JPL GRACE, SPEIbase and CRU TS 0.5°, CSR GRACE and ESA CCI 0.25°, TerraClimate 1/24°.

# %%
adm2 = gpd.read_file(P8 / "data_raw/01_boundaries/pak_admin2.shp")[["adm2_pcode", "adm2_name", "adm1_name", "area_sqkm", "geometry"]]
adm2 = adm2.sort_values("adm2_pcode").reset_index(drop=True)
adm1 = gpd.read_file(P8 / "data_raw/01_boundaries/pak_admin1.shp")
adm0 = gpd.read_file(P8 / "data_raw/01_boundaries/pak_admin0.shp")
PC = adm2.adm2_pcode.tolist()
NAME = dict(zip(adm2.adm2_pcode, adm2.adm2_name))
PROV = dict(zip(adm2.adm2_pcode, adm2.adm1_name))
AREA = adm2.set_index("adm2_pcode").area_sqkm
print(len(PC), "districts in", adm2.adm1_name.nunique(), "provinces/territories:", adm2.adm1_name.value_counts().to_dict())
assert len(PC) == 160

def _weights(lats, lons, f, buffer=0.0):
    if f.exists():
        return sp.load_npz(f).tocsr()
    lats, lons = np.asarray(lats), np.asarray(lons)
    dy, dx = abs(lats[1] - lats[0]), abs(lons[1] - lons[0])
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    cells = gpd.GeoDataFrame({"cell": np.arange(LA.size), "lat": LA.ravel()},
                             geometry=[box(x - dx / 2, y - dy / 2, x + dx / 2, y + dy / 2) for y, x in zip(LA.ravel(), LO.ravel())],
                             crs="EPSG:4326")
    cells = cells[cells.intersects(adm0.unary_union.envelope.buffer(buffer + 0.5))]
    polys = adm2[["adm2_pcode", "geometry"]].copy()
    if buffer:
        polys["geometry"] = polys.geometry.buffer(buffer)
    ov = gpd.overlay(cells, polys, how="intersection", keep_geom_type=True)
    ov["w"] = ov.geometry.area * np.cos(np.deg2rad(ov.lat))
    rows = ov.adm2_pcode.map({p: i for i, p in enumerate(PC)}).values
    W = sp.csr_matrix((ov.w.values, (rows, ov.cell.values)), shape=(len(PC), LA.size))
    W = sp.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    sp.save_npz(f, W.tocsr())
    return W.tocsr()

def grid_weights(lats, lons, name):
    """Sparse (n_district x n_cell) row-normalised area weights for a regular lat/lon grid of cell centres.
    A second matrix for polygons buffered by 1.5 grid cells is attached (W.buf). It is used only for districts
    whose own cells are all missing (e.g. coastal Korangi, masked as sea in ERA5-Land), so that every one of the
    160 districts receives a value from its nearest land cells."""
    W = _weights(lats, lons, PROC / f"weights_{name}.npz")
    step = abs(np.asarray(lats)[1] - np.asarray(lats)[0])
    W.buf = _weights(lats, lons, PROC / f"weights_{name}_buf.npz", buffer=1.5 * step)
    return W

def _agg1(W, a, m):
    num = np.where(m, a, 0) @ W.T
    den = m.astype("float64") @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.5, num / den, np.nan), den

def agg(W, arr):
    """arr (time, ny, nx) -> (time, n_district); NaN cells are excluded and weights renormalised.
    Districts with less than half their area covered by valid cells fall back to the buffered weights."""
    a = arr.reshape(arr.shape[0], -1).astype("float64")
    m = np.isfinite(a)
    out, den = _agg1(W, a, m)
    if getattr(W, "buf", None) is not None:
        weak = (den <= 0.5).all(axis=0)
        if weak.any():
            ob, _ = _agg1(W.buf, a, m)
            out[:, weak] = ob[:, weak]
    return out

E5_LAT = np.round(np.arange(23.0, 38.0001, 0.1), 2)       # ERA5-Land grid used by Papers 3/7/8 (ascending)
E5_LON = np.round(np.arange(60.0, 79.0001, 0.1), 2)
W_E5 = grid_weights(E5_LAT, E5_LON, "era5land_0p1")
print("ERA5-Land weights", W_E5.shape, "nnz", W_E5.nnz)

# %% [markdown]
# ### §2.1 District daily rainfall (CHIRPS primary; CPC, ERA5-Land and IMERG for the four-dataset check)

# %%
RAIN = {k: pd.read_parquet(P3S / f"{k}.parquet")[PC].loc["1981":"2025"] for k in ["CHIRPS", "CPC", "ERA5L", "IMERG"]}
for k, v in RAIN.items():
    print(f"{k:6s} {v.index[0].date()} – {v.index[-1].date()}  missing={v.isna().mean().mean():.4f}  "
          f"national mean annual={v.resample('YE').sum().mean().mean():.0f} mm")
P = RAIN["CHIRPS"]
# QA: negative or absurd values
for k, v in RAIN.items():
    assert (v.min().min() >= -1e-6) and (v.max().max() < 1500), k

# %% [markdown]
# ### §2.2 ERA5-Land daily fields → district series: temperature, dew point, root-zone soil moisture (0–100 cm), runoff, precipitation, and FAO-56 Penman–Monteith / Hargreaves ET0 computed on the 0.1° grid
# **FAO-56 PM:**
#
# ET0 = [0.408 Δ (Rn − G) + γ · 900/(T + 273) · u2 · (es − ea)] / [Δ + γ (1 + 0.34 u2)], with G = 0 at the daily step.
#
# - **Rn** is ERA5-Land net shortwave plus net longwave radiation.
# - **u2** is 10-m wind scaled to 2 m: u2 = u10 · 4.87 / ln(67.8·10 − 5.42).
# - **ea** comes from the dew point.
#
# **Hargreaves:** ET0 = 0.0023 · Ra · (Tmean + 17.8) · √(Tmax − Tmin), with Ra converted to mm-equivalent (× 0.408).

# %%
def esat(t):  # kPa, t in degC
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))

def extraterrestrial_ra(lat_deg, doy):
    """FAO-56 eq. 21, MJ m-2 d-1; lat (ny,1), doy (nt,1,1)."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))

PM_BANDS = ["ssr", "str", "u10", "v10", "sp"]   # order written by scripts/01_download_all.py (toBands per day)

def era5_month(y, m):
    """Return dict of district daily series for one month (ERA5-Land, 0.1 deg)."""
    t = xr.open_dataset(P3 / "era5land_daily" / f"era5land_daily_PAK_{y}{m:02d}.nc").load()
    t = t.sel(lat=E5_LAT, lon=E5_LON, method="nearest")
    tmax = t.temperature_2m_max.values - 273.15
    tmin = t.temperature_2m_min.values - 273.15
    pr = t.total_precipitation_sum.values * 1000
    days = pd.DatetimeIndex(t.time.values)
    d8 = xr.open_dataset(P8 / "data_raw/02_climate/era5land_dewpoint_soilmoisture" / f"era5land_dew_swvl_PAK_{y}{m:02d}.nc").load()
    d8 = d8.sel(lat=E5_LAT, lon=E5_LON, method="nearest")
    td = d8.dewpoint_temperature_2m.values - 273.15
    out = {"tmax": tmax, "tmin": tmin, "pr_e5": pr}
    tm = (tmax + tmin) / 2
    doy = days.dayofyear.values[:, None, None]
    ra = extraterrestrial_ra(E5_LAT[None, :, None], doy)
    out["et0_hg"] = 0.0023 * 0.408 * ra * (tm + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None))
    out["vpd"] = (esat(tmax) + esat(tmin)) / 2 - esat(td)
    f = RAW / "era5land_pm" / f"era5land_pm_PAK_{y}{m:02d}.tif"
    if f.exists():
        with rasterio.open(f) as r:
            a = r.read().astype("float64")              # (5*nd, 151, 191), north-up
        a[~np.isfinite(a)] = np.nan                     # GEE nodata (-inf) outside land
        a = a.reshape(-1, 5, a.shape[1], a.shape[2])[:, :, ::-1, :]   # -> ascending latitude
        if a.shape[0] == len(days):
            ssr, strd, u10, v10, spr = (a[:, i] for i in range(5))
            rn = (ssr + strd) / 1e6                                     # MJ m-2 d-1
            u2 = np.hypot(u10, v10) * 4.87 / np.log(67.8 * 10 - 5.42)
            gam = 0.000665 * spr / 1000
            es = (esat(tmax) + esat(tmin)) / 2
            ea = esat(td)
            dlt = 4098 * esat(tm) / (tm + 237.3) ** 2
            et0 = (0.408 * dlt * rn + gam * 900 / (tm + 273) * u2 * (es - ea)) / (dlt + gam * (1 + 0.34 * u2))
            out["et0_pm"] = np.clip(et0, 0, None)
            out["rn"] = rn
            out["u2"] = u2
    return days, {k: agg(W_E5, v) for k, v in out.items()}

def build_era5():
    parts = {}
    for y in range(YEARS[0], YEARS[1] + 1):
        for m in range(1, 13):
            days, d = era5_month(y, m)
            for k, v in d.items():
                parts.setdefault(k, []).append(pd.DataFrame(v, index=days, columns=PC))
    long = []
    for k, lst in parts.items():
        df = pd.concat(lst).sort_index()
        df.columns = pd.MultiIndex.from_product([[k], PC])
        long.append(df)
    return pd.concat(long, axis=1)

E5_FILE = PROC / "era5land_district_daily.parquet"
n_pm = len(list((RAW / "era5land_pm").glob("*.tif")))
if E5_FILE.exists():
    E5 = pd.read_parquet(E5_FILE)
else:
    assert n_pm == 540, f"ERA5-Land PM inputs incomplete ({n_pm}/540): finish scripts/01_download_all.py era5l_pm"
    E5 = build_era5()
    E5.to_parquet(E5_FILE)
print(E5.columns.levels[0].tolist(), E5.shape)

# %%
def build_sm_ro():
    """Root-zone (0-100 cm) volumetric soil moisture and daily runoff from the Paper 7 ERA5-Land 00 UTC files."""
    sm, ro, idx = [], [], []
    for y in range(YEARS[0], YEARS[1] + 2):
        f = P7 / "era5land_sm_ro" / f"era5land_sm_ro_00utc_{y}.nc"
        if not f.exists():
            continue
        d = xr.open_dataset(f).sortby("latitude").sel(latitude=E5_LAT, longitude=E5_LON, method="nearest").load()
        rz = (7 * d.swvl1 + 21 * d.swvl2 + 72 * d.swvl3).values / 100
        sm.append(agg(W_E5, rz)); ro.append(agg(W_E5, d.ro.values * 1000)); idx.append(pd.DatetimeIndex(d.valid_time.values))
    idx = pd.DatetimeIndex(np.concatenate(idx))
    SM = pd.DataFrame(np.vstack(sm), index=idx, columns=PC)
    # ERA5-Land 'ro' at 00 UTC of day D+1 is the accumulation over day D
    RO = pd.DataFrame(np.vstack(ro), index=idx - pd.Timedelta(days=1), columns=PC)
    SM.columns = pd.MultiIndex.from_product([["sm_rz"], PC]); RO.columns = pd.MultiIndex.from_product([["ro"], PC])
    out = pd.concat([SM, RO], axis=1).loc["1981":"2025"]
    return out[~out.index.duplicated()]

SMRO = cached("era5land_sm_ro_district_daily", build_sm_ro)
print(SMRO.shape, SMRO.index[0].date(), SMRO.index[-1].date())

# %% [markdown]
# ### §2.3 QA of the district series
# Checks: physical ranges, gaps, and PM vs Hargreaves ET0 consistency.

# %%
qa = {}
for k in E5.columns.levels[0]:
    v = E5[k]
    qa[k] = dict(min=float(np.nanmin(v.values)), max=float(np.nanmax(v.values)), missing=float(v.isna().mean().mean()))
for k in ["sm_rz", "ro"]:
    v = SMRO[k]
    qa[k] = dict(min=float(np.nanmin(v.values)), max=float(np.nanmax(v.values)), missing=float(v.isna().mean().mean()))
qa = pd.DataFrame(qa).T
print(qa.round(3))
qa.to_csv(TAB / "QA_district_series.csv")
et_pm_y = E5["et0_pm"].resample("YE").sum().mean()
et_hg_y = E5["et0_hg"].resample("YE").sum().mean()
print("annual ET0 PM vs Hargreaves: r =", round(np.corrcoef(et_pm_y, et_hg_y)[0, 1], 3),
      "| national median PM", round(et_pm_y.median()), "mm, HG", round(et_hg_y.median()), "mm")
KEY["ET0_PM_median_mm"] = float(et_pm_y.median()); KEY["ET0_HG_median_mm"] = float(et_hg_y.median())
