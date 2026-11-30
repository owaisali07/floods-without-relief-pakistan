# %% [markdown]
# ## §3 Drought and wetness indices (baseline 1985–2014)
# - **SPI-k** (McKee et al. 1993): k-month precipitation, fitted with a gamma distribution plus a probability of zero for each calendar month.
# - **SPEI-k** (Vicente-Serrano et al. 2010): k-month climatic water balance W = P − ET0, using a three-parameter log-logistic distribution fitted by unbiased probability-weighted moments (eq. 1).
# - **SSI, SDI and TWS-DI**: non-parametric indices using Gringorten plotting positions within the baseline and Φ⁻¹ (Hao & AghaKouchak 2013).
#
# k = 1, 3, 6, 12. All five indices share the baseline 1985–2014.

# %%
from scipy.special import gamma as G_

def monthly(df, how="sum"):
    return (df.resample("MS").sum(min_count=20) if how == "sum" else df.resample("MS").mean())

def _base_mask(idx, base=None):
    b = base or BASE
    return (idx.year >= b[0]) & (idx.year <= b[1])

def spi(Pm, k, base=None):
    """Gamma-based SPI on monthly totals (DataFrame time x district)."""
    X = Pm.rolling(k, min_periods=k).sum()
    out = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    bm = _base_mask(X.index, base)
    for mth in range(1, 13):
        sel = X.index.month == mth
        for c in X.columns:
            x = X.loc[sel, c].values
            xb = X.loc[sel & bm, c].dropna().values
            if len(xb) < 20:
                continue
            q = np.mean(xb <= 0.01)
            pos = xb[xb > 0.01]
            if len(pos) < 8 or np.std(pos) == 0:
                continue
            a, loc, sc = stats.gamma.fit(pos, floc=0)
            H = q + (1 - q) * stats.gamma.cdf(np.where(x > 0.01, x, 0), a, loc=0, scale=sc)
            H = np.where(x <= 0.01, q / 2 if q > 0 else 1e-3, H)     # centre-of-mass probability for zero totals
            out.loc[sel, c] = stats.norm.ppf(np.clip(H, 1e-4, 1 - 1e-4))
    return out

def _loglogistic_pwm(xb):
    x = np.sort(xb); n = len(x)
    F = (np.arange(1, n + 1) - 0.35) / n
    w0, w1, w2 = x.mean(), np.mean((1 - F) * x), np.mean((1 - F) ** 2 * x)
    beta = (2 * w1 - w0) / (6 * w1 - w0 - 6 * w2)
    g1, g2 = G_(1 + 1 / beta), G_(1 - 1 / beta)
    alpha = (w0 - 2 * w1) * beta / (g1 * g2)
    gam = w0 - alpha * g1 * g2
    return alpha, beta, gam

def spei(Wm, k, base=None):
    """Log-logistic SPEI on the monthly water balance W = P - ET0."""
    X = Wm.rolling(k, min_periods=k).sum()
    out = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    bm = _base_mask(X.index, base)
    for mth in range(1, 13):
        sel = X.index.month == mth
        for c in X.columns:
            xb = X.loc[sel & bm, c].dropna().values
            if len(xb) < 20:
                continue
            a, b, g = _loglogistic_pwm(xb)
            x = X.loc[sel, c].values
            # beta > 0: support x > gamma (lower bound); beta < 0 (left-skewed samples, common in arid
            # months where W is dominated by ET0): alpha < 0 and support x < gamma (upper bound).
            cdf = lambda v: np.where(a / (v - g) > 0, 1 / (1 + (a / (v - g)) ** b), 1e-4 if b > 0 else 1 - 1e-4)
            with np.errstate(all="ignore"):
                Fb = cdf(xb)
                F = cdf(x)
                ok_fit = (np.isfinite(b) and np.mean(np.abs(stats.norm.ppf(np.clip(Fb, 1e-4, 1 - 1e-4))) > 3.09) <= 1.0 / len(xb)
                          and stats.kstest(Fb, "uniform").pvalue > 0.05)
            SPEI_FIT_LOG.append(ok_fit)
            if not ok_fit:   # goodness-of-fit gate failed -> empirical Gringorten transform (as for SSI)
                bs = np.sort(xb)
                F = (np.searchsorted(bs, x, side="right") - 0.44) / (len(bs) + 0.12)
                F = np.clip(F, 0.5 / len(bs), 1 - 0.5 / len(bs))
                F = np.where(np.isfinite(x), F, np.nan)
            out.loc[sel, c] = stats.norm.ppf(np.clip(F, 1e-4, 1 - 1e-4))
    return out

SPEI_FIT_LOG = []   # True = log-logistic accepted, False = empirical fallback

def npsi(Xm, k=1):
    """Non-parametric standardised index (Gringorten) for SSI / SDI / TWS-DI, per calendar month, baseline-referenced."""
    X = Xm.rolling(k, min_periods=k).mean()
    out = pd.DataFrame(np.nan, index=X.index, columns=X.columns)
    bm = _base_mask(X.index)
    for mth in range(1, 13):
        sel = X.index.month == mth
        xb = X.loc[sel & bm].values                       # (nbase, ncol)
        nb = np.isfinite(xb).sum(0)
        for j, c in enumerate(X.columns):
            b = np.sort(xb[np.isfinite(xb[:, j]), j])
            if len(b) < 8:
                continue
            x = X.loc[sel, c].values
            r = np.searchsorted(b, x, side="right")
            p = (r - 0.44) / (len(b) + 0.12)
            p = np.clip(p, 0.5 / len(b), 1 - 0.5 / len(b))
            v = stats.norm.ppf(p); v[~np.isfinite(x)] = np.nan
            out.loc[sel, c] = v
    return out

Pm = monthly(P)                                  # CHIRPS monthly totals
ET0m = monthly(E5["et0_pm"])
ET0hg = monthly(E5["et0_hg"])
Wm = Pm - ET0m
ET0clim = ET0m.groupby(ET0m.index.month).transform(lambda s: s[_base_mask(s.index)].mean())   # climatological ET0
SMm = monthly(SMRO["sm_rz"], "mean")
ROm = monthly(SMRO["ro"])

def build_indices():
    frames = {}
    for k in (1, 3, 6, 12):
        frames[f"SPI{k}"] = spi(Pm, k)
        frames[f"SPEI{k}"] = spei(Wm, k)
        frames[f"SSI{k}"] = npsi(SMm, k)
    frames["SPEI3_HG"] = spei(Pm - ET0hg, 3)                 # Hargreaves sensitivity
    frames["SPEI3_PCLIM"] = spei(Pm - ET0clim, 3)            # PET held at climatology (M4 PET share)
    frames["SPEI6_PCLIM"] = spei(Pm - ET0clim, 6)
    frames["SPEI12_PCLIM"] = spei(Pm - ET0clim, 12)
    for ds in ("CPC", "ERA5L", "IMERG"):                     # four-dataset check
        Pd = monthly(RAIN[ds])
        b = (2001, 2025) if ds == "IMERG" else None          # IMERG starts mid-2000: own baseline
        frames[f"SPI3_{ds}"] = spi(Pd, 3, b)
        frames[f"SPEI3_{ds}"] = spei(Pd - ET0m, 3, b)
    out = pd.concat(frames, axis=1)
    return out

IDX = cached("indices_monthly", build_indices)
_fit_f = PROC / "spei_fit_share.json"
if SPEI_FIT_LOG:
    json.dump({"accepted_share": float(np.mean(SPEI_FIT_LOG)), "n_fits": len(SPEI_FIT_LOG)}, open(_fit_f, "w"))
KEY["SPEI_loglogistic_accepted_share"] = json.load(open(_fit_f))["accepted_share"]
print(f"log-logistic fits accepted: {KEY['SPEI_loglogistic_accepted_share']:.1%} (rest: empirical Gringorten)")
I = lambda name: IDX[name]
print(sorted(IDX.columns.levels[0]))
print("SPEI-3 baseline mean/sd:", round(np.nanmean(I("SPEI3").loc["1985":"2014"].values), 3),
      round(np.nanstd(I("SPEI3").loc["1985":"2014"].values), 3))

# %% [markdown]
# ### §3.1 Streamflow (SDI) at the eight GloFAS barrages / rim stations and the districts they serve
# The district lists below are each barrage's canal command, or the riverine districts downstream of each rim station. They come from IRSA/WAPDA command maps (approximate, documented in the README). Each station uses the GloFAS cell with the largest mean discharge.

# %%
def load_glofas():
    Q = {}
    for f in sorted((P7 / "glofas").glob("glofas_v4_*.csv")):
        st = f.stem.split("_")[2]
        d = pd.read_csv(f, parse_dates=["date"])
        best = d.groupby("cell").Q.mean().idxmax()
        Q.setdefault(st, d[d.cell == best].set_index("date").Q)
    return pd.DataFrame(Q).loc["1984":"2025"]

Qd = load_glofas()
SERVES = {   # station -> districts in its command / riverine reach (names as in OCHA adm2)
    "Tarbela": ["Attock", "Haripur", "Swabi", "Mianwali", "Chakwal"],
    "Nowshera": ["Nowshera", "Peshawar", "Charsadda", "Mardan"],
    "Mangla": ["Jhelum", "Gujrat", "Mandi Bahauddin", "Sargodha", "Khushab"],
    "Marala": ["Sialkot", "Narowal", "Gujranwala", "Sheikhupura", "Hafizabad"],
    "Panjnad": ["Bahawalpur", "Rahim Yar Khan", "Multan", "Muzaffargarh", "Lodhran"],
    "Guddu": ["Rajanpur", "Kashmore", "Ghotki", "Jacobabad", "Shikarpur", "Jaffarabad", "Nasirabad", "Dera Ghazi Khan"],
    "Sukkur": ["Sukkur", "Khairpur", "Larkana", "Kambar Shahdad Kot", "Naushahro Feroze", "Shaheed Benazir Abad", "Dadu"],
    "Kotri": ["Hyderabad", "Matiari", "Tando Allahyar", "Tando Muhammad Khan", "Badin", "Thatta", "Sujawal", "Jamshoro"],
}
NAME2PC = {v: k for k, v in NAME.items()}
SERVES_PC = {s: [NAME2PC[n] for n in v if n in NAME2PC] for s, v in SERVES.items()}
missing = {s: [n for n in v if n not in NAME2PC] for s, v in SERVES.items()}
print("unmatched names:", {k: v for k, v in missing.items() if v})
Qm = Qd.resample("MS").mean()
SDI3 = npsi(Qm, 3)
SDI1 = npsi(Qm, 1)
DIST_STATION = {pc: s for s, l in SERVES_PC.items() for pc in l}
print(Qd.describe().T[["mean", "max"]].round(0))

# %% [markdown]
# ### §3.2 GRACE/GRACE-FO terrestrial water storage
# **Primary:** CSR GRACE/GRACE-FO RL06.3 mascons (0.25° grid; release of November 2026), 2002-04 onward, covering the 2010, 2022 and 2025 floods. **Cross-check:** JPL mascon CRI RL06.3 V04 (0.5°, 2002-04 to 2024-09; §12.6).
# TWS is aggregated to districts and provinces, and the TWS-DI is derived from it. Missing months, including the 2017-07 to 2018-05 GRACE/GRACE-FO gap, are filled by seasonal climatology plus linear interpolation of the anomaly, and flagged.

# %%
def _fill_monthly(d, end):
    d = d.groupby(level=0).mean()
    full = pd.date_range(d.index.min(), end, freq="MS")
    d = d.reindex(full)
    gap = d.isna().all(axis=1)
    clim = d.groupby(d.index.month).transform("mean")
    fill = (d - clim).interpolate(limit_direction="both") + clim
    return fill, gap

def load_grace_jpl():
    f = RAW / "grace" / "grace_jpl_mascon_cri_v04_PAK.tif"
    if not f.exists():
        return None, None
    with rasterio.open(f) as r:
        a = r.read().astype("float64")[:, ::-1, :] * 10          # cm -> mm, ascending latitude
    meta = json.load(open(RAW / "grace" / "grace_dates.json"))
    t0 = pd.to_datetime(meta["time_start_ms"], unit="ms"); t1 = pd.to_datetime(meta["time_end_ms"], unit="ms")
    mid = t0 + (t1 - t0) / 2
    lat = 38.0 - 0.25 - 0.5 * np.arange(30)[::-1]
    lon = 60.0 + 0.25 + 0.5 * np.arange(38)
    W = grid_weights(lat, lon, "grace_0p5")
    a[~np.isfinite(a)] = np.nan
    d = pd.DataFrame(agg(W, a), index=mid.to_period("M").to_timestamp(), columns=PC)
    return _fill_monthly(d, d.index.max())

def load_grace_csr():
    ds = xr.open_dataset(RAW / "grace_csr" / "CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc")
    v = ds["lwe_thickness"]
    v = v.sortby("lat").sel(lat=slice(23.0, 38.0), lon=slice(60.0, 79.0))
    a = v.values.astype("float64") * 10                            # cm -> mm
    a[~np.isfinite(a)] = np.nan
    W = grid_weights(v.lat.values, v.lon.values, "grace_csr_0p25")
    # time is "days since 2002-01-01" (attribute spelled "Units", so xarray does not decode it)
    t = (pd.Timestamp("2002-01-01") + pd.to_timedelta(v.time.values.astype("float64"), unit="D")).to_period("M").to_timestamp()
    d = pd.DataFrame(agg(W, a), index=t, columns=PC)
    return _fill_monthly(d, d.index.max())

TWS_JPL, TWS_JPL_GAP = load_grace_jpl()
load_grace = load_grace_csr
TWS, TWS_GAP = load_grace()
# TWS baseline for GRACE cannot be 1985-2014: the full GRACE record is used (documented)
def npsi_full(Xm):
    out = Xm.copy() * np.nan
    for mth in range(1, 13):
        sel = Xm.index.month == mth
        b = Xm.loc[sel]
        out.loc[sel] = stats.norm.ppf(((b.rank() - 0.44) / (b.notna().sum() + 0.12)).clip(1e-3, 1 - 1e-3))
    return out
TWSDI = npsi_full(TWS)
print("GRACE (CSR RL06.3) months", len(TWS), "gap-filled", int(TWS_GAP.sum()), TWS.index[0].date(), TWS.index[-1].date())
KEY["GRACE_first_month"] = str(TWS.index[0].date()); KEY["GRACE_last_month"] = str(TWS.index[-1].date()); KEY["GRACE_months_filled"] = int(TWS_GAP.sum())

# %% [markdown]
# ## §4 Part A — describing the paradox
# ### §4.1 Flood months, drought months and flood-and-drought years (FDY)
# - **Flood month:** SPEI-3 ≥ +1 together with a monthly Rx5day above the local 95th percentile (P95 of baseline monthly Rx5day), **or** mapped flooding of ≥ 1 % of the district area. Mapped flooding comes from GFD 2010 (Aug–Sep 2010) and Sentinel-1 (Aug–Sep 2022 and 2025).
# - **Drought month:** SPEI-3 ≤ −1 **or** SSI-3 ≤ −1.
# - **FDY:** a calendar year with ≥ 1 flood month and ≥ 3 drought months.

# %%
RX5 = P.rolling(5, min_periods=5).sum().resample("MS").max()
P95 = RX5.loc[str(BASE[0]):str(BASE[1])].quantile(0.95)

def mosaic_frac(prod, band=1, scale_div=100.0, nodata_value=np.nan):
    """District mean of a tiled 250 m product (e.g. flood %), area-weighted by rasterised district ids.
    Nodata / negative fill values are set to `nodata_value` (0 for GFD: outside every event footprint = not flooded)."""
    files = sorted((RAW / prod).glob("*.tif"))
    num = np.zeros(len(PC)); den = np.zeros(len(PC))
    shapes = [(g, i + 1) for i, g in enumerate(adm2.geometry)]
    for f in files:
        with rasterio.open(f) as r:
            a = r.read(band).astype("float64")
            ids = features.rasterize(shapes, out_shape=a.shape, transform=r.transform, fill=0, dtype="int32")
            lat = r.transform.f + r.transform.e * (np.arange(a.shape[0]) + 0.5)
            w = np.repeat(np.cos(np.deg2rad(lat))[:, None], a.shape[1], 1)
        # NB: GEE GeoTIFFs declare nodata=0, but 0 is a valid value here (0 % flooded); only negative fill
        # values (e.g. GFD -32768) and non-finite values are treated as missing.
        bad = (a < 0) | (~np.isfinite(a))
        a[bad] = nodata_value
        ok = (ids > 0) & np.isfinite(a)
        num += np.bincount(ids[ok], weights=(a * w)[ok], minlength=len(PC) + 1)[1:]
        den += np.bincount(ids[ok], weights=w[ok], minlength=len(PC) + 1)[1:]
    return pd.Series(num / np.where(den > 0, den, np.nan) / scale_div, index=PC)

def mosaic_sum(prod, weight_prod=None, band=1, wband=1, wdiv=100.0):
    """District sum of a tiled product (e.g. population), optionally multiplied by a fraction product (flooded pop)."""
    from rasterio.merge import merge as _merge
    from rasterio.warp import reproject as _reproject, Resampling
    files = sorted((RAW / prod).glob("*.tif"))
    tot = np.zeros(len(PC))
    shapes = [(g, i + 1) for i, g in enumerate(adm2.geometry)]
    if weight_prod is not None:   # weight tiles use a different tiling (1 deg) -> mosaic once, then warp onto each tile
        srcs = [rasterio.open(x) for x in sorted((RAW / weight_prod).glob("*.tif"))]
        wmos, wtr = _merge(srcs, indexes=[wband], nodata=255)
        [s_.close() for s_ in srcs]
        wmos = wmos[0].astype("float64")
        wmos[(wmos > 100) | (wmos < 0)] = 0.0                 # outside the mapped tiles = not flooded
    for f in files:
        with rasterio.open(f) as r:
            a = r.read(band).astype("float64")
            a[(a < 0) | ~np.isfinite(a)] = 0.0
            ids = features.rasterize(shapes, out_shape=a.shape, transform=r.transform, fill=0, dtype="int32")
            if weight_prod is not None:
                wv = np.zeros(a.shape)
                _reproject(wmos, wv, src_transform=wtr, src_crs="EPSG:4326", dst_transform=r.transform,
                           dst_crs="EPSG:4326", resampling=Resampling.nearest)
                a = a * wv / wdiv
        ok = (ids > 0) & np.isfinite(a)
        tot += np.bincount(ids[ok], weights=a[ok], minlength=len(PC) + 1)[1:]
    return pd.Series(tot, index=PC)

def build_flood_maps():
    d = pd.DataFrame(index=PC)
    d["flood_2010_frac"] = mosaic_frac("gfd_freq", band=3, scale_div=1.0, nodata_value=0.0)
    d["gfd_n_events_mean"] = mosaic_frac("gfd_freq", band=1, scale_div=1.0, nodata_value=0.0)
    d["gfd_ever_frac"] = mosaic_frac("gfd_freq", band=2, scale_div=1.0, nodata_value=0.0)
    for y in (2022, 2025):
        d[f"flood_{y}_frac"] = mosaic_frac(f"s1_flood_{y}", band=1)
        d[f"s1cover_{y}"] = mosaic_frac(f"s1_flood_{y}", band=2)
    d["jrc_occ_mean"] = mosaic_frac("jrc_occurrence", band=1)
    d["cropland_frac"] = mosaic_frac("worldcover_cropland", band=1)
    # The 250 m grid (GEE unweighted sum of 100 m cells) over-counts absolute totals, so it is used only for the
    # within-district distribution; absolute counts are scaled to the WorldPop 2020 district totals (Paper 3).
    wp = pd.read_csv(P3 / "population" / "worldpop2020_district.csv").set_index("adm2_pcode").worldpop2020.reindex(PC)
    grid_pop = mosaic_sum("worldpop2020")
    d["pop2020"] = wp
    for y in (2022, 2025):
        d[f"pop_flooded_share_{y}"] = mosaic_sum("worldpop2020", weight_prod=f"s1_flood_{y}") / grid_pop
        d[f"pop_flooded_{y}"] = d[f"pop_flooded_share_{y}"] * wp
    return d

FM = cached("district_flood_maps", build_flood_maps)
FM["flood_2010_km2"] = FM.flood_2010_frac * AREA
for y in (2022, 2025):
    FM[f"flood_{y}_km2"] = FM[f"flood_{y}_frac"] * AREA
print(FM[["flood_2010_frac", "flood_2022_frac", "flood_2025_frac", "pop_flooded_2022", "pop_flooded_2025"]].describe().round(3))

MAPPED = pd.DataFrame(False, index=Pm.index, columns=PC)
for y, months in ((2010, (8, 9)), (2022, (8, 9)), (2025, (8, 9))):
    fl = FM[f"flood_{y}_frac"] >= 0.01
    for m in months:
        MAPPED.loc[f"{y}-{m:02d}-01", fl[fl].index] = True

def states(spei3, ssi3, rx5=RX5, p95=P95, thr=1.0, mapped=MAPPED):
    flood = ((spei3 >= thr) & (rx5.reindex(spei3.index) > p95)) | mapped.reindex(spei3.index).fillna(False)
    drought = (spei3 <= -thr) | (ssi3 <= -thr)
    return flood, drought

FLOOD, DRY = states(I("SPEI3"), I("SSI3"))

def fdy_table(flood, drought, by="cal"):
    if by == "water":   # water year Apr-Mar labelled by starting year
        g = flood.index.year - (flood.index.month < 4)
    else:
        g = flood.index.year
    nf = flood.groupby(g).sum(); nd = drought.groupby(g).sum()
    return ((nf >= 1) & (nd >= 3)).astype(int), nf, nd

FDY, NFm, NDm = fdy_table(FLOOD, DRY)
FDY = FDY.loc[1981:2025]
FDYw, _, _ = fdy_table(FLOOD, DRY, "water")
area_w = AREA.reindex(PC) / AREA.sum()
fdy_nat = FDY.sum(1)
KEY["FDY_district_years_total"] = int(FDY.values.sum())
KEY["FDY_share_of_flood_years"] = float(FDY.values.sum() / (NFm.loc[1981:2025] >= 1).values.sum())
print("district-years with >=1 flood month:", int((NFm >= 1).values.sum()), "| FDY:", KEY["FDY_district_years_total"],
      f"| share of flood years that are also drought years: {KEY['FDY_share_of_flood_years']:.2f}")

# %% [markdown]
# ### §4.2 Trends
# - National FDY counts: Poisson regression on year.
# - Per district: Mann–Kendall with trend-free pre-whitening (TFPW, Yue et al. 2002) and Sen's slope, applied to annual flood-month and drought-month counts and to FDY occurrence.
# - Multiple testing: Benjamini–Hochberg FDR at α = 0.10 (Wilks 2016).

# %%
import pymannkendall as mk
import statsmodels.api as sm_
import statsmodels.formula.api as smf

def mk_tfpw(y):
    y = pd.Series(y).dropna().values.astype(float)
    if len(y) < 10 or np.nanstd(y) == 0:
        return np.nan, 1.0
    r = mk.trend_free_pre_whitening_modification_test(y)
    return r.slope, r.p

def fdr(p, q=0.10):
    p = np.asarray(p, float); n = np.sum(np.isfinite(p))
    o = np.argsort(np.where(np.isfinite(p), p, np.inf))
    thr = np.zeros_like(p, dtype=bool)
    ranked = p[o]
    ok = ranked <= q * (np.arange(1, len(p) + 1) / max(n, 1))
    if ok.any():
        kmax = np.max(np.where(ok)[0])
        thr[o[:kmax + 1]] = True
    return thr

pois = smf.glm("n ~ year", data=pd.DataFrame({"n": fdy_nat.values, "year": fdy_nat.index}),
               family=sm_.families.Poisson()).fit()
KEY["FDY_poisson_rate_per_decade_pct"] = float((np.exp(pois.params["year"] * 10) - 1) * 100)
KEY["FDY_poisson_p"] = float(pois.pvalues["year"])
print(f"National FDY count: Poisson trend {KEY['FDY_poisson_rate_per_decade_pct']:+.1f}%/decade, p={KEY['FDY_poisson_p']:.3f}")

TR = pd.DataFrame(index=PC)
for lab, tab in (("drought_months", NDm.loc[1981:2025]), ("flood_months", NFm.loc[1981:2025]), ("fdy", FDY)):
    res = [mk_tfpw(tab[c]) for c in PC]
    TR[f"{lab}_slope"] = [r[0] for r in res]; TR[f"{lab}_p"] = [r[1] for r in res]
    TR[f"{lab}_sig"] = fdr(TR[f"{lab}_p"].values)
TR.to_csv(TAB / "Table_trends_partA.csv")
for lab in ("drought_months", "flood_months", "fdy"):
    s = TR[f"{lab}_slope"]
    KEY[f"{lab}_n_sig_up"] = int((TR[f"{lab}_sig"] & (s > 0)).sum()); KEY[f"{lab}_n_sig_down"] = int((TR[f"{lab}_sig"] & (s < 0)).sum())
    print(f"{lab:15s} districts with FDR-significant increase: {KEY[f'{lab}_n_sig_up']:3d}, decrease: {KEY[f'{lab}_n_sig_down']:3d}")

# %% [markdown]
# ### §4.3 National co-existence index and block-bootstrap null
# CoI(t) = min(f_wet(t), f_dry(t)), where f is the area fraction of districts in each state (wet: SPEI-3 ≥ 1; dry: SPEI-3 ≤ −1).
#
# **Null models (following He & Sheffield 2020):**
# 1. **Co-existence:** each district's index series is shifted circularly by a random multiple of 12 months. This keeps seasonality, autocorrelation and the marginal frequencies, but breaks synchrony between districts.
# 2. **FDY:** within each district, the drought series is block-shuffled (12-month blocks) relative to the flood series.
#
# The bootstrap uses 1,000 replicates.

# %%
S3 = I("SPEI3").loc["1981-03":"2025-12"]
fw = ((S3 >= 1) * area_w).sum(1); fd = ((S3 <= -1) * area_w).sum(1)
CoI = np.minimum(fw, fd)
KEY["CoI_mean"] = float(CoI.mean()); KEY["CoI_months_ge10pct"] = int((CoI >= 0.10).sum())

def boot_coi(n=1000):
    vals = S3.values; T = vals.shape[0]; ny = T // 12
    out = np.empty(n)
    for b in range(n):
        sh = np.column_stack([np.roll(vals[:, j], 12 * RNG.integers(0, ny)) for j in range(vals.shape[1])])
        fw_ = ((sh >= 1) * area_w.values).sum(1); fd_ = ((sh <= -1) * area_w.values).sum(1)
        out[b] = np.minimum(fw_, fd_).mean()
    return out
coi_null = boot_coi()
KEY["CoI_null_mean"] = float(coi_null.mean()); KEY["CoI_p_greater"] = float((coi_null >= CoI.mean()).mean())

def boot_fdy(n=1000):
    fl = FLOOD.loc["1981":"2025"].values; dr = DRY.loc["1981":"2025"].values
    ny = fl.shape[0] // 12
    obs = ((fl.reshape(ny, 12, -1).sum(1) >= 1) & (dr.reshape(ny, 12, -1).sum(1) >= 3)).sum()
    out = np.empty(n)
    for b in range(n):
        perm = RNG.permuted(np.tile(np.arange(ny), (fl.shape[1], 1)), axis=1)      # per-district year shuffle of drought
        drb = np.stack([dr.reshape(ny, 12, -1)[perm[j], :, j] for j in range(fl.shape[1])], axis=-1)
        out[b] = ((fl.reshape(ny, 12, -1).sum(1) >= 1) & (drb.sum(1) >= 3)).sum()
    return obs, out
fdy_obs, fdy_null = boot_fdy()
KEY["FDY_obs"] = int(fdy_obs); KEY["FDY_null_mean"] = float(fdy_null.mean())
KEY["FDY_p_greater"] = float((fdy_null >= fdy_obs).mean())
KEY["FDY_ratio_obs_null"] = float(fdy_obs / fdy_null.mean())
print(f"CoI mean {CoI.mean():.3f} vs null {coi_null.mean():.3f} (p={KEY['CoI_p_greater']:.3f}); "
      f"FDY obs {fdy_obs} vs null {fdy_null.mean():.0f} (ratio {KEY['FDY_ratio_obs_null']:.2f}, p={KEY['FDY_p_greater']:.3f})")

# %% [markdown]
# ### §4.4 Flood-to-drought transitions and Kharif-to-Rabi LDFAI
# Transitions follow Chen & Wang (2022), run in the reverse direction:
# - From each wet peak t_w (SPEI-3 ≥ 1), find the first month t_d with SPEI-3 ≤ −1.
# - Transition time T_t = t_d − t_w, magnitude ΔI = I(t_d) − I(t_w), and rate R = ΔI/T_t.
# - A transition within L = 6 months is **rapid**; one within 7–30 months is **sequential**.
#
# LDFAI (eq. 2, Wu et al. 2006) uses standardised Kharif (Apr–Sep) rainfall R1 and the following Rabi (Oct–Mar) rainfall R2. LDFAI ≤ −1 marks a Kharif-flood → Rabi-drought alternation.

# %%
def transitions(S, L=30):
    rows = []
    v = S.values; idx = S.index
    for j, c in enumerate(S.columns):
        x = v[:, j]
        wet = np.where(x >= 1)[0]
        # wet peaks: local maxima of contiguous wet runs
        runs = np.split(wet, np.where(np.diff(wet) > 1)[0] + 1) if len(wet) else []
        for r in runs:
            tw = r[np.argmax(x[r])]
            after = np.where(x[tw + 1: tw + 1 + L] <= -1)[0]
            if len(after):
                td = tw + 1 + after[0]
                rows.append((c, idx[tw], idx[td], td - tw, x[td] - x[tw], (x[td] - x[tw]) / (td - tw)))
            else:
                rows.append((c, idx[tw], pd.NaT, np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["pcode", "t_wet", "t_dry", "Tt", "dI", "R"])

TRN = transitions(I("SPEI3").loc["1981-03":])
TRN["kind"] = np.select([TRN.Tt <= 6, TRN.Tt <= 30], ["rapid", "sequential"], "none")
TRN["decade"] = (TRN.t_wet.dt.year // 10) * 10
KEY["n_wet_episodes"] = int(len(TRN)); KEY["share_wet_followed_by_drought_30m"] = float(TRN.Tt.notna().mean())
KEY["share_rapid"] = float((TRN.kind == "rapid").mean()); KEY["median_Tt_months"] = float(TRN.Tt.median())
print(TRN.groupby("decade").agg(n=("pcode", "size"), rapid=("kind", lambda s: (s == "rapid").mean()),
                                seq=("kind", lambda s: (s == "sequential").mean()), Tt=("Tt", "median"), R=("R", "median")).round(2))

def ldfai():
    m = Pm.copy(); yr = m.index.year - (m.index.month < 4)          # Apr-Mar season year
    kh = m[(m.index.month >= 4) & (m.index.month <= 9)].groupby(yr[(m.index.month >= 4) & (m.index.month <= 9)]).sum()
    ra = m[(m.index.month >= 10) | (m.index.month <= 3)].groupby(yr[(m.index.month >= 10) | (m.index.month <= 3)]).sum()
    kh, ra = kh.loc[1981:2024], ra.loc[1981:2024]
    z = lambda d: (d - d.loc[BASE[0]:BASE[1]].mean()) / d.loc[BASE[0]:BASE[1]].std()
    R1, R2 = z(kh), z(ra)
    return (R2 - R1) * (R1.abs() + R2.abs()) * 1.8 ** (-(R1 + R2).abs())

LDFAI = ldfai()
KHRA = (LDFAI <= -1)
KEY["LDFAI_kharif_flood_rabi_drought_district_years"] = int(KHRA.values.sum())
ld_nat = KHRA.sum(1)
ld_p = smf.glm("n ~ year", data=pd.DataFrame({"n": ld_nat.values, "year": ld_nat.index}), family=sm_.families.Poisson()).fit()
KEY["LDFAI_poisson_pct_per_decade"] = float((np.exp(ld_p.params["year"] * 10) - 1) * 100); KEY["LDFAI_poisson_p"] = float(ld_p.pvalues["year"])
print(f"Kharif-flood->Rabi-drought (LDFAI<=-1): {KHRA.values.sum()} district-years; trend {KEY['LDFAI_poisson_pct_per_decade']:+.1f}%/decade p={KEY['LDFAI_poisson_p']:.3f}")
