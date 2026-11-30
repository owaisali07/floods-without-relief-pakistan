# %% [markdown]
# ## §8 Part B · M3 — runoff instead of recharge
# **Event catalogue (1981–2025, every district).** A heavy-rain ("flood") event is a peak in the 5-day CHIRPS total that is ≥ the district's baseline 95th percentile of 5-day totals, with a floor of 25 mm. Events are declustered so that peaks are at least 15 days apart.
#
# For each event:
# - **Runoff ratio:** RR = Σ runoff / Σ precipitation over the event window (t0−4 … t0+5), both from ERA5-Land so the water balance is consistent (after Sharma et al. 2018).
# - **Antecedent soil moisture:** the 30-day mean daily SSI before the event.
# - **Drought-relief efficiency:** DRE = ΔSSI over 30 days, per 100 mm of event rain.
# - **Termination probability:** for events that start in drought (index ≤ −1 in the month before), the share for which SPI-3, SSI-3, SDI-3 or TWS-DI is back to ≥ 0 three and six months later (motivated by Peterson et al. 2021).
# - **Deficit to recover:** the water needed to bring SPEI-12 back to its baseline median, compared with the event rain.

# %%
def daily_ssi(sm):
    """Daily standardised soil-moisture anomaly by day-of-year (31-day window climatology, baseline 1985-2014)."""
    doy = sm.index.dayofyear.values.copy(); doy[doy == 366] = 365
    base = sm[_base_mask(sm.index)]
    bd = base.index.dayofyear.values.copy(); bd[bd == 366] = 365
    mu = base.groupby(bd).mean(); sd = base.groupby(bd).std()
    ext = lambda d: pd.concat([d.iloc[-15:], d, d.iloc[:15]]).rolling(31, center=True).mean().iloc[15:-15]
    mu, sd = ext(mu), ext(sd)
    return (sm - mu.loc[doy].values) / sd.loc[doy].values, sm - mu.loc[doy].values

SSId, SMA = daily_ssi(SMRO["sm_rz"])
P5 = P.rolling(5, min_periods=5).sum()
P5_e5 = E5["pr_e5"].rolling(10, min_periods=10).sum()          # t0-4..t0+5 (10 days ending t0+5)
RO10 = SMRO["ro"].rolling(10, min_periods=10).sum()

def event_catalogue():
    thr = np.maximum(P5.loc[str(BASE[0]):str(BASE[1])].quantile(0.95), 25.0)
    rows = []
    for c in PC:
        x = P5[c].values; idx = P5.index
        cand = np.where(x >= thr[c])[0]
        peaks = []
        for i in cand[np.argsort(-x[cand])]:               # largest first, 15-day declustering
            if all(abs(i - j) >= 15 for j in peaks):
                peaks.append(i)
        for i in sorted(peaks):
            t0 = idx[i]
            if i + 95 >= len(idx) or i < 40:
                continue
            ant = SSId[c].iloc[i - 34:i - 4].mean()
            s30 = SSId[c].iloc[i + 30]
            pe5 = P5_e5[c].iloc[i + 5]; ro = RO10[c].iloc[i + 5]
            rows.append(dict(pcode=c, t0=t0, year=t0.year, month=t0.month, P_event=x[i], intensity=x[i] / 5,
                             P_e5=pe5, RO=ro, RR=ro / pe5 if pe5 > 1 else np.nan, ant_SSI=ant, SSI_30=s30,
                             dSSI30=s30 - ant, DRE=(s30 - ant) / (x[i] / 100)))
    ev = pd.DataFrame(rows)
    ev["mapped_flood"] = [bool(MAPPED.get(r.pcode, pd.Series(dtype=bool)).get(r.t0.to_period("M").to_timestamp(), False)) for r in ev.itertuples()]
    return ev

EV = cached("M3_event_catalogue", event_catalogue)
EV["clay"] = EV.pcode.map(pd.Series(dtype=float))            # filled below from SoilGrids
print(len(EV), "events;", EV.groupby("pcode").size().median(), "per district (median)")

# district covariates: SoilGrids clay/sand (1 km), WorldCover cropland, elevation
def soil_district():
    with rasterio.open(RAW / "soilgrids" / "soilgrids_clay_sand_0_30cm_PAK_1km.tif") as r:
        a = r.read().astype("float64"); tr = r.transform
    ids = features.rasterize([(g, i + 1) for i, g in enumerate(adm2.geometry)], out_shape=a.shape[1:], transform=tr, fill=0)
    out = {}
    for b, n in enumerate(["clay", "sand"]):
        v = a[b] / 10.0                                         # g/kg -> %
        ok = (ids > 0) & (a[b] > 0)
        s = np.bincount(ids[ok], v[ok], len(PC) + 1)[1:]; k = np.bincount(ids[ok], None, len(PC) + 1)[1:]
        out[n] = s / np.where(k > 0, k, np.nan)
    return pd.DataFrame(out, index=PC)
SOIL = soil_district()
ELEV = pd.read_csv(P3 / "elevation" / "district_elevation_srtm.csv").set_index("adm2_pcode")["elev_mean_m"]
COV = pd.DataFrame({"clay": SOIL.clay, "sand": SOIL.sand, "cropland": FM.cropland_frac, "elev": ELEV.reindex(PC),
                    "aridity_P": Pm.loc["1985":"2014"].resample("YE").sum().mean(),
                    "aridity_PET": ET0m.loc["1985":"2014"].resample("YE").sum().mean()})
COV["AI"] = COV.aridity_P / COV.aridity_PET
EV["clay"] = EV.pcode.map(COV.clay); EV["cropland"] = EV.pcode.map(COV.cropland)

# runoff-ratio model (Sharma et al. 2018 framing): mixed effects with a district random intercept
ev_m = EV.dropna(subset=["RR", "ant_SSI", "intensity", "clay", "cropland"]).copy()
ev_m = ev_m[(ev_m.RR >= 0) & (ev_m.RR <= 1)]
for v in ["ant_SSI", "intensity", "clay", "cropland"]:
    ev_m[f"z_{v}"] = (ev_m[v] - ev_m[v].mean()) / ev_m[v].std()
ev_m["logit_RR"] = np.log((ev_m.RR + 0.005) / (1 - ev_m.RR + 0.005))
mm_rr = smf.mixedlm("logit_RR ~ z_ant_SSI + z_intensity + z_clay + z_cropland", ev_m, groups=ev_m["pcode"]).fit(reml=True)
RR_COEF = pd.DataFrame({"coef": mm_rr.params, "se": mm_rr.bse, "p": mm_rr.pvalues}).loc[["z_ant_SSI", "z_intensity", "z_clay", "z_cropland"]]
RR_COEF.to_csv(TAB / "Table_M3_runoff_ratio_mixedlm.csv")
print(RR_COEF.round(4))
KEY["M3_RR_median"] = float(ev_m.RR.median())
KEY["M3_RR_dry_antecedent_median"] = float(ev_m[ev_m.ant_SSI <= -1].RR.median())
KEY["M3_RR_wet_antecedent_median"] = float(ev_m[ev_m.ant_SSI >= 1].RR.median())
KEY["M3_RR_coef_antSSI"] = float(RR_COEF.loc["z_ant_SSI", "coef"]); KEY["M3_RR_p_antSSI"] = float(RR_COEF.loc["z_ant_SSI", "p"])
KEY["M3_RR_coef_intensity"] = float(RR_COEF.loc["z_intensity", "coef"]); KEY["M3_RR_p_intensity"] = float(RR_COEF.loc["z_intensity", "p"])
KEY["M3_DRE_median_SSI_per_100mm"] = float(EV.DRE.median())
KEY["M3_DRE_drought_start_median"] = float(EV[EV.ant_SSI <= -1].DRE.median())
print(f"RR median {KEY['M3_RR_median']:.3f} (dry antecedent {KEY['M3_RR_dry_antecedent_median']:.3f}, "
      f"wet {KEY['M3_RR_wet_antecedent_median']:.3f}); DRE median {KEY['M3_DRE_median_SSI_per_100mm']:.2f} SSI/100 mm")

# %%
MIDX = pd.date_range("1981-01-01", "2025-12-01", freq="MS")
TERM_LEVELS = {"SPI-3": I("SPI3"), "SSI-3": I("SSI3"),
               "SDI-3": pd.DataFrame({pc: SDI3[DIST_STATION[pc]] for pc in PC if pc in DIST_STATION}),
               "TWS-DI": TWSDI}
TERM_ARR = {k: X.reindex(index=MIDX, columns=PC).values for k, X in TERM_LEVELS.items()}   # (month, district), NaN where absent

def termination(ev, thr_end=0.0, thr_dr=-1.0):
    """Share of events starting in drought (index<=thr_dr in month before) where index >= thr_end at +3 / +6 months (vectorised)."""
    mi = ((ev.t0.dt.year.values - 1981) * 12 + ev.t0.dt.month.values - 1).astype(int)
    ci = ev.pcode.map({p: i for i, p in enumerate(PC)}).values.astype(int)
    res = []
    for name, A in TERM_ARR.items():
        for h in (3, 6):
            ok = (mi - 1 >= 0) & (mi + h < len(MIDX))
            a = np.full(len(mi), np.nan); b = np.full(len(mi), np.nan)
            a[ok] = A[mi[ok] - 1, ci[ok]]; b[ok] = A[mi[ok] + h, ci[ok]]
            sel = np.isfinite(a) & np.isfinite(b) & (a <= thr_dr)
            n = int(sel.sum())
            res.append(dict(level=name, horizon=h, n_events=n, P_term=float((b[sel] >= thr_end).mean()) if n else np.nan))
    return pd.DataFrame(res)

TERM = termination(EV)
TERM_mapped = termination(EV[EV.mapped_flood])
TERM.to_csv(TAB / "Table_M3_termination_probability.csv", index=False)
print(TERM.pivot(index="level", columns="horizon", values="P_term").round(2))
for r in TERM.itertuples():
    KEY[f"M3_Pterm_{r.level}_{r.horizon}m"] = float(r.P_term); KEY[f"M3_Nterm_{r.level}_{r.horizon}m"] = int(r.n_events)

# Deficit to recover: water needed to bring SPEI-12 to its baseline median, vs event rain
W12 = Wm.rolling(12, min_periods=12).sum()
W12med = W12[_base_mask(W12.index)].groupby(W12[_base_mask(W12.index)].index.month).median()
need = []
for r in EV.itertuples():
    m0 = r.t0.to_period("M").to_timestamp(); pre = m0 - pd.DateOffset(months=1)
    if pre in I("SPEI12").index and I("SPEI12").at[pre, r.pcode] <= -1:
        req = W12med.loc[m0.month, r.pcode] - W12.at[pre, r.pcode]
        need.append(dict(pcode=r.pcode, t0=r.t0, required_mm=req, P_event=r.P_event, ratio=r.P_event / req if req > 0 else np.nan))
NEED = pd.DataFrame(need)
KEY["M3_deficit_events_n"] = int(len(NEED)); KEY["M3_event_rain_over_required_median"] = float(NEED.ratio.median())
KEY["M3_share_events_cover_deficit"] = float((NEED.ratio >= 1).mean())
print(f"events in SPEI-12 drought: {len(NEED)}; median event rain / water needed = {NEED.ratio.median():.2f}; "
      f"share that covered the deficit {KEY['M3_share_events_cover_deficit']:.2f}")

# %% [markdown]
# ## §9 Part B · M4 — evaporative demand (heat)
# - **Post-flood soil-moisture surplus decay:** fit A(t) = A0·e^(−t/τ) (eq. 4) to the daily root-zone anomaly over the 90 days after the anomaly peak.
# - **PET share of drought:** (SPEI-3 − SPEI-3_Pclim) / SPEI-3 in drought months of flood years.
# - **SPEI–SPI persistence gap:** drought months by SPEI-3 minus drought months by SPI-3, in flood years.
# - **Post-flood flash drought:** within 120 days of the event, the 7-day mean SSI falls from ≥ 0 to ≤ −1 within 8 weeks.

# %%
SSI7 = SSId.rolling(7, min_periods=5).mean()

def tau_fit(c, t0):
    a = SMA[c].loc[t0: t0 + pd.Timedelta(days=100)].values
    if len(a) < 60 or np.isnan(a[:11]).all():
        return np.nan, np.nan
    ip = int(np.nanargmax(a[:11])); A0 = a[ip]
    seg = a[ip: ip + 91]
    t = np.arange(len(seg))
    ok = seg > 0.05 * A0
    if A0 <= 0 or ok.sum() < 15:
        return np.nan, A0
    # use the leading positive run only
    run = np.argmin(ok) if not ok.all() else len(ok)
    run = max(run, 15) if ok[:15].all() else run
    if run < 10:
        return np.nan, A0
    sl = np.polyfit(t[:run], np.log(seg[:run]), 1)[0]
    return (min(-1 / sl, 365) if sl < 0 else 365.0), A0

def flash(c, t0):
    s = SSI7[c].loc[t0: t0 + pd.Timedelta(days=120)]
    if len(s) < 60:
        return np.nan
    pos = np.where(s.values[:30] >= 0)[0]
    if not len(pos):
        return 0
    ta = pos[0]
    v = s.values
    for i in range(ta, len(v) - 1):
        if v[i] >= 0 and np.nanmin(v[i + 1: i + 57]) <= -1:
            return 1
    return 0

def m4_events():
    out = EV[["pcode", "t0", "year", "month"]].copy()
    tt = [tau_fit(r.pcode, r.t0) for r in EV.itertuples()]
    out["tau"] = [x[0] for x in tt]; out["A0"] = [x[1] for x in tt]
    out["flash"] = [flash(r.pcode, r.t0) for r in EV.itertuples()]
    return out
M4E = cached("M4_event_tau_flash", m4_events)
EV = EV.merge(M4E[["pcode", "t0", "tau", "A0", "flash"]], on=["pcode", "t0"], how="left")
evm = EV[(EV.month >= 6) & (EV.month <= 9) & EV.tau.notna() & (EV.tau < 365)]
kt = stats.kendalltau(evm.year, evm.tau)
KEY["M4_tau_median_days"] = float(evm.tau.median()); KEY["M4_tau_kendall"] = float(kt.correlation); KEY["M4_tau_p"] = float(kt.pvalue)
for y in (2010, 2022, 2025):
    KEY[f"M4_tau_median_{y}"] = float(evm[evm.year == y].tau.median())
tau_dec = evm.groupby((evm.year // 10) * 10).tau.median()
KEY["M4_tau_1980s"] = float(tau_dec.iloc[0]); KEY["M4_tau_2020s"] = float(tau_dec.iloc[-1])
KEY["M4_flash_share"] = float(EV.flash.mean())
fl_tr = EV.groupby("year").flash.mean()
KEY["M4_flash_trend_kendall"], KEY["M4_flash_trend_p"] = map(float, stats.kendalltau(fl_tr.index, fl_tr.values))
print(f"tau median {evm.tau.median():.0f} d (Kendall vs year {kt.correlation:+.3f}, p={kt.pvalue:.3g}); by decade:\n{tau_dec.round(0)}")
print(f"post-flood flash drought in {EV.flash.mean():.1%} of events")

# PET share and SPEI-SPI gap in flood years
fy = (NFm.loc[1981:2025] >= 1)
mask_fy = pd.DataFrame({c: I("SPEI3").index.year.map(lambda y: bool(fy.at[y, c]) if y in fy.index else False) for c in PC},
                       index=I("SPEI3").index)
S3_, S3p = I("SPEI3"), I("SPEI3_PCLIM")
dm = (S3_ <= -1) & mask_fy
pet_share = ((S3_ - S3p) / S3_).where(dm)
PET_SHARE = pet_share.mean()
gap = ((I("SPEI3") <= -1) & mask_fy).sum() - ((I("SPI3") <= -1) & mask_fy).sum()
PERSIST_GAP = gap / fy.sum().replace(0, np.nan)
KEY["M4_PET_share_median"] = float(PET_SHARE.median())
KEY["M4_PET_share_national_pooled"] = float(np.nanmean(pet_share.values))
KEY["M4_SPEI_minus_SPI_drought_months_per_flood_year_median"] = float(PERSIST_GAP.median())
ET0_TR = pd.Series([mk_tfpw(ET0m[c].resample("YE").sum().loc["1981":"2025"])[0] for c in PC], index=PC)
TMAX_TR = pd.Series([mk_tfpw(E5["tmax"][c].resample("YE").mean().loc["1981":"2025"])[0] for c in PC], index=PC)
KEY["M4_ET0_trend_median_mm_per_decade"] = float(ET0_TR.median() * 10)
KEY["M4_Tmax_trend_median_C_per_decade"] = float(TMAX_TR.median() * 10)
print(f"PET share of drought in flood years: median {PET_SHARE.median():.2f}; SPEI-SPI gap {PERSIST_GAP.median():.2f} months/flood-year; "
      f"ET0 trend {ET0_TR.median()*10:+.1f} mm/decade; Tmax {TMAX_TR.median()*10:+.2f} C/decade")

# %% [markdown]
# ## §10 Part B · M5 — storage deficit (GRACE)
# - **Decomposition:** TWS = trend + seasonal + residual, using STL with a 12-month period (robust).
# - **Trend:** Sen's slope in mm/yr.
# - **Flood pulse:** the peak residual in Aug–Dec of the flood year.
# - **Retention:** R12 = residual 12 months after the peak / peak.
# - **Pulse/deficit ratio:** the pulse divided by the cumulative trend deficit since January 2003 (Hannan et al. 2024).
#
# These are computed nationally, by province and by district.

# %%
from statsmodels.tsa.seasonal import STL

def m5_series(s, name):
    s = s.dropna()
    st = STL(s, period=12, robust=True).fit()
    tr, res = st.trend, st.resid
    sen = stats.theilslopes((s - st.seasonal).values, np.arange(len(s)) / 12.0)[0]
    out = dict(region=name, trend_mm_yr=sen)
    for y in (2010, 2022, 2025):
        w = res.loc[f"{y}-08":f"{y}-12"]
        if w.dropna().empty:
            continue
        tp = w.idxmax(); pk = w.max()
        t12 = tp + pd.DateOffset(months=12)
        r12 = res.get(t12, np.nan) / pk if pk > 0 else np.nan
        deficit = tr.loc[tp] - tr.loc["2003-01-01"]
        out.update({f"pulse_{y}_mm": pk, f"peak_{y}": tp.strftime("%Y-%m"), f"R12_{y}": r12,
                    f"deficit_{y}_mm": deficit, f"pulse_deficit_ratio_{y}": pk / abs(deficit) if deficit < 0 else np.nan})
    return out, st

m5_rows, STL_NAT = [], None
for lab, pcs in [("Pakistan", PC)] + list(prov_pc.items()):
    o, st = m5_series(wmean(TWS, pcs), lab)
    m5_rows.append(o)
    if lab == "Pakistan":
        STL_NAT = st
M5 = pd.DataFrame(m5_rows).set_index("region")
M5.to_csv(TAB / "Table_M5_GRACE_storage.csv")
print(M5.round(2).T)
for k in [c for c in M5.columns if c != "region" and not c.startswith("peak_")]:
    KEY[f"M5_Pakistan_{k}"] = float(M5.loc["Pakistan", k])
for k in [c for c in M5.columns if c.startswith("peak_")]:
    KEY[f"M5_Pakistan_{k}"] = str(M5.loc["Pakistan", k])

M5D = pd.DataFrame([m5_series(TWS[c], c)[0] for c in PC]).set_index("region")
KEY["M5_districts_negative_trend"] = int((M5D.trend_mm_yr < 0).sum())
