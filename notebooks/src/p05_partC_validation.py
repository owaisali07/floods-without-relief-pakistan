# %% [markdown]
# ## §11 Part C — synthesis and impacts
# ### §11.1 Propensity-score matching: flooded vs non-flooded districts (2010, 2022, 2025)
# - **Treated districts:** mapped flooding ≥ 1 % of the district area.
# - **Propensity score:** logit on aridity index, mean elevation, cropland fraction, log population density and pre-flood SPEI-12 (June).
# - **Matching:** 1:1 nearest neighbour with replacement, caliper 0.2 SD of the logit score (Stuart 2010).
# - **Outcomes:** drought months (SPEI-3 or SSI-3 ≤ −1) in the 12 months after the flood (Oct–Sep), and mean SSI-3 over the following Rabi season (Oct–Mar).
#
# For 2025 only Oct–Dec 2025 can be observed, so its outcome window is three months.

# %%
from sklearn.linear_model import LogisticRegression

COV["logpopd"] = np.log1p(FM.pop2020 / AREA)
def psm(year, n_boot=1000):
    treat = (FM[f"flood_{year}_frac"] >= 0.01).astype(int)
    if treat.sum() < 3 or treat.sum() > len(PC) - 3:
        print(f"PSM {year}: too few treated/control districts ({int(treat.sum())}) - skipped")
        return dict(year=year, n_treated=int(treat.sum()), n_pairs=0)
    X = COV[["AI", "elev", "cropland", "logpopd"]].copy()
    X["spei12_pre"] = I("SPEI12").loc[f"{year}-06-01"]
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]                         # drop constant / all-missing covariates
    Z = (X - X.mean()) / X.std()
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z, treat)
    ps = lr.predict_proba(Z)[:, 1]; lps = np.log(ps / (1 - ps))
    cal = 0.2 * lps.std()
    t_idx = np.where(treat == 1)[0]; c_idx = np.where(treat == 0)[0]
    pairs = []
    for i in t_idx:
        j = c_idx[np.argmin(np.abs(lps[c_idx] - lps[i]))]
        if abs(lps[j] - lps[i]) <= cal:
            pairs.append((PC[i], PC[j]))
    end = f"{year + 1}-09-01" if year < 2025 else "2025-12-01"
    win = slice(f"{year}-10-01", end)
    dmo = ((I("SPEI3").loc[win] <= -1) | (I("SSI3").loc[win] <= -1)).sum()
    rabi = I("SSI3").loc[f"{year}-10-01": f"{year + 1}-03-01"].mean()
    out = {}
    for name, y in (("drought_months_12m", dmo), ("SSI3_rabi", rabi)):
        d = np.array([y[a] - y[b] for a, b in pairs])
        bs = [RNG.choice(d, len(d)).mean() for _ in range(n_boot)] if len(d) else [np.nan]
        out[name] = (d.mean() if len(d) else np.nan, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    # covariate balance: standardised mean difference after matching
    smd = {c: (Z.loc[[a for a, _ in pairs], c].mean() - Z.loc[[b for _, b in pairs], c].mean()) for c in Z.columns} if pairs else {}
    return dict(year=year, n_treated=int(treat.sum()), n_pairs=len(pairs), **{f"ATT_{k}": v[0] for k, v in out.items()},
                **{f"ATT_{k}_lo": v[1] for k, v in out.items()}, **{f"ATT_{k}_hi": v[2] for k, v in out.items()},
                max_abs_SMD=max(abs(v) for v in smd.values()) if smd else np.nan)

PSM = pd.DataFrame([psm(y) for y in (2010, 2022, 2025)]).set_index("year")
PSM.round(3).to_csv(TAB / "Table_C_PSM.csv")
print(PSM.round(2).T)
for y in PSM.index:
    for k in ["n_treated", "n_pairs", "ATT_drought_months_12m", "ATT_drought_months_12m_lo", "ATT_drought_months_12m_hi", "ATT_SSI3_rabi"]:
        KEY[f"PSM_{y}_{k}"] = float(PSM.loc[y, k])

# %% [markdown]
# ### §11.2 Drought persistence after floods: random forest + SHAP "why" map
# - **Unit:** each heavy-rain event in the district's main wet season, defined as its four wettest consecutive calendar months in the 1985–2014 CHIRPS climatology. That season is Jun–Sep or Jul–Oct for monsoon districts and Dec–Mar or Jan–Apr for the western-disturbance districts of north-western Balochistan, so every one of the 160 districts is represented.
# - **Target:** the number of drought months (SPEI-3 or SSI-3 ≤ −1) in the 12 months after the event month.
# - **Predictors**, grouped by mechanism:
#   - **M1:** D50, PCI, HY-INT and CDD of the event year.
#   - **M2:** the district's drought co-occurrence share during national flood months; the share of the national area in drought at the event; the station's "flood without local rain" share (0 outside barrage commands).
#   - **M3:** runoff ratio, antecedent SSI and DRE.
#   - **M4:** τ, the post-flood flash-drought flag, the PET share and the ET0 trend.
#   - **M5:** the GRACE TWS trend and the 2022 pulse retention.
#   - **Controls** (not attributed to a mechanism): aridity index and event rain.
#
# The **dominant mechanism** of a district is the group with the largest mean positive SHAP contribution to persistence. The attribution is cross-checked against standardised OLS.

# %%
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

drought_m = ((I("SPEI3") <= -1) | (I("SSI3") <= -1)).astype(int)
nat_dry_frac = (drought_m * area_w).sum(1)
# drought months in the 12 months after month t (t+1 .. t+12); NaN where the window runs past Dec 2025
F12 = drought_m.loc["1981":"2025"].rolling(12, min_periods=12).sum().shift(-12)
F12A = F12.reindex(index=MIDX, columns=PC).values
def persistence_vec(ev):
    mi = ((ev.t0.dt.year.values - 1981) * 12 + ev.t0.dt.month.values - 1).astype(int)
    ci = ev.pcode.map({p: i for i, p in enumerate(PC)}).values.astype(int)
    return F12A[mi, ci]

_clim = P.loc["1985":"2014"].resample("MS").sum()
_clim = _clim.groupby(_clim.index.month).mean()                     # 12 x district
_roll = pd.concat([_clim, _clim.iloc[:3]]).rolling(4).sum().iloc[3:]  # window ending at month k (circular)
_roll.index = list(range(4, 13)) + [1, 2, 3]                        # row k = window ending at that month
_roll = _roll.sort_index()
WET_END = _roll.idxmax()                                              # last month of the wettest 4-month window
WET_SEASON = {p: {((int(WET_END[p]) - k - 1) % 12) + 1 for k in range(4)} for p in PC}
_ws_lab = pd.Series({p: "-".join(pd.Timestamp(2001, m, 1).strftime("%b") for m in sorted(WET_SEASON[p], key=lambda m: (m - int(WET_END[p]) - 1) % 12)) for p in PC})
print("main wet season:", _ws_lab.value_counts().to_dict())
KEY["wet_season_counts"] = _ws_lab.value_counts().to_dict()
EVM = EV[[m in WET_SEASON[p] for p, m in zip(EV.pcode, EV.month)]].copy()
EVM["persist12"] = persistence_vec(EVM)
m1y = M1.set_index(["pcode", "year"])
for v in ["D50", "PCI", "HYINT", "CDD"]:
    EVM[v] = [m1y[v].get((r.pcode, r.year), np.nan) for r in EVM.itertuples()]
EVM["cooc_share"] = EVM.pcode.map(M2_COOC)
EVM["nat_dry_frac"] = [nat_dry_frac.get(r.t0.to_period("M").to_timestamp(), np.nan) for r in EVM.itertuples()]
EVM["fwlr_share"] = EVM.pcode.map(M2_DIST).fillna(0.0)
EVM["PET_share"] = EVM.pcode.map(PET_SHARE)
EVM["ET0_trend"] = EVM.pcode.map(ET0_TR)
EVM["TWS_trend"] = EVM.pcode.map(M5D.trend_mm_yr)
EVM["R12_2022"] = EVM.pcode.map(M5D.R12_2022)
EVM["AI"] = EVM.pcode.map(COV.AI)
EVM["tau_c"] = EVM.tau.clip(upper=365)

GROUPS = {"M1 concentration": ["D50", "PCI", "HYINT", "CDD"],
          "M2 mismatch": ["cooc_share", "nat_dry_frac", "fwlr_share"],
          "M3 runoff not recharge": ["RR", "ant_SSI", "DRE"],
          "M4 evaporative demand": ["tau_c", "flash", "PET_share", "ET0_trend"],
          "M5 storage": ["TWS_trend", "R12_2022"],
          "control": ["AI", "P_event"]}
FEATS = [f for g in GROUPS.values() for f in g]
RFD = EVM.dropna(subset=FEATS + ["persist12"]).reset_index(drop=True)
Xrf, yrf = RFD[FEATS].values, RFD.persist12.values
rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, oob_score=True, n_jobs=-1, random_state=SEED)
cv_r2 = []
for tr_i, te_i in GroupKFold(5).split(Xrf, yrf, groups=RFD.year.values):
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED).fit(Xrf[tr_i], yrf[tr_i])
    cv_r2.append(m.score(Xrf[te_i], yrf[te_i]))
rf.fit(Xrf, yrf)
KEY["RF_n_events"] = int(len(RFD)); KEY["RF_oob_R2"] = float(rf.oob_score_); KEY["RF_cv_R2_year_blocked"] = float(np.mean(cv_r2))
KEY["persist12_median_months"] = float(RFD.persist12.median()); KEY["persist12_share_ge3"] = float((RFD.persist12 >= 3).mean())
print(f"events {len(RFD)}, OOB R2 {rf.oob_score_:.2f}, year-blocked CV R2 {np.mean(cv_r2):.2f}; "
      f"median persistence {RFD.persist12.median():.0f} months; >=3 drought months after {KEY['persist12_share_ge3']:.0%} of floods")

expl = shap.TreeExplainer(rf)
SV = expl.shap_values(Xrf, check_additivity=False)
SVD = pd.DataFrame(SV, columns=FEATS); SVD["pcode"] = RFD.pcode.values; SVD["year"] = RFD.year.values
grp = pd.DataFrame({g: SVD[f].sum(1) for g, f in GROUPS.items()}); grp["pcode"] = SVD.pcode
GLOBAL_IMP = pd.Series({g: np.abs(SVD[f].sum(1)).mean() for g, f in GROUPS.items()}).sort_values(ascending=False)
FEAT_IMP = pd.Series(np.abs(SV).mean(0), index=FEATS).sort_values(ascending=False)
print("mean |SHAP| by group:\n", GLOBAL_IMP.round(3))
dist_contrib = grp.groupby("pcode").mean()
mech_cols = [g for g in GROUPS if g != "control"]
DOM = dist_contrib[mech_cols].idxmax(1).where(dist_contrib[mech_cols].max(1) > 0, "none (low persistence)")
DOM = DOM.reindex(PC)
TYPOLOGY = {"M1 concentration": "concentration-limited", "M2 mismatch": "mismatch-limited",
            "M3 runoff not recharge": "recharge-limited", "M4 evaporative demand": "heat-limited", "M5 storage": "storage-limited"}
DOM_TYPE = DOM.map(lambda g: TYPOLOGY.get(g, g))
print(DOM_TYPE.value_counts())
for g, n in DOM.value_counts().items():
    KEY[f"dominant_{g}"] = int(n)
for g, v in GLOBAL_IMP.items():
    KEY[f"SHAP_mean_abs_{g}"] = float(v)
KEY["districts_with_typology"] = int(DOM.notna().sum())
for pv, pcs in prov_pc.items():
    KEY[f"typology_{pv}"] = DOM_TYPE.reindex(pcs).value_counts().to_dict()

# Cross-check: standardised OLS, grouped |beta| ranking
Zr = (RFD[FEATS] - RFD[FEATS].mean()) / RFD[FEATS].std()
ols = sm_.OLS(RFD.persist12, sm_.add_constant(Zr)).fit(cov_type="cluster", cov_kwds={"groups": RFD.pcode.astype("category").cat.codes})
OLS_GRP = pd.Series({g: np.abs(ols.params[f]).sum() for g, f in GROUPS.items()})
KEY["OLS_vs_SHAP_rank_spearman"] = float(stats.spearmanr(OLS_GRP[mech_cols], GLOBAL_IMP[mech_cols]).correlation)
pd.DataFrame({"SHAP_mean_abs": GLOBAL_IMP, "OLS_sum_abs_beta": OLS_GRP}).to_csv(TAB / "Table_C_mechanism_importance.csv")
pd.DataFrame({"dominant": DOM, "typology": DOM_TYPE}).join(dist_contrib[mech_cols]).to_csv(TAB / "Table_C_district_typology.csv")

# %% [markdown]
# ### §11.3 Crop impacts: mixed-effects wheat model (eq. 5) and VCI
# The model is Y_a,d,t = β0 + β1·S + β2·F + β3·S·F + u_d + ε, where:
# - **Y_a:** the standardised LOESS-detrended wheat-yield anomaly;
# - **S:** Rabi SPEI-6 ending in March;
# - **F:** a preceding-Kharif flood (flood month in Jun–Sep of the previous calendar year);
# - **u_d:** a district random intercept.
#
# Crop condition uses the VCI (Kogan 1995) from MODIS cropland NDVI (2000–2025).

# %%
from statsmodels.nonparametric.smoothers_lowess import lowess
yp = pd.read_csv(P8 / "data_processed/yield_panel/wheat_yield_district_panel_1982_2025.csv")
yp = yp[yp.adm2_pcode.isin(PC)].dropna(subset=["yield_t_ha"])
def detrend(g):
    g = g.sort_values("year")
    if len(g) < 12:
        return pd.Series(np.nan, index=g.index)
    fit = lowess(g.yield_t_ha, g.year, frac=0.5, return_sorted=False)
    r = g.yield_t_ha - fit
    return (r - r.mean()) / r.std()
yp["Ya"] = yp.groupby("adm2_pcode", group_keys=False).apply(detrend)
yp["S"] = [I("SPEI6").get(r.adm2_pcode, pd.Series(dtype=float)).get(pd.Timestamp(f"{r.year}-03-01"), np.nan) for r in yp.itertuples()]
kharif_flood = FLOOD[(FLOOD.index.month >= 6) & (FLOOD.index.month <= 9)].groupby(FLOOD[(FLOOD.index.month >= 6) & (FLOOD.index.month <= 9)].index.year).any()
yp["F"] = [int(kharif_flood.at[r.year - 1, r.adm2_pcode]) if (r.year - 1) in kharif_flood.index else np.nan for r in yp.itertuples()]
ypm = yp.dropna(subset=["Ya", "S", "F"])
mm_y = smf.mixedlm("Ya ~ S * F", ypm, groups=ypm["adm2_pcode"]).fit(reml=True)
YIELD_COEF = pd.DataFrame({"coef": mm_y.params, "se": mm_y.bse, "p": mm_y.pvalues}).drop("Group Var", errors="ignore")
YIELD_COEF.to_csv(TAB / "Table_C_yield_mixedlm.csv")
print(YIELD_COEF.round(4), "\n n =", len(ypm), "districts", ypm.adm2_pcode.nunique())
for k in ["S", "F", "S:F"]:
    KEY[f"yield_beta_{k}"] = float(YIELD_COEF.loc[k, "coef"]); KEY[f"yield_p_{k}"] = float(YIELD_COEF.loc[k, "p"])
KEY["yield_n_obs"] = int(len(ypm)); KEY["yield_n_districts"] = int(ypm.adm2_pcode.nunique())

def load_vci():
    fs = sorted((P8 / "data_raw/03_earth_observation/modis_mod13q1_ndvi_evi").glob("modis_ndvi_evi_cropland_district_*.csv"))
    d = pd.concat([pd.read_csv(f, parse_dates=["composite"]) for f in fs])
    n = d.pivot_table(index="composite", columns="adm2_pcode", values="NDVI_mean")
    doy = n.index.dayofyear
    mn = n.groupby(doy).transform("min"); mx = n.groupby(doy).transform("max")
    return 100 * (n - mn) / (mx - mn)
VCI = cached("vci_16day", load_vci)
VCI.index = pd.to_datetime(VCI.index)
rabi_vci = VCI[VCI.index.month.isin([1, 2, 3])].groupby(VCI[VCI.index.month.isin([1, 2, 3])].index.year).mean()
for y in (2011, 2023, 2025):
    KEY[f"VCI_rabi_{y}_national_median"] = float(rabi_vci.loc[y].median())
print(rabi_vci.loc[[2010, 2011, 2022, 2023, 2024, 2025]].median(1).round(1))

# %% [markdown]
# ### §11.4 Hotspots: local Moran's I of district drought persistence after floods (Anselin 1995)

# %%
import libpysal, esda
dist_persist = RFD.groupby("pcode").persist12.mean().reindex(PC)
g_lisa = adm2.set_index("adm2_pcode").loc[PC].copy(); g_lisa["persist"] = dist_persist.fillna(dist_persist.median())
wq = libpysal.weights.Queen.from_dataframe(g_lisa, use_index=False, silence_warnings=True); wq.transform = "r"
np.random.seed(SEED)
mi = esda.Moran(g_lisa.persist.values, wq, permutations=999)
lisa = esda.Moran_Local(g_lisa.persist.values, wq, permutations=999, seed=SEED)
LISA = pd.Series(np.where(lisa.p_sim < 0.05, lisa.q, 0), index=PC).map({0: "ns", 1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"})
KEY["Moran_I_persistence"] = float(mi.I); KEY["Moran_p"] = float(mi.p_sim)
KEY["LISA_HH_n"] = int((LISA == "High-High").sum()); KEY["LISA_HH_districts"] = [NAME[c] for c in LISA[LISA == "High-High"].index]
print(f"Moran's I = {mi.I:.3f} (p={mi.p_sim:.3f}); High-High: {KEY['LISA_HH_districts']}")

# %% [markdown]
# ## §12 Validation and uncertainty
# ### §12.1 Four rainfall datasets: CHIRPS, CPC, ERA5-Land, IMERG

# %%
val4 = {}
for ds in ["CHIRPS", "CPC", "ERA5L", "IMERG"]:
    s3 = I("SPEI3") if ds == "CHIRPS" else I(f"SPEI3_{ds}")
    fl, dr = states(s3, I("SSI3"), rx5=RAIN[ds].rolling(5).sum().resample("MS").max(),
                    p95=RAIN[ds].rolling(5).sum().resample("MS").max().loc[slice("2001", "2025") if ds == "IMERG" else slice("1985", "2014")].quantile(0.95))
    per = slice("2001", "2025") if ds == "IMERG" else slice("1981", "2025")
    f_, _, _ = fdy_table(fl.loc[per], dr.loc[per])
    val4[ds] = dict(FDY_total=int(f_.values.sum()), FDY_per_year=float(f_.values.sum() / f_.shape[0]),
                    r_SPI3_with_CHIRPS=float(np.nanmean([np.corrcoef(*pd.concat([I("SPI3")[c], (I("SPI3") if ds == "CHIRPS" else I(f"SPI3_{ds}"))[c]], axis=1).loc[per].dropna().values.T)[0, 1] for c in PC])))
M1_ds = {"CHIRPS": M1}
for ds in ["CPC", "ERA5L", "IMERG"]:
    M1_ds[ds] = cached(f"M1_concentration_{ds}", lambda ds=ds: m1_indices(RAIN[ds].loc["2001":] if ds == "IMERG" else RAIN[ds]))
sign = pd.DataFrame({ds: [np.sign(mk_tfpw(M1_ds[ds].pivot(index="year", columns="pcode", values="D50")[c])[0]) for c in PC] for ds in M1_ds}, index=PC)
agree = (sign[["CPC", "ERA5L", "IMERG"]].values == sign[["CHIRPS"]].values).sum(1)
VAL4 = pd.DataFrame(val4).T
VAL4.to_csv(TAB / "Table_V_four_datasets.csv")
KEY["V_D50_trend_sign_agree_ge2_of3"] = float((agree >= 2).mean())
print(VAL4.round(3)); print("D50 trend sign: share of districts where >=2 of 3 other datasets agree with CHIRPS:", round((agree >= 2).mean(), 2))

# %% [markdown]
# ### §12.2 Flood state vs mapped flood extent (critical success index)
# For each mapped event (Aug–Sep), the rain-based flood state (SPEI-3 ≥ 1 and Rx5day > P95, with no mapped input) is compared with mapped flooding of ≥ 1 % of the district area.

# %%
fl_rain, _ = states(I("SPEI3"), I("SSI3"), mapped=pd.DataFrame(False, index=MAPPED.index, columns=PC))
csi = []
for y in (2010, 2022, 2025):
    mod = fl_rain.loc[f"{y}-07-01":f"{y}-09-01"].any()
    obs = FM[f"flood_{y}_frac"] >= 0.01
    h, m_, f_ = int((mod & obs).sum()), int((~mod & obs).sum()), int((mod & ~obs).sum())
    csi.append(dict(event=y, hits=h, misses=m_, false_alarms=f_, CSI=h / (h + m_ + f_) if h + m_ + f_ else np.nan,
                    POD=h / (h + m_) if h + m_ else np.nan))
CSI = pd.DataFrame(csi).set_index("event")
CSI.to_csv(TAB / "Table_V_CSI_flood_maps.csv")
print(CSI)
for y in CSI.index:
    KEY[f"V_CSI_{y}"] = float(CSI.loc[y, "CSI"]); KEY[f"V_POD_flood_{y}"] = float(CSI.loc[y, "POD"])

# %% [markdown]
# ### §12.3 Drought state vs PMD-NDMC declarations (2021–2025): POD and FAR
# Bulletin text is extracted with pypdf. A district counts as **declared** in a bulletin month when its name appears in a sentence about drought, or when a regional term covering it does (e.g. "Thar" → Tharparkar and Umerkot; "Cholistan" → Bahawalpur, Bahawalnagar and Rahim Yar Khan). Negated sentences ("no drought", "drought ... eased") are excluded.

# %%
import pypdf, logging
logging.getLogger("pypdf").setLevel(logging.ERROR)
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}
REGIONS = {"thar": ["Tharparkar", "Umerkot"], "cholistan": ["Bahawalpur", "Bahawalnagar", "Rahim Yar Khan"],
           "potohar": ["Rawalpindi", "Attock", "Chakwal", "Jhelum"], "kachhi": ["Kachhi", "Jhal Magsi"],
           "makran": ["Gwadar", "Kech", "Panjgur"]}
def parse_ndmc():
    idx = pd.read_csv(P6 / "data_raw/pmd_bulletins/wayback/wayback_index.csv")
    rows = []
    names = {NAME[c].lower(): c for c in PC}
    for f in idx.file.unique():
        fp = P6 / "data_raw/pmd_bulletins/wayback" / f
        try:
            t = " ".join((p.extract_text() or "") for p in pypdf.PdfReader(str(fp)).pages)
        except Exception:
            continue
        t = re.sub(r"\s+", " ", t)
        head = t[:600].lower()
        mm = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)[,\s]+(20\d\d)", head)
        if not mm:
            continue
        month = pd.Timestamp(int(mm.group(2)), MONTHS[mm.group(1)], 1)
        declared = set()
        for s in re.split(r"(?<=[.!?])\s", t.lower()):
            if "drought" not in s or re.search(r"no drought|drought.{0,40}(eased|ended|subsided|improved|not)", s):
                continue
            for n, c in names.items():
                if re.search(r"\b" + re.escape(n) + r"\b", s):
                    declared.add(c)
            for k, v in REGIONS.items():
                if k in s:
                    declared.update(NAME2PC[x] for x in v if x in NAME2PC)
        rows.append(dict(month=month, file=f, n_declared=len(declared), districts=";".join(sorted(declared))))
    return pd.DataFrame(rows)

NDMC = cached("ndmc_bulletins_parsed", parse_ndmc)
NDMC["month"] = pd.to_datetime(NDMC.month)
dec = pd.DataFrame(False, index=pd.date_range("2021-01-01", "2025-12-01", freq="MS"), columns=PC)
for r in NDMC.itertuples():
    if r.month in dec.index and isinstance(r.districts, str) and r.districts:
        dec.loc[r.month, r.districts.split(";")] = True
covered = NDMC.month.drop_duplicates()
covered = covered[covered.isin(dec.index)]
mod = DRY.reindex(dec.index).loc[covered]
obs = dec.loc[covered]
hits = int((mod & obs).values.sum()); miss = int((~mod & obs).values.sum()); fa = int((mod & ~obs).values.sum())
KEY["V_NDMC_bulletin_months"] = int(len(covered)); KEY["V_NDMC_declared_district_months"] = int(obs.values.sum())
KEY["V_NDMC_POD"] = hits / (hits + miss) if hits + miss else np.nan
KEY["V_NDMC_FAR"] = fa / (hits + fa) if hits + fa else np.nan
print(f"NDMC: {len(covered)} bulletin months, {obs.values.sum()} declared district-months; POD={KEY['V_NDMC_POD']:.2f}, FAR={KEY['V_NDMC_FAR']:.2f}")

# %% [markdown]
# ### §12.4 Sensitivity, leave-one-event-out, placebo floods and bootstrap confidence intervals

# %%
sens = []
for lab, (s3, ss3, thr) in {"baseline (|1|, PM)": (I("SPEI3"), I("SSI3"), 1.0), "threshold 1.5": (I("SPEI3"), I("SSI3"), 1.5),
                           "threshold 0.8": (I("SPEI3"), I("SSI3"), 0.8), "Hargreaves PET": (I("SPEI3_HG"), I("SSI3"), 1.0)}.items():
    fl, dr = states(s3, ss3, thr=thr)
    f_, nf_, _ = fdy_table(fl.loc["1981":"2025"], dr.loc["1981":"2025"])
    ratio = f_.values.sum() / max((nf_ >= 1).values.sum(), 1)
    tr = smf.glm("n ~ year", data=pd.DataFrame({"n": f_.sum(1).values, "year": f_.index}), family=sm_.families.Poisson()).fit()
    sens.append(dict(variant=lab, FDY=int(f_.values.sum()), share_flood_years_with_drought=ratio,
                     trend_pct_decade=(np.exp(tr.params["year"] * 10) - 1) * 100, p=tr.pvalues["year"]))
fw_, nfw_, _ = fdy_table(FLOOD.loc["1981-04":"2025-03"], DRY.loc["1981-04":"2025-03"], "water")
sens.append(dict(variant="water year (Apr-Mar)", FDY=int(fw_.values.sum()), share_flood_years_with_drought=fw_.values.sum() / max((nfw_ >= 1).values.sum(), 1)))
t5 = termination(EV, thr_end=-0.5)
SENS = pd.DataFrame(sens).set_index("variant")
SENS.to_csv(TAB / "Table_V_sensitivity.csv")
print(SENS.round(3))
KEY["V_sens_FDY_share_range"] = [float(SENS.share_flood_years_with_drought.min()), float(SENS.share_flood_years_with_drought.max())]
KEY["V_Pterm_SPI3_6m_end_-0.5"] = float(t5[(t5.level == "SPI-3") & (t5.horizon == 6)].P_term.iloc[0])
KEY["V_Pterm_SSI3_6m_end_-0.5"] = float(t5[(t5.level == "SSI-3") & (t5.horizon == 6)].P_term.iloc[0])

# leave-one-event-out: drop 2010 / 2022 monsoon events
loo = {}
for y in (2010, 2022):
    t_ = termination(EV[EV.year != y])
    sub = RFD[RFD.year != y]
    rf_ = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED).fit(sub[FEATS], sub.persist12)
    sv_ = shap.TreeExplainer(rf_).shap_values(sub[FEATS].values[:3000], check_additivity=False)
    imp_ = pd.Series({g: np.abs(sv_[:, [FEATS.index(f) for f in fs]].sum(1)).mean() for g, fs in GROUPS.items()})
    loo[y] = dict(Pterm_SPI3_6m=float(t_[(t_.level == "SPI-3") & (t_.horizon == 6)].P_term.iloc[0]),
                  Pterm_SSI3_6m=float(t_[(t_.level == "SSI-3") & (t_.horizon == 6)].P_term.iloc[0]),
                  top_mechanism=imp_[mech_cols].idxmax(),
                  rank_spearman_vs_full=float(stats.spearmanr(imp_[mech_cols], GLOBAL_IMP[mech_cols]).correlation))
LOO = pd.DataFrame(loo).T
LOO.to_csv(TAB / "Table_V_leave_one_event_out.csv")
print(LOO)
KEY["V_LOO"] = {int(k): v for k, v in loo.items()}

# placebo floods: persistence after random Jun-Sep months vs after real events
real = RFD.persist12.mean()
# placebo: same districts and same calendar month as the real events, but a random year (1981-2024)
mi_real = ((RFD.t0.dt.year.values - 1981) * 12 + RFD.t0.dt.month.values - 1).astype(int)
ci_real = RFD.pcode.map({p: i for i, p in enumerate(PC)}).values.astype(int)
plac = []
for b in range(500):
    yrs = RNG.integers(0, 44, len(RFD))
    mi_p = yrs * 12 + (mi_real % 12)
    plac.append(np.nanmean(F12A[mi_p, ci_real]))
plac = np.array(plac)
KEY["V_placebo_persist_mean"] = float(plac.mean()); KEY["V_real_persist_mean"] = float(real)
KEY["V_placebo_p_real_lower"] = float((plac <= real).mean())
print(f"persistence after real floods {real:.2f} vs placebo months {plac.mean():.2f} (share of placebo <= real: {KEY['V_placebo_p_real_lower']:.3f})")

# bootstrap CIs on termination probabilities (6 months)
boot_t = {lv: [] for lv in ["SPI-3", "SSI-3", "SDI-3", "TWS-DI"]}
evd = EV.reset_index(drop=True)
for b in range(200):
    t_ = termination(evd.sample(len(evd), replace=True, random_state=SEED + b))
    for lv in boot_t:
        boot_t[lv].append(float(t_[(t_.level == lv) & (t_.horizon == 6)].P_term.iloc[0]))
TERM_CI = pd.DataFrame({lv: dict(P_term_6m=float(TERM[(TERM.level == lv) & (TERM.horizon == 6)].P_term.iloc[0]),
                                 lo=np.nanpercentile(v, 2.5), hi=np.nanpercentile(v, 97.5)) for lv, v in boot_t.items()}).T
TERM_CI.to_csv(TAB / "Table_M3_termination_bootstrapCI.csv")
print(TERM_CI.round(3))
for lv in TERM_CI.index:
    KEY[f"M3_Pterm6_{lv}_CI"] = [float(TERM_CI.loc[lv, "lo"]), float(TERM_CI.loc[lv, "hi"])]

# %% [markdown]
# ### §12.5 Independent products (Table II)
# - TerraClimate PET vs ERA5-Land PM ET0.
# - SPEIbase v2.11 SPEI-3 vs the locally computed SPEI-3.
# - ESA CCI soil moisture vs ERA5-Land soil moisture.

# %%
def tc_pet():
    fs = sorted((RAW / "terraclimate").glob("terraclimate_pet_pr_PAK_*.tif"))
    out = []
    W = None
    for f in fs:
        y = int(f.stem[-4:])
        with rasterio.open(f) as r:
            a = r.read().astype("float64"); tr = r.transform
        a[a < -1e3] = np.nan
        a = a.reshape(-1, 2, a.shape[1], a.shape[2])            # (12, [pet, pr], ny, nx)
        if W is None:
            lat = tr.f + tr.e * (np.arange(a.shape[2]) + 0.5); lon = tr.c + tr.a * (np.arange(a.shape[3]) + 0.5)
            W = grid_weights(lat[::-1], lon, "terraclimate")
        pet = a[:, 0, ::-1, :] * 0.1                              # scale 0.1 mm
        out.append(pd.DataFrame(agg(W, pet), index=pd.date_range(f"{y}-01-01", periods=a.shape[0], freq="MS"), columns=PC))
    return pd.concat(out)
TCPET = cached("terraclimate_pet_district_monthly", tc_pet)
common = TCPET.index.intersection(ET0m.index)
r_tc = pd.Series({c: np.corrcoef(TCPET.loc[common, c], ET0m.loc[common, c])[0, 1] for c in PC})
KEY["V_TerraClimate_PET_r_median"] = float(r_tc.median())
KEY["V_TerraClimate_PET_ratio_median"] = float((TCPET.loc[common].resample("YE").sum().mean() / ET0m.loc[common].resample("YE").sum().mean()).median())

def speibase_d():
    meta = json.load(open(RAW / "speibase" / "speibase_dates.json"))
    t = pd.to_datetime(meta["time_start_ms"], unit="ms").to_period("M").to_timestamp()
    lat = 38.0 - 0.25 - 0.5 * np.arange(30)[::-1]; lon = 60.0 + 0.25 + 0.5 * np.arange(38)
    W = grid_weights(lat, lon, "grace_0p5")
    with rasterio.open(RAW / "speibase" / "speibase_v211_SPEI_03_month_PAK.tif") as r:
        a = r.read().astype("float64")[:, ::-1, :]
    a[~np.isfinite(a) | (np.abs(a) > 10)] = np.nan
    return pd.DataFrame(agg(W, a), index=t, columns=PC)
SPEIB = cached("speibase_spei03_district", speibase_d)
cm = SPEIB.index.intersection(I("SPEI3").index)
r_sb = pd.Series({c: pd.concat([SPEIB.loc[cm, c], I("SPEI3").loc[cm, c]], axis=1).dropna().corr().iloc[0, 1] for c in PC})
KEY["V_SPEIbase_r_median"] = float(r_sb.median())

def cci_d():
    lat = np.arange(23.125, 38.0, 0.25); lon = np.arange(60.125, 79.0, 0.25)
    W = grid_weights(lat, lon, "cci_0p25")
    out = []
    for z in sorted(CCI.glob("*.zip")):
        with zipfile.ZipFile(z) as zz:
            for n in sorted(x for x in zz.namelist() if x.endswith(".nc")):
                ds = xr.open_dataset(io.BytesIO(zz.read(n)), engine="h5netcdf")
                sm = ds["sm"].sortby("lat").sel(lat=slice(23.0, 38.0), lon=slice(60.0, 79.0))
                arr = sm.values.astype("float64")
                if arr.ndim == 2:
                    arr = arr[None]
                out.append(pd.DataFrame(agg(W, arr), index=pd.DatetimeIndex(sm.time.values).to_period("M").to_timestamp(), columns=PC))
    return pd.concat(out).groupby(level=0).mean()
CCISM = cached("esacci_sm_district_monthly", cci_d)
SMm_s = SMm.copy()
cm2 = CCISM.index.intersection(SMm_s.index)
anom = lambda d: d - d.groupby(d.index.month).transform("mean")
r_cci = pd.Series({c: pd.concat([anom(CCISM.loc[cm2])[c], anom(SMm_s.loc[cm2])[c]], axis=1).dropna().corr().iloc[0, 1] for c in PC})
KEY["V_CCI_SM_anom_r_median"] = float(r_cci.median())
print(f"TerraClimate PET r={r_tc.median():.2f}; SPEIbase SPEI-3 r={r_sb.median():.2f}; CCI SM anomaly r={r_cci.median():.2f}")
pd.DataFrame({"r_TerraClimate_PET": r_tc, "r_SPEIbase_SPEI3": r_sb, "r_CCI_SM_anom": r_cci}).to_csv(TAB / "Table_V_independent_products.csv")

# %% [markdown]
# ### §12.6 Further Table II products: GHCN-Daily stations, CRU TS 4.10, NASA FLDAS, and JPL vs CSR GRACE
# - **GHCN-Daily** precipitation at every Pakistan station with ≥ 10 complete years is the point-scale substitute for restricted PMD records. Each station is compared with the CHIRPS series of the district that contains it: monthly correlation, and the probability of detecting station heavy-rain months (top 5 %) in the district series.
# - **CRU TS 4.10** PET (Penman–Monteith variant) is a second independent reference evapotranspiration product; SPEI-3 is recomputed with CRU P − PET for comparison.
# - **NASA FLDAS Noah** 0–100 cm soil moisture is an independent land-surface-model check on ERA5-Land. It substitutes for GLEAM, whose SFTP server requires a registered account. The checks are the anomaly correlation and the share of the 2022 flood surplus retained after six months.
# - **JPL vs CSR GRACE** mascons: agreement of district TWS anomalies over the common period. CSR RL06.3 is the primary storage product because it extends to 2026.

# %%
# --- GHCN-Daily stations vs district CHIRPS
GH = pd.read_parquet(RAW / "ghcnd_prcp" / "ghcnd_prcp_PK_1981_2025.parquet")
GST = pd.read_csv(RAW / "ghcnd_prcp" / "stations_PK.csv")
gpts = gpd.GeoDataFrame(GST, geometry=gpd.points_from_xy(GST.lon, GST.lat), crs="EPSG:4326")
gpts = gpd.sjoin(gpts, adm2[["adm2_pcode", "geometry"]], how="inner", predicate="within")
rows = []
for r_ in gpts.itertuples():
    d = GH[GH.station == r_.station].set_index("date").prcp_mm
    if d.empty:
        continue
    cnt = d.resample("MS").count(); ms = d.resample("MS").sum()[cnt >= 25]          # complete months only
    if ms.index.year.nunique() < 10:
        continue
    cp = Pm[r_.adm2_pcode].reindex(ms.index)
    ok = cp.notna()
    ms, cp = ms[ok], cp[ok]
    hi_st = ms >= ms.quantile(0.95); hi_cp = cp >= Pm[r_.adm2_pcode].quantile(0.90)
    rows.append(dict(station=r_.station, name=r_.name, pcode=r_.adm2_pcode, province=PROV[r_.adm2_pcode], n_months=len(ms),
                     r_monthly=float(np.corrcoef(ms, cp)[0, 1]),
                     r_anom=float(pd.concat([anom(ms.to_frame("a")).a, anom(cp.to_frame("a")).a], axis=1).corr().iloc[0, 1]),
                     POD_heavy=float((hi_st & hi_cp).sum() / max(hi_st.sum(), 1)), bias_pct=float(100 * (cp.sum() / ms.sum() - 1))))
GHV = pd.DataFrame(rows)
GHV.round(3).to_csv(TAB / "Table_V_GHCND_stations.csv", index=False)
KEY["V_GHCND_n_stations"] = int(len(GHV)); KEY["V_GHCND_n_districts"] = int(GHV.pcode.nunique())
KEY["V_GHCND_r_monthly_median"] = float(GHV.r_monthly.median()); KEY["V_GHCND_POD_heavy_median"] = float(GHV.POD_heavy.median())
KEY["V_GHCND_bias_pct_median"] = float(GHV.bias_pct.median())
print(f"GHCN-D: {len(GHV)} stations in {GHV.pcode.nunique()} districts; monthly r median {GHV.r_monthly.median():.2f}; "
      f"heavy-month POD {GHV.POD_heavy.median():.2f}; CHIRPS bias {GHV.bias_pct.median():+.0f}%")

# --- CRU TS 4.10 PET and SPEI-3
def cru_d(v):
    ds = xr.open_dataset(RAW / "cru_ts410" / f"cru_ts4.10.1981.2025.{v}_PAK.nc")
    a = ds[v].sortby("lat").values.astype("float64")
    W = grid_weights(ds.lat.sortby("lat").values, ds.lon.values, "cru_0p5")
    t = pd.DatetimeIndex(ds.time.values).to_period("M").to_timestamp()
    return pd.DataFrame(agg(W, a), index=t, columns=PC)
CRUPET = cached("cru_pet_district_monthly", lambda: cru_d("pet"))           # mm/day
CRUPRE = cached("cru_pre_district_monthly", lambda: cru_d("pre"))           # mm/month
CRUPETm = CRUPET.mul(CRUPET.index.days_in_month, axis=0)
cmc = CRUPETm.index.intersection(ET0m.index)
r_cru = pd.Series({c: pd.concat([CRUPETm.loc[cmc, c], ET0m.loc[cmc, c]], axis=1).dropna().corr().iloc[0, 1] for c in PC})
KEY["V_CRU_PET_r_median"] = float(r_cru.median())
KEY["V_CRU_PET_ratio_median"] = float((CRUPETm.loc[cmc].resample("YE").sum().mean() / ET0m.loc[cmc].resample("YE").sum().mean()).median())
SPEI3_CRU = spei((CRUPRE - CRUPETm).loc["1981":"2025"], 3)                  # same log-logistic fit and 1985-2014 baseline
cs_ = SPEI3_CRU.index.intersection(I("SPEI3").index)
r_spei_cru = pd.Series({c: pd.concat([SPEI3_CRU.loc[cs_, c], I("SPEI3").loc[cs_, c]], axis=1).dropna().corr().iloc[0, 1] for c in PC})
KEY["V_CRU_SPEI3_r_median"] = float(r_spei_cru.median())
_drc = (SPEI3_CRU.loc[cs_] <= -1); _dr = (I("SPEI3").loc[cs_] <= -1)
KEY["V_CRU_SPEI3_drought_month_agreement"] = float(((_drc & _dr).values.sum()) / max((_drc | _dr).values.sum(), 1))
print(f"CRU TS PET r={r_cru.median():.2f}, CRU/ERA5-Land PM ratio {KEY['V_CRU_PET_ratio_median']:.2f}; CRU SPEI-3 r={r_spei_cru.median():.2f}")

# --- NASA FLDAS soil moisture vs ERA5-Land
def fldas_d():
    out = []
    lat = np.round(37.95 - 0.1 * np.arange(150), 2)[::-1]; lon = np.round(60.05 + 0.1 * np.arange(190), 2)
    W = grid_weights(lat, lon, "fldas_0p1")
    for f in sorted((RAW / "fldas").glob("fldas_*.tif")):
        y = int(f.stem[-4:])
        with rasterio.open(f) as r:
            a = r.read().astype("float64")[:, ::-1, :]
        a[~np.isfinite(a) | (a < -1e3)] = np.nan
        a = a.reshape(-1, 2, a.shape[1], a.shape[2])
        out.append(pd.DataFrame(agg(W, a[:, 0]), index=pd.date_range(f"{y}-01-01", periods=a.shape[0], freq="MS"), columns=PC))
    return pd.concat(out)
FLSM = cached("fldas_sm100_district_monthly", fldas_d)
cmf = FLSM.index.intersection(SMm.index)
r_fl = pd.Series({c: pd.concat([anom(FLSM.loc[cmf])[c], anom(SMm.loc[cmf])[c]], axis=1).dropna().corr().iloc[0, 1] for c in PC})
KEY["V_FLDAS_SM_anom_r_median"] = float(r_fl.median())
def retained(sm, pcs=PC):
    a = anom(sm.loc["1985":"2025"]); n = wmean(a, pcs)
    pk = n.loc["2022-08":"2022-10"].max()
    return float(n.loc["2023-03-01"] / pk) if pk > 0 else np.nan
KEY["V_SM_2022_surplus_retained_6m_ERA5L"] = retained(SMm); KEY["V_SM_2022_surplus_retained_6m_FLDAS"] = retained(FLSM)
print(f"FLDAS SM anomaly r={r_fl.median():.2f}; 2022 surplus left after ~6 months: ERA5-Land {KEY['V_SM_2022_surplus_retained_6m_ERA5L']:.2f}, "
      f"FLDAS {KEY['V_SM_2022_surplus_retained_6m_FLDAS']:.2f}")

# --- JPL vs CSR GRACE
if TWS_JPL is not None:
    cmg = TWS_JPL.index.intersection(TWS.index)[~TWS_GAP.reindex(TWS_JPL.index.intersection(TWS.index)).fillna(True).values]
    r_gr = pd.Series({c: pd.concat([anom(TWS_JPL.loc[cmg])[c], anom(TWS.loc[cmg])[c]], axis=1).dropna().corr().iloc[0, 1] for c in PC})
    KEY["V_GRACE_JPL_CSR_r_median"] = float(r_gr.median())
    KEY["V_GRACE_JPL_national_trend_mm_yr"] = float(stats.theilslopes(wmean(TWS_JPL.loc[cmg]).values, np.arange(len(cmg)) / 12)[0])
    KEY["V_GRACE_CSR_national_trend_same_period_mm_yr"] = float(stats.theilslopes(wmean(TWS.loc[cmg]).values, np.arange(len(cmg)) / 12)[0])
    print(f"GRACE JPL vs CSR district anomaly r={r_gr.median():.2f}; national trend JPL {KEY['V_GRACE_JPL_national_trend_mm_yr']:.1f} vs CSR "
          f"{KEY['V_GRACE_CSR_national_trend_same_period_mm_yr']:.1f} mm/yr")
else:
    r_gr = pd.Series(np.nan, index=PC)
pd.DataFrame({"r_TerraClimate_PET": r_tc, "r_CRU_PET": r_cru, "r_CRU_SPEI3": r_spei_cru, "r_SPEIbase_SPEI3": r_sb,
              "r_CCI_SM_anom": r_cci, "r_FLDAS_SM_anom": r_fl, "r_GRACE_JPL_CSR": r_gr}).to_csv(TAB / "Table_V_independent_products.csv")
