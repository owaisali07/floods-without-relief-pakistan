# %% [markdown]
# ## §5 Case: 2018–21 drought → 2022 flood → 2024–25 drought → 2025 flood
# This section builds national and provincial area-weighted trajectories and computes a **mechanism budget** for the 2024–25 drought (Sep 2024 – Mar 2025). The SPEI-6 deficit is split into two parts:
# - the **rain-deficit** part, from SPEI computed with climatological ET0;
# - the **evaporative-demand** part, SPEI − SPEI_Pclim.
#
# Soil moisture (SSI-6) and storage at onset (TWS-DI, Sep 2024) are reported alongside.

# %%
PROVS = ["Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "Gilgit Baltistan", "Azad Kashmir", "Islamabad"]   # all 7 provinces/territories
def wmean(df, pcs=None):
    pcs = pcs or PC
    w = AREA.reindex(pcs); w = w / w.sum()
    return (df[pcs] * w).sum(1, min_count=1) / (df[pcs].notna() * w).sum(1)

prov_pc = {p: [c for c in PC if PROV[c] == p] for p in PROVS}
CASE = pd.DataFrame({
    "SPI3": wmean(I("SPI3")), "SPEI3": wmean(I("SPEI3")), "SSI3": wmean(I("SSI3")),
    "SPEI12": wmean(I("SPEI12")), "SSI12": wmean(I("SSI12")), "TWSDI": wmean(TWSDI.reindex(I("SPEI3").index)),
    "SDI3_Kotri": SDI3["Kotri"].reindex(I("SPEI3").index), "SDI3_Guddu": SDI3["Guddu"].reindex(I("SPEI3").index),
}).loc["2017":"2025"]
CASE.to_csv(TAB / "case_2017_2025_national.csv")

pa = Pm.loc["2024-09":"2025-03"].sum() / Pm.groupby(Pm.index.month).mean().loc[[9, 10, 11, 12, 1, 2, 3]].sum() - 1
budget = []
for lab, pcs in [("Pakistan", PC)] + list(prov_pc.items()):
    s6 = wmean(I("SPEI6"), pcs)["2025-03-01"]; s6p = wmean(I("SPEI6_PCLIM"), pcs)["2025-03-01"]
    budget.append(dict(region=lab, P_anom_pct=100 * float((pa[pcs] * AREA[pcs]).sum() / AREA[pcs].sum()),
                       SPEI6_Mar2025=s6, rain_part=s6p, PET_part=s6 - s6p,
                       PET_share=(s6 - s6p) / s6 if s6 < 0 else np.nan,
                       SSI6_Mar2025=wmean(I("SSI6"), pcs)["2025-03-01"],
                       TWSDI_Mar2025=wmean(TWSDI, pcs).get(pd.Timestamp("2025-03-01"), np.nan)))
BUDGET = pd.DataFrame(budget).set_index("region")
BUDGET.round(2).to_csv(TAB / "Table_mechanism_budget_2024_25.csv")
print(BUDGET.round(2))
KEY["P_anom_SepMar2025_Pakistan_pct"] = float(BUDGET.loc["Pakistan", "P_anom_pct"])
KEY["P_anom_SepMar2025_Sindh_pct"] = float(BUDGET.loc["Sindh", "P_anom_pct"])

# how fast was the 2022 surplus gone?  months after Sep 2022 until the national index first drops below 0
def first_below(s, start="2022-10-01", thr=0.0):
    s = s.loc[start:].dropna(); b = s[s < thr]
    return (b.index[0].to_period("M") - pd.Period("2022-09", "M")).n if len(b) else np.nan
for k in ["SPI3", "SPEI3", "SSI3", "SPEI12", "SSI12", "TWSDI"]:
    KEY[f"months_2022_surplus_gone_{k}"] = first_below(CASE[k])
print({k: v for k, v in KEY.items() if k.startswith("months_2022")})

# %% [markdown]
# ## §6 Part B · M1 — rainfall concentration
# Indices are computed per district and year from CHIRPS daily rain:
# - **D50**: the number of wettest days that deliver 50 % of annual rain (Pendergrass & Knutti 2018).
# - **PCI** on monthly totals (eq. 3).
# - **R95pTOT/PRCPTOT**: the share of annual rain falling on days above the baseline wet-day 95th percentile.
# - **CDD**: maximum consecutive dry days.
# - **SDII**: mean wet-day intensity.
# - **DSL**: mean dry-spell length.
# - **HY-INT** = (SDII/SDII_ref) · (DSL/DSL_ref), with references from the 1985–2014 baseline (Giorgi et al. 2011).
#
# Wet day: ≥ 1 mm.

# %%
def run_lengths(dry):
    """lengths of consecutive True runs in a 1-D bool array"""
    d = np.concatenate([[0], dry.astype(int), [0]])
    s = np.flatnonzero(np.diff(d) == 1); e = np.flatnonzero(np.diff(d) == -1)
    return e - s

def m1_indices(Pd):
    rows = []
    wet_all = Pd.where(Pd >= 1)
    p95 = wet_all.loc[str(BASE[0]):str(BASE[1])].quantile(0.95)
    for y, g in Pd.groupby(Pd.index.year):
        mon = g.resample("MS").sum()
        for c in Pd.columns:
            x = g[c].values
            tot = np.nansum(x)
            wet = x >= 1
            prcptot = x[wet].sum()
            srt = np.sort(x)[::-1]; cs = np.cumsum(srt)
            d50 = int(np.searchsorted(cs, 0.5 * tot) + 1) if tot > 0 else np.nan
            pm = mon[c].values
            pci = 100 * np.sum(pm ** 2) / np.sum(pm) ** 2 if pm.sum() > 0 else np.nan
            dl = run_lengths(~wet)
            rows.append((c, y, tot, prcptot, wet.sum(), d50, pci,
                         x[wet & (x > p95[c])].sum() / prcptot if prcptot > 0 else np.nan,
                         dl.max() if len(dl) else 0, prcptot / wet.sum() if wet.sum() else np.nan,
                         dl.mean() if len(dl) else np.nan))
    df = pd.DataFrame(rows, columns=["pcode", "year", "ptot", "prcptot", "wetdays", "D50", "PCI", "R95share", "CDD", "SDII", "DSL"])
    ref = df[(df.year >= BASE[0]) & (df.year <= BASE[1])].groupby("pcode")[["SDII", "DSL"]].mean()
    df = df.join(ref, on="pcode", rsuffix="_ref")
    df["HYINT"] = (df.SDII / df.SDII_ref) * (df.DSL / df.DSL_ref)
    return df.drop(columns=["SDII_ref", "DSL_ref"])

M1 = cached("M1_concentration_CHIRPS", lambda: m1_indices(P))
M1T = pd.DataFrame(index=PC)
for v in ["D50", "PCI", "R95share", "CDD", "SDII", "DSL", "HYINT", "wetdays", "ptot"]:
    piv = M1.pivot(index="year", columns="pcode", values=v)
    res = [mk_tfpw(piv[c]) for c in PC]
    M1T[f"{v}_slope"] = [r[0] for r in res]; M1T[f"{v}_p"] = [r[1] for r in res]
    M1T[f"{v}_sig"] = fdr(M1T[f"{v}_p"].values)
    M1T[f"{v}_mean"] = piv.mean()
M1T.to_csv(TAB / "Table_M1_trends.csv")
for v in ["D50", "PCI", "R95share", "CDD", "HYINT"]:
    up = int((M1T[f"{v}_sig"] & (M1T[f"{v}_slope"] > 0)).sum()); dn = int((M1T[f"{v}_sig"] & (M1T[f"{v}_slope"] < 0)).sum())
    KEY[f"M1_{v}_sig_up"], KEY[f"M1_{v}_sig_down"] = up, dn
    KEY[f"M1_{v}_median_slope_per_decade"] = float(M1T[f"{v}_slope"].median() * 10)
    print(f"{v:8s} median Sen slope/decade {M1T[f'{v}_slope'].median()*10:+.3f}; FDR-sig up {up}, down {dn}")
KEY["M1_D50_national_median"] = float(M1T.D50_mean.median())

# Logistic (GEE, exchangeable within district) model of FDY occurrence on concentration metrics
panel = M1.merge(FDY.stack().rename("FDY").reset_index().rename(columns={"level_0": "year", "level_1": "pcode"}),
                 on=["year", "pcode"])
for v in ["D50", "PCI", "R95share", "CDD", "HYINT", "ptot"]:
    panel[f"z_{v}"] = panel.groupby("pcode")[v].transform(lambda s: (s - s.mean()) / s.std())
panel = panel.dropna(subset=[c for c in panel if c.startswith("z_")])
gee_m1 = smf.gee("FDY ~ z_D50 + z_PCI + z_R95share + z_CDD + z_HYINT + z_ptot", groups="pcode", data=panel,
                 family=sm_.families.Binomial(), cov_struct=sm_.cov_struct.Exchangeable()).fit()
M1_LOGIT = pd.DataFrame({"OR": np.exp(gee_m1.params), "lo": np.exp(gee_m1.conf_int()[0]),
                         "hi": np.exp(gee_m1.conf_int()[1]), "p": gee_m1.pvalues}).drop("Intercept")
M1_LOGIT.to_csv(TAB / "Table_M1_FDY_logit.csv")
print(M1_LOGIT.round(3))
for v in M1_LOGIT.index:
    KEY[f"M1_logit_OR_{v}"] = float(M1_LOGIT.loc[v, "OR"]); KEY[f"M1_logit_p_{v}"] = float(M1_LOGIT.loc[v, "p"])

# %% [markdown]
# ## §7 Part B · M2 — spatial and source mismatch
# 1. **Same-month co-occurrence.** In each month, count the districts in the flood state and in the drought state (SPEI-3/SSI-3 ≤ −1), and record the months in which both coexist.
# 2. **Flood without local rain.** A station day counts when barrage discharge is ≥ its baseline Q95 while the area-mean SPI-3 of the districts it serves is ≤ 0.
# 3. **Upstream vs local composite.** On high-flow days, compare SPI-3 in the upstream catchment (Gilgit-Baltistan, AJK and Khyber Pakhtunkhwa) with SPI-3 in the served districts.

# %%
nfl = FLOOD.loc["1981":"2025"].sum(1); ndr = DRY.loc["1981":"2025"].sum(1)
both_m = (nfl >= 5) & (ndr >= 5)
KEY["M2_months_both_ge5"] = int(both_m.sum()); KEY["M2_flood_months_total"] = int((nfl >= 5).sum())
KEY["M2_share_floodmonths_with_drought"] = float(both_m.sum() / max((nfl >= 5).sum(), 1))
cooc = pd.DataFrame({"n_flood": nfl, "n_drought": ndr})
for ev in ["2010-08", "2010-09", "2022-08", "2022-09", "2025-08", "2025-09"]:
    KEY[f"M2_{ev}_nflood"] = int(nfl[ev].iloc[0]); KEY[f"M2_{ev}_ndrought"] = int(ndr[ev].iloc[0])
print(f"months with >=5 flood districts: {(nfl>=5).sum()}, of which >=5 drought districts at the same time: {both_m.sum()} "
      f"({KEY['M2_share_floodmonths_with_drought']:.0%})")
print(cooc.loc[["2010-08-01", "2010-09-01", "2022-08-01", "2022-09-01", "2025-08-01", "2025-09-01"]])

UP_PROV = ["Gilgit Baltistan", "Azad Kashmir", "Khyber Pakhtunkhwa"]
up_pc = [c for c in PC if PROV[c] in UP_PROV]
spi3_d = I("SPI3").reindex(pd.date_range("1981-01-01", "2025-12-31", freq="D"), method="ffill")
FWLR = []
for st, pcs in SERVES_PC.items():
    q = Qd[st].dropna()
    q95 = q.loc[str(BASE[0]):str(BASE[1])].quantile(0.95)
    hi = q[q >= q95].index
    loc_spi = wmean(spi3_d.loc[hi], pcs)
    up_spi = wmean(spi3_d.loc[hi], up_pc)
    FWLR.append(dict(station=st, q95=q95, high_days=len(hi), fwlr_days=int((loc_spi <= 0).sum()),
                     fwlr_share=float((loc_spi <= 0).mean()), local_spi3_hi=float(loc_spi.mean()),
                     upstream_spi3_hi=float(up_spi.mean()),
                     fwlr_share_2022=float((loc_spi[loc_spi.index.year == 2022] <= 0).mean()) if (loc_spi.index.year == 2022).any() else np.nan,
                     fwlr_share_2025=float((loc_spi[loc_spi.index.year == 2025] <= 0).mean()) if (loc_spi.index.year == 2025).any() else np.nan))
FWLR = pd.DataFrame(FWLR).set_index("station")
FWLR.round(3).to_csv(TAB / "Table_M2_flood_without_local_rain.csv")
print(FWLR.round(2))
KEY["M2_fwlr_share_all_stations"] = float(FWLR.fwlr_days.sum() / FWLR.high_days.sum())
KEY["M2_fwlr_share_Guddu"] = float(FWLR.loc["Guddu", "fwlr_share"])
# district-level M2 indicator: share of high-flow days at its station without local rain (NaN outside barrage commands)
M2_DIST = pd.Series({pc: FWLR.loc[DIST_STATION[pc], "fwlr_share"] if pc in DIST_STATION else np.nan for pc in PC})
# co-occurrence indicator per district: share of national flood months (>=5 flood districts) in which the district was in drought
M2_COOC = DRY.loc["1981":"2025"][nfl >= 5].mean()
