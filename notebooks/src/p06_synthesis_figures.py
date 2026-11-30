# %% [markdown]
# ## §13 National synthesis: district atlas (Table S1) and provincial profiles
# Every metric is assembled for all 160 districts into the district master table (Table S1). The table is then summarised for Pakistan and for each of the seven provinces and territories: Punjab, Sindh, Khyber Pakhtunkhwa, Balochistan, Gilgit-Baltistan, Azad Jammu and Kashmir, and Islamabad Capital Territory. Area-weighted means are used for climate and mechanism metrics; sums are used for flooded area and exposure.

# %%
DM = pd.DataFrame(index=PC)                                    # district master table (Table S1)
DM["district"] = [NAME[c] for c in PC]; DM["province"] = [PROV[c] for c in PC]; DM["area_km2"] = AREA.reindex(PC)
DM["pop2020_worldpop"] = FM.pop2020
DM["mean_annual_P_mm"] = Pm.loc["1985":"2014"].resample("YE").sum().mean()
DM["mean_annual_ET0_mm"] = ET0m.loc["1985":"2014"].resample("YE").sum().mean()
DM["FDY_count_1981_2025"] = FDY.sum()
DM["flood_months"] = NFm.loc[1981:2025].sum(); DM["drought_months"] = NDm.loc[1981:2025].sum()
DM["drought_months_trend_per_decade"] = TR.drought_months_slope * 10
DM["D50_mean"] = M1T.D50_mean; DM["D50_trend_per_decade"] = M1T.D50_slope * 10
DM["PCI_mean"] = M1T.PCI_mean; DM["HYINT_trend_per_decade"] = M1T.HYINT_slope * 10; DM["CDD_mean"] = M1T.CDD_mean
DM["cooc_share_M2"] = M2_COOC; DM["fwlr_share_M2"] = M2_DIST
evd_ = EV.groupby("pcode")
DM["n_events"] = evd_.size(); DM["RR_median"] = evd_.RR.median(); DM["DRE_median"] = evd_.DRE.median()
DM["tau_median_days"] = EV[EV.tau < 365].groupby("pcode").tau.median(); DM["flash_share"] = evd_.flash.mean()
DM["PET_share"] = PET_SHARE; DM["ET0_trend_mm_decade"] = ET0_TR * 10; DM["Tmax_trend_C_decade"] = TMAX_TR * 10
DM["TWS_trend_mm_yr"] = M5D.trend_mm_yr; DM["R12_2022"] = M5D.R12_2022
DM["persist12_mean"] = dist_persist; DM["dominant_mechanism"] = DOM; DM["typology"] = DOM_TYPE; DM["LISA"] = LISA
for y in (2010, 2022, 2025):
    DM[f"flood_{y}_km2"] = FM[f"flood_{y}_frac"] * AREA
for y in (2022, 2025):
    DM[f"pop_flooded_{y}"] = FM[f"pop_flooded_{y}"]
DM.to_csv(TAB / "Table_S1_district_master.csv")
DM.to_excel(TAB / "Table_S1_district_master.xlsx")

num = DM.select_dtypes("number")
cov = num.notna().mean()
print("district coverage per metric (share of 160):"); print(cov.round(3).to_string())
KEY["TableS1_metrics_complete_all160"] = int((cov == 1).sum()); KEY["TableS1_n_metrics"] = int(len(cov))
SUM_COLS = [c for c in num.columns if c.startswith("flood_") or c.startswith("pop_") or c in ("area_km2", "n_events")]
def region_summary(pcs):
    w = AREA.reindex(pcs)
    out = {}
    for c in num.columns:
        v = num.loc[pcs, c]
        if c in SUM_COLS:
            out[c] = float(v.sum())
        else:
            m = v.notna()
            out[c] = float((v[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
    out["n_districts"] = len(pcs)
    t_ = DOM_TYPE.reindex(pcs).dropna()
    out["typology_mode"] = t_.mode().iloc[0] if len(t_) else ""
    return out
PROVTAB = pd.DataFrame({lab: region_summary(pcs) for lab, pcs in [("Pakistan", PC)] + list(prov_pc.items())}).T
PROVTAB.to_csv(TAB / "Table_provincial_profiles.csv")
print(PROVTAB[["n_districts", "area_km2", "mean_annual_P_mm", "FDY_count_1981_2025", "drought_months", "TWS_trend_mm_yr",
               "persist12_mean", "flood_2022_km2", "pop_flooded_2022", "typology_mode"]].to_string())
for lab in PROVTAB.index:
    for c in ["FDY_count_1981_2025", "drought_months", "D50_trend_per_decade", "RR_median", "tau_median_days", "PET_share",
              "TWS_trend_mm_yr", "persist12_mean", "flood_2010_km2", "flood_2022_km2", "flood_2025_km2", "pop_flooded_2022",
              "pop_flooded_2025", "n_districts", "mean_annual_P_mm"]:
        KEY[f"prov_{lab}_{c}"] = PROVTAB.loc[lab, c]
    KEY[f"prov_{lab}_typology_mode"] = str(PROVTAB.loc[lab, "typology_mode"])
KEY["national_pop_flooded_2022"] = float(FM.pop_flooded_2022.sum()); KEY["national_pop_flooded_2025"] = float(FM.pop_flooded_2025.sum())
# Sentinel-1 change detection gives scattered false detections over dark sand in the hyper-arid west (< 130 mm/yr,
# Chagai-Kharan-Washuk-Nushki-Panjgur-Awaran). Area totals are reported with and without these six districts;
# their exposure is small because they are sparsely populated.
DESERT6 = [c for c in PC if NAME[c] in ("Chagai", "Kharan", "Washuk", "Nushki", "Panjgur", "Awaran")]
KEY["desert6_districts"] = [NAME[c] for c in DESERT6]
for y in (2010, 2022, 2025):
    KEY[f"national_flood_km2_{y}"] = float((FM[f"flood_{y}_frac"] * AREA).sum())
    KEY[f"national_flood_km2_{y}_excl_desert6"] = float((FM[f"flood_{y}_frac"] * AREA).drop(DESERT6).sum())
    KEY[f"districts_flooded_gt1pct_{y}"] = int((FM[f"flood_{y}_frac"] > 0.01).sum())
    if y > 2010:
        KEY[f"desert6_share_area_{y}"] = 1 - KEY[f"national_flood_km2_{y}_excl_desert6"] / KEY[f"national_flood_km2_{y}"]
        KEY[f"desert6_pop_flooded_{y}"] = float(FM.loc[DESERT6, f"pop_flooded_{y}"].sum())
top = DM.sort_values("pop_flooded_2022", ascending=False).head(10)[["district", "province", "flood_2022_km2", "pop_flooded_2022", "pop_flooded_2025"]]
top.to_csv(TAB / "Table_top10_exposed_districts.csv")
KEY["top10_exposed_2022"] = [f"{r.district} ({r.province})" for r in top.itertuples()]
print(top.round(0).to_string())

# %% [markdown]
# ## §14 Figures and maps (300 dpi, PNG + PDF)
# **Palette** (validated with the dataviz six-check validator):
# - **Categorical:** blue #2a78d6, orange #eb6834, aqua #1baf7a, yellow #eda100, used in that order and never more than four slots in one panel.
# - **Diverging:** red (dry) ↔ grey #f0efec ↔ blue (wet).
# - **Sequential:** single-hue blue ramp.
#
# The five-class "why" map is drawn as small multiples, one hue per panel, because no five-hue palette separates all pairs on a map.

# %%
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm, TwoSlopeNorm, ListedColormap
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
INK, INK2, MUTED, GRIDC, AXC, NEUT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fde6da", "#f6b08f", "#eb6834", "#b8461b", "#7a2e10"])
DIV = LinearSegmentedColormap.from_list("div", ["#7a1f1f", "#c43c3b", "#e98e8b", NEUT, "#86b6ef", "#2a78d6", "#104281"])
mpl.rcParams.update({"xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlesize": 9, "axes.labelsize": 8,
                     "axes.edgecolor": AXC, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.5})
G = adm2.set_index("adm2_pcode").loc[PC]

def basemap(ax, title=None):
    adm1.boundary.plot(ax=ax, color=INK2, linewidth=0.6, zorder=4)
    ax.set_xlim(60.5, 78); ax.set_ylim(23.5, 37.2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, loc="left")

def choropleth(ax, values, cmap, norm, title=None, hatch_mask=None, label=None):
    v = pd.Series(values).reindex(PC)
    G.assign(v=v).plot(ax=ax, column="v", cmap=cmap, norm=norm, edgecolor="white", linewidth=0.25,
                       missing_kwds=dict(color="#ffffff", edgecolor=GRIDC, hatch="///", linewidth=0.2), zorder=2)
    if hatch_mask is not None:
        hm = pd.Series(hatch_mask).reindex(PC).fillna(False).astype(bool).values
        if hm.any():
            G.loc[hm].plot(ax=ax, facecolor="none", edgecolor=INK2, hatch="....", linewidth=0, zorder=3)
    basemap(ax, title)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = plt.colorbar(sm, ax=ax, fraction=0.035, pad=0.01, shrink=0.75)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, color=MUTED)
    if label:
        import textwrap
        cb.set_label("\n".join(textwrap.wrap(label, 24)), fontsize=7, color=INK2)
        cb.ax.yaxis.set_label_position("right")
    return cb

def flood_shade(ax, s_nat):
    for t in s_nat[s_nat].index:
        ax.axvspan(t, t + pd.DateOffset(months=1), color=CAT[0], alpha=0.18, lw=0, zorder=0)

# %% [markdown]
# ### Map 1 — study area: (a) elevation (SRTM, 1 km hillshade), provinces, the Indus surface-water corridor and the eight GloFAS stations; (b) mean annual rainfall; (c) aridity index P/ET0 for the 160 districts

# %%
from rasterio.merge import merge as rmerge
STATIONS = {}
for f in sorted((P7 / "glofas").glob("glofas_v4_*.csv")):
    st = f.stem.split("_")[2]
    d = pd.read_csv(f, usecols=["Q", "cell", "lat", "lon"]).dropna()
    best = d.groupby("cell").Q.mean().idxmax(); r = d[d.cell == best].iloc[0]
    STATIONS.setdefault(st, (r.lon, r.lat))

def mosaic(prod, band=1):
    srcs = [rasterio.open(f) for f in sorted((RAW / prod).glob("*.tif"))]
    a, tr = rmerge(srcs, indexes=[band]); [s.close() for s in srcs]
    return a[0].astype("float64"), tr

def hillshade(z, az=315, alt=40, dx=90.0):
    gy, gx = np.gradient(z, dx)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    a, b = np.deg2rad(az), np.deg2rad(alt)
    return np.clip(np.sin(b) * np.sin(slope) + np.cos(b) * np.cos(slope) * np.cos(a - aspect), 0, 1)

jrc, jtr = mosaic("jrc_occurrence")
inpak = features.rasterize([(adm0.unary_union, 1)], out_shape=jrc.shape, transform=jtr, fill=0).astype(bool)
jrc[~inpak] = np.nan                                           # inland water only (drop the Arabian Sea)
with rasterio.open(RAW / "dem" / "srtm_dem_PAK_1km.tif") as r_:
    dem = r_.read(1).astype("float64"); dtr = r_.transform
dem[dem < -100] = np.nan
inpk_dem = features.rasterize([(adm0.unary_union, 1)], out_shape=dem.shape, transform=dtr, fill=0).astype(bool)
dext = [dtr.c, dtr.c + dtr.a * dem.shape[1], dtr.f + dtr.e * dem.shape[0], dtr.f]
fig = plt.figure(figsize=(7.2, 7.4))
ax = fig.add_axes([0.0, 0.42, 0.92, 0.58])
hs = hillshade(np.nan_to_num(dem, nan=0.0), dx=1000.0)
ax.imshow(np.ma.masked_where(~inpk_dem, hs), extent=dext, cmap="Greys_r", alpha=0.55, zorder=1)
el = ax.imshow(np.ma.masked_where(~inpk_dem, dem), extent=dext, zorder=2, alpha=0.6, vmin=0, vmax=6000,
               cmap=LinearSegmentedColormap.from_list("el", ["#f4f1e8", "#d9ccb1", "#b39f7c", "#7d6a4f", "#4a3d2c"]))
ext = [jtr.c, jtr.c + jtr.a * jrc.shape[1], jtr.f + jtr.e * jrc.shape[0], jtr.f]
ax.imshow(np.ma.masked_less(jrc, 25), extent=ext, cmap=ListedColormap([CAT[0]]), interpolation="nearest", zorder=3)
G.boundary.plot(ax=ax, color="white", linewidth=0.25, zorder=3.5)
LBL_OFF = {"Nowshera": (-0.3, 0.35, "right"), "Tarbela": (0.25, 0.3, "left"), "Mangla": (0.25, 0.0, "left"),
           "Marala": (0.25, 0.0, "left"), "Panjnad": (0.25, 0.0, "left"), "Guddu": (0.25, -0.15, "left"),
           "Sukkur": (0.25, -0.2, "left"), "Kotri": (0.25, 0.0, "left")}
for st, (x, y) in STATIONS.items():
    ax.plot(x, y, marker="o", ms=4, mfc="white", mec=INK, mew=0.8, zorder=7)
    dx_, dy_, ha = LBL_OFF.get(st, (0.25, 0, "left"))
    ax.text(x + dx_, y + dy_, st, fontsize=6.5, color=INK, zorder=7, ha=ha, va="center",
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])
for p_, lab, (ox, oy) in [("Punjab", "Punjab", (0.6, 0.3)), ("Sindh", "Sindh", (0.3, 0)), ("Balochistan", "Balochistan", (0, 0)),
                          ("Khyber Pakhtunkhwa", "Khyber\nPakhtunkhwa", (-1.6, -1.3)), ("Gilgit Baltistan", "Gilgit-Baltistan", (0, 0)),
                          ("Azad Kashmir", "AJK", (0.45, 0.0)), ("Islamabad", "ICT", (0.55, -0.2))]:
    c = adm1[adm1.adm1_name == p_].geometry.iloc[0].representative_point()
    ax.text(c.x + ox, c.y + oy, lab, fontsize=7, color=INK, style="italic", ha="center", zorder=8,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])
basemap(ax, "a  160 districts in 7 provinces/territories, elevation, permanent water and GloFAS stations")
cb = plt.colorbar(el, ax=ax, fraction=0.025, pad=0.01, shrink=0.6); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=6.5); cb.set_label("elevation (m)", fontsize=7, color=INK2)
PANN = Pm.loc["1985":"2014"].resample("YE").sum().mean()
AIX = PANN / ET0m.loc["1985":"2014"].resample("YE").sum().mean()
ax_b = fig.add_axes([0.0, 0.0, 0.48, 0.38]); ax_c = fig.add_axes([0.5, 0.0, 0.48, 0.38])
choropleth(ax_b, PANN, BLUES, BoundaryNorm([0, 100, 200, 300, 500, 750, 1000, 1500, 2500], BLUES.N),
           "b  Mean annual rainfall (mm), 1985–2014, CHIRPS")
AICM = LinearSegmentedColormap.from_list("ai", ["#7a2e10", "#eb6834", "#f6b08f", NEUT, "#9ec5f4", "#2a78d6"])
choropleth(ax_c, AIX, AICM, BoundaryNorm([0, 0.05, 0.2, 0.5, 0.65, 1.0, 3.0], AICM.N), "c  Aridity index P/ET0 (UNEP classes)", label="P / ET0")
KEY["districts_arid_AI_lt_0p2"] = int((AIX < 0.2).sum()); KEY["districts_hyperarid_AI_lt_0p05"] = int((AIX < 0.05).sum())
KEY["districts_humid_AI_ge_0p65"] = int((AIX >= 0.65).sum())
savefig(fig, "Map1_study_area", MAPS)

# %% [markdown]
# ### Figure 3 — the paradox: national SPEI-3, SSI-3 and TWS-DI (1981–2025), with national flood months shaded

# %%
nat = pd.DataFrame({"SPEI-3": wmean(I("SPEI3")), "SSI-3": wmean(I("SSI3")), "TWS-DI (GRACE)": wmean(TWSDI.reindex(I("SPEI3").index))}).loc["1981-03":"2025-12"]
flood_nat = (FLOOD.loc["1981-03":"2025-12"].sum(1) >= 5)
fig, axs = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 0.9], hspace=0.32))
for ax, (k, s), col in zip(axs, nat.items(), CAT):
    flood_shade(ax, flood_nat)
    ax.fill_between(s.index, 0, s.clip(upper=0), color="#c43c3b", alpha=0.85, lw=0)
    ax.fill_between(s.index, 0, s.clip(lower=0), color="#2a78d6", alpha=0.85, lw=0)
    ax.axhline(0, color=AXC, lw=0.6); ax.axhline(-1, color=MUTED, lw=0.5, ls=":")
    ax.set_ylabel(k, fontsize=8); ax.set_ylim(-2.5, 2.5)
axs[0].set_title("a  National area-weighted indices; blue bands = months with ≥ 5 districts in flood state", loc="left")
axs[3].bar(fdy_nat.index.map(lambda y: pd.Timestamp(f"{y}-07-01")), fdy_nat.values, width=250, color=CAT[1])
axs[3].set_ylabel("FDY districts", fontsize=8)
_p = KEY['FDY_poisson_p']; _ps = "p < 0.001" if _p < 0.001 else f"p = {_p:.3f}"
axs[3].set_title(f"b  Districts with a flood-and-drought year (Poisson trend {KEY['FDY_poisson_rate_per_decade_pct']:+.0f}%/decade, {_ps})", loc="left")
savefig(fig, "Fig3_paradox_timeseries")

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
choropleth(axs[0], FDY.sum(), BLUES, BoundaryNorm([0, 2, 4, 6, 8, 10, 12, 15, 20], BLUES.N), "a  Flood-and-drought years (count)", label="years, 1981–2025")
lim = np.nanpercentile(np.abs(TR.drought_months_slope * 10), 95)
choropleth(axs[1], TR.drought_months_slope * 10, DIV.reversed(), TwoSlopeNorm(0, -lim, lim),
           "b  Drought-month trend", hatch_mask=TR.drought_months_sig, label="months per decade")
savefig(fig, "Map2_FDY_frequency_trend", MAPS)

# %% [markdown]
# ### Figure 4 — the 2017–2025 sequence and the 2024–25 mechanism budget

# %%
prov4 = pd.DataFrame({lab: wmean(I("SSI3"), prov_pc[p_]) for p_, lab in
                      [("Punjab", "Punjab"), ("Sindh", "Sindh"), ("Khyber Pakhtunkhwa", "KP"), ("Balochistan", "Balochistan")]}).loc["2017":"2025"]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw=dict(width_ratios=[1.6, 1], hspace=0.38, wspace=0.32))
for ax, df, ttl in ((axs[0, 0], CASE[["SPEI3", "SSI3", "TWSDI", "SDI3_Kotri"]].set_axis(["SPEI-3", "SSI-3", "TWS-DI", "SDI-3 Kotri"], axis=1), "a  Pakistan (area-weighted)"),
                    (axs[1, 0], prov4, "c  Provinces: SSI-3 (root-zone soil moisture)")):
    for (k, s), col in zip(df.items(), CAT):
        ax.plot(s.index, s.values, color=col, lw=1.6, label=k)
    ax.axhline(0, color=AXC, lw=0.6); ax.axhline(-1, color=MUTED, lw=0.5, ls=":")
    for a_, b_, lab, yl in (("2022-07", "2022-09", "2022 flood", 2.6), ("2024-09", "2025-03", "2024–25\ndrought", 2.25), ("2025-07", "2025-09", "2025\nflood", 2.25)):
        ax.axvspan(pd.Timestamp(a_), pd.Timestamp(b_) + pd.DateOffset(months=1), color=NEUT, zorder=0)
        ax.text(pd.Timestamp(a_) - pd.DateOffset(months=1), yl, lab, fontsize=6, color=INK2, ha="right", va="center")
    ax.set_ylim(-3.5, 3.4); ax.set_title(ttl, loc="left"); ax.legend(ncol=4, fontsize=6.5, loc="lower left")
    ax.xaxis.set_major_locator(mpl.dates.YearLocator(2)); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
b = BUDGET.loc[[r_ for r_ in ["Pakistan", "Punjab", "Sindh", "Balochistan", "Khyber Pakhtunkhwa", "Gilgit Baltistan", "Azad Kashmir"] if r_ in BUDGET.index]]
yy = np.arange(len(b))
axs[0, 1].barh(yy - 0.2, b.rain_part, color=CAT[0], height=0.36, label="rain-deficit part")
axs[0, 1].barh(yy + 0.2, b.PET_part, color=CAT[1], height=0.36, label="evaporative-demand part")
axs[0, 1].plot(b.SPEI6_Mar2025, yy, "D", ms=4.5, mfc=INK, mec="white", mew=0.8, label="SPEI-6 (total)", zorder=5)
axs[0, 1].set_yticks(yy, [x.replace("Khyber Pakhtunkhwa", "KP").replace("Gilgit Baltistan", "GB").replace("Azad Kashmir", "AJK") for x in b.index]); axs[0, 1].invert_yaxis()
axs[0, 1].axvline(0, color=AXC, lw=0.6); axs[0, 1].set_title("b  SPEI-6 in March 2025, split", loc="left")
axs[0, 1].set_xlim(-1.6, 2.9); axs[0, 1].legend(fontsize=6, loc="lower right", framealpha=0.95); axs[0, 1].grid(axis="y", visible=False)
axs[1, 1].barh(yy, b.P_anom_pct, color=CAT[1], height=0.6)
for i, v in enumerate(b.P_anom_pct):
    axs[1, 1].text(v + 0.8, i, f"{v:.0f}%", va="center", ha="left", fontsize=6.5, color="white", weight="bold")
axs[1, 1].set_yticks(yy, [x.replace("Khyber Pakhtunkhwa", "KP").replace("Gilgit Baltistan", "GB").replace("Azad Kashmir", "AJK") for x in b.index]); axs[1, 1].invert_yaxis()
axs[1, 1].set_xlabel("rainfall anomaly vs 1985–2014 mean (%)"); axs[1, 1].grid(axis="y", visible=False)
axs[1, 1].set_title("d  Rain anomaly, Sep 2024–Mar 2025", loc="left"); axs[1, 1].axvline(0, color=AXC, lw=0.6)
savefig(fig, "Fig4_case_2017_2025")

# %% [markdown]
# ### Map 3 and Figure 5 — M1: district concentration trends, the national D50 series with four rainfall datasets, and provincial distributions of D50 trends

# %%
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.7), gridspec_kw=dict(hspace=0.12))
for ax, (v, lab, unit) in zip(axs.ravel(), [("D50", "a  D50 (days giving half the annual rain)", "days/decade"),
                                            ("PCI", "b  Precipitation concentration index", "PCI/decade"),
                                            ("CDD", "c  Consecutive dry days", "days/decade"),
                                            ("HYINT", "d  Hydroclimatic intensity HY-INT", "1/decade")]):
    s = M1T[f"{v}_slope"] * 10
    lim = np.nanpercentile(np.abs(s), 95) or 1
    cm_ = DIV if v == "D50" else DIV.reversed()          # fewer wet days / more concentration shown in red
    choropleth(ax, s, cm_, TwoSlopeNorm(0, -lim, lim), lab, hatch_mask=M1T[f"{v}_sig"], label=unit)
savefig(fig, "Map3_M1_concentration_trends", MAPS)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3))
for (ds, m1d), col in zip(M1_ds.items(), CAT):
    pv_ = m1d.pivot(index="year", columns="pcode", values="D50").reindex(columns=PC)
    wA = AREA.reindex(PC)
    nat_ = (pv_ * wA).sum(1) / pv_.notna().mul(wA).sum(1)
    nat_ = nat_.loc[(2001 if ds == "IMERG" else 1981):2025]
    # implausible years: half the annual rain on a single day in the median district (spurious one-day extremes in
    # gauge-sparse CPC years); masked for display and for the national slope only
    md_ = pv_.median(1).reindex(nat_.index)
    bad = md_ <= 1
    KEY[f"M1_years_masked_{ds}"] = [int(y) for y in nat_.index[bad.values]]
    nat_ = nat_[~bad.values]
    sl, ic, *_ = stats.theilslopes(nat_.values, nat_.index.values)
    axs[0].plot(nat_.index, nat_.values, color=col, lw=1.5, marker="o" if ds == "CPC" else None, ms=2.5, label=f"{ds} ({sl*10:+.2f} d/decade)")
    KEY[f"M1_D50_national_series_slope_{ds}"] = float(sl * 10)
axs[0].set_ylim(3, 24.5); axs[0].set_ylabel("D50 (days), area-weighted national mean"); axs[0].legend(fontsize=6.3, loc="upper left", ncol=2)
axs[0].set_title("a  National D50 with four rainfall datasets", loc="left")
order = ["Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "Gilgit Baltistan", "Azad Kashmir"]
dat = [M1T.loc[prov_pc[p_], "D50_slope"].dropna() * 10 for p_ in order]
axs[1].boxplot(dat, vert=False, widths=0.55, showfliers=False, medianprops=dict(color=INK),
               boxprops=dict(color=CAT[0]), whiskerprops=dict(color=CAT[0]), capprops=dict(color=CAT[0]))
_rng = np.random.default_rng(SEED)
for i, d in enumerate(dat):
    sig = M1T.loc[d.index, "D50_sig"].values.astype(bool)
    axs[1].scatter(d.values, np.full(len(d), i + 1) + _rng.uniform(-0.18, 0.18, len(d)),
                   s=9, c=np.where(sig, CAT[1], "#b7c9e0"), edgecolors="white", linewidths=0.3, zorder=3)
axs[1].axvline(0, color=AXC, lw=0.6); axs[1].invert_yaxis()
axs[1].set_yticks(range(1, len(order) + 1), ["Punjab", "Sindh", "KP", "Balochistan", "GB", "AJK"])
axs[1].set_xlabel("district D50 trend, days/decade\n(orange: FDR q < 0.10)"); axs[1].grid(axis="y", visible=False)
axs[1].set_title("b  District D50 trends by province", loc="left")
savefig(fig, "Fig5_M1_national_concentration")

# %% [markdown]
# ### Map 4 and Figure 6 — M2: flood and drought districts in the same month, and floods without local rain

# %%
months = ["2010-08-01", "2011-02-01", "2022-08-01", "2023-02-01", "2025-08-01", "2025-12-01"]
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.12, wspace=0.04))
for ax, m in zip(axs.T.ravel(), months):
    f_, d_ = FLOOD.loc[m], DRY.loc[m]
    st = pd.Series(0, index=PC); st[f_ & ~d_] = 1; st[d_ & ~f_] = 2; st[f_ & d_] = 3
    G.assign(s=st).plot(ax=ax, color=st.map({0: "#f4f3ef", 1: CAT[0], 2: CAT[1], 3: CAT[0]}).values, edgecolor="white", linewidth=0.2)
    if (st == 3).any():
        G.loc[(st == 3).values].plot(ax=ax, facecolor="none", edgecolor=CAT[1], hatch="////", linewidth=0)
    basemap(ax)
    ax.set_title(f"{pd.Timestamp(m):%b %Y}: {int(f_.sum())} flood, {int(d_.sum())} drought", loc="left", fontsize=6.8)
fig.legend(handles=[Patch(color=CAT[0], label="flood state"), Patch(color=CAT[1], label="drought state (SPEI-3/SSI-3 ≤ −1)"),
                    Patch(facecolor=CAT[0], edgecolor=CAT[1], hatch="////", label="both"), Patch(color="#f4f3ef", label="neither")],
           loc="lower center", ncol=4, fontsize=7)
savefig(fig, "Map4_M2_cooccurrence", MAPS)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.45))
fw = FWLR.sort_values("fwlr_share")
axs[0].barh(fw.index, fw.fwlr_share * 100, color=CAT[0], height=0.6)
for i, v in enumerate(fw.fwlr_share * 100):
    axs[0].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=6.5, color=INK)
axs[0].set_xlim(0, max(30, fw.fwlr_share.max() * 115)); axs[0].grid(axis="y", visible=False)
axs[0].set_xlabel("% of high-flow days (Q ≥ Q95)"); axs[0].set_title("a  Floods without local rain (SPI-3 ≤ 0)", loc="left")
x = np.arange(len(fw)); wbar = 0.38
axs[1].barh(x - wbar / 2, fw.local_spi3_hi, height=wbar, color=CAT[1], label="served districts")
axs[1].barh(x + wbar / 2, fw.upstream_spi3_hi, height=wbar, color=CAT[0], label="upstream (GB, AJK, KP)")
axs[1].set_yticks(x, fw.index); axs[1].axvline(0, color=AXC, lw=0.6); axs[1].grid(axis="y", visible=False)
axs[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
axs[1].set_xlabel("mean SPI-3 on high-flow days"); axs[1].set_title("b  Local vs upstream wetness", loc="left")
savefig(fig, "Fig6_M2_flood_without_local_rain")

# %% [markdown]
# ### Figure 7 — M3: runoff ratio vs antecedent soil moisture, and the drought-termination staircase

# %%
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.3))
bins = np.arange(-2.5, 2.6, 0.5)
ev_m["bin"] = pd.cut(ev_m.ant_SSI, bins)
gb = ev_m.groupby("bin", observed=True).RR
mids = [i.mid for i in gb.median().index]
axs[0].fill_between(mids, gb.quantile(0.25), gb.quantile(0.75), color=CAT[0], alpha=0.2, lw=0)
axs[0].plot(mids, gb.median(), color=CAT[0], lw=2, marker="o", ms=4)
axs[0].set_xlabel("antecedent SSI (30-day)"); axs[0].set_ylabel("event runoff ratio")
axs[0].set_title("a  Runoff ratio vs antecedent SSI", loc="left")
axs[0].text(0.02, 0.97, f"median and IQR of {len(ev_m):,} events", transform=axs[0].transAxes, fontsize=6.5, color=INK2, va="top")
lv = ["SPI-3", "SSI-3", "SDI-3", "TWS-DI"]
for h, col, off in ((3, CAT[0], -0.18), (6, CAT[1], 0.18)):
    t = TERM[TERM.horizon == h].set_index("level").loc[lv]
    axs[1].bar(np.arange(4) + off, t.P_term * 100, width=0.34, color=col, label=f"+{h} months")
ci = TERM_CI.loc[lv]
axs[1].errorbar(np.arange(4) + 0.18, ci.P_term_6m * 100, yerr=[(ci.P_term_6m - ci.lo) * 100, (ci.hi - ci.P_term_6m) * 100],
                fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
axs[1].set_xticks(range(4), lv); axs[1].set_ylabel("% of droughts ended (index ≥ 0)")
axs[1].set_ylim(0, 75); axs[1].legend(fontsize=6.5, ncol=2, loc="upper right"); axs[1].set_title("b  Droughts ended after heavy rain", loc="left"); axs[1].grid(axis="x", visible=False)
savefig(fig, "Fig7_M3_runoff_termination")

# %% [markdown]
# ### Figure 8 — M4 (soil-moisture surplus decay τ) and M5 (GRACE storage trend and flood pulses)

# %%
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(wspace=0.3))
dec_ = (evm.year // 10) * 10
data = [evm.tau[dec_ == d].values for d in sorted(dec_.unique())]
bp = axs[0].boxplot(data, positions=range(len(data)), widths=0.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color=INK, lw=1.2), boxprops=dict(facecolor="#9ec5f4", edgecolor=CAT[0]),
                    whiskerprops=dict(color=CAT[0]), capprops=dict(color=CAT[0]))
axs[0].set_xticks(range(len(data)), [f"{d}s" for d in sorted(dec_.unique())]); axs[0].set_ylabel("τ (days)")
for y, col in ((2010, CAT[1]), (2022, CAT[2]), (2025, CAT[3])):
    v = KEY[f"M4_tau_median_{y}"]
    if np.isfinite(v):
        axs[0].axhline(v, color=col, lw=1, ls="--"); axs[0].text(len(data) - 0.4, v, f"{y}: {v:.0f} d", fontsize=6.5, color=INK, va="center", ha="left",
                                                                  bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
axs[0].set_xlim(-0.6, len(data) + 0.5)
axs[0].set_title("a  Soil-moisture memory τ after floods", loc="left"); axs[0].grid(axis="x", visible=False)
tws_n = wmean(TWS)
axs[1].plot(tws_n.index, tws_n, color=MUTED, lw=0.8, label="TWS anomaly")
axs[1].plot(STL_NAT.trend.index, STL_NAT.trend, color=CAT[0], lw=2, label=f"trend {KEY['M5_Pakistan_trend_mm_yr']:+.1f} mm/yr")
axs[1].axvspan(pd.Timestamp("2017-07-01"), pd.Timestamp("2018-05-01"), color=NEUT, zorder=0)
axs[1].text(pd.Timestamp("2017-12-01"), 80, "GRACE gap", fontsize=6, color=INK2, ha="center", va="top")
for y, (dx, dy, ha_) in ((2010, (-8, 16, "right")), (2022, (8, 34, "left")), (2025, (-14, -34, "right"))):
    if not isinstance(M5.loc['Pakistan'].get(f'peak_{y}'), str):
        continue
    tp = pd.Timestamp(M5.loc['Pakistan', f'peak_{y}'])
    axs[1].plot(tp, tws_n.loc[tp], "o", ms=5, mfc=CAT[1], mec="white", mew=1, zorder=5)
    axs[1].annotate(f"{y} pulse\nR12 = {KEY[f'M5_Pakistan_R12_{y}']:.2f}", (tp, tws_n.loc[tp]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.5, ha=ha_, va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2),
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9),
                    path_effects=[pe.withStroke(linewidth=2, foreground="white")])
axs[1].set_ylabel("mm water equivalent"); axs[1].legend(fontsize=6.5, loc="lower left"); axs[1].set_ylim(top=85)
axs[1].set_title("b  GRACE storage (CSR), Pakistan", loc="left")
savefig(fig, "Fig8_M4_M5_decay_storage")

# %% [markdown]
# ### Map 5 and Figure 9 — the district "why" map (dominant mechanism, small multiples) and mechanism importance

# %%
fig = plt.figure(figsize=(7.2, 5.0))
gsm = fig.add_gridspec(2, 3, hspace=0.12, wspace=0.05)
axs = np.array([fig.add_subplot(gsm[i, j]) for i in range(2) for j in range(3)])
for ax, g in zip(axs.ravel()[:5], mech_cols):
    sel = (DOM == g)
    G.plot(ax=ax, color=np.where(sel.values, CAT[0], "#f4f3ef"), edgecolor="white", linewidth=0.2)
    basemap(ax, f"{TYPOLOGY[g]} ({int(sel.sum())})")
ax = axs.ravel()[5]
pos = ax.get_position(); ax.set_position([pos.x0 + 0.09, pos.y0 + 0.04, pos.width - 0.1, pos.height - 0.1])
gi = GLOBAL_IMP[mech_cols].sort_values()
ax.barh([TYPOLOGY[g].replace("-limited", "") for g in gi.index], gi.values, color=CAT[0], height=0.6)
ax.set_title("f  mean |SHAP| (months)", loc="left"); ax.tick_params(labelsize=7); ax.grid(axis="y", visible=False)
for i, (ax_, g) in enumerate(zip(axs.ravel()[:5], mech_cols)):
    ax_.set_title(f"{'abcde'[i]}  {TYPOLOGY[g]} (n={int((DOM == g).sum())})", loc="left", fontsize=7.5)
savefig(fig, "Map5_why_map_dominant_mechanism", MAPS)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
FEATLAB = {"D50": "D50 (event year)", "PCI": "PCI (event year)", "HYINT": "HY-INT (event year)", "CDD": "CDD (event year)",
           "cooc_share": "drought share in national flood months", "nat_dry_frac": "national drought extent at the flood",
           "fwlr_share": "flood-without-local-rain share", "RR": "event runoff ratio", "ant_SSI": "antecedent SSI",
           "DRE": "drought-relief efficiency", "tau_c": "soil-moisture memory τ", "flash": "post-flood flash drought",
           "PET_share": "PET share of drought", "ET0_trend": "ET0 trend", "TWS_trend": "GRACE storage trend",
           "R12_2022": "2022 pulse retention R12", "AI": "aridity index (control)", "P_event": "event rain (control)"}
fi = FEAT_IMP.sort_values()
gcol = {f: CAT[[0, 1, 2, 3, 0, 3][i]] for i, (g, fs) in enumerate(GROUPS.items()) for f in fs}
ghat = {f: ("" if i < 4 else "////") for i, (g, fs) in enumerate(GROUPS.items()) for f in fs}
ax.barh([FEATLAB[f] for f in fi.index], fi.values, color=[gcol[f] for f in fi.index], hatch=[ghat[f] for f in fi.index], edgecolor="white", height=0.65)
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(facecolor=CAT[0], label="M1 concentration"), Patch(facecolor=CAT[1], label="M2 mismatch"),
                   Patch(facecolor=CAT[2], label="M3 runoff/recharge"), Patch(facecolor=CAT[3], label="M4 evaporative demand"),
                   Patch(facecolor=CAT[0], hatch="////", edgecolor="white", label="M5 storage"),
                   Patch(facecolor=CAT[3], hatch="////", edgecolor="white", label="control")], fontsize=6.5, loc="lower right")
ax.set_xlabel("mean |SHAP| (drought months in the 12 months after a flood)"); ax.tick_params(labelsize=7)
ax.set_title("Feature importance for post-flood drought persistence", loc="left")
savefig(fig, "Fig9_feature_importance_SHAP")

# %% [markdown]
# ### Figure 10 and Map 6 — impacts: wheat yield after floods, Rabi VCI, and LISA hotspots of persistence

# %%
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
sgrid = np.linspace(-2.5, 2.5, 50)
for f_, col, lab in ((0, CAT[0], "no preceding Kharif flood"), (1, CAT[1], "after a Kharif flood")):
    yhat = YIELD_COEF.loc["Intercept", "coef"] + YIELD_COEF.loc["S", "coef"] * sgrid + YIELD_COEF.loc["F", "coef"] * f_ + YIELD_COEF.loc["S:F", "coef"] * sgrid * f_
    axs[0].plot(sgrid, yhat, color=col, lw=2, label=lab)
axs[0].axhline(0, color=AXC, lw=0.6); axs[0].set_xlabel("Rabi SPEI-6 (March)"); axs[0].set_ylabel("standardised wheat-yield anomaly")
axs[0].legend(fontsize=6.5); axs[0].set_title(f"a  Mixed-effects yield model (n={KEY['yield_n_obs']:,})", loc="left")
nv = rabi_vci.median(1).loc[2001:2025]
axs[1].bar(nv.index, nv.values, color=[CAT[1] if y in (2011, 2023) else ("#c43c3b" if y == 2025 else "#9ec5f4") for y in nv.index], width=0.7)
axs[1].axhline(50, color=MUTED, lw=0.6, ls=":"); axs[1].set_ylabel("Rabi VCI (Jan–Mar), national median")
axs[1].set_title("b  Crop condition: post-flood Rabi (orange), 2025 (red)", loc="left")
savefig(fig, "Fig10_impacts_yield_vci")

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
choropleth(axs[0], dist_persist, BLUES, mpl.colors.Normalize(0, np.nanpercentile(dist_persist, 98)),
           "a  Drought months after a flood", label="drought months in the next 12")
lc = {"High-High": "#c43c3b", "Low-Low": CAT[0], "High-Low": "#e98e8b", "Low-High": "#86b6ef", "ns": "#f4f3ef"}
G.plot(ax=axs[1], color=LISA.map(lc).values, edgecolor="white", linewidth=0.2)
basemap(axs[1], f"b  LISA clusters (Moran's I {KEY['Moran_I_persistence']:.2f})")
axs[1].legend(handles=[Patch(color=v, label=k) for k, v in lc.items()], fontsize=6.5, loc="lower right")
savefig(fig, "Map6_persistence_LISA", MAPS)

# %% [markdown]
# ### Map 7 — exposure: population in mapped flood water (Sentinel-1), 2022 and 2025

# %%
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
vmax = np.nanpercentile(np.r_[FM.pop_flooded_2022, FM.pop_flooded_2025], 98) / 1000
for ax, y in zip(axs, (2022, 2025)):
    choropleth(ax, FM[f"pop_flooded_{y}"] / 1000, ORANGES, mpl.colors.Normalize(0, vmax),
               f"{'ab'[y == 2025]}  {y}: {FM[f'pop_flooded_{y}'].sum()/1e6:.1f} M people in flood water", label="thousand people")
savefig(fig, "Map7_flood_exposure_2022_2025", MAPS)

# %% [markdown]
# ### Map 8 and Figure 11 — national flood footprints (GFD 2010, Sentinel-1 2022 and 2025) and the provincial profiles

# %%
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2), gridspec_kw=dict(wspace=0.02))
m8norm = BoundaryNorm([0, 0.5, 1, 2, 5, 10, 20, 40], BLUES.N)
for k_, (ax, y, src) in enumerate(zip(axs, (2010, 2022, 2025), ("GFD/MODIS", "Sentinel-1", "Sentinel-1"))):
    v = FM[f"flood_{y}_frac"] * 100
    G.assign(v=v.reindex(PC)).plot(ax=ax, column="v", cmap=BLUES, norm=m8norm, edgecolor="white", linewidth=0.2, zorder=2)
    if y > 2010:
        G.loc[DESERT6].plot(ax=ax, facecolor="none", edgecolor=CAT[1], hatch="////", linewidth=0.6, zorder=3)
    basemap(ax)
    ttl = f"{'abc'[k_]}  {y} ({src})\n     {KEY[f'national_flood_km2_{y}']/1000:,.1f}k km²"
    if y > 2010:
        ttl += f"; {KEY[f'national_flood_km2_{y}_excl_desert6']/1000:,.1f}k excl. hatched"
    ax.set_title(ttl, loc="left", fontsize=7)
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=m8norm, cmap=BLUES), ax=axs, orientation="horizontal", fraction=0.05, pad=0.02, shrink=0.5)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5); cb.set_label("% of district flooded (hatched: hyper-arid western districts with likely false detections)", fontsize=6.5, color=INK2)
savefig(fig, "Map8_national_flood_footprints", MAPS)

PROF = {"FDY_count_1981_2025": ("flood-and-drought years", "{:.1f}", False), "drought_months": ("drought months, 1981–2025", "{:.0f}", False),
        "D50_trend_per_decade": ("D50 trend (d/decade)", "{:+.2f}", True), "RR_median": ("event runoff ratio", "{:.2f}", False),
        "DRE_median": ("relief efficiency", "{:.1f}", True), "tau_median_days": ("τ surplus memory (d)", "{:.0f}", True),
        "PET_share": ("PET share of drought", "{:.2f}", False), "Tmax_trend_C_decade": ("Tmax trend (°C/decade)", "{:+.2f}", False),
        "TWS_trend_mm_yr": ("storage trend (mm/yr)", "{:+.1f}", True), "persist12_mean": ("drought months after a flood", "{:.1f}", False)}
regs = [r_ for r_ in ["Pakistan", "Punjab", "Sindh", "Khyber Pakhtunkhwa", "Balochistan", "Gilgit Baltistan", "Azad Kashmir", "Islamabad"] if r_ in PROVTAB.index]
M = PROVTAB.loc[regs, list(PROF)].astype(float)
Z = (M - M.loc[regs[1:]].mean()) / M.loc[regs[1:]].std()
for c, (_, _, good_high) in PROF.items():
    if good_high:
        Z[c] = -Z[c]                       # orient every column so that red = less drought relief
fig, ax = plt.subplots(figsize=(7.2, 3.7))
ax.imshow(Z.values.clip(-2, 2), cmap=DIV.reversed(), vmin=-2, vmax=2, aspect="auto")
for i in range(Z.shape[0]):
    for j, c in enumerate(PROF):
        ax.text(j, i, PROF[c][1].format(M.iloc[i, j]), ha="center", va="center", fontsize=6.3,
                color="white" if abs(Z.iloc[i, j]) > 1.3 else INK)
ax.set_xticks(range(len(PROF)), [PROF[c][0] for c in PROF], rotation=35, ha="right", fontsize=6.8)
NICE = {"Gilgit Baltistan": "Gilgit-Baltistan", "Azad Kashmir": "Azad Jammu & Kashmir", "Islamabad": "Islamabad CT"}
ax.set_yticks(range(len(regs)), [f"{NICE.get(r_, r_)} ({int(PROVTAB.loc[r_, 'n_districts'])})" for r_ in regs], fontsize=7)
ax.axhline(0.5, color="white", lw=2.5); ax.grid(False)
for s_ in ax.spines.values():
    s_.set_visible(False)
ax.set_title("Provincial profiles, area-weighted (districts in brackets); red = less drought relief than the provincial mean", loc="left", fontsize=8)
savefig(fig, "Fig11_provincial_profiles")

# %% [markdown]
# ### Figure 12 — validation summary
# Panels: four rainfall datasets, flood-map CSI, NDMC POD/FAR, and independent products.

# %%
fig = plt.figure(figsize=(7.2, 5.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.55, wspace=0.38)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2])]
axs[0].bar(VAL4.index, VAL4.FDY_per_year, color=CAT[0], width=0.6)
axs[0].set_title("a  FDY per year", loc="left"); axs[0].tick_params(labelsize=7)
cs_ = CSI[["POD", "CSI"]]
for i, (k, col) in enumerate((("POD", CAT[0]), ("CSI", CAT[1]))):
    axs[1].bar(np.arange(len(cs_)) + (i - 0.5) * 0.36, cs_[k], width=0.34, color=col, label=k)
axs[1].set_xticks(range(len(cs_)), cs_.index, fontsize=7); axs[1].set_ylim(0, 1); axs[1].legend(fontsize=6.5)
axs[1].set_title("b  Flood state vs maps", loc="left")
axs[2].scatter(GHV.r_monthly, GHV.POD_heavy, s=14, color=CAT[0], edgecolors="white", linewidths=0.4)
axs[2].set_xlabel("monthly r (station vs district)"); axs[2].set_ylabel("heavy-month POD"); axs[2].set_xlim(0, 1); axs[2].set_ylim(0, 1)
axs[2].set_title(f"c  GHCN-Daily ({len(GHV)} stations)", loc="left")
rr = pd.DataFrame({"TerraClimate\nPET": r_tc, "CRU TS\nPET": r_cru, "SPEIbase\nSPEI-3": r_sb, "CRU\nSPEI-3": r_spei_cru,
                   "ESA CCI\nSM anom.": r_cci, "FLDAS\nSM anom.": r_fl, "GRACE\nJPL vs CSR": r_gr})
rr = rr.loc[:, rr.notna().any()]
axs[3].boxplot([rr[c].dropna() for c in rr], widths=0.5, showfliers=False, medianprops=dict(color=INK), boxprops=dict(color=CAT[0]),
               whiskerprops=dict(color=CAT[0]), capprops=dict(color=CAT[0]))
axs[3].set_xticks(range(1, rr.shape[1] + 1), rr.columns, fontsize=6.5); axs[3].set_ylabel("district r (160 districts)"); axs[3].set_ylim(-0.2, 1)
axs[3].set_title("d  Independent products (160 districts)", loc="left")
ret = pd.Series({"ERA5-Land": KEY["V_SM_2022_surplus_retained_6m_ERA5L"], "FLDAS": KEY["V_SM_2022_surplus_retained_6m_FLDAS"]})
axs[4].bar(ret.index, ret.values, color=[CAT[0], CAT[2]], width=0.55)
axs[4].axhline(0, color=AXC, lw=0.6); axs[4].set_ylabel("share of peak anomaly left")
axs[4].set_title("e  2022 soil-moisture surplus\n     left in March 2023", loc="left")
savefig(fig, "Fig12_validation")

# Figure 2: black-and-white methodology flowchart drawn in draw.io (scripts/make_flowchart_drawio.py -> figures/Fig2_methodology_flowchart.drawio/.png/.pdf)
subprocess.run([PY, str(ROOT / "scripts" / "make_flowchart_drawio.py")], check=True)

# %% [markdown]
# ## §15 Export key numbers and a run log

# %%
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o
json.dump(_clean(KEY), open(PROC / "key_numbers.json", "w"), indent=1)
print(len(KEY), "key numbers ->", PROC / "key_numbers.json")
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
print("maps:", sorted(p.name for p in MAPS.glob("*.png")))
