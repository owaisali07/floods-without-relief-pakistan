"""Graphical abstract (13 x 5 cm, saved at 600 dpi equivalent; Elsevier minimum 1328 x 531 px), built from the study's own results.
Run: python scripts/make_graphical_abstract.py   ->  figures/Graphical_abstract.png / .tif / .pdf
"""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
cfg_file = ROOT / "config" / "paths.json"
CFG = json.loads((cfg_file if cfg_file.exists() else ROOT / "config" / "paths.example.json").read_text(encoding="utf-8"))
p8 = Path(CFG["boundaries_yield_ndvi_project"])
p8 = p8 if p8.is_absolute() else ROOT / p8
K = json.loads((ROOT / "data" / "processed" / "key_numbers.json").read_text())
S1 = pd.read_csv(ROOT / "data" / "processed" / "tables" / "Table_S1_district_master.csv", index_col=0)
G = gpd.read_file(p8 / "data_raw" / "01_boundaries" / "pak_admin2.shp").set_index("adm2_pcode")
A1 = gpd.read_file(p8 / "data_raw" / "01_boundaries" / "pak_admin1.shp")

mpl.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix"})
INK, MUTED, BLUE, ORANGE, AQUA, GREY = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#d9d9d9"
NL = chr(10)

fig = plt.figure(figsize=(13 / 2.54 * 2, 5 / 2.54 * 2))
fig.text(0.012, 0.93, "Floods without relief: why Pakistan remains in drought despite recurrent floods (160 districts, 1981-2025)".replace("-", "–", 1)
         if False else "Floods without relief: why Pakistan remains in drought despite recurrent floods (160 districts, 1981–2025)",
         fontsize=13, fontweight="bold", color=INK, va="center")

W, H, Y0, GAP, X0 = 0.2275, 0.74, 0.07, 0.022, 0.012
xs = [X0 + k * (W + GAP) for k in range(4)]
titles = ["1  Drought follows floods", "2  Relief stops short of storage", "3  Two limiting regimes", "4  Policy treats one cycle as two"]
for x, t in zip(xs, titles):
    fig.patches.append(FancyBboxPatch((x, Y0), W, H, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure,
                                      facecolor="none", edgecolor="#9a9a9a", linewidth=1.0, zorder=-5))
    fig.text(x + 0.01, Y0 + H - 0.06, t, fontsize=11.5, fontweight="bold", color=INK, va="center")
for x in xs[:-1]:
    fig.patches.append(FancyArrowPatch((x + W + 0.003, Y0 + H / 2), (x + W + GAP - 0.003, Y0 + H / 2), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=15, color=MUTED, linewidth=1.5))

# panel 1: headline numbers
x = xs[0]
fig.text(x + W / 2, Y0 + 0.45, f"{K['share_wet_followed_by_drought_30m'] * 100:.0f}%", fontsize=34, fontweight="bold",
         color=ORANGE, ha="center", va="center")
fig.text(x + W / 2, Y0 + 0.28, "of wet episodes are followed" + NL + "by drought within 30 months", fontsize=10.5, ha="center", va="center", color=INK)
fig.text(x + W / 2, Y0 + 0.10, "Kharif-flood → Rabi-drought" + NL + f"alternations +{K['LDFAI_poisson_pct_per_decade']:.0f}% per decade",
         fontsize=9.5, ha="center", va="center", color=MUTED)

# panel 2: termination staircase
ax = fig.add_axes([xs[1] + 0.03, Y0 + 0.17, W - 0.05, H - 0.34])
lv = ["SPI-3", "SDI-3", "SSI-3", "TWS-DI"]
lab = ["Rain", "River", "Soil", "Storage"]
vals = [K[f"M3_Pterm_{l}_6m"] * 100 for l in lv]
ax.bar(range(4), vals, color=[BLUE, BLUE, AQUA, ORANGE], width=0.62)
for i, v in enumerate(vals):
    ax.text(i, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)
ax.set_xticks(range(4), lab, fontsize=9.5)
ax.set_ylim(0, 72)
ax.set_yticks([])
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.set_title("droughts ended 6 months after heavy rain", fontsize=9.2, color=MUTED, pad=2)
fig.text(xs[1] + W / 2, Y0 + 0.055, f"storage −{abs(K['M5_Pakistan_trend_mm_yr']):.1f} mm yr$^{{-1}}$; every flood" + NL + "pulse gone within a year",
         fontsize=8.8, ha="center", va="center", color=MUTED)

# panel 3: two regimes map
ax = fig.add_axes([xs[2] + 0.02, Y0 + 0.20, W - 0.04, H - 0.31])
typ = S1["typology"].reindex(G.index)
col = typ.map({"concentration-limited": BLUE, "heat-limited": ORANGE}).fillna(GREY)
G.plot(ax=ax, color=col.values, edgecolor="white", linewidth=0.15)
A1.boundary.plot(ax=ax, color="#4d4d4d", linewidth=0.4)
ax.set_axis_off()
ax.set_aspect("equal")
n_c = int((typ == "concentration-limited").sum())
n_h = int((typ == "heat-limited").sum())
ax.legend(handles=[Patch(color=BLUE, label=f"rainfall concentration ({n_c})"),
                   Patch(color=ORANGE, label=f"evaporative demand ({n_h})"),
                   Patch(color=GREY, label="other mechanisms")],
          loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8.6, frameon=False, handlelength=1.0, borderaxespad=0)

# panel 4: policy gap and remedy
x = xs[3]
lines = [("84%", "of planned flood-protection" + NL + "funds are structural works"),
         ("0", "instruments monitor drought" + NL + "at soil or storage level"),
         ("3", "sites with financed flood-" + NL + "water retention")]
for k, (big, small) in enumerate(lines):
    yy = Y0 + 0.50 - k * 0.15
    fig.text(x + 0.012, yy, big, fontsize=17, fontweight="bold", color=ORANGE, va="center")
    fig.text(x + 0.068, yy, small, fontsize=8.8, color=INK, va="center")
fig.patches.append(FancyBboxPatch((x + 0.012, Y0 + 0.03), W - 0.024, 0.085, boxstyle="round,pad=0.003,rounding_size=0.01",
                                  transform=fig.transFigure, facecolor="#e8f1fb", edgecolor=BLUE, linewidth=1.0, zorder=-4))
fig.text(x + W / 2, Y0 + 0.072, "Retain and recharge flood water:" + NL + "shared core of flood and drought policy",
         fontsize=8.6, fontweight="bold", color=INK, ha="center", va="center")

out = ROOT / "figures" / "Graphical_abstract"
for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("tif", {"dpi": 300, "pil_kwargs": {"compression": "tiff_lzw"}})):
    fig.savefig(f"{out}.{ext}", facecolor="white", **kw)
print("wrote", out)
