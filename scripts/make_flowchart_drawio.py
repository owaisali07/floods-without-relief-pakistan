"""Figure 2 (analytical framework), black-and-white, drawn as a draw.io diagram and exported with the draw.io CLI.

Revised after co-author comment ("This figure needs improvement significantly"):
- a numbered step rail (1 Data, 2 Pre-processing, 3 Analysis, 4 Validation, 5 Outputs) gives the reading order;
- standard flowchart notation: datasets = cylinders, operations = rectangles, outputs = document shapes;
- one concise method box per research question instead of 20 stacked boxes;
- an explicit "evidence" link from the empirical parts (A–C) into the policy review (D);
- larger type and fewer words, so the figure stays legible at journal column width.
Outputs: figures/Fig2_methodology_flowchart.drawio / .png (3x) / .pdf
Run: python scripts/make_flowchart_drawio.py
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import json, os
ROOT = Path(__file__).resolve().parents[1]
_CFG_FILE = ROOT / "config" / "paths.json"
CFG = json.loads((_CFG_FILE if _CFG_FILE.exists() else ROOT / "config" / "paths.example.json").read_text(encoding="utf-8"))

OUT = ROOT / "figures" / "Fig2_methodology_flowchart.drawio"
DRAWIO = Path(os.environ.get("DRAWIO", CFG.get("drawio_exe", "draw.io")))
F = "Times New Roman"
cells, _n = [], [1]


def nid():
    _n[0] += 1
    return f"n{_n[0]}"


def esc(t):
    return escape(t, {'"': "&quot;"})


BASE = f"html=1;whiteSpace=wrap;fontFamily={F};fontColor=#000000;strokeColor=#000000;"
S_BOX = BASE + "rounded=0;fillColor=#FFFFFF;strokeWidth=1.3;fontSize=14;spacing=6;"
S_LIST = BASE + "rounded=0;fillColor=#FFFFFF;strokeWidth=1.3;fontSize=13.5;align=left;verticalAlign=top;spacingLeft=10;spacingTop=8;"
S_HEAD = BASE + "rounded=0;fillColor=#D9D9D9;strokeWidth=1.5;fontSize=15;fontStyle=1;"
S_CYL = BASE + "shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=11;fillColor=#F2F2F2;strokeWidth=1.3;fontSize=13.5;"
S_DOC = BASE + "shape=document;boundedLbl=1;size=0.16;fillColor=#E6E6E6;strokeWidth=1.5;fontSize=14;"
S_RAIL = BASE + "rounded=1;arcSize=12;fillColor=#404040;fontColor=#FFFFFF;strokeColor=#404040;fontSize=14;fontStyle=1;horizontal=0;"
S_VAL = BASE + "rounded=0;fillColor=#FFFFFF;strokeWidth=1.3;dashed=1;dashPattern=7 4;fontSize=13.5;"
E = "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#000000;strokeWidth=1.4;endArrow=block;endFill=1;endSize=7;" \
    f"fontFamily={F};fontSize=13;fontStyle=2;labelBackgroundColor=#FFFFFF;"


def v(x, y, w, h, text, style):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{esc(text)}" style="{style}" vertex="1" parent="1">'
                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def e(s, t, ex=None, en=None, label="", extra=""):
    st = E + extra
    if ex: st += f"exitX={ex[0]};exitY={ex[1]};exitDx=0;exitDy=0;"
    if en: st += f"entryX={en[0]};entryY={en[1]};entryDx=0;entryDy=0;"
    cells.append(f'<mxCell id="{nid()}" value="{esc(label)}" style="{st}" edge="1" parent="1" source="{s}" target="{t}">'
                 f'<mxGeometry relative="1" as="geometry"/></mxCell>')


X0, XR = 80, 820                 # content area (left rail occupies 10–62)
COLW, GAP = 166, 32               # four analysis columns
colx = [X0 + k * (COLW + GAP) for k in range(4)]
ABC_R = colx[2] + COLW            # right edge of parts A–C

TIERS = {1: (20, 112), 2: (176, 74), 3: (300, 228), 4: (578, 72), 5: (700, 86)}
NAMES = {1: "1  Data", 2: "2  Processing", 3: "3  Analysis", 4: "4  Validation", 5: "5  Outputs"}
for k, (y, h) in TIERS.items():
    v(10, y, 52, h, NAMES[k], S_RAIL)

# 1 Data (cylinders)
y, h = TIERS[1]
data = ["<b>Rainfall</b><br>CHIRPS · CPC<br>ERA5-Land · IMERG",
        "<b>Land surface</b><br>ERA5-Land · GloFAS<br>GRACE/GRACE-FO",
        "<b>Floods and impacts</b><br>GFD · Sentinel-1<br>WorldPop · MODIS<br>yields · NDMC",
        "<b>Checks and policy</b><br>GHCN-D · CRU · CCI<br>FLDAS · 10 policy<br>instruments"]
cyl = [v(colx[k], y, COLW, h, t, S_CYL) for k, t in enumerate(data)]

# 2 Pre-processing (above parts A–C only, leaving a free lane for the policy column)
y, h = TIERS[2]
pre = [v(colx[0], y, COLW, h, "<b>District aggregation</b><br>160 districts,<br>area weights", S_BOX),
       v(colx[1], y, COLW, h, "<b>Reference ET<sub>0</sub></b><br>FAO-56<br>Penman–Monteith", S_BOX),
       v(colx[2], y, COLW, h, "<b>Drought indices</b><br>SPI · SPEI · SSI<br>SDI · TWS-DI", S_BOX)]
for a, b in zip(pre, pre[1:]):
    e(a, b, (1, 0.5), (0, 0.5))
for k in range(3):
    e(cyl[k], pre[0] if k == 0 else (pre[1] if k == 1 else pre[2]), (0.5, 1), (0.5, 0))

# 3 Analysis: four parts, header + concise method list
y, h = TIERS[3]
heads = ["A  Paradox<br><span style=\"font-weight:normal;font-size:13px\">RQ1</span>",
         "B  Mechanisms<br><span style=\"font-weight:normal;font-size:13px\">RQ2</span>",
         "C  Synthesis<br><span style=\"font-weight:normal;font-size:13px\">RQ3</span>",
         "D  Policy review<br><span style=\"font-weight:normal;font-size:13px\">RQ4</span>"]
lists = ["• Flood-and-drought years<br>• Co-existence and<br>&nbsp;&nbsp;&nbsp;bootstrap null<br>• Transitions and LDFAI<br>• Trends: Poisson,<br>&nbsp;&nbsp;&nbsp;Mann–Kendall, FDR<br>• 2018–2025 sequence",
         "• M1 Rainfall concentration<br>• M2 Spatial mismatch<br>• M3 Runoff vs recharge:<br>&nbsp;&nbsp;&nbsp;RR, DRE, P<sub>term</sub><br>• M4 Evaporative demand:<br>&nbsp;&nbsp;&nbsp;τ, PET share<br>• M5 Storage: trend, R<sub>12</sub>",
         "• Propensity-score<br>&nbsp;&nbsp;&nbsp;matching<br>• Random forest + SHAP<br>• District typology<br>• Yield model and VCI<br>• Exposure and<br>&nbsp;&nbsp;&nbsp;provincial profiles",
         "• Ten instruments,<br>&nbsp;&nbsp;&nbsp;2010–2026<br>• Evidence from A–C<br>• Criteria C1–C6<br>• Coverage matrix<br>• Seven gaps (G1–G7)<br>• Gap → action →<br>&nbsp;&nbsp;&nbsp;indicator"]
hd, ls = [], []
for k in range(4):
    hd.append(v(colx[k], y, COLW, 58, heads[k], S_HEAD))
    ls.append(v(colx[k], y + 58, COLW, h - 58, lists[k], S_LIST))
for k in range(3):
    e(pre[2] if k == 2 else (pre[1] if k == 1 else pre[0]), hd[k], (0.5, 1), (0.5, 0))
e(cyl[3], hd[3], (0.5, 1), (0.5, 0), label="policy texts")
e(ls[2], ls[3], (1, 0.35), (0, 0.35))

# 4 Validation (parts A–C)
y, h = TIERS[4]
val = v(X0, y, ABC_R - X0, h,
        "<b>Independent validation of Parts A–C</b><br>4 rainfall datasets · 25 GHCN-Daily stations · CRU/TerraClimate PET · SPEIbase<br>"
        "CCI/FLDAS soil moisture · JPL vs CSR GRACE · CSI, POD/FAR · sensitivity · placebo · bootstrap", S_VAL)
for k in range(3):
    e(ls[k], val, (0.5, 1), ((colx[k] + COLW / 2 - X0) / (ABC_R - X0), 0), extra="dashed=1;")

# 5 Outputs (document shapes)
y, h = TIERS[5]
ow = (ABC_R - X0 - 24) / 2
o1 = v(X0, y, ow, h, "<b>Why floods fail to end drought</b><br>dominant mechanism in each district", S_DOC)
o2 = v(X0 + ow + 24, y, ow, h, "<b>Drought relief per flood</b><br>SPI → SSI → TWS-DI staircase", S_DOC)
o3 = v(colx[3], y, COLW, h, "<b>Policy gaps and actions</b><br>provinces → federal → COP31", S_DOC)
e(val, o1, ((ow / 2) / (ABC_R - X0), 1), (0.5, 0))
e(val, o2, ((ow * 1.5 + 24) / (ABC_R - X0), 1), (0.5, 0))
e(ls[3], o3, (0.5, 1), (0.5, 0))

xml = ('<mxfile host="drawio"><diagram id="fig2" name="Framework"><mxGraphModel dx="900" dy="900" grid="1" gridSize="10" '
       'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="840" pageHeight="806" '
       'background="#FFFFFF" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
OUT.write_text(xml, encoding="utf-8")
print("wrote", OUT)
for fmt, extra in (("png", ["--scale", "3"]), ("pdf", [])):
    dst = OUT.with_suffix("." + fmt)
    r = subprocess.run([str(DRAWIO), "--export", "--format", fmt, *extra, "--border", "14", "--output", str(dst), str(OUT)],
                       capture_output=True, text=True, timeout=180)
    print(fmt, r.returncode, dst.exists())
