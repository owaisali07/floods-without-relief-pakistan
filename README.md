# Floods Without Relief: Why Pakistan Remains in Drought Despite Recurrent Floods

Code and derived data for the article:

> Ali, O., Iqbal, M.S., Muhammad, W. *Floods Without Relief: Why Pakistan Remains in Drought Despite Recurrent Floods.* Submitted to *Climate Risk Management* (Elsevier), 2026.

The study asks why floods fail to end drought across all **160 districts of Pakistan** in **1981–2025**, and whether national and provincial flood and drought policies address the reasons. It combines four rainfall datasets, ERA5-Land, GloFAS river discharge, GRACE/GRACE-FO water storage (to September 2026) and Sentinel-1 flood maps, and reviews ten policy instruments against the evidence.

## Key results

- 89% of wet episodes were followed by drought within 30 months, and Kharif-flood → Rabi-drought alternations rose by about a third per decade.
- Six months after heavy rain that began in drought:

  | Drought type | Share that had ended |
  |---|---|
  | Meteorological | 56% |
  | Soil-moisture | 40% |
  | Storage | 12% |

- Storage declined by 4.3 mm yr⁻¹ in 141 districts, and the GRACE pulses of the 2010, 2022 and 2025 floods all vanished within a year.
- Rainfall concentration limits relief in 85 districts of the Indus plains and Balochistan, and evaporative demand in 39 northern districts.

## Repository structure

```text
config/paths.example.json      input-folder and Earth Engine settings (copy to config/paths.json)
scripts/01_download_all.py     downloads every dataset not available locally (Earth Engine, CSR, CRU, NOAA)
scripts/02_build_notebook.py   assembles the notebook from notebooks/src and optionally executes it
scripts/make_flowchart_drawio.py  Figure 1 (analytical framework) as a draw.io diagram
scripts/make_graphical_abstract.py graphical abstract from the derived results
notebooks/src/p01–p06          notebook source in six stages (jupytext percent format)
notebooks/floods_without_relief_analysis.ipynb   the executed analysis notebook (all outputs)
data/README_data.md            every dataset: variables, resolution, period, source, licence, gaps
data/derived/                  district, provincial and validation tables; key_numbers.json
figures/, maps/                all figures and maps at 300 dpi
docs/figure_index.md           manuscript figure numbers → files
```

## Notebook stages

| Stage | Content |
|---|---|
| p01 | Environment, data inventory, district aggregation, FAO-56 Penman–Monteith ET0 |
| p02 | SPI, SPEI, SSI, SDI and TWS-DI indices; Part A (flood-and-drought years, co-existence, transitions, LDFAI, trends) |
| p03 | The 2018–2025 sequence; mechanisms M1 (concentration) and M2 (mismatch) |
| p04 | Mechanisms M3 (runoff vs recharge), M4 (evaporative demand) and M5 (storage) |
| p05 | Part C (matching, random forest + SHAP, yield model, VCI, LISA) and validation |
| p06 | Provincial profiles, district master table and all figures and maps |

## Reproducing the analysis

1. **Environment.** Python 3.12. Create the environment with `conda env create -f environment.yml` or `pip install -r requirements.txt`. Authenticate Earth Engine once with `earthengine authenticate`.
2. **Configuration.** Copy `config/paths.example.json` to `config/paths.json`. Set your Earth Engine project, and the folders that hold the pre-processed inputs listed in `data/README_data.md`: district rainfall series, ERA5-Land daily aggregates, OCHA boundaries, MODIS NDVI, the wheat-yield panel, PMD bulletins and ESA CCI soil moisture.
3. **Download.** Run `python scripts/01_download_all.py`. Downloads are idempotent, about 5 GB in total.
4. **Analysis.** Run `python scripts/02_build_notebook.py --execute`. The first run takes about an hour; intermediate results are cached in `data/processed/`.

All figures, maps, tables and the key numbers quoted in the article are regenerated in `figures/`, `maps/` and `data/processed/`. A fixed random seed (20261123) is used throughout.

## Data

All input datasets are openly available from their providers (see `data/README_data.md` for links and licences). Raw inputs are not redistributed here.

| Folder or file | Content |
|---|---|
| `data/derived/Table_S1_district_master.*` | Every hazard, mechanism, typology and exposure metric for the 160 districts |
| `data/derived/Table_provincial_profiles.csv` | Area-weighted summaries for the seven provinces and territories |
| `data/derived/key_numbers.json` | Every number quoted in the manuscript |

## Licence

- **Code:** MIT licence (`LICENSE`).
- **Derived data and figures:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Input datasets:** the licences of their providers.

## Citation

Please cite the article (details will be added on publication) and this repository (`CITATION.cff`).

## Use of AI tools

The analysis code was written with the assistance of an AI assistant (Claude, Anthropic). It was reviewed, executed and verified by the authors.
