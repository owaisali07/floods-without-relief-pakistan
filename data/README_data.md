# Paper 9 – Data README

*Floods Without Relief: Why Pakistan Remains in Drought Despite Recurrent Floods. A national analysis of all 160 districts of Pakistan, 1981–2025.*

Every dataset used by `notebooks/Paper9_analysis.ipynb` is listed below.

- **"Existing"** datasets are read in place from the input folders configured in `config/paths.json`. They are not copied.
- **"Downloaded"** datasets were fetched for this paper by `scripts/01_download_all.py` into `data/raw/<product>/`.
- Every download is logged with a UTC timestamp and byte size in `data/raw/_download_log.csv`.

## 1. Command to (re)download everything

```powershell
# one-time: Earth Engine authentication (set earth_engine_project in config/paths.json)
python -m pip install earthengine-api pymannkendall
earthengine authenticate
# all products (idempotent; finished files are skipped)
python scripts/01_download_all.py
# or one product at a time, e.g.
python scripts/01_download_all.py era5l_pm grace_csr s1_flood cru ghcnd fldas
```

The notebook's §1 cell calls the same script, so running the notebook top to bottom also downloads anything that is missing.

## 2. Datasets

### 2.1 Existing datasets (read in place)

| # | Dataset | Variables | Resolution | Period | Local path | Licence | Reference |
|---|---|---|---|---|---|---|---|
| E1 | District daily rainfall (CHIRPS v2.0, CPC Unified, ERA5-Land, IMERG V07), 160 OCHA districts, area-weighted | precipitation | district / daily | 1981–2025 (IMERG 2000-06–) | `<input-folder>` | CHIRPS: public domain; CPC: NOAA public domain; ERA5-Land: Copernicus licence (CC BY 4.0); IMERG: NASA open data | Funk 2015; Chen 2008; Muñoz-Sabater 2021; Huffman 2023 |
| E2 | ERA5-Land daily aggregates | Tmax, Tmin, T2m, precipitation | 0.1° / daily | 1950-01 – 2026-09 (1981–2025 used) | `<input-folder>` | Copernicus licence | Muñoz-Sabater 2021 |
| E3 | ERA5-Land daily aggregates | 2 m dew point; swvl1–2 | 0.1° / daily | 1980–2025 | `<input-folder>` | Copernicus licence | Muñoz-Sabater 2021 |
| E4 | ERA5-Land 00 UTC | swvl1–3 (0–100 cm), runoff | 0.1° / daily | 1979–2025 | `<input-folder>` | Copernicus licence | Muñoz-Sabater 2021 |
| E5 | GloFAS-ERA5 v4 discharge at Tarbela, Nowshera, Mangla, Marala, Panjnad, Guddu, Sukkur and Kotri | discharge | 0.05° cell / daily | 1984–2025 | `<input-folder>` | CEMS, CC BY 4.0 | Harrigan 2020 |
| E8 | OCHA COD-AB Pakistan admin 0–3 (160 districts) | boundaries | vector | 2022 | `<input-folder>` | CC BY-IGO | OCHA 2022 |
| E9 | MODIS MOD13Q1 NDVI/EVI over district cropland (WorldCover class 40) | NDVI | district / 16-day | 2000–2025 | `<input-folder>` | NASA open data | Didan 2021 |
| E10 | District wheat-yield panel (PBS, provincial Crop Reporting Services) | area, production, yield | district / annual | 1982–2025 | `<input-folder>` | Government statistics (public) | PBS; CRS |
| E11 | PMD National Drought Monitoring Centre bulletins (Wayback Machine copies, 399 PDFs) | declared drought (text) | monthly / fortnightly | 2020-10 – 2026-03 | `<input-folder>` | PMD public documents | PMD-NDMC |
| E12 | Census 2023 district population; SRTM district elevation | population, elevation | district | 2023 | `<input-folder>`, `...\elevation\` | PBS public; SRTM public | PBS 2023 |
| E13 | C3S/ESA CCI soil moisture COMBINED, monthly, CDR v202505 (global zips) | surface soil moisture | 0.25° / monthly | 1981–2024 | `<input-folder>` (Paper 6 download) | Copernicus licence | Dorigo 2017 |

### 2.2 Downloaded for Paper 9

| # | Product (`data/raw/…`) | Variables | Resolution | Period | Source / access | Licence | Role in the methodology |
|---|---|---|---|---|---|---|---|
| D1 | `era5land_pm/` (540 monthly GeoTIFFs, 155–155 bands = days × 5) | net solar and net thermal radiation (daily sums), u10, v10, surface pressure | 0.1° (ERA5-Land grid, centres 60–79°E, 23–38°N) / daily | 1981-01 – 2025-12 | GEE `ECMWF/ERA5_LAND/DAILY_AGGR` | Copernicus licence | FAO-56 Penman–Monteith ET0 → SPEI; M4 |
| D2 | `grace_csr/` | lwe_thickness (TWS anomaly) | 0.25° mascon grid / monthly | 2002-04 – 2026-09 | CSR RL06.3 mascons, `download.csr.utexas.edu/outgoing/grace/RL0603_mascons/` (release of 2026-11-09; parallel HTTPS range download with standard certificate verification) | public (cite Save et al. 2016) | **primary** storage product: M5, TWS-DI, storage-level termination; covers the 2010, 2022 and 2025 floods |
| D2b | `grace/` | lwe_thickness (TWS anomaly) | 0.5° / monthly | 2002-04 – 2024-09 | GEE `NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI` (JPL RL06.3 V04) | NASA open data | cross-check of CSR (§12.6) |
| D3 | `s1_flood_2022/`, `s1_flood_2025/` (119 one-degree tiles per year intersecting Pakistan) | flood % per 250 m cell, S1 coverage % | 250 m (from 60 m processing) | post-flood windows 15 Aug–15 Sep 2022 and 15 Aug–30 Sep 2025 | GEE `COPERNICUS/S1_GRD`. The Paper 7 change-detection rule is used: pre = Aug–Sep 2021 median; ΔVV ≤ −3 dB and VV < −15 dB; JRC occurrence < 80 %; slope < 2.86°. The national product is processed at 60 m with ≥ 2 connected pixels, which keeps the same ≈ 7,200 m² minimum mapping unit as ≥ 8 pixels at 30 m. This was needed because processing 1° tiles at 30 m exceeded the Earth Engine per-request memory limit | Copernicus free and open | flood months (Part A), M2, PSM, exposure |
| D5 | `gfd/gfd_events_pakistan.csv`, `gfd_freq/` | event table; number of events, ever flooded, 2010 flood | 250 m | 2000–2018 | GEE `GLOBAL_FLOOD_DB/MODIS_EVENTS/V1` (cc contains PAK; JRC permanent water removed) | CC BY-NC 4.0 | flood months 2010, flood frequency |
| D6 | `jrc_occurrence/` | surface-water occurrence % | 250 m | 1984–2021 | GEE `JRC/GSW1_4/GlobalSurfaceWater` | CC BY 4.0 (JRC) | permanent-water masking, maps |
| D7 | `worldpop2020/` | population count | 250 m (unweighted sum of 100 m cells) | 2020 | GEE `WorldPop/GP/100m/pop` | CC BY 4.0 | flood exposure (loss & damage framing). The unweighted 250 m sum over-counts absolute totals (≈ 2×), so it is used only for the within-district distribution of people relative to flood water. Absolute counts are scaled to the WorldPop 2020 district totals in `Paper 3\...\population\worldpop2020_district.csv` (198.9 M) |
| D8 | `soilgrids/` | clay and sand, 0–30 cm mean | 1 km | static | GEE `projects/soilgrids-isric/*` | CC BY 4.0 | M3 covariate |
| D9 | `worldcover_cropland/` | cropland fraction (class 40) | 250 m | 2021 | GEE `ESA/WorldCover/v200` | CC BY 4.0 | M3 covariate, PSM |
| D10 | `terraclimate/` | PET, precipitation | ~4.6 km / monthly | 1981–2024 | GEE `IDAHO_EPSCOR/TERRACLIMATE` | CC0 | Table II independent PET |
| D11 | `speibase/` | SPEI-03, SPEI-12 | 0.5° / monthly | 1981–2023 | GEE `CSIC/SPEI/2_11` (SPEIbase v2.11) | ODbL | Table II SPEI benchmark |
| D12 | `dem/` | elevation | 1 km (SRTM v4, national) | static | GEE `CGIAR/SRTM90_V4` | CGIAR-CSI (non-commercial) | study-area map |
| D13 | `indices/` | ONI, DMI | monthly | 1950–2026 | NOAA CPC `oni.ascii.txt`; NOAA PSL `dmi.had.long.data` | public domain | drivers (context) |
| D14 | `cru_ts410/` | PET (Penman–Monteith), precipitation | 0.5° / monthly | 1981–2025 | CRU TS 4.10, `crudata.uea.ac.uk` (subset to 60–78.5°E, 23–38°N) | Open Government Licence (cite Harris et al. 2020) | Table II: independent PET and CRU-based SPEI-3 |
| D15 | `ghcnd_prcp/` | daily precipitation; 27 of the 35 Pakistan stations in the inventory have data | station / daily | 1981–2025 | NOAA NCEI GHCN-Daily `by_station` files (quality-flagged values removed) | public domain | Table II: point validation in place of restricted PMD records |
| D16 | `fldas/` | root-zone soil moisture 0–100 cm (thickness-weighted), evapotranspiration | 0.1° / monthly | 1982–2025 | GEE `NASA/FLDAS/NOAH01/C/GL/M/V001` | NASA open data (cite McNally et al. 2017) | Table II: independent soil-moisture check (GLEAM substitute) |

### 2.3 Datasets that could not be obtained, and their substitutes (no results invented)

| Dataset | Why it is missing | Consequence / substitute |
|---|---|---|
| GLEAM v3/v4 evaporation and root-zone soil moisture (Table II) | distributed only through an SFTP server that requires a registered account | NASA FLDAS Noah root-zone soil moisture (D16) and ESA CCI (E13) are the independent soil-moisture checks |
| ESA CCI soil moisture 2025 | not in the Paper 6 archive (CDR v202505 ends 2024) | CCI validation covers 1981–2024; FLDAS covers 2025 |
| TerraClimate 2025, SPEIbase after 2023 | not yet released in the GEE catalogue | these benchmarks end in 2024 and 2023; CRU TS 4.10 covers 2025 |
| PMD station records, WAPDA/IRSA gauge inflows, PCRWR groundwater wells | require formal requests (not public) | GHCN-Daily (D15), GloFAS-ERA5 (E5) and GRACE (D2) are used instead, as Table II of the methodology specifies |
| EM-DAT losses; NDMA district damage tables 2025 | registration / unpublished at district level | loss and damage are discussed from the published PDNA 2022 national totals (cited), plus mapped exposure (D3 × D7) |

The GRACE gap flagged in the first version (no data after 2024-09) is closed: the CSR RL06.3 mascons extend to 2026-09 and are the primary storage product.

## 3. Processing notes

- **District aggregation:** each grid cell is weighted by its intersection area with the district polygon × cos(latitude). The weights are cached in `data/processed/weights_*.npz`. Where fewer than half of a district's cells are valid (only coastal Korangi, whose ERA5-Land cells are masked as sea), polygons buffered by 1.5 grid cells are used, so all 160 districts receive values. 250 m rasters are aggregated by rasterising district ids onto the tile grid.
- **ET0:** FAO-56 Penman–Monteith, computed on the 0.1° grid before aggregation (Rn = ERA5-Land net shortwave + net longwave; u2 from the daily-mean 10 m wind vector; ea from the dew point). Hargreaves is the sensitivity variant.
- **Index baseline:** 1985–2014 for every index except TWS-DI, which is referenced to the full CSR GRACE record (2002-04 – 2026-09) because GRACE starts in 2002.
- **GRACE gap:** the 2017-07 – 2018-05 gap is filled with seasonal climatology plus linear interpolation, and flagged.
- **Barrage commands:** the barrage → served-district lists (M2) are approximations from IRSA/WAPDA canal-command maps and are listed in the notebook (§3.1).
- **NDMC declarations:** these are parsed heuristically from the bulletin text (district names and regional terms in drought sentences), so validation against them is indicative.
