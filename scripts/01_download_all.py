"""Download every dataset that is not already available locally (see data/README_data.md).

Run:  python scripts/01_download_all.py [product ...]
Idempotent: finished files are skipped, so it can be re-run after an interruption.
Earth Engine project: set "earth_engine_project" in config/paths.json (or $EE_PROJECT).  Output: data/raw/<product>/

Products (methodology Table I/II gaps):
  era5l_pm     ERA5-Land DAILY_AGGR net solar + net thermal radiation, u10, v10, surface pressure,
               0.1 deg, 60-79E 23-38N (same grid as the Paper 3 / Paper 8 ERA5-Land files), 1981-2025 -> FAO-56 PM ET0
  grace        GRACE/GRACE-FO JPL mascon CRI RL06.3 V04 (GEE), monthly, 0.5 deg, 2002-04 .. 2024-09 (cross-check)
  grace_csr    GRACE/GRACE-FO CSR RL06.3 mascons, 0.25 deg, 2002-04 .. latest (primary storage product)
  s1_flood     Sentinel-1 flood fraction 2022 and 2025, national, 250 m (Paper 7 rule)
  gfd          Global Flood Database: all events touching Pakistan 2000-2018 (event table + frequency/max, 250 m)
  jrc          JRC GSW occurrence, national, 250 m
  pop          WorldPop 2020 population count, national, 250 m (sum) -> flood exposure
  soil         SoilGrids clay/sand 0-30 cm, national, 1 km
  cropland     ESA WorldCover 2021 cropland fraction, national, 250 m
  terraclimate TerraClimate monthly PET + ppt, national, ~4.6 km, 1981-2024 (Table II PET benchmark)
  dem          SRTM v4 DEM, national, 1 km (study-area map)
  indices      ONI (NOAA CPC) and DMI (NOAA PSL) refresh
  cru          CRU TS 4.10 PET, precipitation, temperature, 0.5 deg monthly, 1981-2025 (Table II)
  ghcnd        GHCN-Daily precipitation, all Pakistan stations, 1981-2025 (Table II: PMD substitute)
  fldas        NASA FLDAS Noah 0.1 deg monthly soil moisture 0-100 cm and ET (Table II: GLEAM substitute)
"""
import os, sys, time, json, io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
_CFG_FILE = Path(ROOT) / "config" / "paths.json"
CFG = json.loads((_CFG_FILE if _CFG_FILE.exists() else Path(ROOT) / "config" / "paths.example.json").read_text(encoding="utf-8"))

RAW = os.path.join(ROOT, "data", "raw")
LOG = os.path.join(RAW, "_download_log.csv")
PAK = [60.8, 23.5, 77.9, 37.2]                 # national box (lon0, lat0, lon1, lat1)


def log(prod, item, status, size=0, msg=""):
    new = not os.path.exists(LOG)
    with open(LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("utc,product,item,status,bytes,message\n")
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())},{prod},{item},{status},{size},\"{str(msg)[:200]}\"\n")
    print(prod, item, status, size, msg, flush=True)


def outdir(*p):
    d = os.path.join(RAW, *p)
    os.makedirs(d, exist_ok=True)
    return d


_ee = None
def EE():
    global _ee
    if _ee is None:
        import ee
        ee.Initialize(project=os.environ.get("EE_PROJECT", CFG["earth_engine_project"]))
        _ee = ee
    return _ee


def gee_download(img, dst, region=None, scale=None, crs_transform=None, dims=None, prod="gee", tries=4):
    """Download an ee.Image as GeoTIFF via getDownloadURL (retries, atomic write)."""
    if os.path.exists(dst):
        return True
    ee = EE()
    p = {"format": "GEO_TIFF", "crs": "EPSG:4326"}
    if crs_transform is not None:
        p.update(crs_transform=crs_transform, dimensions=dims)
    else:
        p.update(region=ee.Geometry.Rectangle(region), scale=scale)
    for k in range(tries):
        try:
            url = img.getDownloadURL(p)
            r = requests.get(url, timeout=(60, 1200))
            r.raise_for_status()
            with open(dst + ".part", "wb") as f:
                f.write(r.content)
            os.replace(dst + ".part", dst)
            log(prod, os.path.basename(dst), "done", os.path.getsize(dst))
            return True
        except Exception as e:
            if k == tries - 1:
                log(prod, os.path.basename(dst), "failed", 0, e)
            time.sleep(15 * (k + 1))
    return False


def tiles(box, d):
    x0, y0, x1, y1 = box
    xs = np.arange(np.floor(x0 / d) * d, x1, d)
    ys = np.arange(np.floor(y0 / d) * d, y1, d)
    return [(round(x, 4), round(y, 4), round(x + d, 4), round(y + d, 4)) for x in xs for y in ys]


def pak_tiles(box, d):
    """Tiles of the box that intersect Pakistan (OCHA COD-AB admin0 boundary; folder set in config/paths.json)."""
    import geopandas as gpd
    from shapely.geometry import box as sbox
    p8 = Path(CFG["boundaries_yield_ndvi_project"])
    p8 = p8 if p8.is_absolute() else Path(ROOT) / p8
    pak = gpd.read_file(p8 / "data_raw" / "01_boundaries" / "pak_admin0.shp").unary_union
    return [t for t in tiles(box, d) if sbox(*t).intersects(pak)]


def tiled(prod, img, scale, d, box=PAK, workers=6, only_pakistan=False):
    od = outdir(prod)
    tl = pak_tiles(box, d) if only_pakistan else tiles(box, d)
    jobs = [(img, os.path.join(od, f"{prod}_{t[1]:05.2f}N_{t[0]:06.2f}E.tif"), list(t)) for t in tl]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: gee_download(j[0].clip(EE().Geometry.Rectangle(j[2])), j[1], region=j[2],
                                           scale=scale, prod=prod), jobs))


# ---------------------------------------------------------------------------------------------
def era5l_pm():
    """Monthly multiband GeoTIFFs on the exact ERA5-Land 0.1 deg grid (centres 60.0..79.0E, 23.0..38.0N)."""
    ee = EE()
    od = outdir("era5land_pm")
    bands = ["surface_net_solar_radiation_sum", "surface_net_thermal_radiation_sum",
             "u_component_of_wind_10m", "v_component_of_wind_10m", "surface_pressure"]
    col = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(bands)
    tr = [0.1, 0, 59.95, 0, -0.1, 38.05]
    jobs = []
    for y in range(1981, 2026):
        for m in range(1, 13):
            dst = os.path.join(od, f"era5land_pm_PAK_{y}{m:02d}.tif")
            if os.path.exists(dst):
                continue
            s = ee.Date.fromYMD(y, m, 1)
            img = col.filterDate(s, s.advance(1, "month")).toBands().toFloat()   # band = <yyyymmdd>_<var>
            jobs.append((img, dst))
    with ThreadPoolExecutor(int(os.environ.get("GEE_WORKERS", "6"))) as ex:
        list(ex.map(lambda j: gee_download(j[0], j[1], crs_transform=tr, dims="191x151", prod="era5l_pm"), jobs))
    # band-name sidecar (GeoTIFF drops names): one JSON per file written on first conversion in the notebook


def grace():
    ee = EE()
    od = outdir("grace")
    col = ee.ImageCollection("NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI").select("lwe_thickness")
    dates = col.aggregate_array("system:time_start").getInfo()
    ends = col.aggregate_array("system:time_end").getInfo()
    with open(os.path.join(od, "grace_dates.json"), "w") as f:
        json.dump({"time_start_ms": dates, "time_end_ms": ends}, f)
    img = col.toBands().toFloat()
    gee_download(img, os.path.join(od, "grace_jpl_mascon_cri_v04_PAK.tif"),
                 crs_transform=[0.5, 0, 60.0, 0, -0.5, 38.0], dims="38x30", prod="grace")


def _s1_flood(year, pre=("2021-08-01", "2021-09-30"), res=30, min_px=8):
    """Paper 7 rule: post = min of VV in the flood window, pre = median of a normal year (2021);
    dVV <= -3 dB & VV < -15 dB, JRC occurrence < 80 %, slope < 2.86 deg, >= 8 connected 30 m pixels.
    National product: res=60 m with >= 2 connected pixels (same ~7,200 m2 minimum mapping unit) to stay
    within the Earth Engine per-request memory limit."""
    ee = EE()
    win = {2022: ("2022-08-15", "2022-09-15"), 2025: ("2025-08-15", "2025-09-30")}[year]
    aoi = ee.Geometry.Rectangle(PAK)
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")).select("VV"))
    pre_i = s1.filterDate(*pre).median()
    post = s1.filterDate(*win).min()
    slope = ee.Terrain.slope(ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic()
                             .setDefaultProjection("EPSG:4326", None, 30))
    fl = post.subtract(pre_i).lte(-3).And(post.lt(-15))
    fl = fl.updateMask(gsw.unmask(0).lt(80)).updateMask(slope.lt(2.86)).unmask(0).reproject("EPSG:4326", None, res)
    fl = fl.updateMask(fl.connectedPixelCount(max(min_px, 2) + 1).gte(min_px)).unmask(0)
    valid = post.mask().And(pre_i.mask()).reproject("EPSG:4326", None, res)
    return fl, valid


def s1_flood():
    for yr in (2022, 2025):
        fl, valid = _s1_flood(yr, res=60, min_px=2)
        img = (fl.multiply(100).reduceResolution(EE().Reducer.mean(), maxPixels=64).reproject("EPSG:4326", None, 250)
               .addBands(valid.multiply(100).reduceResolution(EE().Reducer.mean(), maxPixels=64)
                         .reproject("EPSG:4326", None, 250)).rename(["flood_pct", "s1_cover_pct"]).toByte())
        tiled(f"s1_flood_{yr}", img, 250, 1.0, workers=int(os.environ.get("GEE_WORKERS", "12")), only_pakistan=True)


def gfd():
    ee = EE()
    od = outdir("gfd")
    col = (ee.ImageCollection("GLOBAL_FLOOD_DB/MODIS_EVENTS/V1")
           .filterBounds(ee.Geometry.Rectangle(PAK)).filter(ee.Filter.stringContains("cc", "PAK")))
    props = ["id", "dfo_id", "began", "ended", "cc", "dfo_main_cause", "dfo_dead", "dfo_displaced", "dfo_severity"]
    import pandas as pd
    feats = ee.FeatureCollection(col.map(lambda i: ee.Feature(None, i.toDictionary(props)))).getInfo()["features"]
    ev = pd.DataFrame([f["properties"] for f in feats])
    ev.to_csv(os.path.join(od, "gfd_events_pakistan.csv"), index=False)
    log("gfd", "gfd_events_pakistan.csv", "done", len(ev))
    perm = col.first().select("jrc_perm_water")
    fl = col.map(lambda i: i.select("flooded").updateMask(perm.Not()).unmask(0))
    img = (fl.sum().rename("n_events").addBands(fl.max().rename("ever_flooded"))
           .addBands(col.filterDate("2010-07-01", "2010-10-31").map(
               lambda i: i.select("flooded").updateMask(perm.Not()).unmask(0)).max().rename("flood_2010"))
           .toInt16())
    tiled("gfd_freq", img, 250, 3.0, workers=6)


def jrc():
    ee = EE()
    img = (ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
           .reduceResolution(ee.Reducer.mean(), maxPixels=128).reproject("EPSG:4326", None, 250).toByte())
    tiled("jrc_occurrence", img, 250, 3.0)


def pop():
    ee = EE()
    wp = (ee.ImageCollection("WorldPop/GP/100m/pop").filter(ee.Filter.eq("country", "PAK"))
          .filter(ee.Filter.eq("year", 2020)).first())
    img = (wp.unmask(0).reduceResolution(ee.Reducer.sum().unweighted(), maxPixels=128)
           .reproject("EPSG:4326", None, 250).rename("pop2020").toFloat())
    tiled("worldpop2020", img, 250, 3.0)


def soil():
    ee = EE()
    clay = ee.Image("projects/soilgrids-isric/clay_mean").select(["clay_0-5cm_mean", "clay_5-15cm_mean", "clay_15-30cm_mean"])
    sand = ee.Image("projects/soilgrids-isric/sand_mean").select(["sand_0-5cm_mean", "sand_5-15cm_mean", "sand_15-30cm_mean"])
    img = clay.reduce(ee.Reducer.mean()).rename("clay").addBands(sand.reduce(ee.Reducer.mean()).rename("sand")).toInt16()
    gee_download(img, os.path.join(outdir("soilgrids"), "soilgrids_clay_sand_0_30cm_PAK_1km.tif"),
                 region=PAK, scale=1000, prod="soil")


def cropland():
    ee = EE()
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    # 10 m -> 250 m needs ~625 input pixels per output cell: two-step mean (10 -> 50 m -> 250 m)
    c50 = wc.eq(40).multiply(100).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject("EPSG:4326", None, 50)
    img = c50.reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject("EPSG:4326", None, 250).rename("cropland_pct").toByte()
    tiled("worldcover_cropland", img, 250, 1.0)


def terraclimate():
    ee = EE()
    od = outdir("terraclimate")
    col = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE").select(["pet", "pr"])
    jobs = []
    for y in range(1981, 2026):
        dst = os.path.join(od, f"terraclimate_pet_pr_PAK_{y}.tif")
        sub = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        jobs.append((y, sub, dst))
    def run(j):
        y, sub, dst = j
        if os.path.exists(dst):
            return
        try:
            n = sub.size().getInfo()
        except Exception as e:
            log("terraclimate", y, "failed", 0, e); return
        if n == 0:
            log("terraclimate", y, "not_available", 0, "year not yet in GEE catalog"); return
        gee_download(sub.toBands().toFloat(), dst, region=PAK, scale=4638.3, prod="terraclimate")
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(run, jobs))


def dem():
    ee = EE()
    od = outdir("dem")
    # national basemap: SRTM 90 m (CGIAR v4) resampled by the GEE mean pyramid to 1 km
    gee_download(ee.Image("CGIAR/SRTM90_V4").select("elevation").toInt16(),
                 os.path.join(od, "srtm_dem_PAK_1km.tif"), region=PAK, scale=1000, prod="dem")


def speibase():
    """SPEIbase v2.11 (CSIC, GEE CSIC/SPEI/2_11), SPEI-03 and SPEI-12, 0.5 deg monthly, 1981 - latest (Table II benchmark)."""
    ee = EE()
    od = outdir("speibase")
    col = ee.ImageCollection("CSIC/SPEI/2_11").filterDate("1981-01-01", "2026-01-01")
    dates = col.aggregate_array("system:time_start").getInfo()
    with open(os.path.join(od, "speibase_dates.json"), "w") as f:
        json.dump({"time_start_ms": dates}, f)
    for b in ("SPEI_03_month", "SPEI_12_month"):          # one file per scale (GEE limit 1024 bands)
        gee_download(col.select(b).toBands().toFloat(), os.path.join(od, f"speibase_v211_{b}_PAK.tif"),
                     crs_transform=[0.5, 0, 60.0, 0, -0.5, 38.0], dims="38x30", prod="speibase")


def indices():
    od = outdir("indices")
    for name, url in [("oni.ascii.txt", "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"),
                      ("dmi.had.long.data", "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data")]:
        dst = os.path.join(od, name)
        try:
            r = requests.get(url, timeout=60); r.raise_for_status()
            open(dst, "wb").write(r.content); log("indices", name, "done", len(r.content))
        except Exception as e:
            log("indices", name, "failed", 0, e)


PRODUCTS = {"indices": indices, "grace": grace, "speibase": speibase, "soil": soil, "dem": dem, "jrc": jrc, "pop": pop,
            "cropland": cropland, "gfd": gfd, "terraclimate": terraclimate,
            "s1_flood": s1_flood, "era5l_pm": era5l_pm}

# ------------------------------------------------------------------ added in the national revision
def _http(url, dst, prod, tries=5):
    """Stream a public HTTPS file to disk (standard certificate verification, atomic write)."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                tmp = dst + ".part"
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(1 << 20):
                        f.write(ch)
            os.replace(tmp, dst)
            log(prod, os.path.basename(dst), "done", os.path.getsize(dst))
            return dst
        except Exception as e:
            log(prod, os.path.basename(dst), f"retry{k}", 0, e)
            time.sleep(10 * (k + 1))
    raise RuntimeError(url)


def _http_ranged(url, dst, prod, workers=24, chunk=1 << 20):
    """Parallel HTTP range download for slow servers (each range retried; standard certificate verification)."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    n = int(requests.head(url, timeout=120).headers["content-length"])
    parts = os.path.join(os.path.dirname(dst), "_parts_" + os.path.basename(dst))
    os.makedirs(parts, exist_ok=True)
    def get(i):
        f = os.path.join(parts, f"{i:06d}")
        a, b = i * chunk, min(n, (i + 1) * chunk) - 1
        if os.path.exists(f) and os.path.getsize(f) == b - a + 1:
            return
        for k in range(8):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=600)
                if r.status_code == 206 and len(r.content) == b - a + 1:
                    open(f, "wb").write(r.content); return
            except Exception:
                pass
            time.sleep(5 * (k + 1))
        raise RuntimeError(f"range {i} failed")
    nchunks = (n + chunk - 1) // chunk
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, range(nchunks)))
    with open(dst + ".part", "wb") as fo:
        for i in range(nchunks):
            fo.write(open(os.path.join(parts, f"{i:06d}"), "rb").read())
    assert os.path.getsize(dst + ".part") == n
    os.replace(dst + ".part", dst)
    import shutil; shutil.rmtree(parts)
    log(prod, os.path.basename(dst), "done", n)
    return dst


def grace_csr():
    """CSR GRACE/GRACE-FO RL06.3 mascons (0.25 deg, 2002-04 onward, updated 2026-11): the full-record TWS."""
    od = outdir("grace_csr")
    base = "https://download.csr.utexas.edu/outgoing/grace/RL0603_mascons/"
    for f in ["CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc", "CSR_GRACE_GRACE-FO_RL06_Mascons_v02_LandMask.nc"]:
        _http_ranged(base + f, os.path.join(od, f), "grace_csr")


def cru():
    """CRU TS 4.10 PET and precipitation, 0.5 deg monthly, 1901-2025, subset to Pakistan (Table II)."""
    import gzip, shutil, xarray as xr
    od = outdir("cru_ts410")
    base = "https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10"
    for v in ["pet", "pre"]:
        dst = os.path.join(od, f"cru_ts4.10.1981.2025.{v}_PAK.nc")
        if os.path.exists(dst):
            continue
        gz = _http(f"{base}/{v}/cru_ts4.10.1901.2025.{v}.dat.nc.gz", os.path.join(od, f"_{v}.nc.gz"), "cru")
        nc = gz[:-3]
        with gzip.open(gz, "rb") as fi, open(nc, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        with xr.open_dataset(nc) as ds:
            sub = ds[[v]].sel(lon=slice(60, 78.5), lat=slice(23, 38), time=slice("1981-01-01", "2025-12-31")).load()
        sub.to_netcdf(dst)
        os.remove(nc); os.remove(gz)
        log("cru", os.path.basename(dst), "done", os.path.getsize(dst))


def ghcnd():
    """GHCN-Daily precipitation for every Pakistan station (Table II: PMD substitute for point validation)."""
    import pandas as pd
    od = outdir("ghcnd_prcp")
    inv = os.path.join(od, "ghcnd-stations.txt")
    _http("https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt", inv, "ghcnd")
    st = [l for l in open(inv, encoding="utf8", errors="ignore") if l.startswith("PK")]
    rows = []
    for l in st:
        sid, lat, lon, name = l[0:11], float(l[12:20]), float(l[21:30]), l[41:71].strip()
        rows.append((sid, lat, lon, name))
        gz = os.path.join(od, f"{sid}.csv.gz")
        try:
            _http(f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{sid}.csv.gz", gz, "ghcnd", tries=2)
        except Exception as e:
            log("ghcnd", sid, "failed", 0, e)
    pd.DataFrame(rows, columns=["station", "lat", "lon", "name"]).to_csv(os.path.join(od, "stations_PK.csv"), index=False)
    out = []
    for sid, lat, lon, name in rows:
        gz = os.path.join(od, f"{sid}.csv.gz")
        if not os.path.exists(gz):
            continue
        d = pd.read_csv(gz, header=None, usecols=[0, 1, 2, 3, 5], names=["station", "date", "elem", "value", "qflag"], dtype={"qflag": str})
        d = d[(d.elem == "PRCP") & d.qflag.isna()]
        d["date"] = pd.to_datetime(d.date.astype(str), format="%Y%m%d")
        d = d[(d.date >= "1981-01-01") & (d.date <= "2025-12-31")]
        d["prcp_mm"] = d.value / 10.0
        out.append(d[["station", "date", "prcp_mm"]])
    pd.concat(out).to_parquet(os.path.join(od, "ghcnd_prcp_PK_1981_2025.parquet"))
    log("ghcnd", "ghcnd_prcp_PK_1981_2025.parquet", "done", 0, f"{len(rows)} stations")


def fldas():
    """NASA FLDAS Noah 0.1 deg monthly root-zone soil moisture (0-100 cm) and ET, 1982-2025.
    Independent land-surface-model check of soil-moisture relief/decay, substituting for GLEAM v3/v4,
    whose SFTP server requires a registered account."""
    ee = EE()
    od = outdir("fldas")
    col = ee.ImageCollection("NASA/FLDAS/NOAH01/C/GL/M/V001")
    for y in range(1982, 2026):
        dst = os.path.join(od, f"fldas_{y}.tif")
        if os.path.exists(dst):
            continue
        c = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
        n = c.size().getInfo()
        if n == 0:
            log("fldas", y, "missing", 0, "no images"); continue
        def f(i):
            i = ee.Image(i)
            sm = i.select("SoilMoi00_10cm_tavg").multiply(100).add(i.select("SoilMoi10_40cm_tavg").multiply(300))                   .add(i.select("SoilMoi40_100cm_tavg").multiply(600)).divide(1000).rename("sm100")
            return sm.addBands(i.select("Evap_tavg").multiply(86400).rename("et_mm_d"))
        img = ee.ImageCollection(c.map(f)).toBands().toFloat()
        gee_download(img, dst, crs_transform=[0.1, 0, 60.0, 0, -0.1, 38.0], dims="190x150", prod="fldas")


PRODUCTS.update({"grace_csr": grace_csr, "cru": cru, "ghcnd": ghcnd, "fldas": fldas})


if __name__ == "__main__":
    todo = sys.argv[1:] or list(PRODUCTS)
    for p in todo:
        print(f"===== {p}", flush=True)
        try:
            PRODUCTS[p]()
        except Exception as e:
            log(p, "-", "failed", 0, e)
    print("FINISHED", todo, flush=True)
