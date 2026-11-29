# -*- coding: utf-8 -*-
"""E19: Q3 peak-stage scenario for the Hengzhou flood.

Source of the peak stage
------------------------
Nanning Hydrological Center, red warning 2026-07-07 12:21: the Yu River reach
through Hengzhou city will exceed the 54.2 m warning stage by about 1.8 m, i.e.
a peak near 56.0 m on the 85 datum.  The DEM channel surface is flattened at
43.50 m, so the peak uplift is 12.5 m.  No Sentinel-1 pass exists on 6 July;
both available passes (4 and 16 July) bracket the peak.

Outputs
-------
results/e19_q3_peak_scenario.json   stage-area curve, peak area, interval
peak_scenario_hengzhou.tif          peak new-inundation mask (10 m, EPSG:32649)
figures/fig_q3_peak_stage.pdf       stage-area curve with observed points
"""
import json
import os
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import reproject, Resampling
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(os.path.dirname(HERE), "data")
DEM = os.path.join(DATA, "collected", "公开数据", "DEM_clip", "DEM_Hengzhou_30m_mosaic.tif")
BND = os.path.join(DATA, "collected", "公开数据", "Boundary", "Hengzhou_boundary.geojson")
W0_OUT = os.path.join(ROOT, "output", "q3_w0.tif")
W0_DER = os.path.join(DATA, "derived", "q3_w0.tif")
W0 = W0_DER if os.path.exists(W0_DER) else W0_OUT

H0 = 43.50                 # DEM-flattened channel surface, m
DH_PEAK = 12.50            # 56.0 m peak minus 43.50 m
WARNING = 54.20
PEAK = 56.00
OBS = {"2026-07-04": 24.53, "2026-07-16": 26.90}

with rasterio.open(W0) as w:
    wt, wcrs, shape = w.transform, w.crs, (w.height, w.width)
    w0 = w.read(1)

with rasterio.open(DEM) as d:
    dem = d.read(1).astype("float32")
    src_transform, src_crs = d.transform, d.crs

dem_u = np.full(shape, np.nan, "float32")
reproject(dem, dem_u, src_transform=src_transform, src_crs=src_crs,
          dst_transform=wt, dst_crs=wcrs, resampling=Resampling.bilinear,
          src_nodata=None, dst_nodata=np.nan)

bnd = gpd.read_file(BND).to_crs(wcrs)
inside = geometry_mask(bnd.geometry, out_shape=shape, transform=wt, invert=True)
px_km2 = abs(wt.a * wt.e) / 1e6
land = inside & (w0 == 0) & np.isfinite(dem_u)

# ---- stage-area curve -------------------------------------------------------
dhs = np.arange(0.0, 15.01, 0.25)
areas = np.array([(land & (dem_u <= H0 + dh)).sum() * px_km2 for dh in dhs])

def area_at(dh):
    return float(np.interp(dh, dhs, areas))

peak_area = area_at(DH_PEAK)
lo_area = area_at(DH_PEAK - 0.5)   # 55.5 m
hi_area = area_at(DH_PEAK + 0.5)   # 56.5 m

# ---- back-solve the stage each observed pass implies ------------------------
obs_stage = {}
for tag, a in OBS.items():
    idx = np.searchsorted(areas, a)
    dh = float(np.interp(a, areas, dhs))
    obs_stage[tag] = {"A_new_km2": a, "uplift_m": round(dh, 2),
                      "stage_85_m": round(H0 + dh, 2)}

# ---- peak mask --------------------------------------------------------------
peak = (land & (dem_u <= H0 + DH_PEAK))
with rasterio.open(os.path.join(ROOT, "peak_scenario_hengzhou.tif"), "w",
                   driver="GTiff", height=shape[0], width=shape[1], count=1,
                   dtype="uint8", crs=wcrs, transform=wt, compress="lzw") as out:
    out.write(peak.astype("uint8"), 1)

# ---- zone-level shares, reusing the Q4 units --------------------------------
units_path = os.path.join(ROOT, "q4_units.geojson")
zone_out = {}
if os.path.exists(units_path):
    units = gpd.read_file(units_path).to_crs(wcrs)
    name_col = next((c for c in units.columns
                     if c.lower() in ("zone", "town", "name", "unit_name")), None)
    rows = []
    for _, u in units.iterrows():
        m = geometry_mask([u.geometry], out_shape=shape, transform=wt, invert=True) & inside
        n_unit = int(m.sum())
        n_flood = int((m & peak).sum())
        rows.append({"name": str(u[name_col]) if name_col else str(u.name),
                     "area_km2": round(n_unit * px_km2, 3),
                     "flood_km2": round(n_flood * px_km2, 3),
                     "share": round(n_flood / n_unit, 4) if n_unit else 0.0})
    zone_out = sorted(rows, key=lambda x: -x["flood_km2"])[:12]

# ---- figure -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(H0 + dhs, areas, lw=1.8, color="#1f4e79", label="Yu River stage-area curve (DEM)")
ax.axvline(WARNING, ls=":", lw=1.0, color="#7f7f7f")
ax.text(WARNING + 0.05, 14, "warning 54.2 m", rotation=90, fontsize=7, color="#7f7f7f")
ax.axvline(PEAK, ls="--", lw=1.2, color="#c00000")
ax.scatter([PEAK], [peak_area], s=60, zorder=6, color="#c00000")
ax.annotate(f"peak 56.0 m\n{peak_area:.1f} km$^2$", (PEAK, peak_area),
            xytext=(PEAK - 4.9, peak_area - 24), fontsize=7.5, color="#c00000")
ax.fill_between([PEAK - 0.5, PEAK + 0.5], [lo_area] * 2, [hi_area] * 2,
                color="#c00000", alpha=0.12, lw=0)
ax.axhline(26.90, ls="-", lw=0.9, color="#404040")
ax.text(43.8, 30.5, "16 July observation 26.90 km$^2$\n(composite: 62% north of northing 2520 km,\ndriven by tributaries and reservoir overtopping)",
        fontsize=6.6, color="#404040", va="bottom")
ax.set_xlabel("Water stage, Yu River at Hengzhou (85 datum, m)")
ax.set_ylabel("New inundation area (km$^2$)")
ax.set_title("Floodplain area flooded by the Yu River stage", fontsize=8.5, pad=6)
ax.set_xlim(43.5, 58.0)
ax.set_ylim(0, 140)
ax.legend(fontsize=7, frameon=False, loc="upper left")
ax.tick_params(labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "fig_q3_peak_stage.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "fig_q3_peak_stage.png"), dpi=220)

# ---- json -------------------------------------------------------------------
out = {
    "meta": {"source": "Nanning Hydrological Center red warning, 2026-07-07 12:21",
             "warning_stage_m": WARNING, "peak_stage_m": PEAK,
             "dem_channel_surface_m": H0, "peak_uplift_m": DH_PEAK,
             "area_method": "inside Hengzhou boundary, W0==0, DEM <= H0 + uplift"},
    "peak": {"A_new_km2": round(peak_area, 2),
             "interval_km2": [round(lo_area, 2), round(hi_area, 2)],
             "interval_stage_m": [PEAK - 0.5, PEAK + 0.5]},
    "observed_backsolve": obs_stage,
    "observed_areas": OBS,
    "ratio_peak_to_observed": round(peak_area / 26.90, 2),
    "stage_area_curve": {"stage_m": [round(H0 + x, 2) for x in dhs],
                         "area_km2": [round(float(a), 2) for a in areas]},
    "top_zones_by_peak_flood": zone_out,
}
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, "results", "e19_q3_peak_scenario.json"), "w",
                    encoding="utf-8"), indent=1, ensure_ascii=False)

print(f"peak area   : {peak_area:.2f} km2  [{lo_area:.2f}, {hi_area:.2f}]")
print(f"ratio to 16 July observation: {peak_area / 26.90:.2f}")
for k, v in obs_stage.items():
    print(k, v)
print("\ntop zones:")
for z in zone_out[:8]:
    print(f"  {z['name']:<14} flood {z['flood_km2']:7.2f} km2  share {z['share']:.3f}")
