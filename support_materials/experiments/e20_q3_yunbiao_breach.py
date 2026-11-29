# -*- coding: utf-8 -*-
"""E20: Liulan reservoir breach scenario for Yunbiao town.

Physics
-------
Broad-crested weir at the breach: Q = C b h^1.5, C = 1.7 (SI), breach width
b = 110 m (stabilised 15:00 on 6 July), overtopping head h = 2.0-3.0 m.
Q_peak = 480-1130 m3/s, nominal 730 m3/s at h = 2.5 m.

Manning normal depth on the downstream channel (width b_c = 40 m,
slope S = 25 m / 13.3 km = 1.9 per mille, n = 0.035):
    d = (Q n / (b_c S^0.5))^0.6 = 4.9 m at Q = 730 m3/s.

Local stage = valley-floor elevation + d, applied inside the Yunbiao zone.
A volume check is reported but not used to set the stage: the downstream
valley is wide, so a static-volume closure would put the whole 40 Mm3
release under half a metre of water, which is not how a breach wave behaves.

Outputs
-------
results/e20_q3_yunbiao_breach.json
figures/fig_q3_yunbiao_breach.pdf/.png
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
F04_DER = os.path.join(DATA, "derived", "q3_newflood_0704.tif")
F16_DER = os.path.join(DATA, "derived", "q3_newflood_0716.tif")
F04 = F04_DER if os.path.exists(F04_DER) else os.path.join(ROOT, "q3_newflood_0704.tif")
F16 = F16_DER if os.path.exists(F16_DER) else os.path.join(ROOT, "q3_newflood_0716.tif")
UNITS = os.path.join(ROOT, "q4_units.geojson")

C_WEIR, B_BREACH = 1.70, 110.0
B_CHAN, S_CHAN, N_MAN = 40.0, 0.0019, 0.035
HEADS = (2.0, 2.5, 3.0)

def q_peak(h):
    return C_WEIR * B_BREACH * h ** 1.5

def normal_depth(q):
    return (q * N_MAN / (B_CHAN * S_CHAN ** 0.5)) ** 0.6

qs = {h: q_peak(h) for h in HEADS}
ds = {h: normal_depth(q) for h, q in qs.items()}
print("weir Q (m3/s):", {k: round(v) for k, v in qs.items()})
print("normal depth (m):", {k: round(v, 2) for k, v in ds.items()})

with rasterio.open(F04) as a:
    f4 = a.read(1); wt, crs, shape = a.transform, a.crs, (a.height, a.width)
with rasterio.open(F16) as b:
    f16 = b.read(1)

dem_u = np.full(shape, np.nan, "float32")
with rasterio.open(DEM) as d:
    reproject(d.read(1).astype("float32"), dem_u,
              src_transform=d.transform, src_crs=d.crs,
              dst_transform=wt, dst_crs=crs, resampling=Resampling.bilinear,
              src_nodata=None, dst_nodata=np.nan)

px_km2 = abs(wt.a * wt.e) / 1e6
units = gpd.read_file(UNITS).to_crs(crs)
zone = units[units["zone"] == "云表镇"]
zmask = geometry_mask(zone.geometry, out_shape=shape, transform=wt, invert=True)

floor = float(np.nanpercentile(dem_u[zmask], 5))
print(f"Yunbiao zone floor (p5 DEM): {floor:.2f} m")

rows = []
for h, depth in ds.items():
    stage = floor + depth
    flooded = zmask & (dem_u <= stage)
    a_f = flooded.sum() * px_km2
    rows.append({"head_m": h, "Q_m3s": round(qs[h]),
                 "depth_m": round(depth, 2), "stage_m": round(stage, 2),
                 "A_new_km2": round(float(a_f), 2),
                 "share": round(float(a_f) / (zmask.sum() * px_km2), 4)})
    print(f"  head {h} m -> Q {qs[h]:4.0f} m3/s, depth {depth:.2f} m, "
          f"stage {stage:.1f} m, A {a_f:6.2f} km2 ({a_f/(zmask.sum()*px_km2):.3f})")

nom = [r for r in rows if abs(r["head_m"] - 2.5) < 1e-9][0]
stage_nom = nom["stage_m"]

# observed, for context only
obs = {}
for tag, arr in [("2026-07-04", f4), ("2026-07-16", f16)]:
    n = int((zmask & (arr == 1)).sum())
    obs[tag] = {"A_km2": round(float(n * px_km2), 2),
                "share": round(float(n * px_km2) / (zmask.sum() * px_km2), 4)}

# volume check
cell_m2 = abs(wt.a * wt.e)
vol = float(np.nansum(np.maximum(0, stage_nom - dem_u[zmask]))) * cell_m2 / 1e6
release = 40.0   # Mm3, flood-control 25.26 + part of the effective storage
d_eff = release / nom["A_new_km2"] if nom["A_new_km2"] else 0.0
print(f"static volume held at nominal stage: {vol:.1f} Mm3 (release {release} Mm3)")
print(f"volume-consistent mean depth over {nom['A_new_km2']} km2: {d_eff:.2f} m")

# figure: inundated area against overtopping head, with the volume check
fig, ax = plt.subplots(figsize=(5.2, 3.6))
hs = [r["head_m"] for r in rows]
As = [r["A_new_km2"] for r in rows]
ax.plot(hs, As, "-o", lw=1.4, ms=6, color="#c00000")
for r in rows:
    ax.annotate(f"{r['A_new_km2']:.1f}", (r["head_m"], r["A_new_km2"]),
                textcoords="offset points", xytext=(6, 5), fontsize=7, color="#c00000")
ax.scatter([2.5], [nom["A_new_km2"]], s=110, facecolor="none", edgecolor="#1f4e79", lw=1.6)
ax.annotate(f"nominal: Q={nom['Q_m3s']} m$^3$s$^{{-1}}$\n"
            f"stage {nom['stage_m']} m; spread depth {d_eff:.1f} m",
            (2.5, nom["A_new_km2"]), textcoords="offset points", xytext=(-108, 20),
            fontsize=7, color="#1f4e79")
ax.set_xlabel("Overtopping head at the breach (m)")
ax.set_ylabel("Inundated area, Yunbiao zone (km$^2$)")
ax.set_xlim(1.7, 3.4)
ax.set_ylim(12, 22)
ax.tick_params(labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "fig_q3_yunbiao_breach.pdf"))
fig.savefig(os.path.join(ROOT, "figures", "fig_q3_yunbiao_breach.png"), dpi=220)

out = {
    "meta": {"breach": "Liulan reservoir, 2026-07-06 morning, overtopping of a homogeneous earth dam",
             "breach_width_m": B_BREACH, "weir_coefficient": C_WEIR,
             "channel_width_m": B_CHAN, "channel_slope": S_CHAN, "manning_n": N_MAN,
             "reservoir": {"total_Mm3": 93.19, "flood_control_Mm3": 25.26,
                           "effective_Mm3": 66.0, "catchment_km2": 195}},
    "scenario": rows,
    "nominal": nom,
    "observed": obs,
    "static_volume_at_nominal_Mm3": round(vol, 1),
    "release_Mm3": release,
    "volume_consistent_depth_m": round(d_eff, 2),
    "note": "Observed passes bracket the breach: 4 July precedes it, 16 July is 10 days after.",
}
json.dump(out, open(os.path.join(ROOT, "results", "e20_q3_yunbiao_breach.json"), "w",
                    encoding="utf-8"), indent=1, ensure_ascii=False)
print("\nwritten.")
