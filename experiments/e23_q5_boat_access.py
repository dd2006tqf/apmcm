"""e23 - the 57 cut-off units: are they reachable by boat?

No highway pair exists inside the 120-min window for these units, so the MILP
cannot serve them however the tonnage is split.  This script asks a physical
question instead: how far is each cut-off unit from standing water, i.e. could a
boat or a helicopter put supplies ashore there, and what tonnage would that take.
"""
import sys, json, numpy as np

sys.path.insert(0, r"code")
import config as C
import problem5 as P5
import rasterio
from scipy.ndimage import distance_transform_edt
from network import RoadNet
from problem4 import facility_proxies

OUT = C.ROOT / "results" / "e23_q5_boat_access.json"

with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
    crs, tr, res = d.crs, d.transform, d.res[0]

net = RoadNet(crs)
fac = facility_proxies(crs)
p = P5.base_params()
inp = P5.build_inputs(C.MAIN_DATE, p, net, fac)
tt, dem = inp["tt"], inp["dem"]
served_col = np.isfinite(tt) & (tt <= p["t_max"])
unreach = ~served_col.any(0)
print(f"[e23] demand units {len(dem)}, cut off {int(unreach.sum())}, pop {dem.P.values[unreach].sum():.0f}", flush=True)

def rd(path):
    with rasterio.open(path) as d:
        return d.read(1)


water_mask = (rd(C.OUT / "q3_w0.tif") > 0) | (rd(C.OUT / "q3_newflood_0716.tif") > 0)
dist = distance_transform_edt(~water_mask, sampling=(res, res))  # metres to nearest water pixel

col = ((dem.cx.values - tr[2]) / res).astype(int)
row = ((tr[5] - dem.cy.values) / res).astype(int)
col = np.clip(col, 0, dist.shape[1] - 1); row = np.clip(row, 0, dist.shape[0] - 1)
d_water = dist[row, col]

pw = dem.P.values
tiers = [(0, 500), (500, 1000), (1000, 2000), (2000, np.inf)]
res_t = []
for lo, hi in tiers:
    m = unreach & (d_water >= lo) & (d_water < hi)
    res_t.append(dict(band_m=[lo, None if np.isinf(hi) else hi], units=int(m.sum()), pop=float(pw[m].sum())))
served = ~unreach
res_t.append(dict(band_m="served_by_road", units=int(served.sum()), pop=float(pw[served].sum())))

kits_per_50 = 1.0
for lo, hi in [(0, 500), (500, 1000), (1000, 2000)]:
    m = unreach & (d_water >= lo) & (d_water < hi)
    pop = pw[m].sum()
    t_water = pop * 3 * 1.0 * p["H"] / 1000
    t_food = pop * p["q"] * p["H"] / 1000
    t_med = pop / 50 * p["H"] * kits_per_50 / 1000
    res_t.append(dict(band_m=[lo, hi], units=int(m.sum()), pop=float(pop),
                      water_t=float(t_water), food_t=float(t_food), med_t=float(t_med),
                      total_t=float(t_water + t_food + t_med)))

d1 = float(d_water[unreach].max()); med = float(np.median(d_water[unreach]))
print(f"[e23] cut-off units: median {med:.0f} m from water, max {d1:.0f} m", flush=True)
print(f"[e23] within 500 m: {(unreach & (d_water < 500)).sum()} units, {pw[unreach & (d_water < 500)].sum():.0f} people", flush=True)

json.dump(dict(unreachable_units=int(unreach.sum()), unreachable_pop=float(pw[unreach].sum()),
               total_pop=float(pw.sum()), median_dist_m=med, max_dist_m=d1, tiers=res_t,
               demand_total_t=float(dem["d"].sum())),
          open(OUT, "w"), indent=1)
print(f"[e23] wrote {OUT}", flush=True)
