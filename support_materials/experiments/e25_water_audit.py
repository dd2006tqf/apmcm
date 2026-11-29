"""e25 - audit the water-mode assumptions.

Two things were asserted but not checked, and both can break the coverage claim:

1. Is the nearest water pixel beside each cut-off unit part of a navigable water
   body, or an isolated puddle?  Distance alone says nothing about connectivity.
2. Does the water route actually start at a depot?  The MILP lets boats load at
   the depot, which is only true if the depot sits on the water.
"""
import sys, json
import numpy as np
import rasterio
from scipy.ndimage import label, distance_transform_edt

sys.path.insert(0, r"code")
import config as C
import problem5 as P5
from network import RoadNet
from problem4 import facility_proxies

OUT = C.ROOT / "results" / "e25_water_audit.json"


def rd(path):
    with rasterio.open(path) as d:
        return d.read(1)


with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
    crs, tr, res = d.crs, d.transform, d.res[0]
net, fac = RoadNet(crs), facility_proxies(crs)
p = P5.base_params()
inp = P5.build_inputs(C.MAIN_DATE, p, net, fac)
dem, cand, tt = inp["dem"], inp["cand"], inp["tt"]
reach = np.array([bool((tt[:, j] <= p["t_max"]).any()) for j in range(len(dem))])
BJ = [j for j in range(len(dem)) if not reach[j]]

water = (rd(C.OUT / "q3_w0.tif") > 0) | (rd(C.OUT / "q3_newflood_0716.tif") > 0)
lab, nlab = label(water, structure=np.ones((3, 3), int))
sizes = np.bincount(lab.ravel())
sizes[0] = 0
print(f"[e25] water components {nlab}, largest {sizes.max()*res*res/1e6:.2f} km2", flush=True)

col = np.clip(((dem.cx.values - tr[2]) / res).astype(int), 0, water.shape[1] - 1)
row = np.clip(((tr[5] - dem.cy.values) / res).astype(int), 0, water.shape[0] - 1)

# the component each unit's centroid falls in; if dry, take the nearest water pixel's component
dist = distance_transform_edt(~water, sampling=(res, res))
dcomp, pop_comp, via = [], [], []
for j in BJ:
    r0, c0 = row[j], col[j]
    if water[r0, c0]:
        cid, how = int(lab[r0, c0]), "centroid_in_water"
    else:
        rr, cc = np.unravel_index(np.argmin(dist[max(0, r0 - 40):r0 + 41, max(0, c0 - 40):c0 + 41]),
                                  dist[max(0, r0 - 40):r0 + 41, max(0, c0 - 40):c0 + 41].shape)
        r1, c1 = max(0, r0 - 40) + rr, max(0, c0 - 40) + cc
        cid, how = int(lab[r1, c1]), "nearest_pixel"
    a_km2 = sizes[cid] * res * res / 1e6 if cid > 0 else 0.0
    dcomp.append(dict(uid=int(dem.uid.iloc[j]), comp_id=cid, comp_km2=a_km2, via=how,
                      pop=float(dem.P.iloc[j]), dist_m=float(dist[r0, c0])))
    pop_comp.append((cid, float(dem.P.iloc[j]), a_km2))

comp_sum = {}
for cid, pop, a in pop_comp:
    s = comp_sum.setdefault(cid, dict(pop=0.0, km2=a, units=0))
    s["pop"] += pop
    s["units"] += 1

# depots: distance from each admissible candidate to the nearest water
d_depot = []
for i in range(len(cand)):
    if not cand["admissible"].iloc[i]:
        continue
    r0 = int((tr[5] - cand.y.iloc[i]) / res)
    c0 = int((cand.x.iloc[i] - tr[2]) / res)
    r0, c0 = np.clip(r0, 0, water.shape[0] - 1), np.clip(c0, 0, water.shape[1] - 1)
    d_depot.append((cand["name"].iloc[i], float(dist[r0, c0])))

res = dict(water_components=int(nlab), largest_km2=float(sizes.max() * res * res / 1e6),
           cut_off_units=len(BJ),
           units_by_component=sorted(comp_sum.values(), key=lambda s: -s["pop"])[:12],
           units_on_largest_component=float(sum(dem.P.iloc[j] for j, c in zip(BJ, dcomp) if c["comp_id"] == int(np.argmax(sizes)))),
           smallest_comp_used_km2=float(min(c["comp_km2"] for c in dcomp)),
           units_on_tiny_water=float(sum(dem.P.iloc[j] for j, c in zip(BJ, dcomp) if c["comp_km2"] < 0.1)),
           depot_water_distance_km=sorted(d_depot, key=lambda t: t[1]),
           per_unit=dcomp)
json.dump(res, open(OUT, "w"), indent=1)

print(f"[e25] cut-off units {len(BJ)}; smallest water body used {res['smallest_comp_used_km2']:.3f} km2", flush=True)
print(f"[e25] people on water bodies <0.1 km2: {res['units_on_tiny_water']:.0f}", flush=True)
print("[e25] cut-off population by water-body size (km2):", flush=True)
for lo, hi in [(0, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 1e9)]:
    m = [c for c in dcomp if lo <= c["comp_km2"] < hi]
    pop = sum(dem.P.iloc[BJ.index(j)] for j, c in zip(BJ, dcomp) if lo <= c["comp_km2"] < hi)
    print(f"        [{lo:g},{hi:g}) units {len(m):3d} pop {pop:6.0f}", flush=True)
print("[e25] depot -> nearest water (m):", flush=True)
for nm, dm in res["depot_water_distance_km"][:8]:
    print(f"        {nm:24s} {dm:7.0f}", flush=True)
print(f"[e25] wrote {OUT}", flush=True)
