"""e24 - two-mode relief: road fleet plus a boat fleet.

Roads serve 107 of the 164 units; the other 57 have no admissible depot pair
inside 120 min.  This model adds a second mode instead of a post-hoc remark:
boats leave the open depots, cross standing water, and land at those units.
Both modes draw on the same depot tonnage, and each has its own fleet-minute
budget, so the split between them is a decision, not an assumption.

Water distance: straight line depot -> unit x 1.2 detour, 15 km/h river speed,
30 min loading per trip.  Boat fleet: 12 craft, 2 t each, 8 h shift, 3 days.
"""
import sys, json, time
import numpy as np
import pulp
import rasterio

sys.path.insert(0, r"code")
import config as C
import problem5 as P5
from network import RoadNet
from problem4 import facility_proxies

OUT = C.ROOT / "results" / "e24_q5_waterway.json"
NB, QB, SHIFT = 12, 2.0, 8.0
NBOAT_GRID = [2, 4, 6, 8, 10, 12]
MIN_POND = 0.1          # km2 of connected water a craft needs (audit e25)
DETOUR, SPEED_KMH, LOAD_MIN = 1.2, 15.0, 30.0

with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
    crs = d.crs
net, fac = RoadNet(crs), facility_proxies(crs)
p0 = P5.base_params()
inp = P5.build_inputs(C.MAIN_DATE, p0, net, fac)
dem, cand, tt, cap = inp["dem"], inp["cand"], inp["tt"], inp["cap"]
nI, nJ = tt.shape
d, w, P = dem["d"].values, dem["w"].values, dem["P"].values
Wd = float((w * d).sum())
A = [(i, j) for i in range(nI) for j in range(nJ) if tt[i, j] <= p0["t_max"]]
reach = np.array([bool((tt[:, j] <= p0["t_max"]).any()) for j in range(nJ)])
BJ0 = [j for j in range(nJ) if not reach[j]]

# a boat needs a navigable water body, not a puddle: keep only units whose nearest water
# belongs to a component of at least MIN_POND km2 (audit e25)
from scipy.ndimage import label, distance_transform_edt
with rasterio.open(C.OUT / "q3_w0.tif") as dw0:
    w0 = dw0.read(1) > 0
with rasterio.open(C.OUT / "q3_newflood_0716.tif") as df:
    fl = df.read(1) > 0
water = w0 | fl
lab, _ = label(water, structure=np.ones((3, 3), int))
sizes = np.bincount(lab.ravel())
dwat = distance_transform_edt(~water, sampling=(10.0, 10.0))
colw = np.clip(((dem.cx.values - 272000.0) / 10.0).astype(int), 0, water.shape[1] - 1)
roww = np.clip(((2561000.0 - dem.cy.values) / 10.0).astype(int), 0, water.shape[0] - 1)
BJ, boat_ok = [], []
for j in BJ0:
    r0, c0 = roww[j], colw[j]
    if water[r0, c0]:
        cid = int(lab[r0, c0])
    else:
        r1, c1 = np.unravel_index(np.argmin(dwat[max(0, r0 - 40):r0 + 41, max(0, c0 - 40):c0 + 41]),
                                  dwat[max(0, r0 - 40):r0 + 41, max(0, c0 - 40):c0 + 41].shape)
        cid = int(lab[max(0, r0 - 40) + r1, max(0, c0 - 40) + c1])
    a = sizes[cid] * 100.0 / 1e6
    boat_ok.append(a >= MIN_POND)
    if a >= MIN_POND:
        BJ.append(j)
print(f"[e24] units {nJ}, road-served {int(reach.sum())}, boat-only {len(BJ0)} "
      f"({d[BJ0].sum():.1f} t), navigable {len(BJ)} ({d[BJ].sum():.1f} t), pond-bound {len(BJ0)-len(BJ)}", flush=True)

dist = np.array([[np.hypot(cand.x[i] - dem.cx[j], cand.y[i] - dem.cy[j]) for j in BJ] for i in range(nI)])
T = dist * DETOUR / (SPEED_KMH * 1000 / 60) + LOAD_MIN


def solve(enable_boat, n_boat=NB, time_limit=120):
    def build():
        m = pulp.LpProblem("relief2", pulp.LpMinimize)
        eta = {i: pulp.LpVariable(f"e_{i}", cat=pulp.LpBinary) for i in range(nI)}
        f = {(i, j): pulp.LpVariable(f"f_{i}_{j}", lowBound=0) for (i, j) in A}
        s = {(i, j): pulp.LpVariable(f"s_{i}_{j}", lowBound=0) for i in range(nI) for j in BJ} if enable_boat else {}
        u = {j: pulp.LpVariable(f"u_{j}", lowBound=0) for j in range(nJ)}
        f1 = pulp.lpSum(w[j] * u[j] for j in range(nJ)) / Wd
        byj, byi, sbj, sbi = {}, {}, {}, {}
        for (i, j) in A:
            byj.setdefault(j, []).append(f[i, j])
            byi.setdefault(i, []).append(f[i, j])
        for (i, j), v in s.items():
            sbj.setdefault(j, []).append(v)
            sbi.setdefault(i, []).append(v)
        for j in range(nJ):
            m += pulp.lpSum(byj.get(j, [])) + pulp.lpSum(sbj.get(j, [])) + u[j] == d[j], f"bal_{j}"
        for i in range(nI):
            m += pulp.lpSum(byi.get(i, [])) + pulp.lpSum(sbi.get(i, [])) <= cap[i] * eta[i], f"cap_{i}"
            if not cand["admissible"].iloc[i]:
                m += eta[i] == 0, f"ex_{i}"
        for (i, j) in A:
            m += f[i, j] <= d[j] * eta[i]
        for (i, j) in s:
            m += s[i, j] <= d[j] * eta[i]
        m += pulp.lpSum(eta.values()) <= p0["K"], "K"
        m += pulp.lpSum((2 * tt[i, j] + p0["t_load"]) / p0["q_veh"] * f[i, j] for (i, j) in A) \
            <= 60 * p0["n_veh"] * p0["shift"] * p0["H"], "fleet"
        road_min = pulp.lpSum(w[j] * tt[i, j] * f[i, j] for (i, j) in A)
        boat_min = pulp.lpSum(w[j] * T[i, BJ.index(j)] * s[i, j] for (i, j) in s) if enable_boat else 0
        f2 = (road_min + boat_min) / Wd
        if enable_boat:
            m += pulp.lpSum(2 * T[i, BJ.index(j)] * s[i, j] / QB for (i, j) in s) \
                <= 60 * n_boat * SHIFT * p0["H"], "boatfleet"
        return m, eta, f, s, u, f1, f2

    m1, eta, f, s, u, f1, f2 = build()
    m1.setObjective(f1)
    m1.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
    st1 = pulp.LpStatus[m1.status]
    f1s = pulp.value(f1)
    f1s = 1.0 if f1s is None else float(f1s)
    m2, eta, f, s, u, f1b, f2b = build()
    m2 += f1b <= f1s + 1e-6, "lex"
    m2.setObjective(f2b)
    m2.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
    st2 = pulp.LpStatus[m2.status]
    f2v = pulp.value(f2b)
    f2v = float("nan") if f2v is None else float(f2v)
    served = np.zeros(nJ)
    for (i, j) in A:
        served[j] += f[i, j].value() or 0
    for (i, j) in s:
        served[j] += s[i, j].value() or 0
    boat_min = sum(2 * T[i, BJ.index(j)] * (s[i, j].value() or 0) / QB for (i, j) in s) if enable_boat else 0.0
    return dict(boat=enable_boat, status=[st1, st2], f1=float(f1s), f2=f2v,
                open=[cand["name"].iloc[i] for i in range(nI) if round(eta[i].value() or 0)],
                served_pop=float((np.minimum(served / np.maximum(d, 1e-12), 1) * P).sum()),
                total_pop=float(P.sum()), shipped_t=float(served.sum()),
                boat_minutes=float(boat_min), boat_budget=60 * NB * SHIFT * p0["H"])


res = dict(params=dict(n_boat_grid=NBOAT_GRID, q_boat=QB, shift_h=SHIFT, detour=DETOUR, speed_kmh=SPEED_KMH,
                       load_min=LOAD_MIN, t_max=p0["t_max"], H=p0["H"]),
           boat_only_units=len(BJ), boat_only_demand_t=float(d[BJ].sum()),
           median_water_distance_km=float(np.median(dist) / 1000),
           road_only=solve(False),
           grid=[])
for k in NBOAT_GRID:
    r = solve(True, n_boat=k)
    r["n_boat"] = k
    res["grid"].append(r)
    print(f"[e24] boats={k:2d} f1={r['f1']:.4f} f2={r['f2']:6.2f} served={r['served_pop']:.0f}/{r['total_pop']:.0f} "
          f"boat_min={r['boat_minutes']:6.0f}", flush=True)
res["two_mode"] = [r for r in res["grid"] if r["n_boat"] == 12][0] if 12 in NBOAT_GRID else res["grid"][-1]
json.dump(res, open(OUT, "w"), indent=1)
r = res["road_only"]
print(f"[e24] road_only  f1={r['f1']:.4f} f2={r['f2']:.2f} served={r['served_pop']:.0f}/{r['total_pop']:.0f} "
      f"({100*r['served_pop']/r['total_pop']:.1f}%)", flush=True)
print(f"[e24] wrote {OUT}", flush=True)
