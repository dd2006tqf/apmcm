"""Problem 5 — emergency relief allocation with depot activation on the flood-cut network
(MODELING_REPORT.md §8). Bi-objective MILP (8.2)-(8.3) solved exactly (HiGHS by default, CBC selectable):
lexicographic (min weighted unmet share f1, then min weighted delivery time f2) + epsilon-constraint
Pareto front, information-update value 07-04 -> 07-16, and 30 one-at-a-time sensitivity solves
(the 28 of the plan + the facility-proxy alternative A12).
Demand d_j = q*H*P_j/1000 and priority w_j = S_j come from Q4; road cuts and depot exclusion from Q3 F.
"""
import os, sys, json, time
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from scipy.ndimage import label, distance_transform_edt
import pulp
import config as C
import common as U
from network import RoadNet
from problem4 import read_F, near_F, facility_proxies

SOLVER = os.environ.get("Q5_SOLVER", "highs")   # "highs" (default) or "cbc"
W_FLOOR = 1e-3     # priority floor so that an affected unit with S_j = 0 (TOPSIS minimum) still counts


def base_params():
    return dict(K=C.K_MAX, cap_town=C.CAP_TOWN_T, cap_city=C.CAP_CITY_T, t_max=C.T_MAX_MIN, q=C.Q_KG, H=C.HORIZON_D,
                speed=C.SPEED_FACTOR, buffer=C.ROAD_BUFFER_M, n_veh=C.N_VEH, q_veh=C.Q_VEH_T, shift=C.SHIFT_H,
                t_load=C.T_LOAD_MIN, cap_scale=1.0, facility=C.FACILITY_PROXY)


def demand_table(date):
    """Q4 units of the decision date: affected units with flooded population >= 1."""
    if date == C.MAIN_DATE:
        g = gpd.read_file(C.OUT / "q4_units.geojson")
        df = pd.DataFrame(dict(uid=g["uid"], P=g["E1"], S=g["S"], cx=g["cx"], cy=g["cy"], affected=g["affected"].astype(bool)))
    else:
        df = pd.read_csv(C.OUT / "q4_units_0704.csv").rename(columns={"E1": "P"})
        df["affected"] = df["affected"].astype(bool)
    return df[(df.affected) & (df.P >= 1)].reset_index(drop=True)


def build_inputs(date, p, net, fac, cache={}):
    """Cut graph, candidate depots (C14), demand (C15) and travel times t_ij for one decision date."""
    key = (date, p["buffer"], p["speed"], p.get("facility", C.FACILITY_PROXY))
    if key in cache:
        base = cache[key]
    else:
        F, T, crs = read_F(f"q3_newflood_{date[4:]}.tif")
        cut = net.cut_mask(F, T, buffer_m=p["buffer"])
        G, active = net.graph(cut, speed_factor=p["speed"])
        # candidate depots: town/city nodes + schools merged within 300 m (city first)
        if p.get("facility", C.FACILITY_PROXY) == "schools_only":     # A12 alternative
            fac = fac[fac["kind"] == "school"]
        fc = fac.sort_values("kind", key=lambda s: s.map({"city": 0, "town": 1, "school": 2})).reset_index(drop=True)
        keep = []
        for i, r in fc.iterrows():
            if all(np.hypot(r.x - fc.x[j], r.y - fc.y[j]) > C.DEPOT_MERGE_M for j in keep):
                keep.append(i)
        cand = fc.loc[keep].reset_index(drop=True)
        cand["near_F100"] = [near_F(F, T, x, y, C.DEPOT_FLOOD_CLEAR_M) for x, y in zip(cand.x, cand.y)]
        node, dist = net.snap(np.c_[cand.x, cand.y], active)
        cand["node"], cand["access_m"] = node, dist
        cand["admissible"] = (~cand.near_F100) & (cand.access_m <= C.DEPOT_ACCESS_MAX_KM * 1000)
        dem = demand_table(date)
        dnode, ddist = net.snap(np.c_[dem.cx, dem.cy], active)
        dem["node"], dem["access_m"] = dnode, ddist
        dem["reach"] = ddist <= C.ACCESS_MAX_KM * 1000
        acc = C.ACCESS_KMH * 1000 / 60
        D = net.times_from(G, cand["node"].values)                    # (n_cand, n_nodes)
        tt = cand["access_m"].values[:, None] / acc + D[:, dem["node"].values] + dem["access_m"].values[None, :] / acc
        tt[:, ~dem["reach"].values] = np.inf
        tt[~cand["admissible"].values, :] = np.inf
        base = dict(T=T, cut=cut, G=G, active=active, cand=cand, dem=dem, tt=tt)
        del F
        cache[key] = base
    dem = base["dem"].copy()
    dem["d"] = p["q"] * p["H"] * dem["P"] / 1000.0
    dem["w"] = np.maximum(dem["S"], W_FLOOR)
    cap = np.where(base["cand"]["kind"].values == "city", p["cap_city"], p["cap_town"]) * p["cap_scale"]
    return dict(base, dem=dem, cap=cap, p=p, date=date)


# ============================================================ water mode (A17)
def water_inputs(inp):
    """Connected water bodies, navigable units and depot loading points.

    The 16 July mask is W0 union F.  A 2 t craft is assumed to need a connected
    body of at least C.MIN_NAV_KM2; a depot can load a craft only when its
    nearest water pixel is within C.DEPOT_WATER_MAX_M and lies on such a body.
    Boats may serve a unit only when the depot and the unit sit on the *same*
    connected body, so a boat cannot cross a levee or teleport across dry land.
    """
    dem, cand, tt = inp["dem"], inp["cand"], inp["tt"]
    with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
        tr, res = d.transform, d.res[0]
    water = (rasterio.open(C.OUT / "q3_w0.tif").read(1) > 0) | \
            (rasterio.open(C.OUT / "q3_newflood_0716.tif").read(1) > 0)
    lab, _ = label(water, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    dist = distance_transform_edt(~water, sampling=(res, res))

    def comp_at(x, y, win=30):
        c0 = int(round((x - tr[2]) / res)); r0 = int(round((tr[5] - y) / res))
        c0 = np.clip(c0, 0, water.shape[1] - 1); r0 = np.clip(r0, 0, water.shape[0] - 1)
        if water[r0, c0]:
            return int(lab[r0, c0]), 0.0
        sl = (slice(max(0, r0 - win), min(water.shape[0], r0 + win + 1)),
              slice(max(0, c0 - win), min(water.shape[1], c0 + win + 1)))
        dd = dist[sl]
        rr, cc = np.unravel_index(np.argmin(dd), dd.shape)
        r1, c1 = max(0, r0 - win) + rr, max(0, c0 - win) + cc
        return int(lab[r1, c1]), float(dist[r1, c1])

    dep_comp, dep_water_m = [], []
    for i in range(len(cand)):
        cid, dmm = comp_at(cand.x.iloc[i], cand.y.iloc[i])
        dep_comp.append(cid); dep_water_m.append(dmm)
    dep_km2 = np.array([sizes[c] * res * res / 1e6 if c > 0 else 0.0 for c in dep_comp])
    dep_nav = (dep_km2 >= C.MIN_NAV_KM2) & (np.array(dep_water_m) <= C.DEPOT_WATER_MAX_M)

    reach = np.array([bool((tt[:, j] <= inp["p"]["t_max"]).any()) for j in range(len(dem))])
    bj0 = [j for j in range(len(dem)) if not reach[j]]
    unit_comp, unit_km2 = {}, {}
    for j in bj0:
        cid, _ = comp_at(dem.cx.iloc[j], dem.cy.iloc[j])
        unit_comp[j] = cid
        unit_km2[j] = sizes[cid] * res * res / 1e6 if cid > 0 else 0.0

    boat_pairs = []
    for j in bj0:
        for i in range(len(cand)):
            if dep_nav[i] and unit_comp[j] > 0 and unit_comp[j] == dep_comp[i] \
                    and unit_km2[j] >= C.MIN_NAV_KM2:
                boat_pairs.append((i, j))
    bj = sorted({j for (_, j) in boat_pairs})
    pond = [j for j in bj0 if j not in bj]
    T = {(i, j): np.hypot(cand.x.iloc[i] - dem.cx.iloc[j], cand.y.iloc[i] - dem.cy.iloc[j])
         * C.BOAT_DETOUR / (C.BOAT_SPEED_KMH * 1000 / 60) + C.BOAT_LOAD_MIN for (i, j) in boat_pairs}

    return dict(water=water, lab=lab, sizes=sizes, res=res, tr=tr,
                dep_comp=dep_comp, dep_km2=dep_km2, dep_water_m=dep_water_m, dep_nav=dep_nav,
                bj0=bj0, bj=bj, pond=pond, unit_comp=unit_comp, unit_km2=unit_km2,
                boat_pairs=boat_pairs, T=T,
                boat_pop=float(dem.P.iloc[bj].sum()), pond_pop=float(dem.P.iloc[pond].sum()),
                boat_demand_t=float(dem.d.iloc[bj].sum()), pond_demand_t=float(dem.d.iloc[pond].sum()),
                boat_units=len(bj), pond_units=len(pond),
                boat_depots=[cand["name"].iloc[i] for i in range(len(cand)) if dep_nav[i]])


# ============================================================ MILP (8.2)-(8.3)
def solve(inp, stage="lex", eps=None, fix_eta=None, time_limit=300):
    p, dem, cand, tt, cap = inp["p"], inp["dem"], inp["cand"], inp["tt"], inp["cap"]
    nI, nJ = tt.shape
    d, w = dem["d"].values, dem["w"].values
    Wd = float((w * d).sum())
    A = [(i, j) for i in range(nI) for j in range(nJ) if tt[i, j] <= p["t_max"]]
    t0 = time.time()

    def build(obj):
        m = pulp.LpProblem("relief", pulp.LpMinimize)
        eta = {i: pulp.LpVariable(f"eta_{i}", cat=pulp.LpBinary) for i in range(nI)}
        f = {(i, j): pulp.LpVariable(f"f_{i}_{j}", lowBound=0) for (i, j) in A}
        u = {j: pulp.LpVariable(f"u_{j}", lowBound=0) for j in range(nJ)}
        f1 = pulp.lpSum(w[j] * u[j] for j in range(nJ)) * (1.0 / Wd)
        f2 = pulp.lpSum(w[j] * tt[i, j] * f[i, j] for (i, j) in A) * (1.0 / Wd)
        byj, byi = {}, {}
        for (i, j) in A:
            byj.setdefault(j, []).append(f[i, j]); byi.setdefault(i, []).append(f[i, j])
        for j in range(nJ):                                              # C10 demand balance
            m += pulp.lpSum(byj.get(j, [])) + u[j] == d[j], f"bal_{j}"
        for i in range(nI):                                              # C11 capacity / open depots only
            m += pulp.lpSum(byi.get(i, [])) <= cap[i] * eta[i], f"cap_{i}"
            if not cand["admissible"].iloc[i]:                          # C14 excluded candidates stay closed
                m += eta[i] == 0, f"excl_{i}"
            if fix_eta is not None:
                m += eta[i] == int(fix_eta[i] and cand["admissible"].iloc[i]), f"fix_{i}"
        for (i, j) in A:                                                 # valid tightening
            m += f[i, j] <= d[j] * eta[i], f"tight_{i}_{j}"
        m += pulp.lpSum(eta.values()) <= p["K"], "K"                     # C12
        m += pulp.lpSum((2 * tt[i, j] + p["t_load"]) / p["q_veh"] * f[i, j] for (i, j) in A) \
            <= 60 * p["n_veh"] * p["shift"] * p["H"], "fleet"
        return m, eta, f, u, f1, f2

    def run(m):
        # HiGHS is the default: CBC 2.10 (PULP_CBC_CMD) stalled without CPU progress for 20 min on one
        # sensitivity case on Windows. Both are exact branch-and-bound MILP solvers with gapRel = 0.
        if SOLVER == "cbc":
            m.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=0, threads=1, options=["twoMirCuts off"]))
        else:
            m.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
        return pulp.LpStatus[m.status]

    statuses = []
    if stage == "lex":
        m, eta, f, u, f1, f2 = build(None)
        m.setObjective(f1)
        statuses.append(run(m))
        f1s = pulp.value(f1)
        m, eta, f, u, f1, f2 = build(None)
        m += f1 <= f1s + 1e-6, "lex"
        m.setObjective(f2)
        statuses.append(run(m))
    else:
        m, eta, f, u, f1, f2 = build(None)
        m += f1 <= eps, "eps"
        m.setObjective(f2)
        statuses.append(run(m))
    sol = dict(status=statuses, optimal=all(s == "Optimal" for s in statuses), f1=pulp.value(f1), f2=pulp.value(f2),
               eta=[int(round(eta[i].value() or 0)) for i in range(nI)],
               flows=[dict(i=i, j=j, depot=cand["name"].iloc[i], uid=int(dem["uid"].iloc[j]), t=float(tt[i, j]),
                           tons=float(f[i, j].value())) for (i, j) in A if (f[i, j].value() or 0) > 1e-7],
               u=[float(u[j].value() or 0) for j in range(nJ)], n_pairs=len(A), seconds=time.time() - t0,
               gap=0.0 if all(s == "Optimal" for s in statuses) else None)
    served = np.zeros(nJ)
    for fl in sol["flows"]:
        served[fl["j"]] += fl["tons"]
    P = dem["P"].values
    sol["served_pop"] = float((np.minimum(served / np.maximum(d, 1e-12), 1) * P).sum())
    sol["total_demand_t"] = float(d.sum())
    sol["total_shipped_t"] = float(served.sum())
    sol["open_depots"] = [cand["name"].iloc[i] for i in range(nI) if sol["eta"][i]]
    use = np.zeros(nI)
    for fl in sol["flows"]:
        use[fl["i"]] += fl["tons"]
    sol["depot_use_t"] = {cand["name"].iloc[i]: float(use[i]) for i in range(nI) if sol["eta"][i]}
    sol["fleet_used_vehmin"] = float(sum((2 * fl["t"] + p["t_load"]) / p["q_veh"] * fl["tons"] for fl in sol["flows"]))
    sol["fleet_budget_vehmin"] = 60 * p["n_veh"] * p["shift"] * p["H"]
    return sol


def solve_water(inp, n_boat=C.N_BOAT, fix_eta=None, stage="lex", time_limit=300):
    """Two-mode MILP: road flows f_ij plus boat flows s_kj.

    Both modes draw on the same depot capacity C_i eta_i; each has its own
    fleet-minute budget.  Boat pairs are restricted to the same connected
    water body (water_inputs), so this is a physical route, not a straight-line
    shortcut across dry land.  f1 is the priority-weighted unmet share and f2
    the priority-weighted delivery time, with the boat term included.
    """
    wi = water_inputs(inp)
    p, dem, cand, tt, cap = inp["p"], inp["dem"], inp["cand"], inp["tt"], inp["cap"]
    nI, nJ = tt.shape
    d, w, P = dem["d"].values, dem["w"].values, dem["P"].values
    Wd = float((w * d).sum())
    A = [(i, j) for i in range(nI) for j in range(nJ) if tt[i, j] <= p["t_max"]]
    BP = wi["boat_pairs"]
    T = wi["T"]
    boat_budget = 60 * n_boat * C.BOAT_SHIFT_H * p["H"]
    t0 = time.time()

    def build():
        m = pulp.LpProblem("relief_water", pulp.LpMinimize)
        eta = {i: pulp.LpVariable(f"e_{i}", cat=pulp.LpBinary) for i in range(nI)}
        f = {(i, j): pulp.LpVariable(f"f_{i}_{j}", lowBound=0) for (i, j) in A}
        s = {(i, j): pulp.LpVariable(f"s_{i}_{j}", lowBound=0) for (i, j) in BP}
        u = {j: pulp.LpVariable(f"u_{j}", lowBound=0) for j in range(nJ)}
        f1 = pulp.lpSum(w[j] * u[j] for j in range(nJ)) * (1.0 / Wd)
        f2 = (pulp.lpSum(w[j] * tt[i, j] * f[i, j] for (i, j) in A) +
              pulp.lpSum(w[j] * T[(i, j)] * s[i, j] for (i, j) in BP)) * (1.0 / Wd)
        byj, byi, sbj, sbi = {}, {}, {}, {}
        for (i, j) in A:
            byj.setdefault(j, []).append(f[i, j]); byi.setdefault(i, []).append(f[i, j])
        for (i, j) in BP:
            sbj.setdefault(j, []).append(s[i, j]); sbi.setdefault(i, []).append(s[i, j])
        for j in range(nJ):
            m += pulp.lpSum(byj.get(j, [])) + pulp.lpSum(sbj.get(j, [])) + u[j] == d[j], f"bal_{j}"
        for i in range(nI):
            m += pulp.lpSum(byi.get(i, [])) + pulp.lpSum(sbi.get(i, [])) <= cap[i] * eta[i], f"cap_{i}"
            if not cand["admissible"].iloc[i]:
                m += eta[i] == 0, f"excl_{i}"
            if fix_eta is not None:
                m += eta[i] == int(fix_eta[i] and cand["admissible"].iloc[i]), f"fix_{i}"
        for (i, j) in A:
            m += f[i, j] <= d[j] * eta[i], f"tight_{i}_{j}"
        for (i, j) in BP:
            m += s[i, j] <= d[j] * eta[i], f"tight_s_{i}_{j}"
        m += pulp.lpSum(eta.values()) <= p["K"], "K"
        m += pulp.lpSum((2 * tt[i, j] + p["t_load"]) / p["q_veh"] * f[i, j] for (i, j) in A) \
            <= 60 * p["n_veh"] * p["shift"] * p["H"], "fleet"
        m += pulp.lpSum(2 * T[(i, j)] * s[i, j] / C.Q_BOAT_T for (i, j) in BP) <= boat_budget, "boatfleet"
        return m, eta, f, s, u, f1, f2

    if stage == "lex":
        m1, eta, f, s, u, f1, f2 = build()
        m1.setObjective(f1)
        m1.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
        st1 = pulp.LpStatus[m1.status]
        f1s = pulp.value(f1); f1s = 1.0 if f1s is None else float(f1s)
        m2, eta, f, s, u, f1b, f2b = build()
        m2 += f1b <= f1s + 1e-6, "lex"
        m2.setObjective(f2b)
        m2.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
        st2 = pulp.LpStatus[m2.status]
        f2v = pulp.value(f2b); f2v = float("nan") if f2v is None else float(f2v)
    else:
        raise ValueError("solve_water supports stage='lex' only")

    served = np.zeros(nJ)
    road_flows, boat_flows = [], []
    for (i, j) in A:
        tons = float(f[i, j].value() or 0)
        served[j] += tons
        if tons > 1e-7:
            road_flows.append(dict(i=i, j=j, depot=cand["name"].iloc[i], uid=int(dem.uid.iloc[j]),
                                   t=float(tt[i, j]), tons=tons))
    for (i, j) in BP:
        tons = float(s[i, j].value() or 0)
        served[j] += tons
        if tons > 1e-7:
            boat_flows.append(dict(i=i, j=j, depot=cand["name"].iloc[i], uid=int(dem.uid.iloc[j]),
                                   t=float(T[(i, j)]), tons=tons,
                                   water_km2=float(wi["unit_km2"][j]), comp_id=int(wi["unit_comp"][j])))
    boat_min = float(sum(2 * T[(i, j)] * (s[i, j].value() or 0) / C.Q_BOAT_T for (i, j) in BP))
    boat_t = float(sum((s[i, j].value() or 0) for (i, j) in BP))
    use = np.zeros(nI)
    for fl in road_flows:
        use[fl["i"]] += fl["tons"]
    for fl in boat_flows:
        use[fl["i"]] += fl["tons"]
    sol = dict(status=[st1, st2], optimal=all(q == "Optimal" for q in (st1, st2)),
               f1=float(f1s), f2=f2v, n_boat=n_boat,
               eta=[int(round(eta[i].value() or 0)) for i in range(nI)],
               open_depots=[cand["name"].iloc[i] for i in range(nI) if round(eta[i].value() or 0)],
               boat_open=sorted({fl["depot"] for fl in boat_flows}),
               road_flows=road_flows, boat_flows=boat_flows,
               u=[float(u[j].value() or 0) for j in range(nJ)],
               served_pop=float((np.minimum(served / np.maximum(d, 1e-12), 1) * P).sum()),
               total_demand_t=float(d.sum()), total_shipped_t=float(served.sum()), boat_t=boat_t,
               fleet_used_vehmin=float(sum((2 * fl["t"] + p["t_load"]) / p["q_veh"] * fl["tons"] for fl in road_flows)),
               fleet_budget_vehmin=60 * p["n_veh"] * p["shift"] * p["H"],
               boat_minutes=boat_min, boat_budget_min=boat_budget,
               n_pairs=len(A) + len(BP), seconds=time.time() - t0,
               boat_units=wi["boat_units"], pond_units=wi["pond_units"],
               boat_pop=wi["boat_pop"], pond_pop=wi["pond_pop"],
               boat_demand_t=wi["boat_demand_t"], pond_demand_t=wi["pond_demand_t"],
               water_summary=dict(depot_water_m=[float(x) for x in wi["dep_water_m"]],
                                  dep_km2=[float(x) for x in wi["dep_km2"]],
                                  dep_comp=[int(x) for x in wi["dep_comp"]],
                                  dep_nav=[bool(x) for x in wi["dep_nav"]],
                                  unit_rows=[dict(uid=int(dem.uid.iloc[j]), comp_id=int(wi["unit_comp"][j]),
                                                  km2=float(wi["unit_km2"][j]), boat=bool(j in wi["bj"]),
                                                  pop=float(dem.P.iloc[j]), d=float(dem.d.iloc[j]),
                                                  w=float(dem.w.iloc[j])) for j in wi["bj0"]]),
               gap=0.0 if all(q == "Optimal" for q in (st1, st2)) else None)
    return sol


def pareto(inp, f1s):
    hi = min(1.0, f1s + 0.5)
    pts = []
    for k in range(15):
        e = f1s + k / 14 * (hi - f1s)
        s = solve(inp, stage="eps", eps=e + (1e-6 if k == 0 else 0))
        pts.append(dict(k=k, eps=e, f1=s["f1"], f2=s["f2"], n_open=sum(s["eta"]), served_pop=s["served_pop"],
                        optimal=s["optimal"], sol=s))
    x = np.array([q["f1"] for q in pts]); y = np.array([q["f2"] for q in pts])
    xn = (x - x.min()) / max(x.max() - x.min(), 1e-12); yn = (y - y.min()) / max(y.max() - y.min(), 1e-12)
    a, b = np.array([xn[0], yn[0]]), np.array([xn[-1], yn[-1]])
    ab = b - a
    dist = np.abs(ab[0] * (yn - a[1]) - ab[1] * (xn - a[0])) / max(np.linalg.norm(ab), 1e-12)
    return pts, int(np.argmax(dist))
# ============================================================ reporting helpers
def plan_record(inp, sol, label):
    """Everything the independent audit needs to recompute C10-C15 from scratch."""
    c, dm = inp["cand"], inp["dem"]
    return dict(label=label, date=inp["date"], params=inp["p"], f1=sol["f1"], f2=sol["f2"], status=sol["status"],
                optimal=sol["optimal"], gap=sol["gap"], open_depots=sol["open_depots"], eta=sol["eta"],
                depots=[dict(name=c["name"].iloc[i], kind=c["kind"].iloc[i], x=float(c.x.iloc[i]), y=float(c.y.iloc[i]),
                             cap=float(inp["cap"][i]), admissible=bool(c["admissible"].iloc[i]),
                             near_F100=bool(c["near_F100"].iloc[i]), access_m=float(c["access_m"].iloc[i])) for i in range(len(c))],
                demand=[dict(uid=int(dm.uid.iloc[j]), P=float(dm.P.iloc[j]), d=float(dm.d.iloc[j]), w=float(dm.w.iloc[j]),
                             S=float(dm.S.iloc[j]), cx=float(dm.cx.iloc[j]), cy=float(dm.cy.iloc[j]),
                             access_m=float(dm.access_m.iloc[j]), u=sol["u"][j]) for j in range(len(dm))],
                flows=sol["flows"], served_pop=sol["served_pop"], total_demand_t=sol["total_demand_t"],
                total_shipped_t=sol["total_shipped_t"], depot_use_t=sol["depot_use_t"],
                fleet_used_vehmin=sol["fleet_used_vehmin"], fleet_budget_vehmin=sol["fleet_budget_vehmin"],
                n_pairs=sol["n_pairs"], seconds=sol["seconds"])


def water_plan_record(inp, sol, label):
    """Plan record with both road and boat flows, plus the water audit fields."""
    c, dm, ws = inp["cand"], inp["dem"], sol["water_summary"]
    return dict(label=label, date=inp["date"], params=dict(inp["p"], n_boat=sol["n_boat"]),
                f1=sol["f1"], f2=sol["f2"], status=sol["status"], optimal=sol["optimal"], gap=sol["gap"],
                open_depots=sol["open_depots"], boat_open=sol["boat_open"], eta=sol["eta"],
                depots=[dict(name=c["name"].iloc[i], kind=c["kind"].iloc[i], x=float(c.x.iloc[i]), y=float(c.y.iloc[i]),
                             cap=float(inp["cap"][i]), admissible=bool(c["admissible"].iloc[i]),
                             near_F100=bool(c["near_F100"].iloc[i]), access_m=float(c["access_m"].iloc[i]),
                             water_m=float(ws["depot_water_m"][i]), water_km2=float(ws["dep_km2"][i]),
                             water_comp=int(ws["dep_comp"][i]), boat_nav=bool(ws["dep_nav"][i])) for i in range(len(c))],
                demand=[dict(uid=int(dm.uid.iloc[j]), P=float(dm.P.iloc[j]), d=float(dm.d.iloc[j]),
                             w=float(dm.w.iloc[j]), S=float(dm.S.iloc[j]), cx=float(dm.cx.iloc[j]),
                             cy=float(dm.cy.iloc[j]), access_m=float(dm.access_m.iloc[j]), u=sol["u"][j],
                             water_km2=next((r["km2"] for r in ws["unit_rows"] if r["uid"] == int(dm.uid.iloc[j])), 0.0),
                             water_comp=next((r["comp_id"] for r in ws["unit_rows"] if r["uid"] == int(dm.uid.iloc[j])), 0),
                             boat=next((r["boat"] for r in ws["unit_rows"] if r["uid"] == int(dm.uid.iloc[j])), False))
                        for j in range(len(dm))],
                flows=sol["road_flows"], boat_flows=sol["boat_flows"],
                served_pop=sol["served_pop"], total_demand_t=sol["total_demand_t"],
                total_shipped_t=sol["total_shipped_t"], boat_t=sol["boat_t"],
                depot_use_t={c["name"].iloc[i]: float(sum(fl["tons"] for fl in sol["road_flows"] + sol["boat_flows"] if fl["i"] == i))
                             for i in range(len(c)) if sol["eta"][i]},
                fleet_used_vehmin=sol["fleet_used_vehmin"], fleet_budget_vehmin=sol["fleet_budget_vehmin"],
                boat_minutes=sol["boat_minutes"], boat_budget_min=sol["boat_budget_min"],
                boat_units=sol["boat_units"], pond_units=sol["pond_units"],
                boat_pop=sol["boat_pop"], pond_pop=sol["pond_pop"],
                boat_demand_t=sol["boat_demand_t"], pond_demand_t=sol["pond_demand_t"],
                n_pairs=sol["n_pairs"], seconds=sol["seconds"])


def flow_paths(inp, sol, net):
    """Node paths of every positive flow (for the allocation map)."""
    from scipy.sparse.csgraph import dijkstra
    out = []
    srcs = sorted({fl["i"] for fl in sol["flows"]})
    if not srcs:
        return out
    nodes = inp["cand"]["node"].values[srcs]
    _, pred = dijkstra(inp["G"], directed=True, indices=nodes, return_predecessors=True)
    for fl in sol["flows"]:
        k = srcs.index(fl["i"])
        tgt = int(inp["dem"]["node"].iloc[fl["j"]])
        path, v, guard = [], tgt, 0
        while v != -9999 and v >= 0 and guard < 100000:
            path.append(v)
            if v == nodes[k]:
                break
            v = pred[k, v]; guard += 1
        xy = net.xy[path[::-1]]
        step = max(1, len(xy) // 200)
        out.append(dict(depot=fl["depot"], uid=fl["uid"], tons=fl["tons"], t=fl["t"], xy=xy[::step].tolist() + [xy[-1].tolist()]))
    return out


def cut_roads_geojson(inp, net, name):
    import shapely.geometry as sg
    g = gpd.GeoDataFrame(dict(cut=inp["cut"].astype(int), speed=net.speed),
                         geometry=[sg.LineString([(a, b), (c, d)]) for a, b, c, d in net.segs], crs="EPSG:32649")
    g.to_crs(4326).to_file(C.OUT / name, driver="GeoJSON")


def validate_capability(res):
    for pl in [res["plan_0716"], res["plan_0704"], res["recourse_0704_to_0716"]]:
        assert pl["optimal"], f"[P5-C2] {pl['label']} not optimal"
        assert sum(pl["eta"]) <= pl["params"]["K"]
    assert res["audit"]["PASS"], "[P5-C2] audit failed"
    assert res["chain"]["demand_from_q4"] and res["chain"]["cuts_from_q3"], "[P5-C3]"
    assert res["plan_0704"]["total_demand_t"] != res["plan_0716"]["total_demand_t"] or \
        res["voi"]["pairs_lost"] + res["voi"]["pairs_gained"] > 0, "[P5-C3] 07-04 and 07-16 inputs identical"
    print("[Q5] validate_capability PASS")
# ============================================================ main
def water_main():
    """Standalone runner for the two-mode water extension (no road re-solve)."""
    U.set_all_seeds()
    with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
        crs = d.crs
    net, fac = RoadNet(crs), facility_proxies(crs)
    p0 = base_params()
    inp = build_inputs(C.MAIN_DATE, p0, net, fac)
    s2 = solve_water(inp, n_boat=C.N_BOAT)
    print(f"[Q5-water] 2-boat plan f1={s2['f1']:.4f} f2={s2['f2']:.2f} served={s2['served_pop']:.0f}/{s2['boat_pop']+s2['pond_pop']:.0f} "
          f"open={s2['open_depots']} boat_open={s2['boat_open']}", flush=True)
    s4 = solve_water(inp, n_boat=4)
    print(f"[Q5-water] 4-boat re-optimized f1={s4['f1']:.4f} f2={s4['f2']:.2f} served={s4['served_pop']:.0f} "
          f"open={s4['open_depots']} boat_open={s4['boat_open']}", flush=True)
    fix = [int(s2["open_depots"].__contains__(n)) for n in inp["cand"]["name"]]
    grid = []
    for k in C.BOAT_GRID:
        sk = solve_water(inp, n_boat=k, fix_eta=fix)
        grid.append(dict(n_boat=k, f1=sk["f1"], f2=sk["f2"], served_pop=sk["served_pop"],
                         boat_t=sk["boat_t"], boat_minutes=sk["boat_minutes"], boat_budget_min=sk["boat_budget_min"],
                         open=sk["open_depots"], boat_open=sk["boat_open"], optimal=sk["optimal"],
                         plan=water_plan_record(inp, sk, f"water_fleet_{k}")))
        print(f"[Q5-water] fixed-depot boats={k}: f1={sk['f1']:.4f} f2={sk['f2']:.2f} "
              f"served={sk['served_pop']:.0f} boat_min={sk['boat_minutes']:.0f}/{sk['boat_budget_min']:.0f}", flush=True)
    road = None
    q5p = C.OUT / "q5_results.json"
    if q5p.exists():
        road = json.load(open(q5p, encoding="utf-8")).get("plan_0716")
    if road is None:
        road = plan_record(inp, solve(inp), "plan_0716")
    res = dict(meta=U.run_meta(), date=C.MAIN_DATE, params=p0,
               task="two-mode depot activation + relief allocation: road flows plus boat flows on connected water bodies",
               boat_params=dict(n_boat=C.N_BOAT, q_boat_t=C.Q_BOAT_T, shift_h=C.BOAT_SHIFT_H,
                                speed_kmh=C.BOAT_SPEED_KMH, detour=C.BOAT_DETOUR, load_min=C.BOAT_LOAD_MIN,
                                min_nav_km2=C.MIN_NAV_KM2, depot_water_max_m=C.DEPOT_WATER_MAX_M),
               road_plan=road,
               water_plan=water_plan_record(inp, s2, "water_2boat"),
               water_reopt4=water_plan_record(inp, s4, "water_4boat_reopt"),
               water_grid=grid,
               water_inputs=dict(boat_units=s2["boat_units"], pond_units=s2["pond_units"],
                                 boat_pop=s2["boat_pop"], pond_pop=s2["pond_pop"],
                                 boat_demand_t=s2["boat_demand_t"], pond_demand_t=s2["pond_demand_t"],
                                 boat_depots=s2["water_summary"]["dep_nav"],
                                 depots=s2["water_summary"]))
    U.save_json(res, C.OUT / "q5_water_results.json")
    U.save_json(res, C.FIG / "problem_5_water_results.json")
    import q5_audit
    res["audit"] = q5_audit.audit_water(C.OUT / "q5_water_results.json")
    U.save_json(res, C.OUT / "q5_water_results.json")
    print(f"[Q5-water] wrote {C.OUT / 'q5_water_results.json'}", flush=True)
    return res


def main():
    U.set_all_seeds()
    t0 = time.time()
    with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
        crs = d.crs
    net = RoadNet(crs)
    fac = facility_proxies(crs)
    p0 = base_params()
    md, ed = C.MAIN_DATE, C.FLOOD_DATES[0]
    inp16, inp04 = build_inputs(md, p0, net, fac), build_inputs(ed, p0, net, fac)
    s16 = solve(inp16)
    print(f"[Q5] 07-16 plan: f1*={s16['f1']:.4f} f2={s16['f2']:.2f} min open={s16['open_depots']} {s16['status']}", flush=True)
    pts, knee = pareto(inp16, s16["f1"])
    s04 = solve(inp04)
    # recourse: keep the 07-04 depot set (by name), re-optimize flows under 07-16 inputs
    names04 = {inp04["cand"]["name"].iloc[i] for i in range(len(inp04["cand"])) if s04["eta"][i]}
    fix = [int(n in names04) for n in inp16["cand"]["name"]]
    rec = solve(inp16, fix_eta=fix)
    ref = solve(inp16, stage="eps", eps=rec["f1"] + 1e-6)
    pairs = lambda inp: {(inp["cand"]["name"].iloc[i], int(inp["dem"]["uid"].iloc[j]))
                         for i in range(inp["tt"].shape[0]) for j in range(inp["tt"].shape[1]) if inp["tt"][i, j] <= inp["p"]["t_max"]}
    P16, P04 = pairs(inp16), pairs(inp04)
    o16, o04 = set(s16["open_depots"]), set(s04["open_depots"])
    voi = dict(VoI1=rec["f1"] - s16["f1"], VoI2=rec["f2"] - ref["f2"], f1_recourse=rec["f1"], f2_recourse=rec["f2"],
               f2_ref_at_equal_f1=ref["f2"], jaccard_open=len(o16 & o04) / max(len(o16 | o04), 1),
               demand_change_t=inp16["dem"]["d"].sum() - inp04["dem"]["d"].sum(),
               pairs_lost=len(P04 - P16), pairs_gained=len(P16 - P04),
               depots_04_excluded_on_16=[n for n in names04 if not inp16["cand"].set_index("name").loc[n, "admissible"]],
               served_pop_recourse=rec["served_pop"], served_pop_opt=s16["served_pop"])
    print(f"[Q5] VoI1={voi['VoI1']:.4f} VoI2={voi['VoI2']:.3f} jaccard={voi['jaccard_open']:.2f}", flush=True)
    # ---------------- sensitivity (8.6), exact re-solves
    sens = []
    grid = [("K", v) for v in (3, 4, 5, 6, 7, 8)] + [("cap_scale", v) for v in (0.5, 0.75, 1.0, 1.5)] + \
           [("t_max", v) for v in (60, 90, 120, 180, 240)] + [("q", v) for v in (2.5, 3.5, 7.0, 15.6)] + \
           [("speed", v) for v in (0.6, 0.8, 1.0)] + [("buffer", v) for v in (0, 20, 50)] + [("n_veh", v) for v in (20, 40, 60)] + \
           [("facility", v) for v in ("town_nodes", "schools_only")]
    for name, v in grid:
        p = dict(p0); p[name] = v
        s = solve(build_inputs(md, p, net, fac), stage="lex")
        sens.append(dict(param=name, value=v, f1=s["f1"], f2=s["f2"], open=s["open_depots"], n_open=sum(s["eta"]),
                         served_pop=s["served_pop"], optimal=s["optimal"], total_demand_t=s["total_demand_t"],
                         fleet_used_share=s["fleet_used_vehmin"] / s["fleet_budget_vehmin"]))
        print(f"[Q5] sens {name}={v}: f1={s['f1']:.4f} f2={s['f2']:.2f} open={sum(s['eta'])}", flush=True)
    # monotonic probes (logic contract)
    def probe(par):
        rows = [r for r in sens if r["param"] == par]
        f = [r["f1"] for r in rows]
        diffs = np.diff(f)
        return int(np.sign(diffs[np.abs(diffs) > 1e-9][0])) if np.any(np.abs(diffs) > 1e-9) else 0, \
            bool(np.all(diffs <= 1e-7))
    k_sign, k_ok = probe("K")
    c_sign, c_ok = probe("cap_scale")
    res = dict(meta=U.run_meta(), solver=SOLVER, decision_time=md, update_time=ed, params=p0,
               task="depot activation + relief allocation (location-allocation MILP) on the Q3 flood-cut network",
               demand_formula="d_j = q*H*P_j/1000 (t), P_j = Q4 flooded population, w_j = max(S_j, 1e-3)",
               n_candidates=len(inp16["cand"]), n_admissible=int(inp16["cand"]["admissible"].sum()),
               n_demand_units=len(inp16["dem"]), unreachable_units=int((~np.isfinite(inp16["tt"]).any(0) |
                                                                       ~(inp16["tt"] <= p0["t_max"]).any(0)).sum()),
               cut_road_km=dict(d0716=float(net.len_m[inp16["cut"]].sum() / 1000), d0704=float(net.len_m[inp04["cut"]].sum() / 1000)),
               plan_0716=plan_record(inp16, s16, "plan_0716"), plan_0704=plan_record(inp04, s04, "plan_0704"),
               recourse_0704_to_0716=plan_record(inp16, rec, "recourse_0704_to_0716"),
               pareto=[dict({k: v for k, v in q.items() if k != "sol"}) for q in pts], knee_index=knee,
               knee_plan=plan_record(inp16, pts[knee]["sol"], "knee"),
               pareto_plans=[plan_record(inp16, q["sol"], f"pareto_{q['k']}") for q in pts],
               voi=voi, sensitivity=sens, paths_0716=flow_paths(inp16, s16, net),
               monotonic_probes=dict(K=dict(sign=k_sign, nonincreasing=k_ok), cap=dict(sign=c_sign, nonincreasing=c_ok)),
               chain=dict(demand_from_q4="output/q4_units.geojson", demand_0704_from_q4="output/q4_units_0704.csv",
                          cuts_from_q3=["output/q3_newflood_0716.tif", "output/q3_newflood_0704.tif"],
                          sha256={f: U.file_sha(C.ROOT / f) for f in ["output/q4_units.geojson", "output/q4_units_0704.csv",
                                                                     "output/q3_newflood_0716.tif", "output/q3_newflood_0704.tif"]}),
               seconds=time.time() - t0)
    cut_roads_geojson(inp16, net, "q5_roads_cut_0716.geojson")
    U.save_json(res, C.OUT / "q5_results.json")
    import q5_audit
    audit = q5_audit.audit(C.OUT / "q5_results.json")
    res["audit"] = audit
    validate_capability(res)
    ok = U.validate_constraints({"f1": [s16["f1"], s04["f1"], rec["f1"]], "n_open": [sum(s16["eta"]), sum(s04["eta"])]},
                                {"f1": (0, 1, "f1 in [0,1]"), "n_open": (0, C.K_MAX, "open depots <= K")}, "Q5")
    if not ok:
        raise ValueError("Q5 constraint validation failed")
    U.save_json(res, C.OUT / "q5_results.json")
    U.save_json(res, C.FIG / "problem_5_results.json")
    print(f"[Q5] done in {time.time() - t0:.0f}s; running the water extension", flush=True)
    water_main()
    return res


if __name__ == "__main__":
    if "--water-only" in sys.argv:
        water_main()
    else:
        main()
