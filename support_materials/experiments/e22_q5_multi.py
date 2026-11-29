"""E22 - Q5 multi-commodity relief: water, food and medical kits on the flood-cut network.

Reuses the Q5 inputs of the 16 July decision (depots, cuts, travel times, demand units)
and solves a three-commodity MILP:
  * demand per unit and commodity from a per-person daily rate over H = 3 days;
  * shared depot tonnage capacity and the aggregate fleet budget, as in the single-commodity model;
  * a priority weight alpha_k that puts medical kits ahead of food and water.

Scenarios:
  A  full capacity (K = 6)            -> the commodity split should not change the answer
  B  supply cut to 60% (K = 6)        -> which commodity gives way first

Outputs: results/e22_q5_multi.json
"""
import os, sys, json, time, types

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.modules.setdefault("lightgbm", types.ModuleType("lightgbm"))

import numpy as np
import pulp
import rasterio
from network import RoadNet
from problem4 import facility_proxies
import config as C
import problem5 as P5

T0 = time.time()
def log(msg):
    print(f"[e22 {time.time() - T0:6.1f}s] {msg}", flush=True)

# water 3 L person-1 day-1 at 1 kg/L, food 3.5 kg, medical 1 kit per 50 people per day at 1 kg
COMM = {"water": dict(rate_kg=3.0, alpha=1.0),
        "food": dict(rate_kg=3.5, alpha=1.0),
        "med": dict(rate_kg=0.02, alpha=3.0)}

with rasterio.open(C.OUT / "q3_newflood_0716.tif") as d:
    crs = d.crs
net = RoadNet(crs)
fac = facility_proxies(crs)
p = P5.base_params()
inp = P5.build_inputs(C.MAIN_DATE, p, net, fac)
dem, cand, tt, cap = inp["dem"], inp["cand"], inp["tt"], inp["cap"]
nI, nJ = tt.shape
P, w = dem["P"].values, dem["w"].values
names = list(COMM)
A = [(i, j) for i in range(nI) for j in range(nJ) if tt[i, j] <= p["t_max"]]
D = {k: COMM[k]["rate_kg"] * p["H"] * P / 1000.0 for k in names}
ALPHA = {k: COMM[k]["alpha"] for k in names}
Wd = sum(ALPHA[k] * float((w * D[k]).sum()) for k in names)
tot_demand = sum(float(D[k].sum()) for k in names)
log(f"pairs {len(A)}; demand water {D['water'].sum():.1f} t, food {D['food'].sum():.1f} t, "
    f"med {D['med'].sum():.2f} t, total {tot_demand:.1f} t; capacity {cap.sum():.0f} t")


def solve_multi(budget=None, K=None, time_limit=600):
    m = pulp.LpProblem("relief_multi", pulp.LpMinimize)
    eta = {i: pulp.LpVariable(f"eta_{i}", cat=pulp.LpBinary) for i in range(nI)}
    f = {(k, i, j): pulp.LpVariable(f"f_{k}_{i}_{j}", lowBound=0) for k in names for (i, j) in A}
    u = {(k, j): pulp.LpVariable(f"u_{k}_{j}", lowBound=0) for k in names for j in range(nJ)}
    f1 = pulp.lpSum(ALPHA[k] * w[j] * u[(k, j)] for k in names for j in range(nJ)) * (1.0 / Wd)
    f2 = pulp.lpSum(w[j] * tt[i, j] * f[(k, i, j)] for k in names for (i, j) in A) * (1.0 / Wd)
    byj, byi = {}, {}
    for k in names:
        for (i, j) in A:
            byj.setdefault((k, j), []).append(f[(k, i, j)])
            byi.setdefault(i, []).append(f[(k, i, j)])
    for k in names:
        for j in range(nJ):
            m += pulp.lpSum(byj.get((k, j), [])) + u[(k, j)] == D[k][j], f"bal_{k}_{j}"
    for i in range(nI):
        m += pulp.lpSum(byi.get(i, [])) <= cap[i] * eta[i], f"cap_{i}"
        if not cand["admissible"].iloc[i]:
            m += eta[i] == 0, f"excl_{i}"
    for k in names:
        for (i, j) in A:
            m += f[(k, i, j)] <= D[k][j] * eta[i], f"tight_{k}_{i}_{j}"
    m += pulp.lpSum(eta.values()) <= (K or p["K"]), "K"
    m += pulp.lpSum((2 * tt[i, j] + p["t_load"]) / p["q_veh"] * f[(k, i, j)] for k in names for (i, j) in A) \
        <= 60 * p["n_veh"] * p["shift"] * p["H"], "fleet"
    if budget is not None:
        m += pulp.lpSum(f[(k, i, j)] for k in names for (i, j) in A) <= budget, "budget"
    m.setObjective(f1)
    m.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
    st1 = pulp.LpStatus[m.status]
    f1s = pulp.value(f1)
    m += f1 <= f1s + 1e-6
    m.setObjective(f2)
    m.solve(pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=0, threads=1))
    st2 = pulp.LpStatus[m.status]
    return dict(status=[st1, st2], f1=f1s, f2=pulp.value(f2),
                eta=[int(round(eta[i].value() or 0)) for i in range(nI)],
                served={k: float(sum(D[k][j] - (u[(k, j)].value() or 0) for j in range(nJ))) for k in names},
                u={k: float(sum((u[(k, j)].value() or 0) for j in range(nJ))) for k in names},
                tons={k: float(D[k].sum()) for k in names},
                seconds=time.time() - T0)


out = {}
log("scenario A: full capacity, K = 6")
A_ = solve_multi()
out["A_full"] = A_
log(f"  f1 {A_['f1']:.4f} f2 {A_['f2']:.2f} served " +
    " ".join(f"{k} {A_['served'][k]:.1f}/{A_['tons'][k]:.1f}" for k in names))

budget = 0.36 * tot_demand
log(f"scenario B: supply {budget:.1f} t of {tot_demand:.1f} t, K = 6")
B_ = solve_multi(budget=budget)
out["B_tight"] = B_
out["B_tight"]["budget"] = budget
log(f"  f1 {B_['f1']:.4f} f2 {B_['f2']:.2f} served " +
    " ".join(f"{k} {B_['served'][k]:.1f}/{B_['tons'][k]:.1f}" for k in names))

json.dump(out, open(os.path.join(ROOT, "results", "e22_q5_multi.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
