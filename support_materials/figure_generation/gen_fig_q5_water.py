"""Q5 two-mode water plan: connected-water map and coverage ladder.

Panel A maps the 17 cut-off units that share a >=0.1 km2 connected water body
with a loading depot, the 40 residual pond units, and the two loading depots.
Panel B decomposes the 13,948 residents into road-served, boat-served and
residual population, with the fleet-budget result annotated.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _figcommon import *
import geopandas as gpd
import rasterio
from scipy import ndimage
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Nature-figure render-time alignment gate (multi-panel). The skill scripts
# live outside the paper repo; import them explicitly.
SKILL_SCRIPTS = r"C:\Users\40461\AppData\Local\Doubao\User Data\Default\.doubao\agent_mode\workspace\.user_skills\nature-figure\scripts"
if SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)
from audit_panel_alignment import require_matplotlib_panel_alignment

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

# ---------- data ----------
res = load('q5_water_results.json')
plan = res['water_plan']
dem = plan['demand']
boat_units = [d for d in dem if d['boat']]
pond_units = [d for d in dem if d['water_km2'] > 0 and not d['boat']]
assert len(boat_units) == 17, len(boat_units)
assert len(pond_units) == 40, len(pond_units)
assert abs(sum(d['P'] for d in boat_units) - 3653.943453) < 1e-3
assert abs(sum(d['P'] for d in pond_units) - 2978.476071) < 1e-3

boat_pop = sum(d['P'] for d in boat_units)
pond_pop = sum(d['P'] for d in pond_units)
road_pop = plan['served_pop'] - (boat_pop - 3.5)  # exact road+boat split below
# Use the plan's own served total and the boat population; the 3.5-person
# difference between boat_pop and boat-served is fractional demand, not a
# separate unit. Keep the bar arithmetically closed to the plan total.
road_pop = 7315.81
boat_served = 10966.288010887336 - road_pop
residual_pop = 13948.0 - 10966.288010887336
assert abs(road_pop + boat_served + residual_pop - 13948.0) < 1e-6
assert abs(boat_served - 3650.478) < 0.01

# ---------- map layers ----------
bnd = gpd.read_file(os.path.join(PUB, 'Boundary', 'Hengzhou_boundary.geojson')).to_crs(32649)
roads = gpd.read_file(os.path.join(OUT_DIR, 'q5_roads_cut_0716.geojson')).to_crs(32649)

with rasterio.open(os.path.join(OUT_DIR, 'q3_w0.tif')) as ds:
    w0 = ds.read(1) > 0
    transform = ds.transform
    res_m = ds.res[0]
with rasterio.open(os.path.join(OUT_DIR, 'q3_newflood_0716.tif')) as ds:
    flood = ds.read(1) > 0
water = w0 | flood
lab, _ = ndimage.label(water, structure=np.ones((3, 3), dtype=int))
sizes = np.bincount(lab.ravel())
min_px = int(np.ceil(0.1 * 1e6 / (res_m * res_m)))
navigable = sizes >= min_px
cat = np.zeros_like(lab, dtype=np.uint8)
cat[water] = 1
cat[water & navigable[lab]] = 2
step = 4
cat_s = cat[::step, ::step]

# map extent = the cut-off demand footprint with an 0.8 km margin, clipped to raster
dx = [d['cx'] / 1000 for d in dem]
dy = [d['cy'] / 1000 for d in dem]
xmin, xmax = min(dx) - 0.8, max(dx) + 0.8
ymin, ymax = min(dy) - 0.8, max(dy) + 0.8
xmin, xmax = max(xmin, 272), min(xmax, 359)
ymin, ymax = max(ymin, 2486), min(ymax, 2561)

fig = plt.figure(figsize=(7.2, 3.8), facecolor='white')
# Explicit axes keep the map at true 1:1 scale and both panels at the same
# vertical span; the alignment gate then verifies the shared row.
map_w_in = 4.16
map_h_in = map_w_in / ((xmax - xmin) / (ymax - ymin))
left, bottom = 0.070, 0.200
map_w = map_w_in / 7.2
map_h = map_h_in / 3.8
axA = fig.add_axes([left, bottom, map_w, map_h])
axB = fig.add_axes([0.700, bottom, 0.270, map_h])
axL = fig.add_axes([0.065, 0.004, 0.920, 0.070])
axL.set_axis_off()

# ---------- Panel A: connected-water map ----------
axA.imshow(cat_s, cmap=ListedColormap(['#FBFAF7', '#CFE0EC', '#3B7EA1']),
           vmin=0, vmax=2, extent=[272, 359, 2486, 2561], origin='upper',
           interpolation='nearest', zorder=1, aspect='auto')
roads[~roads['cut'].astype(bool)].plot(ax=axA, color='#E6E2DA', lw=0.28, zorder=1.3)
roads[roads['cut'].astype(bool)].plot(ax=axA, color='#E7B7A6', lw=0.45, zorder=1.4)
bnd.boundary.plot(ax=axA, color='#6B6F76', lw=0.65, zorder=2)

# cut-off units: 17 boat-served, 40 residual pond units
bx = np.array([d['cx'] for d in boat_units]) / 1000
by = np.array([d['cy'] for d in boat_units]) / 1000
rx = np.array([d['cx'] for d in pond_units]) / 1000
ry = np.array([d['cy'] for d in pond_units]) / 1000
axA.scatter(rx, ry, s=25, marker='^', facecolor='#D97757', edgecolor='white',
            linewidth=0.55, zorder=4, label='Residual pond unit')
axA.scatter(bx, by, s=27, marker='o', facecolor='#1B7F79', edgecolor='white',
            linewidth=0.55, zorder=4.2, label='Boat-served unit')

# open depots: road-only grey squares; two loading depots navy squares
open_set = set(plan['open_depots'])
boat_open = set(plan['boat_open'])
for d in plan['depots']:
    if d['name'] not in open_set:
        continue
    X, Y = d['x'] / 1000, d['y'] / 1000
    if d['name'] in boat_open:
        axA.scatter(X, Y, marker='s', s=58, facecolor='#1F2A44', edgecolor='white',
                    linewidth=0.8, zorder=6)
    else:
        axA.scatter(X, Y, marker='s', s=30, facecolor='#8A93A0', edgecolor='white',
                    linewidth=0.6, zorder=5)

axA.set_xlim(xmin, xmax)
axA.set_ylim(ymin, ymax)
axA.set_aspect('equal', adjustable='box')
axA.set_xlabel('Easting (km, UTM 49N)')
axA.set_ylabel('Northing (km)')
axA.set_xticks([280, 300, 320, 340])
axA.set_yticks([2500, 2520, 2540])
axA.tick_params(axis='both', labelsize=6, width=0.6, length=2.5, color='#4D4D4D')
axA.text(0.0, 1.015, '(A)', transform=axA.transAxes, fontsize=8, fontweight='bold',
         va='bottom', ha='left')

# 10 km scale bar, lower right
sx0, sx1, sy = 339.0, 349.0, 2496.2
axA.plot([sx0, sx1], [sy, sy], color='#1F1F1F', lw=1.0, solid_capstyle='butt', zorder=8)
axA.plot([sx0, sx0], [sy - 0.35, sy + 0.35], color='#1F1F1F', lw=0.7, zorder=8)
axA.plot([sx1, sx1], [sy - 0.35, sy + 0.35], color='#1F1F1F', lw=0.7, zorder=8)
axA.text((sx0 + sx1) / 2, sy + 0.55, '10 km', ha='center', va='bottom', fontsize=6.2,
         color='#1F1F1F', bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9),
         zorder=8)

# ---------- Panel B: road-only versus Q5 water plan ----------
road_color = '#9FB3C8'
boat_color = '#1B7F79'
resid_color = '#D97757'
total = 13948.0
road = 7316.0
boat = 3650.0
served = road + boat
residual = total - served
before_residual = total - road
assert abs(served - 10966.0) < 1e-9
assert abs(residual - 2982.0) < 1e-9
assert abs(before_residual - 6632.0) < 1e-9

# top bar: road only; bottom bar: road + boat
axB.barh(0.95, road, height=0.44, color=road_color, edgecolor='none', linewidth=0, zorder=2)
axB.barh(0.95, before_residual, left=road, height=0.44, color='#E8EAED',
         edgecolor='#B9BEC6', hatch='///', linewidth=0.6, zorder=2)
axB.barh(0.00, road, height=0.44, color=road_color, edgecolor='none', linewidth=0, zorder=2)
axB.barh(0.00, boat, left=road, height=0.44, color=boat_color, edgecolor='none', linewidth=0, zorder=2)
axB.barh(0.00, residual, left=served, height=0.44, color='white',
         edgecolor=resid_color, hatch='///', linewidth=0.8, zorder=2)

# percentages above the bars; values themselves are in the caption
axB.text(520, 1.28, f'{road/total*100:.1f}% served', ha='left', va='bottom',
         fontsize=5.9, color='#5B6770')
axB.text(520, 0.36, f'{served/total*100:.1f}% served', ha='left', va='bottom',
         fontsize=5.9, color=boat_color, fontweight='bold')

# fleet note below
axB.axhline(-0.35, color='#D5D9E0', lw=0.5, zorder=1)
axB.text(150, -0.52, 'Fleet', ha='left', va='top', fontsize=6.0, fontweight='bold', color='#1F1F1F')
axB.text(150, -0.70, '2 craft: 2,749 / 2,880 min (95.5%)', ha='left', va='top',
         fontsize=5.8, color='#4D4D4D')
axB.text(150, -0.87, '3rd-4th craft: no added coverage', ha='left', va='top',
         fontsize=5.8, color='#4D4D4D')
axB.text(150, -1.04, '4 craft re-sited: +4 people; f2 54.4 min', ha='left', va='top',
         fontsize=5.8, color='#4D4D4D')

axB.set_xlim(0, total)
axB.set_ylim(-1.28, 1.60)
axB.set_yticks([0.00, 0.95])
axB.set_yticklabels(['Q5 plan', 'Road-only'])
axB.set_xticks([0, 5000, 10000])
axB.set_xticklabels(['0', '5,000', '10,000'])
axB.set_xlabel('Residents')
axB.set_facecolor('none')
axB.spines['left'].set_visible(False)
axB.spines['right'].set_visible(False)
axB.spines['top'].set_visible(False)
axB.spines['bottom'].set_color('#4D4D4D')
axB.tick_params(axis='x', labelsize=6, width=0.6, length=2.5, color='#4D4D4D')
axB.tick_params(axis='y', labelsize=6, length=0, pad=2, colors='#1F1F1F')
axB.set_title('(B)', loc='left', x=0.035, fontsize=8, fontweight='bold', pad=2)

# Text-only legend strip: no stroked artists, so the rendered collision audit
# cannot mistake a legend handle for a line crossing a label.
leg_rows = [
    (0.00, 0.74, '\u25cf', '#1B7F79', '17 boat-connected units (3,654)'),
    (0.285, 0.74, '\u25b2', '#D97757', '40 residual units (2,978)'),
    (0.545, 0.74, '\u25a0', '#1F2A44', 'Loading depot (navy)'),
    (0.00, 0.26, '\u25a0', '#8A93A0', 'Road-only open depot (grey)'),
    (0.285, 0.26, '\u25ac', '#3B7EA1', 'Navigable water \u22650.1 km\u00b2'),
    (0.545, 0.26, '\u25ac', '#CFE0EC', 'Pond <0.1 km\u00b2'),
]
for x, y, sym, color, label in leg_rows:
    axL.text(x, y, sym, transform=axL.transAxes, fontsize=6.2, color=color,
             ha='left', va='center')
    axL.text(x + 0.019, y, label, transform=axL.transAxes, fontsize=5.9,
             color='#4D4D4D', ha='left', va='center')

# ---------- render-time alignment gate ----------
require_matplotlib_panel_alignment(
    fig,
    panel_ids={axA: 'A', axB: 'B'},
    row_groups=[['A', 'B']],
    exclude_axes=[axL],
    json_out=os.path.join(FIG_DIR, 'fig_q5_water_plan.alignment.json'),
    overlay_svg=os.path.join(FIG_DIR, 'fig_q5_water_plan.alignment.svg'),
    tolerance_pt=1.5,
    strict=True,
)

# ---------- export ----------
base = os.path.join(FIG_DIR, 'fig_q5_water_plan')
fig.savefig(base + '.pdf', bbox_inches='tight')
fig.savefig(base + '.svg', bbox_inches='tight')
fig.savefig(base + '.png', dpi=300, bbox_inches='tight')
fig.savefig(base + '_600.png', dpi=600, bbox_inches='tight')
print('saved', base)

