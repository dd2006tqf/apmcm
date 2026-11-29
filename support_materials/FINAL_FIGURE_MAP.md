# Final figure map — 2026 APMCM Problem A

This map is synchronized with the **44-page final paper** (`paper/Aapmcm26300025.pdf`, compiled 2026-11-29). It lists only the 21 figures cited in the paper. Candidate and retired figures are listed at the end and are not part of the final argument.

## Main figures 1–21

| Figure | Caption (short) | Final asset (`figures/`) | Source / code |
|---|---|---|---|
| 1 | Schematic flood-inundation scenario (not to scale) | `fig_scenario.pdf` | `figure_generation/gen_fig_scenario.py` |
| 2 | Technical route of the five-problem chain | `fig_roadmap.pdf` | `figure_generation/nonpython_sources/fig_roadmap.html` (HTML source; export to PDF) |
| 3 | Representative data samples | `fig_data_samples.pdf` | `figure_generation/gen_fig_data_samples.py` |
| 4 | Label-semantics test on all valid pixels | `fig_q1_label_semantics.pdf` | `figure_generation/gen_fig_q1_label_semantics.py` |
| 5 | Set logic of the area definitions | `tikz_q1_set_logic.pdf` | `figure_generation/nonpython_sources/tikz_q1_set_logic.tex` (TikZ source) |
| 6 | Minimum mapping unit sweep for Problem 1 | `fig_q1_mmu.pdf` | `figure_generation/gen_fig_mmu.py` |
| 7 | Held-out predictions on four official tiles | `fig_q1_visual_cmp.pdf` | `figure_generation/gen_fig_q1_visual_cmp.py` |
| 8 | Bland–Altman agreement of tile area | `fig_q1_area_agreement.pdf` | `figure_generation/gen_fig_q1_area_agreement.py` |
| 9 | Error structure of the Problem 1 model | `fig_q1_error_drivers.pdf` | `figure_generation/gen_fig_q1_error_drivers.py` |
| 10 | Dual-branch gated fusion network | `fig_arch_fusion.pdf` | `figure_generation/nonpython_sources/fig_arch_fusion.html` (HTML source; export to PDF) |
| 11 | Gaussian-mixture grading and MC confusion | `fig_q2_grading.pdf` | `figure_generation/gen_fig_q2_grading.py` |
| 12 | Grade-change probability surface | `fig_q2_flip_surface.pdf` | `figure_generation/gen_fig_q2_flip_surface.py` |
| 13 | Newly inundated area on 16 July 2026 | `fig_q3_newflood_map.pdf` | `figure_generation/gen_fig_q3_newflood_map.py` |
| 14 | New inundation on the DEM | `fig_q3_terrain.pdf` | `figure_generation/gen_fig_q3_terrain.py` |
| 15 | Stage–area curve for the Yu River at Hengzhou | `fig_q3_peak_stage_nature.pdf` | `figure_generation/gen_fig_q3_peak_stage_nature.py` |
| 16 | Sensitivity of the Hengzhou new area | `fig_q3_threshold_surface.pdf` | `figure_generation/gen_fig_q3_threshold_surface.py` |
| 17 | A 1 km exposure layer over the mapped new inundation | `fig_q4_grid1km.pdf` | `figure_generation/gen_fig_q4_grid1km.py` |
| 18 | Hazard–exposure map of the 393 units | `fig_q4_risk_map.pdf` | `figure_generation/gen_fig_q4_risk_map.py` |
| 19 | Robustness of the unit ranking | `fig_q4_rank_robustness.pdf` | `figure_generation/gen_fig_q4_rank_robustness.py` |
| 20 | Recommended road-only relief plan and activated depots | `fig_q5_route_alloc.pdf` | `figure_generation/gen_fig_q5_route_alloc.py` |
| 21 | Pareto front and sensitivity of \(f_1^*\) (road-only model) | `fig_q5_pareto.pdf` | `figure_generation/gen_fig_q5_pareto.py` |

## Figure numbering note

The final paper **does not contain a flood-cut/admissibility schematic**. After that image was removed, the former Figure 21 (road-only relief plan) became **Figure 20**, and the ordinary Pareto front is **Figure 21**. The paper references are label-based, so the numbering follows automatically.

## Archived or unused figure assets

The following PDFs remain in `figures/` as traceable candidates but are **not cited** in the 44-page paper:

- `fig_q1_landcover.pdf`
- `fig_q2_ablation.pdf`
- `fig_q2_model_compare.pdf`
- `fig_q2_mmu.pdf`
- `fig_q3_peak_stage.pdf`
- `fig_q3_yunbiao_breach.pdf`
- `fig_q4_exposure3d.pdf`
- `fig_q5_cvar.pdf`
- `fig_q5_equity.pdf`
- `fig_q5_water_plan.pdf`
- `fig_q5_water_mode.pdf` (map + bar candidate; not used in the final paper)
- `fig_scene3d.pdf`

The rejected Q5 3D admissibility screen and the deleted two-panel flood-cut schematic have been removed from `figures/` and are not part of the final package.

## Reproduction note

All Python figure scripts run from the **repository root**, so relative paths such as `figures/`, `output/` and `experiments/results/` resolve correctly:

```bash
python support_materials/figure_generation/gen_fig_q5_route_alloc.py
```

The final paper itself is built from `paper/main.tex`; the figure numbers above are stable only for the 44-page version described in `README.md`.

