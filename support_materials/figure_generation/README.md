# Figure generation code

本目录归档论文绘图脚本与少量非 Python 图源；`figures/` 保留终稿 PDF/PNG 及可追溯候选资产。最终 21 张图的逐项映射见 **[`../FINAL_FIGURE_MAP.md`](../FINAL_FIGURE_MAP.md)**，以该表为准，不要按旧版图号引用。

所有 Python 脚本均从**仓库根目录**运行，这样脚本内的 `figures/`、`output/`、`experiments/results/` 相对路径才会命中正确位置：

```bash
cd <repo-root>
python support_materials/figure_generation/gen_fig_q5_route_alloc.py
```

`_figcommon.py` 负责 Nature 风格、路径和常用面板函数；`_utils/plot_utils.py` 是随脚本打包的最小绘图工具，避免依赖仓库外的同名模块。

## 终稿图件（44 页版）

| 图号 | 论文图件 | 生成方式 |
|---|---|---|
| 1 | `fig_scenario.pdf` | `gen_fig_scenario.py` |
| 2 | `fig_roadmap.pdf` | `nonpython_sources/fig_roadmap.html`（HTML 源，导出 PDF） |
| 3 | `fig_data_samples.pdf` | `gen_fig_data_samples.py` |
| 4 | `fig_q1_label_semantics.pdf` | `gen_fig_q1_label_semantics.py` |
| 5 | `tikz_q1_set_logic.pdf` | `nonpython_sources/tikz_q1_set_logic.tex` |
| 6 | `fig_q1_mmu.pdf` | `gen_fig_mmu.py` |
| 7 | `fig_q1_visual_cmp.pdf` | `gen_fig_q1_visual_cmp.py` |
| 8 | `fig_q1_area_agreement.pdf` | `gen_fig_q1_area_agreement.py` |
| 9 | `fig_q1_error_drivers.pdf` | `gen_fig_q1_error_drivers.py` |
| 10 | `fig_arch_fusion.pdf` | `nonpython_sources/fig_arch_fusion.html`（HTML 源，导出 PDF） |
| 11 | `fig_q2_grading.pdf` | `gen_fig_q2_grading.py` |
| 12 | `fig_q2_flip_surface.pdf` | `gen_fig_q2_flip_surface.py` |
| 13 | `fig_q3_newflood_map.pdf` | `gen_fig_q3_newflood_map.py` |
| 14 | `fig_q3_terrain.pdf` | `gen_fig_q3_terrain.py` |
| 15 | `fig_q3_peak_stage_nature.pdf` | `gen_fig_q3_peak_stage_nature.py` |
| 16 | `fig_q3_threshold_surface.pdf` | `gen_fig_q3_threshold_surface.py` |
| 17 | `fig_q4_grid1km.pdf` | `gen_fig_q4_grid1km.py` |
| 18 | `fig_q4_risk_map.pdf` | `gen_fig_q4_risk_map.py` |
| 19 | `fig_q4_rank_robustness.pdf` | `gen_fig_q4_rank_robustness.py` |
| 20 | `fig_q5_route_alloc.pdf` | `gen_fig_q5_route_alloc.py` |
| 21 | `fig_q5_pareto.pdf` | `gen_fig_q5_pareto.py` |

Q5 终稿有 **Fig. 20 道路方案图** 和 **Fig. 21 Pareto 前沿**；此前被否决的 Q5 3D 数据图、洪泛切断示意图和多余的服务阶梯图都不进入终稿。`gen_fig_q5_water_mode.py` 生成的水陆双模式地图+条形图保留为候选，不作为正文图引用。

## 非 Python 图源

以下源文件复制到 `nonpython_sources/`，用于追溯：

- `nonpython_sources/fig_roadmap.html` — 图 2 技术路线
- `nonpython_sources/fig_arch_fusion.html` — 图 10 双分支网络
- `nonpython_sources/tikz_q1_set_logic.tex` — 图 5 集合逻辑

`figures/` 中同名 `.html`/`.tex` 是工作副本；提交归档以 `nonpython_sources/` 为准。

## 保留的候选 / 探索脚本

以下脚本生成过候选图，未进入终稿，保留以便追溯。其输出不应再被误认为正文图：

- `gen_fig_q1_landcover.py` — Q1 土地覆盖分层图
- `gen_fig_q2_ablation.py`、`gen_fig_q2_model_compare.py` — Q2 消融/模型对比候选
- `gen_fig_q3_peak_stage.py`、`gen_fig_q3_yunbiao_breach.py` — Q3 峰值/溃口候选
- `gen_fig_q4_exposure3d.py` — Q4 暴露度三维候选
- `gen_fig_q5_cvar_dist.py`、`gen_fig_q5_equity.py` — Q5 风险/公平性候选
- `gen_fig_q5_water.py`、`gen_fig_q5_water_mode.py` — Q5 水陆双模式候选（均未进入终稿）
- `gen_fig_option1.py`、`gen_fig_option2.py`、`gen_fig_scenario_ai.py`、`gen_fig_scene_five.py`、`gen_fig_scene_shared_v2.py`、`gen_fig_studyarea.py`、`compose_fig_scene3d.py` — 场景/研究区候选

## 数据依赖

- `figures/problem_*.json`：各图直接读取的汇总结果
- `output/`：Q1–Q5 原始结果、模型权重与栅格
- `experiments/results/`：补充实验 JSON（e10、e13、e15、e18、e19、e21 等；Q3 峰值图读 `e19_q3_peak_scenario.json`）
- `_tmp/v2/grid1km.npz`：Q4 公里网格中间量
- `user_data/`：`gen_fig_data_samples.py` 与场景图脚本需要的公开数据/官方影像

缺少上述数据时脚本会直接报 `FileNotFoundError`，不会用占位数据静默重绘。

