# 支撑材料归档检查单 — 2026 APMCM Problem A

## 当前终稿

| 项 | 值 |
|---|---|
| 论文 | `paper/Aapmcm26300025.pdf`，44 页（正文 42 页） |
| 同内容工作副本 | `paper/main.pdf`，SHA256 与交付 PDF 相同 |
| AI 使用说明 | `paper/Aapmcm26300025ai.pdf`，2 页；并已复制到 `support_materials/Aapmcm26300025ai.pdf` |
| 论文 SHA256 | `D67346C8C60AAD9570850AF6CB1F3C75D0F4008BDAF712E53613A836A9302ECD` |
| AI 说明 SHA256 | `AA03206A446BFC7BB3A70C263D7AB66248FF0353F056B75E404C602C87FABC0F` |
| 终稿图号 | 21 张；图 20 = Q5 道路方案，图 21 = Q5 Pareto；逐项见 `FINAL_FIGURE_MAP.md` |

## 支撑材料目录

```
support_materials/
├── code/                   五问主程序（main.py、problem1–5、config.py、network.py、审计脚本）
├── experiments/            补充实验 e1–e26 与 results 快照
├── figure_generation/      绘图脚本、_figcommon.py、_utils、nonpython_sources
├── data/                   横州自收集数据（约 2.2 GB，NTFS 硬链接）
├── FINAL_FIGURE_MAP.md     21 张终稿图的编号 / 资产 / 图源
├── SUBMISSION_CHECKLIST.md 本检查单
└── README.md               总说明
```

## 提交前核对

- [x] `paper/Aapmcm26300025.pdf` 为 44 页；与 `main.pdf` 哈希一致。
- [x] `paper/Aapmcm26300025ai.pdf` 保留 2 页版本，正文 AI 使用标注与参考文献条目对应；`support_materials/Aapmcm26300025ai.pdf` 为同一文件。
- [ ] `support_materials/code/main.py --only 3 4 5 --data-dir support_materials/data` 可运行（Q1/Q2 需外部官方数据）。
- [ ] `support_materials/FINAL_FIGURE_MAP.md` 中 21 张图均能在 `figures/` 找到同名 PDF。
- [ ] `figures/` 不再包含 Q5 3D 数据图或已删除的洪泛切断示意图。
- [ ] 若目标平台限制 200 MB：按 `support_materials/README.md` 的裁剪规则另做轻量包；当前完整归档约 2.2 GB，未保留 `support_materials_200mb/`。

## 说明

- 官方 Problem A Dataset 1/2 不在仓库内，位于 `E:\华数数据\official_data_a`；提交包只带横州自收集数据。
- `figures/` 中的非终稿 PDF 仅作追溯候选，不是论文插图；不要按文件名误引。
- 图 2、图 10 的 HTML 源与图 5 的 TikZ 源在 `figure_generation/nonpython_sources/`。




