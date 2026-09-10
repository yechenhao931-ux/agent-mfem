# README 图像与实验数据

这里保存适合 GitHub 展示的精简结果，避免把大型网格、场数据和批量 HTML 加入仓库。整理日期：2026-09-11。

## 数据来源

- `results/historical_runs.json`：每个列出的 case 取本地最新的至少 5 次运行批次，保留全部 trial 的状态、修复次数、解析轮数、耗时与误差。另记录原 `summary.json` 的相对路径及 SHA-256。模型、温度、阈值未记录，因此显式置空；未补造 token 数据。
- `results/case9_verification.json`：由 `out/case9/verification.json` 导出，保留检查指标，将本机绝对路径改为仓库相对路径。
- `results/viewer_screenshots.json`：截图对应的输入 HTML、HTML 摘要、原始 ParaView 数据相对目录和显示时间。

这些文件是已经保存的历史结果，不意味着在当前 commit 上重新执行了全部实验。case9 与 case100 为同一物理问题；case8 的旧空腔版本不用于当前结果展示。

## 重建统计图

需要原机器上的 `workspace/repeat_case*/` 和 `out/case9/verification.json`。安装 `numpy`、`matplotlib` 后执行：

```bash
python scripts/build_readme_assets.py
```

脚本固定批次，输出两张 PNG 和两份 JSON；不会调用 LLM 或启动求解。其他机器可直接读取已提交的 JSON 使用 `plot_results(data, verification)` 重绘图表。

## 重建网页截图

先用项目导出器从真实 ParaView 数据生成 HTML：

```bash
python display/paraview_to_html.py \
  workspace/repeat_case9/20260909_120125/run01/solution \
  -o workspace/readme_preview/case9.html \
  --title "Case 9 | Transient heat in a three-hole plate" --workers 1
python display/paraview_to_html.py \
  workspace/repeat_case5/20260826_153135/run04/solution \
  -o workspace/readme_preview/case5.html \
  --title "Case 5 | Two-layer composite plate" --workers 1
```

截图脚本需要 Node.js、可解析的 `playwright` 包与已安装的 Google Chrome：

```bash
node scripts/capture_readme_viewers.cjs
```

使用临时浏览器会话，以 `1440 × 900` CSS 像素、1.5 倍分辨率截图，选择最后一帧；case9 额外保存开启网格边线的视图。浏览器会检查页面脚本错误。截图没有改写温度值或几何数据，没有生成式图片处理。

GitHub README 本身不能运行这些 HTML 的交互脚本，因此展示 PNG；HTML 与完整 ParaView 数据按现有忽略规则保留在本地。
