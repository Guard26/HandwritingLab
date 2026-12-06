# HandwritingLab 物理实验全链路与个人手写自动执行规范（v0.3.0-beta.1）

> 本文件供接入本项目的任意 AI Agent（Codex CLI / DeepSeek Harness / Antigravity / Claude Code / Cursor）自动读取执行。用户无需重复编写提示词，丢入实验书/讲义与原始测量数据即可按以下标准端到端自动完成。

## 1. 运行环境与零 TeX Live 铁律
- **严禁依赖 TeX Live**：全流程 100% 纯 Python 实现，禁止调用 `xelatex` / `pdflatex`。
- **优先复用项目虚拟环境**：统一使用项目根目录 `.venv/Scripts/python.exe` 与 `.venv/Scripts/hwlab.exe`（已集成 PyTorch CUDA、PyMuPDF、FastAPI、numpy/scipy/matplotlib/pandas/pypdf/python-pptx）。缺包时使用 `uv pip install` 自动安装。
- **手写数据前置硬性检查**：渲染最终手写 PDF 前，必须先运行 `hwlab_doctor` / `hwlab doctor` 检查：若 `natural_unique_chars == 0` 或 `personal_ckpt_ready == false`，**必须硬性提醒用户先通过 `hwlab studio` 的「✍️ 在线采字」或采字表录入亲笔字并微调个人模型**，严禁静默输出全楷体假手写报告！

## 2. 实验教材与混丢材料自动分拣
- 若用户报出实验名但未给 PPT，优先调 `hwlab_textbook_search` 与 `hwlab_textbook_extract`（0.4s 切出图片版实验书原页 PNG）直接多模态视觉读取公式、电路图与思考题（零 OCR 乱码）；
- 用户可能把**课堂自编讲义/PPT 与手机拍的原始实验数据/签字记录混在一起投递**——AI 必须先主动视觉识别分类（分清哪些是讲义要求、哪些是原始测量数据与待附末尾的签字记录页），绝不要求用户手动分框；有课堂讲义时以课堂讲义要求为最高优先级。

## 3. 两步走数据体检与 300 DPI 中文作图铁律
- **先体检后出图**：读取原始数据后先用 Python 检查单调性、离群点、$R^2$、符号与量级及模糊手写数字；有异常先用大白话一次性对齐，无异常则直接出图成稿。
- **目录与脚本分离**：每个实验独立建夹（`hwlab workspace create`），分离 `raw_data.py`（原始数据与仪器精度）与 `process_and_plot.py`（产出 `analysis_summary.json` 唯一数值真理源 + 300 DPI 中文图与三线表 PNG）。
- **图文零重复与视觉硬规范**：
  - 字体 `['Microsoft YaHei', 'SimHei', 'Noto Sans SC']`，`axes.unicode_minus = False`，`dpi=300`，`bbox_inches='tight'`；
  - 曲线图须含实测点、理论/拟合虚线（方程进图例）、关键特征点、舍去异常点（空心 `X`），**严禁图内大段文字汇总框**，**`$...$` 数学模式内严禁放中文下标**；
  - 三线表以 `* / † / ‡` 标注异常/扰动/估算，表底仅留 1 行极简符号说明；
  - **出图后必须逐张目视复查**无遮挡、无豆腐块、无裁切。

## 4. 报告精简标准、人类审核闸门与末尾附原始记录
- 完整 1–7 部分报告自动精简前 3 部分（目的 2–3 句；原理仅留核心模型+公式+变量定义，砍掉教材推导；仪器与内容仅列核心型号精度与 3–5 条关键操作参数）；4–7 部分严谨呈现代入算式、符号量级检查、完整不确定度传递、拓展讨论与思考题。
- **人类审核闸门**：图表与 Markdown 报告完成后必须停下来交用户审查确认，确认后再调用 `hwlab_render_markdown`（默认 `--qa` 或配合 `hwlab studio` 仿真手写纸框选高 CFG 修字）生成终稿。
- **末尾附原始记录**：导出提交 PDF 时提醒或通过 `append_files` 自动将原始手写实验数据/签字记录页无损附在手写 PDF 末尾。
