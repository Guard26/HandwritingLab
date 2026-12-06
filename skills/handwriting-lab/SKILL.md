---
name: handwriting-lab
description: 将实验报告 Markdown 与高清图表 PNG 渲染为个人手写风格多页 A4 PDF；支持收到未整理图片时自动建夹与视觉分类归档、AI 视觉审字质检开关（揪出错笔画并高 CFG 定向纠错）、以及动态生成高频带角标/顽固字补写采字表。兼容 Antigravity / Codex / Claude Code / DeepSeek Harness。
---

# HandwritingLab Agent 协作标准作业程序（SKILL）

> 本技能驱动 HandwritingLab（CLI `hwlab` 与标准 MCP Server `hwlab mcp`），支持从原始数据照片 → 数据分析与 300 DPI 图表 → 手写报告排版 → **AI 视觉审字闭环** → 终稿 A4 PDF。

---

## 一、工具入口优先级

1. **优先使用 MCP Tools**（若客户端已挂载 `handwriting-lab` MCP Server）：
   `hwlab_doctor` / `hwlab_create_workspace` / `hwlab_ingest_image` / `hwlab_generate_sheet` / `hwlab_extract_sheets` / `hwlab_sheet_coverage` / `hwlab_render_markdown` / `hwlab_build_qa_sheet` / `hwlab_repair_glyphs`。
2. **CLI 等价入口**（纯命令行 Harness 如 Codex / DeepSeek Harness 直接调用）：
   在 HandwritingLab 项目目录下运行 `.venv\Scripts\hwlab.exe <subcommand> --json`（Linux/macOS 为 `.venv/bin/hwlab`；若已激活虚拟环境直接用 `hwlab`）。

---

## 二、SOP 1：收到未整理图片时自动建夹与视觉归类

当用户直接发来多张未分类图片时，**不要让用户手动建目录或重命名**，按以下 3 步全自动接管：

1. **建好标准工作区**：
   调用 `hwlab_create_workspace(name="<实验或文档名>")`（或 `hwlab workspace create <name> --json`），自动创建 `raw_photos/`、`figures/`、`reports/`、`output/`。
2. **启发式初判 + Agent 视觉终审**：
   对每张图片先调用 `hwlab_ingest_image(src_path=..., dry_run=true)` 获取本地特征预判（是否含四角品红靶标、长宽比、白底占比），再用 `read_file` 看图确认所属类别：
   - **`filled_sheet`**：带浅蓝米字格与四角品红靶标的已手写采字表 → 从图右上角读出 `[SHEET_01]` 编号，归档至 `local/filled_sheets/sheet_XX.<ext>`；归档完毕后主动询问或直接运行 `hwlab sheet extract` 切片入库。
   - **`paper_template`**：空白实验报告纸/稿纸扫描底图 → 归档至 `local/papers/<名称>.<ext>`。
   - **`figure` / `table`**：300 DPI 曲线图或中文三线表 PNG → 按图号/表号规范命名（如 `表1_xxx.png`、`图13_xxx.png`）归档至 `<workspace>/figures/`。
   - **`raw_data`**：手写原始实验记录拍照、示波器/仪表拍屏图 → 归档至 `<workspace>/raw_photos/`，交由数据分析流程处理。
3. **安全落盘与清单汇报**：
   调用 `hwlab_ingest_image(src_path=..., category=..., dry_run=false)`（默认安全复制不删原图），完成后用一张极简表格汇报每张图的归类去向与下一步动作。

---

## 三、SOP 2：Markdown + 图表一键手写渲染与「AI 视觉审字开关」

调用 `hwlab_render_markdown`（或 `hwlab render <md> -o <pdf> --qa --json`）时，根据用户需求控制 **`qa_enabled` 开关**：
- **快速草稿**：`qa_enabled=false`（秒出预览）；
- **正式交付 / 含大量生僻未见字**：**开启 `qa_enabled=true`（`--qa`）**，自动随 PDF 输出高清双列「左：标准宋体参照 | 右：AI 生成手写」质检对照板 PNG（`qa_sheet_XX.png`），程序初筛低分字自动套红框排在最前。

### 必用提示词模板：手写字形视觉质检官（Glyph Visual QA）

当 `qa_enabled=true` 时，Agent 必须按以下标准逐张调用 `read_file` 审查 `qa_sheet_*.png`：

> **【严苛判错标准（仅抓真错误，不误杀正常连笔）】**
> 1. **必须标记重修的 4 类硬伤**：
>    - 偏旁错换或简并（例如「风」缺内部撇点变成「凡」、「飘」右侧变成「凡」）；
>    - 明显少笔画、多笔画或错笔画（例如「武」右上多一点、走之底/宝盖头漏笔）；
>    - 笔画粘连成黑坨、断成无法辨认的碎块或严重缺角；
>    - 写成了另一个汉字。
> 2. **放行（不误杀）**：自然手写连笔、轻微宽窄/斜势起伏、合理轻重笔锋，只要结构正确、一眼可辨，一律合格。
> 3. **闭环修复动作**：
>    - 整理缺陷清单（格式 `["风:0", "飘:1", "武:1"]`，`:0` 表示重修该字全部变体，`:K` 表示仅修 `#vK`）；
>    - 调用 `hwlab_repair_glyphs(items=..., cfg_boost=8.0, num_candidates=4)` 执行高 CFG 外科手术定向重生；
>    - 调用 `read_file` 审查生成的 `repair_before_after.png` 修复前后对比图；
>    - **顽固字兜底（最多重试 2 轮，严禁死循环）**：若极少数生僻偏旁字（如用户采字表从未出现过的冷门偏旁）经高 CFG 重修后仍不满意，立即停止重试，调用 `hwlab_generate_sheet(extra_chars="<顽固字>")` 生成一张迷你补写纠错格，请用户顺手亲笔补写后永久入库；
>    - 修复完成后，再次调用 `hwlab_render_markdown(..., qa_enabled=false)` 仅需 **~1.5 秒**刷新终稿 PDF，并抽查/逐页目视确认最终页面无溢出或遮挡。

---

## 四、SOP 3：动态带角标变量补充采字表提醒

若报告中包含大量组合角标物理量（如 $f_{c0}, U_R, U_{\max}, R^2, \tau_{\text{RLC}}$）且用户希望极致拟真，可主动提示并调用：
```powershell
hwlab sheet generate --from-md <report.md> --compound-only
```
生成一页包含文档 Top 25 高频带角标变量的补充采字表；用户写完归档后跑 `hwlab sheet extract`，排版引擎将自动优先整块直出。
