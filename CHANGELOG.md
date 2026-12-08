# Changelog

All notable changes to **HandwritingLab** are documented in this file.

## [0.6.2-alpha.2] - 2026-12-07

- Add bounded local diagnostics and sanitized JSON export in Studio and the CLI for tester feedback.

## [0.6.2-alpha.1] - 2026-12-07

- Bind formal rendering and PDF export to the approved report, assets, and attachment selection.
- Preserve unsaved drafts on refresh and synchronize newly rendered previews across Studio windows.
- Route finalization through the available GPU or CPU renderer and show font fallback counts before export.
- Improve clipboard recovery, attachment selection, approval feedback, and keyboard and narrow-window access.
- Keep PNG previews and exports aligned with the latest render when a report becomes shorter.

## [0.6.1] - 2026-12-07

### Security & Consistency Hardening
- **Closed P0 MCP Gate Bypass**: Removed `enforce_validation` and `require_approval` bypass parameters from `hwlab_render_markdown`'s MCP schema and dispatch path. Any workspace backed by `ExperimentWorkflow` (`experiment_state.json` or `summary_path`) now unconditionally enforces full validation and final approval. Added isolated `hwlab_preview_markdown` (`*_draft_preview.pdf`) for non-final draft previews.
- **TOCTOU-Free Frozen Snapshot Directory**: `approve_report()` now executes single-read hashing, `.approved_snapshot/` atomic directory replacement (`report.md`, `figures/`, `attachments/`, `template.yaml`), and post-write SHA-256 verification inside one cross-process `file_lock`. Formal rendering consumes the frozen snapshot markdown and figures directly.
- **Header Approval Scope & Live UI Validity**: Added report header metadata (`header_hash`) to `approval_manifest` (keeping visual style settings like `stroke_weight` / `seed` independent). `workflow.snapshot()` now runs live manifest verification to surface `approval_valid` and `approval_stale_reason` immediately on disk tampering.
- **Strict Workspace & Attachment Guards**:
  - `_resolve_active_workspace` / `run_studio_state` / `run_manage_materials` / `run_sync_check` now raise `ValueError` on invalid explicit `workspace_id` instead of silently falling back to the global session.
  - `run_export_output` and `_collect_workspace_approval_paths` enforce workspace material ownership and `append_to_pdf=True` on the backend, supporting explicit `append_material_ids`.
- **Frontend Conflict & Sync Fixes**: Added `expected_hash` conflict protection, live `syncTick` disk-change detection, and `append_material_ids` export to `RenderTab.tsx`, auto-following `active_md` switches in `App.tsx` when no unsaved edits exist, and showing `approval_stale_reason` banners.
- **Internal Cleanup & LAN Provenance**: Removed legacy `resolved_by` parameters from internal `IssueManager.resolve()` / `ExperimentWorkflow.resolve_issue()` APIs, and preserved `lan_capture` (`direct_user_lan`) as a distinct audit source.
- **Tests**: Added `test_v061_p0_gate_frozen_snapshot_header_and_isolation_guards`, bringing the full suite to **49/49 passing**.

## [0.6.0] - 2026-12-07

### Added & Hardened
- **Strict Experiment Workspace Isolation**: Added `workspaces_registry.json` (`hwlab_app_workspaces` / `hwlab workspace list|switch`) so newly created workspaces auto-activate and strictly isolate `Materials` (`add_paths`, `/api/upload/material` `workspace_id`, `raw_data` & `figures`), `Analysis`, `Report`, `Approval` paths, and `export_output` (`append_to_pdf` only, strictly ordered and deduplicated).
- **Zero-Code Trustworthy Governance (`Blocker` & Provenance)**:
  - `Blocker` issues can no longer be manually closed via any client/agent endpoint; they transition to `auto_resolved` solely upon passing re-checks (`reconcile_stage_issues`) with full `history` preserved and automatic `reopened` transition on recurrence.
  - Removed client-spoofable `resolved_by` from `hwlab_exp_resolve_issue`; the transport layer (`mcp_agent` / `studio_ui` / `cli`) stamps true `operation_source`, `decision_basis`, and `user_instruction` on the server.
  - Preserved immutable `original_spec` alongside reversible `modifications` (`hwlab_exp_revert_modification` / `hwlab exp revert`).
- **Unified Gate, `approval_manifest`, & Anti-TOCTOU Snapshot Rendering**:
  - Reconciled `analysis` and `validation` stages directly into `IssueManager`, with `can_render` unified across workflow snapshot, validation, and UI.
  - Added full SHA-256 `approval_manifest` (`md`, `summary`, `issues`, `figures`, `attachments`, `raw_materials`, `paper_template`, `workspace_state`) + immutable `.approved_snapshot.md` freezing via `hwlab_exp_approve_report` / `hwlab_app_approve_report` / Studio UI button and `strict_ui_approval` config toggle.
  - `validate_report` no longer copies prior validation-stage issues from disk as upstream blockers, allowing clean `auto_resolved` recovery after fixing reports.
- **Editor Conflict Protection & In-Place Figure Sync**:
  - Added `content_hash` / `expected_hash` `FILE_CONFLICT` optimistic locking for Markdown saving, unsaved-change interception when switching files, blocking render on save failure, and `figures_sig` (`stat` signature) + `state_revision` incremental 2.5s sync with cache-busted figure versions.
- **Lightweight Atomic Persistence & Concurrency Control**: Added standard-library `hwlab/storage.py` (`atomic_write_text`, `atomic_write_json`, reentrant cross-thread/cross-process `file_lock`, and optimistic `revision` `RevisionConflictError`).
- **Analyzer Ergonomics**: Added `IDENTICAL_REPEATED_READINGS` non-blocking `Suggestion` and aligned the missing-instrument-error reminder (`当前暂未单独计入 B 类不确定度。如采用多次测量取平均值，或需要考虑仪器误差，请告知。`).
- **Tests**: Added `tests/test_v06_integration.py` (5 comprehensive integration + 4-lab sanitized scanned PDF & raw photo E2E tests), expanding the verified suite from 43 to **48/48 passing**.

## [0.5.0] - 2026-12-06

AI 实验助教交互架构（`IssueManager` + 状态机失效重算）、科学数值/量纲/校验重构与深度安全加固版。

### Added
- **统一问题管理中心 (`hwlab/experiment/issues.py`)**：
  - 将实验各阶段（OCR、单位量纲、分析、拟合、推导、作图、报告一致性、字库预检、渲染）收敛为统一 12 字段 `Issue` 模型，分为 `Blocker` / `Confirmation` / `Suggestion` 三级；
  - 问题收集与展示分离，按严重程度与阶段集中排序输出极简「发现的问题 / 影响 / 建议」报告；
  - 严禁 Agent 擅自将未解决的 `Blocker` 标为已解决（越权抛出 `PermissionError`）。
- **多轮交互工作流状态机与脏数据失效重算 (`hwlab/experiment/workflow.py`)**：
  - 持久化 `experiment_state.json`（含 `INGEST -> ANALYZE -> NEEDS_CONFIRMATION/BLOCKED -> REANALYZE -> VALIDATE -> REPORT_REVIEW -> USER_APPROVAL -> RENDER`）；
  - 无问题自动推进直达审稿，有问题才停下来集中确认；修改原始数据、确认异常值或修正 OCR 读数后自动变更 `spec_hash`，下游摘要/图表/草稿/校验自动标脏（`stale=True`）并支持一键重算；
  - 在 `hwlab_render_markdown` 与 CLI `hwlab render` 接入硬闸门：未决 `Blocker`/`Confirmation` 或过期产物直接阻断手写 PDF 生成。
- **轻量 SI 单位与 AST 静态量纲引擎 (`hwlab/experiment/units.py`)**：
  - 支持常见大物实验单位换算（`mm/cm/m`, `Hz/kHz`, `MPa/GPa`, `mA/V/Ω/μF` 等）与复合单位解析，AST 静态拦截加减两端的量纲冲突、目标单位不兼容及未换算的多尺度单位混用。
- **MCP & CLI 助教接口**：新增 `hwlab_exp_status`、`hwlab_exp_resolve_issue`、`hwlab_exp_update_data` 及 `hwlab exp {status, resolve, update}`；升级 `experiment_report_workflow` 为极简少啰嗦交互提示词。

### Fixed & Improved
- **数值与统计学引擎 (`hwlab/experiment/analyzer.py`)**：
  - 缺仪器误差或分度值时，遵照常见单次测量习惯默认将 $u_B$ 记为 `0.0` 并给出一条不阻断的简短提示（仅 `require_instrument_error=True` 时升级确认）；
  - Grubbs / $3\sigma$ 异常点默认只标记不自动剔除，同步给出「保留 vs 剔除」两套完整结果对比交由学生决策；
  - 二次拟合 `poly2` 严格要求 $n \ge 4$（自由度 $n-3 \ge 1$）；加权线性拟合 `weighted_linear` 缺误差棒禁止静默降级为普通 OLS；
  - 误差传递新增输入量协方差支持（含拟合斜率/截距负协方差自动传导）、定义域/零除诊断、非物理值检查与 OCR 数据溯源低置信度确认。
- **结构化报告校验 (`hwlab/experiment/report_builder.py`)**：
  - 用正则+HTML 溯源锚点解析报告物理量数值与单位，彻底淘汰易被子串欺骗的简单 `v_s in text` 匹配；
  - 移除字库预检 `except Exception: pass` 静默放行，异常直接拦截为 `GLYPH_PREFLIGHT_ERROR`；
  - `markdown_parser.py` 自动过滤 `<!-- ... -->` 注释锚点避免打印进手写稿。
- **深度安全加固 (`hwlab/api/studio_server.py`, `hwlab/service.py`, `web/src/bridge.ts`)**：
  - 实行本机 `local_token` 与局域网 `lan_token` 双令牌权限隔离（不再仅凭来源 IP 授全权）；
  - 取消 `GET /` 本机回环无条件注入 Token，前端从 URL 读完后立刻擦除地址栏参数；
  - 封堵宽泛 `localhost:*` CORS，收紧至精确同端口源；
  - 为 `run_read_markdown`、`run_save_markdown` 与 `run_preview_local_image` 增加工作区根白名单 + 扩展名沙箱。

## [0.4.0] - 2026-12-06

物理实验确定性引擎（Experiment Engine）与全链路质量闭环版。

### Added
- **确定性物理实验数据分析与不确定度引擎 (`hwlab/experiment/analyzer.py`)**：
  - 全确定性 Python 算力替代大模型心算：单次/多次重复测量（$u_A / u_B / u_c$ 合成、Grubbs / $3\sigma$ 异常检测与剔除）、OLS 加权/无权线性回归、过原点比例拟合与二次多项式拟合（含残差与 `exclude_indices` 舍点重算）、中心差分数值偏导传递导出量不确定度与方差贡献度占比；
  - 内置白名单 AST 安全数学表达式沙箱，彻底阻断非白名单函数/属性注入执行；
  - 统一输出唯一数值真理源 `analysis_summary.json`；遇到 `MISSING` 缺测项或未定义变量时拒绝猜测或伪造数据，显式向上游传递缺失告警。
- **300 DPI 中文曲线图与规范三线表引擎 (`hwlab/experiment/plotter.py`)**：
  - 全简体中文 `matplotlib` 渲染（`Microsoft YaHei` / `SimHei` / `Noto Sans SC` + `Agg` 无头后端），自动将 `$...$` 数学模式内的中文下标清洗移出以避免缺字豆腐块；
  - 支持实测点、误差棒、拟合/理论虚线（方程自动入图例）、舍去异常点（空心 `X` 标注），以及标准 2.0 pt / 1.2 pt 三线表（矮表自适应防标题遮挡、`*`/`†`/`‡`/`MISSING` 分色高亮与表底极简单行注记）。
- **结构化草稿生成、强一致性校验与手写字覆盖预检 (`hwlab/experiment/report_builder.py`)**：
  - 基于 `analysis_summary.json` 自动产出精简第 1–3 部分与完整第 4–7 部分 Markdown 草稿（缺测项标注 `【数据缺失待补充：...】`）；
  - 提交/渲染前执行四重闸门校验（禁止 `MISSING` / `待补充` / `TODO` 等未补齐占位符、数值一致性比对、引用图表 PNG 存在性与非空校验、成对 `$` 与手写字库覆盖率/未录入符号预检）。
- **MCP / CLI / Studio 全链路接入**：
  - 新增 4 个 MCP 工具（`hwlab_analyze_experiment`、`hwlab_plot_experiment`、`hwlab_generate_report`、`hwlab_validate_report`）与标准化 SOP 提示词 `experiment_report_workflow`（含非可信图片/PDF/表格的 Prompt 注入隔离规范）；
  - 新增 CLI 子命令 `hwlab exp {analyze, plot, draft, validate}`；
  - `hwlab/api/studio_server.py` 将上述工具纳入 RBAC 分级白名单（`validate` 为只读，`analyze`/`plot`/`generate` 为完全写入）。
- **5 类端到端回归测试 (`tests/test_experiment_e2e.py`)**：覆盖简单单次测量、多次重复与 Grubbs 异常值、线性拟合与 300 DPI 出图、钢丝杨氏模量复杂全链路直出 3 页手写 PDF，以及缺失值拦截、AST 沙箱防注入与 MCP 工具/Prompt 调用。

## [0.3.2] - 2026-12-06

安全、供应链可复现性与多组件版本统一加固版。

### Security
- **Studio 本地 HTTP 服务全面加固 (`hwlab/api/studio_server.py`)**：
  - 默认严格仅绑定回环 `127.0.0.1`；跨设备平板采字改为显式传入 `--lan` 开启；
  - 新增高熵随机会话 Token 认证（`X-HWLAB-Token` / SSE `?token=`，`secrets.compare_digest` 校验），非回环未授权访问 `/` 绝不泄露 Token；
  - 删除 `allow_origins=["*"]`，收紧 CORS 至本机 `127.0.0.1` / `localhost` 来源；
  - 工具调用按「只读 / 采字写入 / 全功能写入」分级白名单控制，局域网默认 `lan_scope="capture"` 仅允许只读与采字；
  - 上传接口改为 256 KB 全流式写盘，强制单文件大小上限（教材 200 MB / 材料 50 MB）、扩展名 + 文件头魔数（Magic Bytes）双重校验、唯一安全文件名与失败自动清理 `.part` 临时文件。

### Fixed & Changed
- **供应链锁定与完整性校验**：`hwlab/bootstrap.py` 锁定 `FontDiffuser` 验证通过的 commit (`7b28ce9c`)，为 `assets-base-v1` 底模包增加强制 `SHA256` 校验并生成 `ckpt_manifest.json`；新增 `requirements.lock.txt` 固定核心依赖版本上界。
- **安装脚本最小授权默认**：`setup_windows.ps1` / `setup_unix.sh` 默认仅生成模板至 `local/mcp_ready/`，需显式传 `-ApplyHost` / `--apply-host` 才修改用户全局宿主配置。
- **全组件版本统一**：统一 `hwlab` Core、`pyproject.toml`、`web` 前端包与 `plugins/deepseek-harness` 插件版本号为 `0.3.2`，并在 `hwlab doctor` 输出各组件环境版本快照。

---

## [0.3.1] - 2026-12-06

面向全机型（NVIDIA 全系 / Intel Arc & Core Ultra 核显 XPU / Apple Silicon MPS / AMD 与旧核显纯 CPU）的系统级性能大优化、后台零卡顿调度与 Agent 零配置开箱引导。

### Added
- **跨平台全硬件自适配引擎 (`hwlab/hardware.py`)**：自动识别 NVIDIA（2–24 GB+，按算力区分 `bf16/fp16`）、Intel 核显 `XPU`、Apple `MPS` 与纯 CPU；按实时剩余空闲显存动态计算安全 batch 与微调梯度累积，并内置 35ms CPU `oneDNN bf16` 实测开关与驱动/CUDA 失配一键修复诊断。
- **操作系统级后台防卡顿调度器 (`hwlab/runtime.py`)**：默认 `power_mode="balanced"` 自动切入 Windows `BELOW_NORMAL` / Unix `nice(+10)`、限制 CPU 线程 ~55%、为桌面预留显存安全垫并在 chunk 间隙极轻让步，新增 `eco / balanced / turbo` 三档及 `hwlab status` / MCP `hwlab_status` 实时进度查询。
- **Agent 零配置一键开箱引导 (`hwlab/bootstrap.py`)**：新增 `hwlab bootstrap --apply-host`、`hwlab setup-models` 与 `hwlab export-base-ckpt`（将 384 MB 底模无损压缩为 ~192 MB `bf16 safetensors` 单包），支持自动检测并接入本机已装的 Codex / Claude / Cursor / DeepSeek Harness；核显/CPU 轻薄本支持免训练 **Zero-Finetune Few-Shot + `hybrid` 亲笔直出** 直接开箱。
- **跨平台三路安装脚本**：重写 `setup_windows.ps1`（自动识别 NVIDIA 驱动真实 CUDA 版本 / Intel XPU / 轻量 CPU）并新增 macOS/Linux 一键脚本 `setup_unix.sh`。

### Performance
- **显存暴降 65%~80% & 推理提速 2.1×+**：无侵入升级 28 层 `CrossAttention` 为原生 SDPA FlashAttention + 预计算条件特征缓存（砍掉 94%+ 重复编码器计算）+ `split_cfg` 拆分 CFG + `UNet-NHWC` + 区间 CFG (`0.65`) + 禁用 `cudnn.benchmark` 消除尾批重搜卡顿。8 GB 主流笔记本峰值显存压至 ~1.18 GB（单字 `0.136 s/张`），4 GB 老卡仅占 ~0.56 GB。
- **纯 CPU / 核显轻薄本提速 ~3×**：`DeformConv2d` 安全边界解锁现代 CPU `oneDNN bf16`，叠加 `8 步区间 CFG` + `hybrid` 自动降载，后台礼让模式下单字降至 `3.43 s/张` 且不卡日常使用。
- **微调低显存化与常驻热加速**：微调接入 SDPA 反向加速与自动 `micro_batch × grad_accum`（4/6/8 GB 卡分别稳控在 `2.45 / 3.48 / 5.28 GB`）；常驻服务启用 3 分钟空闲自动归还热模型池、持久化 `fidelity_cache.json`（翻页提速 `14.3×`）与多线程 PNG 写盘。

---

## [0.3.0-beta.1] - 2026-12-06

首个可分发公测 Beta 版：落地跨平台双通道交互画布、SEP-1865 MCP App 插件生态、在线压感手写采字板与图片版物理实验书按章切图。

### Added
- **双通道单文件画布 (`hwlab/ui/studio.html`)**：一套 React + TypeScript 预编译单文件前端，自动适配 **SEP-1865 MCP App**（内嵌 Antigravity 右侧辅助栏/全屏页）与 **`hwlab studio` 本地浏览器模式**（兼容 Codex CLI / DeepSeek Harness / Claude / Cursor / 网页 AI，零 Node.js 运行依赖）。
- **在线压感手写采字板**：基于 `Pointer Events` 压感画布，支持电脑数位板与同局域网 iPad / 平板浏览器直写直入库（自动生成 `chars_96 / chars_128 / chars_natural / natural_index.json`），彻底免去 OneNote 中转与扫描切图。
- **纸面鼠标框选修字（Antigravity 式批注）**：`engine.py` 导出单字精准边界框 `layout_boxes.json` 并联动骨架保真初筛，支持在仿真手写纸上高亮可疑红框、鼠标拖框对比标准宋体并一键本地 GPU 高 CFG 手术重修。
- **图片版物理实验书引擎 (`hwlab/data/textbook.py`)**：基于 `PyMuPDF` 自动解析纯扫描 PDF 书签目录，0.4 秒按章切出高清原书扫描 PNG 供多模态 AI 直接读取公式与思考题，零 OCR 乱码。
- **三步极简心流 + PDF 末尾自动附原始记录**：配置（搜索引擎下拉目录 + 课堂 PPT/原始数据双投递区）→ 纯净工作区（2.5s 自动左右同步 + 图表审图）→ 渲染导出（PyMuPDF 无损拼接原始数据记录至最终 PDF 末尾）。
- **规则入口、纸张入口与硬性手写数据缺失拦截**：支持在画布顶栏一键查看/修改报告规范与管理/导入纸张模板；未录入手写数据时顶栏强提示并引导直写。

### Fixed
- 修复 stdio MCP Server 下后端 `print()` 日志污染 `stdout` JSON-RPC 管道导致 `MCP_SERVER_STATUS_ERROR` 的问题（强制将全局 `sys.stdout` 重定向至 `sys.stderr`，独占协议输出流）。
- 修复 `.paper-frame` 在 Flex 布局中被垂直压缩引起的单字选框偏移问题。
- 修复 `setup_windows.ps1` 缺失画布与 PDF 依赖的问题，并新增自动生成已替换真实路径的 `local/mcp_ready/` 配置。

---

## [0.2.0] - 2026-12-05

- **Phase 2.5（Unicode IDS 科学采字与结构检索）**：离线 7,262 字 IDS 引擎、Greedy Set-Cover 最优 300 字表（94.23% 部件覆盖 / 12/12 结构）、老用户免重抄 3 页补盲 150 字与推理期零成本 IDS 结构感知风格检索。
- **架构统一与 2.35× 二次提速**：抽取 `hwlab/service.py` 统一应用服务层（严格 5 层无环 DAG）；10 页完整含图报告渲染从 `3.14 s` 降至 `1.34 s`。
- **Phase 2（Agent 生态与视觉审字）**：标准 JSON-RPC 2.0 MCP Server、可开关 AI 视觉审字与高 CFG 定向修字、图片自动建夹归档与全自动跨平台技能包。

## [0.1.0] - 2026-12-04

- **Phase 1（Headless 无头内核与 CLI 闭环）**：拆分 `hwlab/` 无头内核、`bf16 safetensors` 权重瘦身（`1.53 GB → 189.5 MB`）、汉字全 AI 动态防重（Content-Perturbed Diffusion Sampling + 洗牌发牌机）、自适应手绘数学公式与动态高频带角标采字表。
