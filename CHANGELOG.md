# Changelog

All notable changes to **HandwritingLab** are documented in this file.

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
