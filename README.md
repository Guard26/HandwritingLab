# HandwritingLab

> **个人手写笔迹数字化、小样本扩散微调、物理实验全流程自动化与跨平台交互式手写画布（零 TeX Live、全硬件自适应）。**

HandwritingLab 让你只需亲笔书写 **150~300 个科学精选汉字**，即可在本地电脑微调出仅 **`189 MB`** 的个人专属手写模型；配合 **AI Agent 插件（MCP / MCP App / DeepSeek Harness）** 或 **独立浏览器画布（`hwlab studio`）**，将 Markdown 报告、LaTeX 复杂数学公式与 300 DPI 数据图表，一键排版为逼真自然、同字零重复的多页 A4 手写 PDF（并支持末尾自动附原始实验记录）。

### 🤖 一句话发给任意 AI Agent，零配置自动装完开箱即用

直接把本仓库地址发给 **Codex CLI / DeepSeek Harness / Antigravity / Claude Code / Cursor**，说一句：
> **「帮我克隆并安装配置好 HandwritingLab：`https://github.com/Guard26/HandwritingLab.git`」**

Agent 会自动读取 [AGENTS.md](AGENTS.md) 并运行一键部署脚本，全自动完成：
1. **硬件全自动匹配**：自动识别 **NVIDIA 显卡**（按驱动匹配 `cu128/124/121/118`）、**Intel Arc / Core Ultra 核显**（原生 PyTorch `xpu`）、**Apple Silicon**（`mps`）或 **AMD/旧核显与纯 CPU 轻薄本**（轻量化 `cpu`）；
2. **开箱零微调直出**：无独显/核显轻薄本免去漫长训练，写 20~150 个字即可用 **Zero-Finetune Few-Shot + 亲笔高频直出 (`hybrid`)** 秒开箱；
3. **后台礼让绝不卡日常使用**：默认启用操作系统级 `BELOW_NORMAL` 低优先级 + 55% CPU 线程上限 + 1.5 GB 显存安全垫 + 3 分钟空闲自动释放 100% 显存（还支持 `--power-mode eco` 静音边看网课边渲染）。

### 🖥️ 全机型自适应矩阵（含核显与纯 CPU，无需手动调参）

内置 `hwlab/hardware.py` + `hwlab/runtime.py` + 28 层原生 SDPA + 特征缓存 + `UNet-NHWC` + 区间 CFG (`0.65`) + OOM 自动降批护栏：

| 硬件环境 | 自动加速与精度 | 自动批 / 峰值显存 | 默认模式 / 步数 | 日常使用影响 |
| :--- | :---: | :---: | :---: | :--- |
| **NVIDIA 2~4 GB 老卡**（GTX 1650 等） | CUDA `fp16` | `B=4`（仅 **~0.56 GB**） | `ai_only` / 12 步 / 2 变体 | 后台低优先级，零掉帧 |
| **NVIDIA 6 GB 笔记本**（RTX 3050/4050） | CUDA `bf16/fp16` | `B=12`（仅 **~0.98 GB**） | `ai_only` / 12 步 / 2 变体 | 后台低优先级，微调自动 4×2 梯度累积 |
| **NVIDIA 8 GB 笔记本**（RTX 4060/5060） | CUDA `bf16` | `B=16`（仅 **~1.17 GB**） | `ai_only` / 12 步 / 3 变体 | 仅占 14% 显存，绝不触碰共享内存换页 |
| **NVIDIA 12 GB+ 显卡**（RTX 3060 12G / 4070+） | CUDA `bf16` | `B=24`（仅 **~1.21 GB**） | `ai_only` / 12 步 / 4 变体 | 全速且空闲 3 分钟自动归还显存 |
| **Intel Arc / Core Ultra 核显** | 原生 **XPU** `bf16/fp16` | `B=8~12` | `ai_only` / 10 步 / 2 变体 | 自动桥接缺失算子，免装 CUDA |
| **Apple Silicon 核显**（M1–M4） | 原生 **MPS** `fp16` | `B=8~12` | `ai_only` / 10 步 / 2 变体 | 自动桥接缺失算子 |
| **AMD/旧 Intel 核显 & 纯 CPU 轻薄本** | **oneDNN `bf16`**（40ms 实测自适应） | `B=4`（仅占 ~55% 线程） | **`hybrid` 亲笔直出** / 8 步 / 1 变体 + **零微调开箱** | `BELOW_NORMAL` 后台礼让，边刷网页/看网课丝滑不卡 |

---

## ✨ 核心特性

- **✍️ 在线压感手写采字板（支持电脑数位板 & 局域网平板安全直写）**：本机默认 `hwlab studio`（仅监听 `127.0.0.1` + 双域会话 Token 鉴权 + 同端口精确 CORS）；需平板直连采字时显式启动 `hwlab studio --lan --port 8767`，用终端打印的独立低权限 `?token=` 链接在 iPad/平板实时手写，彻底告别 OneNote 中转与切片。
- **🧠 Unicode IDS 科学采字与结构感知检索**：内置 7,262 字离线部件拆解库，Greedy Set-Cover 最优 300 字表达成 **94.2% 加权部件覆盖 + 12/12 汉字结构**；推理期按共享偏旁自动挑选亲笔参考字，大幅降低冷门字翻车率。
- **🎲 汉字全 AI 动态多变体防重**：`Content-Perturbed Diffusion Sampling` + 无放回洗牌发牌机，出现 $\le 5$ 次的重复字 100% 零双胞胎；数字、字母、希腊符号与高频带角标变量（如 $f_{c0}, U_{\max}, R^2$）走亲笔原比例直出。
- **🔍 仿真手写纸鼠标框选修字**：排版引擎导出精准单字坐标 `layout_boxes.json` 并自动初筛可疑字标红框；在画布上鼠标一框即可对比「标准宋体 vs AI 手写」，一键本机 GPU 高 CFG（`8.0~8.4`）手术重修并原地刷新。
- **📖 图片版物理实验书按章极速切图**：基于 `PyMuPDF` 自动解析纯扫描 PDF 书签目录，0.4 秒按实验名切出对应章节高清 PNG 给多模态 AI 直接读公式与思考题，零 OCR 乱码。
- **📊 AI 实验助教与确定性实验引擎 (`hwlab/experiment/`)**：纯 Python AST 安全沙箱完成测量误差分析（$u_A/u_B/u_c$、Grubbs 保留/剔除双对照确认）、加权/普通线性与多项式拟合、SI 量纲校验、协方差误差传递、OCR 置信度溯源与 300 DPI 中文曲线图/规范三线表绘制；配合严格按实验工作区隔离的 `IssueManager`（`Blocker` 仅认引擎自动消解与历史回溯 / `Confirmation` / `Suggestion`）、可撤回原值保护（`original_spec` + `revert`）、乐观文件锁 + SHA-256 `approval_manifest` 防 TOCTOU 不可变快照审批，未通过校验与正式批准硬闸门禁止生成最终手写 PDF。
- **🧩 跨平台双通道架构（零 API 绑架）**：
  - **Antigravity**：一键装成内置 **SEP-1865 MCP App** 插件，左侧直接用原有订阅对话，右侧辅助栏 2.5 秒自动同步画布、框选修字与导出；
  - **Codex CLI / DeepSeek Harness / Claude / Cursor / 网页 AI**：接入标准 `hwlab mcp` + 运行 `hwlab studio` 在浏览器打开完全一致的画布（零 Node.js 运行依赖）。
- **🔒 隐私强隔离 & 零 TeX Live**：所有个人姓名、学号、手写字库、模型权重与实验书严格隔离在 `.gitignore` 忽略的 `local/` 内；全流程纯 Python，无需安装数 GB 的 TeX Live。

---

## 🚀 快速开始（Windows / macOS / Linux）

### 1. 准备官方底模
将开源 [FontDiffuser](https://github.com/yeungchenwa/FontDiffuser) 源码及预训练权重放置于项目根目录 `FontDiffuser/`（如使用已预置底模的测试包，此步可跳过）。

### 2. 一键安装环境（零 TeX Live、零 Node.js、自动匹配显卡/驱动）

- **Windows（PowerShell）**：
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
  ```
  脚本会自动探测本机 `nvidia-smi` 驱动支持的 CUDA 版本，精准匹配 `cu128 / cu124 / cu121 / cu118`（无 NVIDIA 显卡自动安装轻量化 CPU 版；也可传 `-CpuOnly` 或 `-CudaTag cu124` 手动指定），同时创建 `.venv`、初始化 `local/profile.yaml`，并在 `local/mcp_ready/` 与 `local/dsh_plugin_ready/` 生成已填好本机路径的 **Antigravity / Codex / DeepSeek Harness** 配置与插件。

- **macOS（Apple Silicon MPS / Intel）与 Linux**：
  ```bash
  bash ./setup_unix.sh
  ```

### 3. 录入你的手写数据并微调（两种方式任选）
- **方式 A（推荐，在线压感直采）**：
  ```powershell
  # 本机电脑浏览器直采（默认安全绑定 127.0.0.1）：
  .\.venv\Scripts\hwlab.exe studio --port 8767
  # 如需同 Wi-Fi 下 iPad/平板跨设备采字，显式加 --lan（终端会生成一次性 Token 链接）：
  .\.venv\Scripts\hwlab.exe studio --lan --port 8767
  ```
  打开浏览器后点左侧 **「✍️ 在线采字」** 写完基础 150 字（或最优 300 字）→ 点右侧 **「启动本地个人模型微调」**（按显卡显存自动适配混合精度与梯度累积，主流 GPU 约 1–3 分钟）。
- **方式 B（传统平板采字表流）**：
  ```powershell
  .\.venv\Scripts\hwlab.exe sheet generate --preset 150
  # 用平板写完导出到 local/filled_sheets/ 后：
  .\.venv\Scripts\hwlab.exe sheet extract
  .\.venv\Scripts\hwlab.exe train --steps 600
  ```

### 4. 三步极简产出你的手写报告
1. **配置**：搜实验书章节（或拖入课堂 PPT + 原始实验数据照）→ 核对页眉 → 点 **「① 开始实验」**；
2. **工作区**：AI 自动数据体检、画 300 DPI 中文图与写精简报告 → 右侧自动同步审稿 → 点 **「② 确认定稿 · GPU 渲染手写」**；
3. **渲染导出**：浏览仿真报告纸 → 鼠标框选任意可疑字原地高 CFG 重修 → 点 **「③ 导出 PDF」**（自动将原始数据记录无损附在末尾）。

---

## 试用反馈与诊断日志

在 Studio 的「设置与字库体检」中点击「导出诊断日志」，或运行 `hwlab diagnostics --output handwritinglab-diagnostics.json`。分享 JSON 时请注明卡在哪一步和预期结果。文件最多保留最近 300 条操作记录，包含版本、操作、结果、耗时及错误类别。报告内容、实验数据、笔迹、路径、令牌和完整报错不写入。诊断日志只保存在本机，由用户主动分享。

若安装在 `hwlab` 能运行前就失败，请提供安装终端中与失败相关的几行信息。

## 📂 项目结构

```text
HandwritingLab/
├── hwlab/                  # 核心无头 Python 包（5 层无环 DAG）
│   ├── config.py           # 跨平台字体与自适应配置模型
│   ├── hardware.py         # 跨硬件探测与自适配引擎（NVIDIA 全系/MPS/CPU + 驱动诊断）
│   ├── data/               # Unicode IDS 引擎、采字表、透视切片、图片版教材切图、资产归档
│   ├── experiment/         # AI 实验助教工作流、IssueManager、SI 单位量纲、确定性计算与结构化审计
│   ├── model/              # SDPA 加速扩散推理、特征缓存与全硬件梯度累积微调
│   ├── glyph/              # 忠实原笔触校准、多变体洗牌池、保真度缓存与高 CFG 修字
│   ├── render/             # LaTeX 公式 AST、手绘符号、Markdown 解析与多线程多页排版
│   ├── service.py          # 统一应用服务层与常驻热模型缓存（空闲自动归还显存）
│   ├── api/                # 标准 MCP Server (SEP-1865 MCP App) & FastAPI Studio 服务
│   └── ui/studio.html      # 预编译单文件双通道交互画布（运行零 Node 依赖）
├── web/                    # 画布前端源码（React 19 + TypeScript + Vite Singlefile）
├── plugins/                # 各平台原生图形插件（含 DeepSeek Harness Cordis 侧栏插件）
├── configs/                # 通用纸张模板、自适应示例配置与 MCP 模板（零个人隐私）
├── skills/                 # 跨平台 Agent 技能包（物理实验全链路 & 手写审字）
├── tests/                  # 自动化核心单元、安全门禁与四类物理实验端到端工作流测试（49 项；2.5s 心跳用轻量 stat 探测，最终审批与渲染一律基于真实 SHA-256）
├── setup_windows.ps1       # Windows 全硬件自动匹配一键安装脚本
├── setup_unix.sh           # macOS (MPS) / Linux (CUDA/CPU) 一键安装脚本
├── AGENTS.md               # 通用 Agent 自动执行规范
├── TESTER_GUIDE.md         # 新手用户快速上手指南
└── local/                  # [.gitignore 隔离] 个人隐私配置、亲笔字、权重、实验书与输出
```

---

## 📜 开源协议

本项目基于 [MIT License](LICENSE) 开源。请尊重学术诚信，仅将个人手写模型用于合法合规的个人笔记、展示与整理场景，严禁未经授权克隆他人笔迹。
