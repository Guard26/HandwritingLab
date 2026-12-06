# HandwritingLab (`v0.3.0-beta.1`)

> **个人手写笔迹数字化、小样本扩散微调、物理实验全流程自动化与跨平台交互式手写画布（零 TeX Live 依赖）。**

HandwritingLab 让你只需亲笔书写 **150~300 个科学精选汉字**，即可在本地消费级显卡上 1–2 分钟微调出仅 **`189 MB`** 的个人专属手写模型；配合 **AI Agent 插件（MCP / MCP App）** 或 **独立浏览器画布（`hwlab studio`）**，将 Markdown 报告、LaTeX 复杂数学公式与 300 DPI 数据图表，一键排版为逼真自然、同字零重复的多页 A4 手写 PDF（并支持末尾自动附原始实验记录）。

---

## ✨ 核心特性（v0.3.0-beta.1）

- **✍️ 在线压感手写采字板（支持电脑数位板 & 局域网平板直写）**：打开 `hwlab studio --host 0.0.0.0`，用 iPad / 平板浏览器直接拿 Apple Pencil / 触控笔在米字格里写字，实时入库 `chars_96 / chars_natural`，彻底告别 OneNote 中转；也保留传统采字表拍照自动透视切片。
- **🧠 Unicode IDS 科学采字与结构感知检索**：内置 7,262 字离线部件拆解库，Greedy Set-Cover 最优 300 字表达成 **94.2% 加权部件覆盖 + 12/12 汉字结构**；推理期按共享偏旁自动挑选亲笔参考字，大幅降低冷门字翻车率。
- **🎲 汉字全 AI 动态多变体防重**：`Content-Perturbed Diffusion Sampling` + 无放回洗牌发牌机，出现 $\le 5$ 次的重复字 100% 零双胞胎；数字、字母、希腊符号与高频带角标变量（如 $f_{c0}, U_{\max}, R^2$）走亲笔原比例直出。
- **🔍 仿真手写纸鼠标框选修字**：排版引擎导出精准单字坐标 `layout_boxes.json` 并自动初筛可疑字标红框；在画布上鼠标一框即可对比「标准宋体 vs AI 手写」，一键本机 GPU 高 CFG（`8.0~8.4`）手术重修并原地刷新。
- **📖 图片版物理实验书按章极速切图**：基于 `PyMuPDF` 自动解析纯扫描 PDF 书签目录，0.4 秒按实验名切出对应章节高清 PNG 给多模态 AI 直接读公式与思考题，零 OCR 乱码。
- **🧩 跨平台双通道架构（零 API 绑架）**：
  - **Antigravity**：一键装成内置 **SEP-1865 MCP App** 插件，左侧直接用原有订阅对话，右侧辅助栏 2.5 秒自动同步画布、框选修字与导出；
  - **Codex CLI / DeepSeek Harness / Claude / Cursor / 网页 AI**：接入标准 `hwlab mcp` + 运行 `hwlab studio` 在浏览器打开完全一致的画布（零 Node.js 运行依赖）。
- **🔒 隐私强隔离 & 零 TeX Live**：所有个人姓名、学号、手写字库、模型权重与实验书严格隔离在 `.gitignore` 忽略的 `local/` 内；全流程纯 Python，无需安装数 GB 的 TeX Live。

---

## 🚀 快速开始（Windows）

### 1. 准备官方底模
将开源 [FontDiffuser](https://github.com/yeungchenwa/FontDiffuser) 源码及预训练权重放置于项目根目录 `FontDiffuser/`（如使用已预置底模的 Beta 测试包，此步可跳过）。

### 2. 一键安装环境（零 TeX Live、零 Node.js）
```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
```
脚本会自动创建 `.venv`、安装 PyTorch CUDA 与全套绘图/画布依赖、初始化 `local/profile.yaml`，并在 `local/mcp_ready/` 自动生成已填好本机路径的 **Antigravity / Codex / DeepSeek** MCP 配置文件。

### 3. 录入你的手写数据并微调（两种方式任选）
- **方式 A（推荐，在线压感直采）**：
  ```powershell
  .\.venv\Scripts\hwlab.exe studio --host 0.0.0.0 --port 8767
  ```
  在电脑浏览器打开 `http://127.0.0.1:8767`（或同 Wi-Fi 下用 iPad/平板打开 `http://<电脑IP>:8767`）→ 点左侧 **「✍️ 在线采字」** 写完基础 150 字（或最优 300 字）→ 点右侧 **「启动本地 GPU 个人模型微调」**（RTX 显卡约 1–2 分钟）。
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

## 📂 项目结构

```text
HandwritingLab/
├── hwlab/                  # 核心无头 Python 包（5 层无环 DAG）
│   ├── config.py           # 跨平台字体与配置模型
│   ├── data/               # Unicode IDS 引擎、采字表、透视切片、图片版教材切图、资产归档
│   ├── model/              # FontDiffuser 扩散推理与 bf16 safetensors 微调
│   ├── glyph/              # 忠实原笔触校准、多变体洗牌池、视觉质检与高 CFG 修字
│   ├── render/             # LaTeX 公式 AST、手绘符号、Markdown 解析与多页仿真纸排版
│   ├── service.py          # 统一应用服务层（Single Source of Truth）
│   ├── api/                # 标准 MCP Server (SEP-1865 MCP App) & FastAPI Studio 服务
│   └── ui/studio.html      # 预编译单文件双通道交互画布（运行零 Node 依赖）
├── web/                    # 画布前端源码（React 19 + TypeScript + Vite Singlefile）
├── configs/                # 通用纸张模板、示例配置与 MCP 模板（零个人隐私）
├── skills/                 # 跨平台 Agent 技能包（物理实验全链路 & 手写审字）
├── tests/                  # 自动化核心单元测试（15/15）
├── setup_windows.ps1       # Windows 一键全链路安装脚本
├── AGENTS.md               # 通用 Agent 自动执行规范
├── TESTER_GUIDE.md         # 室友/内测用户快速上手指南
└── local/                  # [.gitignore 隔离] 个人隐私配置、亲笔字、权重、实验书与输出
```

---

## 📜 开源协议

本项目基于 [MIT License](LICENSE) 开源。请尊重学术诚信，仅将个人手写模型用于合法合规的个人笔记、展示与整理场景，严禁未经授权克隆他人笔迹。
