# HandwritingLab 快速上手指南（全硬件开箱版）

> **零 TeX Live · 零 Node.js · 零额外 API 账单 · 全硬件自动适配（2~24 GB+ NVIDIA / Apple Silicon MPS / 纯 CPU 笔记本）**
> 后续版本升级均 100% 向下兼容 `local/` 目录，你今天写的手写数据**永远不需要重写**！

---

## 第一步：一键装环境（只需做一次，约 3–5 分钟）

1. 将项目文件夹放在任意空间充足、无过深中文路径的目录（例如 `HandwritingLab`）。
2. 在文件夹内打开 PowerShell，执行一键安装脚本（macOS/Linux 运行 `bash ./setup_unix.sh`）：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```
   - 脚本会自动检测你的显卡型号与驱动 CUDA 版本，精准安装最匹配的 PyTorch（`cu128/cu124/cu121/cu118`）；
   - 无 NVIDIA 独显会自动装轻量化 CPU 版（也可加 `-CpuOnly` 强制指定），且推理/微调参数全部自动适配你的显存，绝不卡爆内存。
3. 看到末尾输出 `hwlab doctor` 体检报告且提示 `local/mcp_ready/` 已生成，即安装成功！

---

## 第二步：接入你正在用的 AI 平台（任选其一，¥0 额外费）

安装脚本已经按你电脑的实际路径，把配置文件自动生成在 **`local/mcp_ready/`** 里了：

- **Codex CLI（ChatGPT 订阅）**：打开 `local/mcp_ready/codex_mcp_example.toml`，复制内容粘贴进 `~/.codex/config.toml`；
- **DeepSeek Harness**：直接指向 `local/mcp_ready/deepseek_harness_example.json` 或直接让 Agent 在本项目根目录工作（它会自动读根目录的 `AGENTS.md` 与 `skills/`）；
- **Antigravity（Google Pro 订阅）**：复制 `local/mcp_ready/antigravity_mcp_example.json` 配置，或将插件打包安装至 `~/.gemini/config/plugins/handwriting-lab/` 享受右侧栏原生内嵌画布！

---

## 第三步：录入你自己的手写数据（两种方式，平板超丝滑！）

> ⚠️ **硬性提醒**：未录入手写数据并微调前，软件顶部会亮红条提示且无法生成你的专属字迹。

### 🔥 方式 A（最推荐）：在线压感画布直写（免 OneNote、免导图、免切图）
1. 在电脑运行本机画布（默认仅本机 `127.0.0.1` 访问，自动鉴权）：
   ```powershell
   .\.venv\Scripts\hwlab.exe studio --port 8767
   ```
   如需使用平板（iPad / 华为 / 安卓）在**同一个宿舍 Wi-Fi** 跨设备手写采字，请显式启用带会话 Token 与采字白名单保护的 `--lan` 模式，并在平板打开终端打印的带 `?token=` 链接：
   ```powershell
   .\.venv\Scripts\hwlab.exe studio --lan --port 8767
   ```
2. 电脑打开 `http://127.0.0.1:8767`（或平板打开终端生成的 `?token=` 链接）；
3. 点左侧第 4 个钢笔图标 **「✍️ 在线采字」**：
   - 选 **「基础 150 字」**（约 8 分钟）或 **「最优 300 字」**（94%+ 部件覆盖，效果更惊艳）；
   - 直接用触控笔在米字格里正常书写，每写完一字点 **「保存并下一字」**，笔迹实时存入电脑字库；
4. 写完点右侧 **「启动本地 GPU 个人模型微调 (600步)」**（约 1–2 分钟），即产出你自己的 `189 MB` 专属模型！

### 方式 B：平板写采字表 PNG → 直接丢给 AI 对话框
1. 在终端生成 5 页采字表：
   ```powershell
   .\.venv\Scripts\hwlab.exe sheet generate --preset 150
   ```
2. 把 `local/templates/sheet_01~05.png` 导入平板笔记软件写完导出图片；
3. **直接把写好的几张图片一股脑丢进你的 AI 对话框**，说一句：
   > *「这是我写好的采字表，帮我自动归档、切字并微调个人模型」*

---

## 第四步：日常写物理实验报告（三步极简闭环！）

打开本地画布（`.\.venv\Scripts\hwlab.exe studio`）：
1. **① 配置与投递**：
   - 首次可在「配置」页右上角点 **「导入其他实验书」** 导入物理实验书 PDF（支持纯扫描图片版，自动识别书签目录！）；
   - 搜实验名选章节（或把课堂自编 PPT 和手机拍的原始实验数据照拖进下方两个大框，原始数据默认标记 **`📎 附末尾`**），改一下页眉个人信息（首次顺便改下 `local/profile.yaml` 永久记住你的姓名学号）；
   - 点 **「① 开始实验」** 把全部材料交给 AI 自动体检数据、跑 300 DPI 中文图与写精简报告。
2. **② 审稿定稿**：
   - 切到「工作区」，右侧 2.5 秒自动同步显示 AI 写好的报告与生成的 300 DPI 图表（点图表名直接看高清大图审查）；
   - 看完稿和 AI 聊改完后，点右上角 **「② 确认定稿 · GPU 渲染手写」**。
3. **③ 框选修字并导出 PDF**：
   - 在仿真南大报告纸上浏览效果，有极个别歪字直接**鼠标拖框框住它** → 弹出对比气泡点 **「高 CFG 重修」** 几秒原地修好；
   - 点右上角 **「③ 导出 PDF」**（默认勾选将原始数据记录无损附在 PDF 末尾），直接拿到完整可交作业的终稿 PDF！

---

## 常见问题速查
- **顶栏有「📄 纸张」和「📜 规则」入口**：默认已为你内置空白南大物理实验报告纸与全套物实规范，点顶栏胶囊随时可预览、切换或自定义修改。
- **报告里若临时出现楷体**：说明上次点了免 GPU 快速预览，点一下提示条里的 **「立即 GPU 补齐全部新字」** 即可全部变成你的亲笔字迹。
