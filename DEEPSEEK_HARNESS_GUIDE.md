# HandwritingLab × DeepSeek Harness 专属上手指南（v0.3.0-beta.2）

> 本发行包专为 **DeepSeek Harness (`@deepseek-ai/dsh`)** 定制：
> - ✅ **原生图形化右侧栏画布**：在 DeepSeek Harness Web/桌面端右侧直接显示与 Antigravity 版完全一致的手写画布（搜索引擎 60 章实验书 + 混丢材料区 + 在线压感采字板 + 仿真报告纸鼠标框选修字 + 末尾必附原始数据导出 PDF）；
> - ✅ **内置 60 章物理实验书 & 空白南大报告纸 & 官方底模**：开箱零配置、免翻墙、零 TeX Live、零 Node.js 运行依赖；
> - ✅ **后续升级 100% 保留笔迹资产**：你的亲笔字和 189 MB 权重存放在 `local/`，永远无需重写。

---

## 第一步：一键安装本地 Python 引擎（约 3–5 分钟，仅做一次）

1. 将项目文件夹放到空间充足的目录（避免过深中文路径），在目录内打开 PowerShell 执行：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```
   （macOS / Linux 运行 `bash ./setup_unix.sh`）
2. 脚本会自动检测本机显卡与驱动 CUDA 版本并安装最匹配的 PyTorch（无独显自动走轻量化 CPU 档位，4~24 GB+ 显卡自动适配显存与精度），同时在 `local/dsh_plugin_ready/` 生成**已自动填好你电脑真实路径**的 DeepSeek Harness 原生插件！

---

## 第二步：加载 DeepSeek Harness 原生侧栏图形插件

任选一种最顺手的方式接入 DeepSeek Harness：

- **方式 A（命令行一键注册，推荐）**：
  ```powershell
  dsh plugin add ".\local\dsh_plugin_ready"
  ```
- **方式 B（手动合并 Cordis Profile 补丁）**：
  打开 `local/dsh_plugin_ready/cordis.patch.yml`，将里面的两个插件节点复制追加到 `~/.dsh/profiles/<你的profile>/cordis.patch.yml`，并启用客户端注入 `lib/client.js`。

启动 DeepSeek Harness（例如 `npx @deepseek-ai/dsh web`）后：
- 后台会自动托管拉起本地 `hwlab studio` 画布服务，**右侧栏直接出现 `HandwritingLab` 标签页**！
- 如遇到任何端口/权限拦截，也可以随时单独运行 `.\.venv\Scripts\hwlab.exe studio --port 8767` 本机打开（需要跨设备平板直连时再显式加 `--lan` 并使用终端生成的一次性 Token 链接）。

---

## 第三步：录入你自己的手写数据（平板直写最爽！）

> 首次打开画布时，顶栏会弹出**红色硬性提示**提醒你尚未录入手写数据。

1. **🔥 平板浏览器直写（免 OneNote、免传图切字）**：
   电脑运行 `.\.venv\Scripts\hwlab.exe studio --lan --port 8767`（仅开放只读+采字且带随机会话 Token 校验），同 Wi-Fi 下用 iPad / 平板浏览器打开终端打印的带 `?token=` 链接 → 点左侧 **`✍️ 在线采字`** → 拿触控笔在米字格里写完基础 150 字（或最优 300 字）→ 点右侧 **「启动本地 GPU 个人模型微调」**（约 1–2 分钟）。
2. **传统平板写采字表**：用 `hwlab sheet generate --preset 150` 生成 PNG 写完后，**直接把写好的图片丢进 DeepSeek Harness 对话框**，说一句 *「帮我归档切字并微调个人模型」* 即可。

---

## 第四步：日常 3 次点击搞定大学物理实验报告

1. **① 配置与混丢材料**：
   - 顶栏已默认绿灯 **`实验书 60章`** 与 **`纸张：nju_physics`**；
   - 在顶部搜索框搜实验名选用章节（若是自编讲义就跳过），把 **课堂 PPT 与手机拍的原始数据照混在一起直接拖进大投递区**（不用怕放反，AI 会自动视觉分辨！），改好页眉后点 **「① 开始实验」**。
2. **② 审稿定稿**：
   - 切到 **「工作区」**，DeepSeek 跑完 300 DPI 图表和精简版报告后右侧 2.5 秒自动同步显示（点图表名直接看高清大图）；
   - 看完稿聊改完，点右上角 **「② 确认定稿 · GPU 渲染手写」**。
3. **③ 鼠标框选修字 & 导出终稿 PDF**：
   - 仿真南大报告纸上自动标出可疑红框，鼠标拖框即可原地对比标准宋体并一键本机 GPU 高 CFG 重修；
   - 点 **「③ 导出 PDF」**，系统自动将本次原始实验数据/签字记录页无损拼在报告末尾，直接交作业！
