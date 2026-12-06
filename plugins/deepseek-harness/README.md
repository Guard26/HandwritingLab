# HandwritingLab for DeepSeek Harness (`dsh-plugin-handwriting-lab`)

面向 **DeepSeek Harness (`@deepseek-ai/dsh`)** 的官方 Cordis 规范插件包：
- **原生右侧栏图形画布**：通过 `sidebarRightTabs.register` + `slots.register('sidebar.right.pane.tab')` 直接在 DeepSeek Harness 会话右侧栏内嵌完整 `HandwritingLab Studio` 图形界面（与 Antigravity 版视觉和交互 100% 一致！）；
- **自动进程托管**：`lib/server.js` 随 DeepSeek Harness 自动拉起本地 `hwlab studio` 画布服务，退出自动回收；
- **原生 MCP + Skills 注册**：通过 `@deepseek-ai/dsh-mcp-client` 挂载全部 13 个工具，并通过 `ctx.skills` 渐进披露物理实验全链路规范与手写审字技能。

## 快速安装（运行 `setup_windows.ps1` 后）

一键部署脚本会自动将路径写入 `local/dsh_plugin_ready/`，然后执行以下任意一种方式即可加载：

```powershell
# 方式 1：通过 DeepSeek Harness CLI 直接注册本地插件目录
dsh plugin add ".\local\dsh_plugin_ready"

# 方式 2：将 local/dsh_plugin_ready/cordis.patch.yml 中的节点合并到 ~/.dsh/profiles/<你的profile>/cordis.patch.yml
```

打开 DeepSeek Harness Web/桌面端（`npx @deepseek-ai/dsh web`）后，在右侧边栏即可直接点开 **HandwritingLab** 面板！
- 左侧对话正常用你的 DeepSeek 模型识图/写代码画图/写报告；
- 右侧画布每 2.5 秒自动同步文档与图表，支持鼠标框选歪字原地 GPU 高 CFG 修补、在线压感采字、以及末尾必附原始实验数据记录导出 PDF！
