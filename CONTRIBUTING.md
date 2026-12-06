# Contributing to HandwritingLab

欢迎提交 Issue、纸张模板 PR 与功能改进！为保证项目长期轻量、无环解耦与隐私安全，请遵守以下开发规范：

## 1. 严格 5 层无环架构（DAG）

```text
Layer 4: hwlab/cli.py, hwlab/api/mcp_server.py, hwlab/api/studio_server.py  (薄交互壳)
Layer 3: hwlab/service.py                                                    (唯一应用服务层 / Single Source of Truth)
Layer 2: hwlab/glyph/*, hwlab/render/*                                       (字形校准、缓存、QA 与流式排版引擎)
Layer 1: hwlab/data/*, hwlab/model/*                                         (IDS 引擎、采字表、教材切图、扩散模型后端)
Layer 0: hwlab/config.py                                                     (跨平台字体发现与 YAML 数据类)
```

- **禁止跨层反向依赖**：CLI、MCP 与 FastAPI 仅做参数解析与协议转换，所有业务编排必须收拢到 `hwlab/service.py`。
- **stdio MCP 纯净原则**：`hwlab/api/mcp_server.py` 已将全局 `sys.stdout` 重定向至 `sys.stderr`，请勿绕过该机制直接写文件描述符 1。

## 2. 隐私与大文件铁律

- **严禁提交个人数据**：所有真实姓名、学号、亲笔字库、微调权重、实验书 PDF、学校带校徽纸张扫描图必须放在被 `.gitignore` 忽略的 `local/` 目录内。
- **提交前必须零隐私扫描**：确保 `git status` 不包含 `local/`、`FontDiffuser/`、`.venv/`、`web/node_modules/` 或个人绝对路径。

## 3. 本地开发与测试命令

```powershell
# 1. 运行后端全量单元测试（需全部通过）
python -c "import inspect, tests.test_core as tc; [f() for n, f in inspect.getmembers(tc, inspect.isfunction) if n.startswith('test_')]; print('ALL PASSED')"

# 2. 修改前端画布（web/）后重新打包单文件 hwlab/ui/studio.html
cd web
npx tsc --noEmit
npm run build

# 3. 浏览器实时调试画布
hwlab studio --port 8767
```

## 4. 笔迹还原原则

- 坚持统一忠实原笔触校准（`natural` + 连续 `stroke_weight`），不引入破坏自然笔锋的人造二值化滤镜。
- 欢迎通过 PR 向 `configs/papers/` 贡献各高校空白报告纸的纯几何 YAML 坐标配置（不含受版权保护的扫描底图）。
