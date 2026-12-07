# HandwritingLab 演进路线图与实时进度（ROADMAP）

> **当前状态**：**Phase 1、Phase 2、Phase 2.5 与 Phase 3 MVP（双通道单文件手写画布 + SEP-1865 MCP App 插件 + 图片版实验书秒搜切图 + 纸面鼠标框选修字）均已 100% 落地验收！**

---

## Phase 1：Headless 内核重构 + `hwlab` CLI 命令行闭环（✅ 已完成）

- [x] **标准包架构与隐私隔离**：拆分为无头内核 `hwlab/`（`config / data / model / glyph / render`）、`pyproject.toml`、`.gitignore`、`configs/papers/`，个人数据隔离于 `local/`，旧脚本归档至 `scripts/legacy/`
- [x] **权重瘦身 87.7%**：清理 `step_150/300/450` 冗余检查点，黄金模型转为半精度 `bf16 safetensors` 增量权重（仅 `unet + style_encoder`，`1,534.6 MB → 189.5 MB`）
- [x] **采字切片断链修复 + 动态带角标采字表**：`hwlab sheet extract` 一次同步导出 `chars_96 / chars_128 / chars_natural / natural_index.json`（相对路径）；`hwlab sheet generate --from-md` 自动扫描报告生成 Top 25 高频带角标补充页（如 $f_{c0}, U_R, U_{\max}, R^2, \tau_{\text{RLC}}$）
- [x] **全硬件 SDPA + 特征缓存 + CPU LUT/LRU 双端极限提速**：无侵入替换 28 层原生 SDPA FlashAttention + 预计算条件特征缓存 + `split_cfg` 拆分前向 + 全硬件自适配引擎（`hwlab/hardware.py`，覆盖 2–24 GB+ NVIDIA / Apple MPS / 纯 CPU），峰值显存暴降 68%~80%（`B=16` 仅占 `~1.07 GB`，`B=4` 仅 `~0.56 GB`），`12 步` 单字提速 2×+；常驻热模型缓存（空闲 5 分钟自动归还显存）+ 持久化保真度缓存 + 多线程页面写盘，翻页 `< 2 ms`、完整长报告重渲 `~1 s`
- [x] **完整科学公式与 Markdown 排版引擎**：自适应高度手绘大括号 `\left(...\right)`、超宽独立公式按 `\quad` 自动折行/缩放、Multiply 高清图表/三线表自然融合、修复间隔号 `·` / Windows BOM / 跨公式 `**`、内置零素材 `blank_a4` 通用稿纸
- [x] **汉字全 AI 按需动态多变体防重**：
  - 默认 `hanzi_mode="ai_only"`（汉字全 AI 动态多变体，数符/字母/希腊符号/动态角标亲笔直出）；
  - 按文档出现频次增量预算（出现 1 次只算 1 变体省算力，重复字按需补齐至 $\min(N, 5)$ 个独立变体）；
  - **Content-Perturbed Diffusion Sampling**：内容图生理低频微弹性形变 + 跨体态 16 字风格参考池，彻底消除同字双胞胎感；
  - **无放回洗牌发牌机（Deck-Shuffle）**：出现 $\le 5$ 次全篇 100% 零底层字形重复
- [x] **单测与端到端目视验收**：9 项单元测试全过，完整 10 页 RLC 报告 PDF、`sheet_06` 动态角标页、《沁园春·雪》全 AI 防重版与 `blank_a4` 均逐页目视通过

---

## Phase 2：Agent Harness 生态集成 + AI 视觉审字与自动归档（✅ 已完成）

- [x] **AI 视觉质检开关与高 CFG 定向纠错（`hwlab/glyph/qa.py`）**：支持 `qa_enabled` / `--qa` 生成「标准参照 vs AI手写」质检对照板；`hwlab qa repair` / `hwlab_repair_glyphs` 实测一次性修好「风×3 / 飘 / 武」并支持 `--chars` 顽固字补写页
- [x] **自动建夹与图片智能归档（`hwlab/data/ingest.py`）**：`hwlab workspace create` 建标准目录，`hwlab ingest` 支持本地特征初判（品红靶标/白底占比）+ Agent 视觉确认后自动归档重命名
- [x] **零依赖标准 MCP Server（`hwlab/api/mcp_server.py`）**：JSON-RPC 2.0 over stdio，暴露 7 Tools + 2 Prompts（`glyph_visual_qa_prompt`、`auto_ingest_images_prompt`），附 Antigravity / Codex / DeepSeek Harness 配置模板（`configs/mcp/`）
- [x] **跨 Agent 技能文件（`skills/handwriting-lab/SKILL.md`）**：同步安装至物理实验工作区 `.agents/skills/handwriting-lab/SKILL.md`，11/11 单元测试全过

---

## Phase 2.5（v2.0 笔迹品质核心跃迁）：IDS 结构感知 + 300 字最优采字表（✅ 已完成）

- [x] **离线 Unicode IDS 资产（`hwlab/data/assets/ids_compact.json`）**：140.3 KB 涵盖 7,262 常用汉字与 GB2312 一级 3,755 常用字，随包离线分发
- [x] **加权 Set-Cover 最优字表与覆盖体检（`hwlab/data/ids_engine.py`）**：新增 `hwlab sheet coverage`、`--preset 300`（94.23% 部件覆盖 / 12/12 结构）与老用户免重抄 `--preset 300-delta`（仅补 3 页 150 字即达 91.2% / 12/12 结构）
- [x] **推理期 IDS 结构感知风格检索（`style_retrieval="ids"` 默认启用）**：按共享偏旁 + 相同顶层结构零成本检索 Top-6 亲笔参考字，10 复杂未见字 A/B 实测 10/10 一次成型零翻车，12/12 单元测试全过
- [x] **全量代码审计、架构收拢与二次极限提速**：抽取统一应用服务层 `hwlab/service.py`（消除 `cli.py` 与 `mcp_server.py` 重复编排与反向依赖，直通 Phase 3 FastAPI）；落地 `_candidates_cache` + 单步 `cv2.warpAffine` + `uint16` 正片叠底，10 页含 7 图完整报告渲染再降 **`3.14 s → 1.34 s`（总函数调用数暴跌 80%）**
- [ ] *（用户随时自选）* 写完增量 3 页补盲表或 `sheet_06` 复合角标表后运行 `hwlab sheet extract` 即可生效

---

## Phase 3：跨平台双通道手写画布 + MCP App 插件生态（✅ MVP 核心闭环已完成）

- [x] **图片版物理实验书按章切图引擎（`hwlab/data/textbook.py`）**：基于 `PyMuPDF` 自动解析纯扫描 PDF 书签目录（实测 297 页 / 60 章秒级建索，按实验名搜索并切出章节高清 PNG 仅 `0.47 s`），告别 OCR 公式乱码
- [x] **单字精准边界框导出（`engine.py` + `pool.py`）**：渲染同步输出 `layout_boxes.json`（每字像素坐标 + 精准 AI 变体号 `字:v`），联动骨架保真初筛，支撑纸面鼠标框选修字与自动高亮可疑红框
- [x] **开放标准 SEP-1865 MCP App + 跨平台 `hwlab studio` 双外壳**：
  - `hwlab/api/mcp_server.py` 暴露 `ui://hwlab/studio.html` 资源、右侧辅助栏（`aux_pane`）与全屏入口（`global`）及 App-Only 工具，100% 向后兼容 Codex CLI / DeepSeek Harness / Claude / Cursor；
  - `hwlab/api/studio_server.py`（`hwlab studio`）基于 FastAPI + SSE 文件热监听托管同一份单文件前端，供任意非 MCP App 平台在浏览器打开相同画布
- [x] **NapCatQQ 丝滑风单文件双通道前端（`web/` → `hwlab/ui/studio.html`）**：自动跟随宿主/系统亮暗主题，打通「配置与实验书切图 → 可折叠工作区审稿 → 仿真手写纸与鼠标框选高 CFG 修字 + 集成导出弹窗」全链路
- [x] **正式打包 Antigravity Plugin**：安装至 `~/.gemini/config/plugins/handwriting-lab/`，零窗口切换直接复用订阅额度
- [ ] *（Phase 3.5 可选扩展）* 可视化鼠标标定新报告纸、远程 GPU 节点切换与 Tauri v2 原生桌面安装包

---

## Phase 4：多端形态与在线压感采字（⏳ 远期规划）

- [ ] iPad / Android / 触控本 Web PWA 压感采字端（浏览器直写直采，免去 OneNote 中转与透视纠偏）
- [ ] 跨设备个人笔迹包（`.hwpack`）与开源社区纸张模板仓库
