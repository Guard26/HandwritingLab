# 阶段二使用说明

## 已有实验与审字

用 `hwlab workspace open "D:\Experiments\周期"` 或在 Studio 配置页直接打开已有目录。项目标识写入 `.hwlab/project.json`，表头、材料及最近打开记录保存在当前个人目录的工作区注册表。项目移动后请重新打开并核查外部引用。修改表头须重新定稿。上传失败时可只重试失败项，嵌入宿主支持按行粘贴本机路径。

渲染后输入页码按 Enter 跳转，左右键翻页。框选后点“补写并锁定亲笔”，在在线采字的“锁定补写表”可重复录入。重新渲染时使用最近的亲笔字形。尚未采到的字沿用现有渲染策略。

## 个人目录

关闭正在写入资产的进程后运行 `hwlab migrate-home "D:\Data\HandwritingLab"`。目标须为新目录。默认从仓库 local 复制个人配置、数据集、微调权重、采字表、模板、底纸、教材、规则与字形缓存。实验输出、会话注册表、临时文件和通用底模保留原位。命令会核对 SHA-256 并试读图片和亲笔索引。独立外部资产路径需先整理。

在 PowerShell 中用 `$env:HWLAB_HOME = 'D:\Data\HandwritingLab'` 试用新目录，运行 `hwlab doctor --json` 核对资产。移除该环境变量并重启即可切回旧目录，两份数据不自动同步。

## 外部计算

在已分析的实验根目录内建立 calc 子目录，放置以下四个非空文件。

- input.json 为 experiment_state.json 中的 spec 对象，须与当前规格一致。
- calculate.py 为实际使用的 Python 脚本，导入器不会执行它。
- environment.json 记录 Python 版本和依赖，例如 `{"python":"3.12","packages":{"numpy":"2.2"}}`。
- results.json 是名称到有限数值的映射，例如 `{"周期(s)":1.52}`。

运行 `hwlab import-results "D:\Experiments\周期" calc`，重新生成草稿，保留末尾自定义结果区段，人工审核计算依据并重新定稿。任一文件改变后需重新计算和导入。哈希仅验证一致性，不能证明脚本或结果正确。原有测量、不确定度与审批检查仍然生效。
