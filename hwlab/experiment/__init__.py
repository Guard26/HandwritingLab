"""
HandwritingLab 确定性物理实验引擎 (Experiment Engine)

与排版渲染层完全解耦，面向所有 AI Agent 与命令行提供确定性的物理计算、作图与审计能力：
- analyzer.py: 安全 AST 公式计算、A/B/合成不确定度、Grubbs/3σ 体检、加权/普通拟合与缺测拦截；
- plotter.py: 300 DPI 中文曲线图与标准学术三线表 PNG（零 `$...$` 中文下标、零图内冗长文本框）；
- report_builder.py: 可编辑精简版手写报告草稿生成与渲染前数值/单位/图表/缺失字形铁面审计闸门。
"""

from hwlab.experiment.analyzer import (
    analyze_experiment,
    format_value_with_uncertainty,
    load_experiment_spec,
)
from hwlab.experiment.plotter import (
    plot_experiment_assets,
    plot_fit_curve,
    plot_three_line_table,
)
from hwlab.experiment.report_builder import (
    generate_report_draft,
    validate_report,
)

__all__ = [
    "analyze_experiment",
    "format_value_with_uncertainty",
    "generate_report_draft",
    "load_experiment_spec",
    "plot_experiment_assets",
    "plot_fit_curve",
    "plot_three_line_table",
    "validate_report",
]
