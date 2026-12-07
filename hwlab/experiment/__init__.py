"""HandwritingLab 物理实验数据分析、单位量纲、问题管理、工作流状态机、300 DPI 中文作图与报告校验引擎。"""

from hwlab.experiment.analyzer import (
    analyze_experiment,
    compute_spec_hash,
    format_value_with_uncertainty,
    load_experiment_spec,
)
from hwlab.experiment.issues import (
    SEVERITY_BLOCKER,
    SEVERITY_CONFIRMATION,
    SEVERITY_SUGGESTION,
    STATUS_ACCEPTED,
    STATUS_AUTO_RESOLVED,
    STATUS_DISMISSED,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Issue,
    IssueManager,
)
from hwlab.storage import RevisionConflictError
from hwlab.experiment.plotter import (
    plot_experiment_assets,
    plot_fit_curve,
    plot_three_line_table,
)
from hwlab.experiment.report_builder import (
    generate_report_draft,
    validate_report,
)
from hwlab.experiment.units import (
    UnitSpec,
    convert_value_to_si,
    evaluate_expr_dimensions,
    parse_unit,
)
from hwlab.experiment.workflow import (
    WORKFLOW_STATES,
    ExperimentWorkflow,
)

__all__ = [
    "analyze_experiment",
    "compute_spec_hash",
    "format_value_with_uncertainty",
    "load_experiment_spec",
    "plot_experiment_assets",
    "plot_fit_curve",
    "plot_three_line_table",
    "generate_report_draft",
    "validate_report",
    "Issue",
    "IssueManager",
    "SEVERITY_BLOCKER",
    "SEVERITY_CONFIRMATION",
    "SEVERITY_SUGGESTION",
    "STATUS_OPEN",
    "STATUS_RESOLVED",
    "STATUS_AUTO_RESOLVED",
    "STATUS_ACCEPTED",
    "STATUS_DISMISSED",
    "RevisionConflictError",
    "UnitSpec",
    "parse_unit",
    "convert_value_to_si",
    "evaluate_expr_dimensions",
    "ExperimentWorkflow",
    "WORKFLOW_STATES",
]
