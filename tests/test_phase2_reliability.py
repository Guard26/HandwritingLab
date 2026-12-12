from pathlib import Path

import pytest

from hwlab.api.mcp_server import dispatch_tool
from hwlab.service import (
    run_analyze_experiment,
    run_create_workspace,
    run_generate_report_draft,
    run_plot_experiment,
)


def test_interleaved_experiment_outputs_stay_in_their_workspaces(synthetic_glyph_profile):
    profile = synthetic_glyph_profile

    def generate(name, values):
        workspace = run_create_workspace(name, profile_path=profile)
        root = Path(workspace["workspace_dir"])
        spec = {"title": "周期测量", "measurements": [
            {"name": "周期", "symbol": "T", "unit": "s", "values": values, "instrument_error": 0.005},
        ]}
        run_analyze_experiment(spec=spec, workspace_dir=str(root), profile_path=profile)
        summary = str(root / "analysis_summary.json")
        plots = dispatch_tool("hwlab_plot_experiment", {"summary_path": summary, "profile": profile})
        draft = run_generate_report_draft(summary_path=summary, profile_path=profile)
        return root, Path(draft["md_path"]), Path(plots["figures"][0]["path"])

    first, first_draft, first_figure = generate("Experiment A", [0.50, 0.51])
    original = first_draft.read_bytes(), first_figure.read_bytes()
    second, second_draft, second_figure = generate("Experiment B", [1.50, 1.51])
    assert first_draft.is_relative_to(first) and first_figure.is_relative_to(first)
    assert second_draft.is_relative_to(second) and second_figure.is_relative_to(second)
    assert original == (first_draft.read_bytes(), first_figure.read_bytes())
    assert original != (second_draft.read_bytes(), second_figure.read_bytes())
    with pytest.raises((ValueError, PermissionError)):
        run_plot_experiment(
            summary_path=str(first / "analysis_summary.json"), out_dir=str(second / "figures"), profile_path=profile,
        )
