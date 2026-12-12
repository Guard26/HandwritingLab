import math

import pytest

from hwlab.experiment import analyze_experiment, generate_report_draft


def test_shared_primitives_and_fit_aliases_preserve_covariance():
    result = analyze_experiment({
        "constants": {"x": {"value": 3, "uncertainty": 1}},
        "fits": [{"kind": "linear", "x_values": [1, 2, 3, 4, 5], "y_values": [2.1, 3.9, 6.2, 7.8, 10.1]}],
        "derived": [
            {"symbol": "y", "expr": "2*x"},
            {"symbol": "z", "expr": "y-2*x"},
            {"symbol": "difference", "expr": "fit_slope-slope"},
            {"symbol": "pred", "expr": "3*slope+fit_intercept"},
            {"symbol": "back", "expr": "pred-3*fit_slope"},
        ],
    })
    by_name = {node["symbol"]: node for node in result["derived"]}
    assert by_name["z"]["u_c"] == pytest.approx(0, abs=1e-8)
    assert by_name["difference"]["u_c"] == pytest.approx(0, abs=1e-8)
    # Closed form for these synthetic OLS data: x̄=3, ȳ=6.02, Sxx=10, fitted slope=1.99.
    residuals = [y - (6.02 + 1.99 * (x - 3)) for x, y in enumerate([2.1, 3.9, 6.2, 7.8, 10.1], 1)]
    residual_variance = sum(e * e for e in residuals) / 3
    assert by_name["pred"]["u_c"] == pytest.approx(math.sqrt(residual_variance / 5))
    assert by_name["back"]["u_c"] == pytest.approx(math.sqrt(residual_variance * (1 / 5 + 9 / 10)))


@pytest.mark.parametrize("covariances", [
    {"x:y": 2},
    {"x:y": 0.2, "y:x": 0.3},
    {"x:y": float("nan")},
    {"x:x": 0.5},
    {"x:y": 0.9, "y:z": 0.9, "x:z": -0.9},
    {"x:y": {"value": 0.5, "unit": "s"}},
])
def test_impossible_covariance_blocks_formal_results(covariances):
    result = analyze_experiment({
        "constants": {name: {"value": 3, "uncertainty": 1} for name in ("x", "y", "z")},
        "covariances": covariances,
        "derived": [{"symbol": "out", "expr": "x-y"}],
    })
    assert not result["can_render"]
    assert any(issue["code"] == "INVALID_COVARIANCE" for issue in result["issues"])
    assert result["derived"][0]["u_c"] is None


def test_perfect_correlation_and_si_covariance_conversion():
    result = analyze_experiment({
        "auto_convert_si": True,
        "constants": {"x": {"value": 10, "uncertainty": 1, "unit": "cm"},
                      "y": {"value": 10, "uncertainty": 1, "unit": "cm"}},
        "covariances": {"x:y": 1, "y:x": {"value": 1, "unit": "cm^2"}},
        "derived": [{"symbol": "out", "unit": "m", "expr": "x-y"}],
    })
    assert result["can_render"]
    assert result["derived"][0]["u_c"] == pytest.approx(0, abs=1e-10)


def test_incomplete_instrument_information_is_not_reported_as_zero(tmp_path):
    result = analyze_experiment({
        "measurements": [
            {"symbol": "T", "unit": "s", "values": [0.51]},
            {"symbol": "R", "unit": "s", "values": [0.51, 0.51]},
            {"symbol": "B", "unit": "s", "values": [0.51], "resolution": 0.01},
            {"symbol": "C", "unit": "s", "values": [0.51, 0.51], "ignore_instrument_error": True},
        ],
        "derived": [{"symbol": "D", "unit": "s", "expr": "2*T"}],
    })
    single, repeated, instrument, ignored = result["measurements"]
    assert single["mean"] == 0.51 and single["u_a"] is None and single["u_b"] is None and single["u_c"] is None
    assert repeated["u_a"] == 0 and repeated["u_c"] is None
    assert instrument["u_a"] is None and instrument["u_c"] == pytest.approx(0.005 / math.sqrt(3))
    assert ignored["u_b"] == 0 and ignored["u_c"] == 0
    assert result["derived"][0]["value"] == pytest.approx(1.02)
    assert result["derived"][0]["u_c"] is None and not result["can_render"]
    path = tmp_path / "draft.md"
    generate_report_draft(result, out_md=path)
    assert "不确定度待补充" in path.read_text(encoding="utf-8")


def test_instrument_confirmation_requires_evidence_and_model_upgrade_invalidates_old_result(tmp_path):
    from hwlab.experiment import ExperimentWorkflow

    path = tmp_path / "experiment_state.json"
    workflow = ExperimentWorkflow.load_or_create(path, spec={
        "measurements": [{"symbol": "T", "unit": "s", "values": [0.50, 0.51]}],
    })
    summary = workflow.run_analysis()
    confirmation = next(issue for issue in summary["issues"] if issue["code"] == "INSTRUMENT_ERROR_MISSING")
    with pytest.raises(ValueError, match="仪器误差"):
        workflow.resolve_issue(confirmation["id"], "looks fine")
    assert workflow.issue_manager.get(confirmation["id"]).status == "open"
    resolved = workflow.resolve_issue(confirmation["id"], "ignore", rationale="Synthetic course convention")
    assert resolved["summary"]["measurements"][0]["u_b"] == 0
    assert resolved["summary"]["measurements"][0]["u_c"] == pytest.approx(0.005)
    workflow.artifacts["summary"].pop("uncertainty_model_version")
    with pytest.raises(ValueError, match="计算模型已更新"):
        workflow.assert_ready_for_render(require_validation=False)
