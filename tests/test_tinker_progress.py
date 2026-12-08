"""Program reporting is independent of algorithm and metric-index conventions."""

import pytest

from modal_dojo.common.framework import Framework
from modal_dojo.common.run import TrainingRun
from modal_dojo.common.run_summary import build_run_summary
from modal_dojo.common.status import SpindleStatus
from modal_dojo.tinker import TinkerContext


@pytest.fixture
def context(monkeypatch):
    from modal_dojo.common import reporting

    payloads = []
    monkeypatch.setattr(reporting, "_enqueue", payloads.append)
    monkeypatch.setattr(reporting, "_enqueue_metric_points", lambda payload: None)
    run = TrainingRun(
        training_run_id="program-test",
        config={},
        framework=Framework.SPINDLE,
        framework_status=SpindleStatus.TRAIN_STEP,
    )
    return TinkerContext(run, "/tmp/program-test"), payloads


def test_completed_steps_are_persisted_and_reported(context):
    ctx, payloads = context
    ctx.report_progress(0, total=2)
    ctx.log_metrics(0, objective=0.5)
    assert ctx.run.metadata["framework_progress"]["current"] == 0
    ctx.report_progress(1, total=2)
    ctx.log_metrics(99, evaluation_score=0.8)
    assert ctx.run.metadata["framework_progress"]["current"] == 1
    ctx.report_progress(2)
    summary = build_run_summary(ctx.run.model_dump(mode="json"))
    assert summary.framework_progress.current == 2
    assert summary.framework_progress.total == 2
    assert [p["progress_current"] for p in payloads] == [0, 1, 2]
    assert summary.summary_view == "metrics"


def test_unknown_horizon_and_failed_training_phase(context, monkeypatch):
    from modal_dojo.frameworks.spindle import reporting

    monkeypatch.setattr(reporting, "report_timing", lambda *args: None)
    ctx, _ = context
    ctx.report_progress(1)
    with pytest.raises(RuntimeError):
        with ctx.phase("train", step=2):
            raise RuntimeError("update failed")
    summary = build_run_summary(ctx.run.model_dump(mode="json"))
    assert summary.framework_progress.current == 1
    assert summary.framework_progress.total is None


@pytest.mark.parametrize(
    "current,total", [(-1, None), (1.5, None), (True, None), (0, 0), (2, 1), (1, 2.5)]
)
def test_invalid_progress_is_rejected(context, current, total):
    ctx, payloads = context
    with pytest.raises(ValueError):
        ctx.report_progress(current, total)
    assert payloads == []


def test_cookbook_batch_indices_are_converted_to_completed_steps(context):
    from modal_dojo.frameworks.spindle.cookbook import _Reporter

    ctx, _ = context
    reporter = _Reporter(ctx, tokenizer=None)
    reporter.log_metrics(
        {"progress/batch": 0, "progress/done_frac": 0.25, "reward": 0.5}
    )
    assert ctx.run.metadata["framework_progress"]["current"] == 1
    assert ctx.run.metadata["framework_progress"]["total"] == 4
    reporter.log_metrics({"evaluation_score": 1}, step=4)
    assert ctx.run.metadata["framework_progress"]["current"] == 1
