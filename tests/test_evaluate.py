"""Tests for the evaluate() entry point. No LLM calls."""
import pytest
from evalprobe import evaluate, EvalSample
from evalprobe.evaluate import METRIC_REGISTRY


def test_registry_has_three_metrics():
    assert set(METRIC_REGISTRY.keys()) == {
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
    }


def test_evaluate_unknown_metric_raises():
    s = EvalSample(question="q", answer="a")
    with pytest.raises(ValueError, match="Unknown metrics"):
        evaluate(s, metrics=["does_not_exist"])


def test_faithfulness_no_contexts_short_circuits():
    """faithfulness has no score without contexts and must not call the LLM."""
    from evalprobe.metrics.faithfulness import faithfulness

    s = EvalSample(question="q", answer="a", contexts=[])
    score = faithfulness(s)
    assert score.score is None
    assert "error" in score.details


def test_correctness_no_ground_truth_short_circuits():
    """answer_correctness has no score if ground_truth is missing (not 0.0)."""
    from evalprobe.metrics.correctness import answer_correctness

    s = EvalSample(question="q", answer="a", ground_truth=None)
    score = answer_correctness(s)
    assert score.score is None
    assert "error" in score.details


def test_relevancy_empty_answer_short_circuits():
    """answer_relevancy should return score=0 with error for empty answer."""
    from evalprobe.metrics.relevancy import answer_relevancy

    s = EvalSample(question="q", answer="   ")
    score = answer_relevancy(s)
    assert score.score == 0.0
    assert "error" in score.details


def test_default_metrics_skip_correctness_without_ground_truth(monkeypatch):
    from evalprobe import MetricScore

    for name in METRIC_REGISTRY:
        monkeypatch.setitem(
            METRIC_REGISTRY, name,
            lambda sample, model, _n=name: MetricScore(name=_n, score=1.0),
        )
    no_gt = evaluate(EvalSample(question="q", answer="a", contexts=["c"]))
    assert [m.name for m in no_gt.scores] == ["faithfulness", "answer_relevancy"]

    with_gt = evaluate(
        EvalSample(question="q", answer="a", contexts=["c"], ground_truth="g")
    )
    assert [m.name for m in with_gt.scores] == [
        "faithfulness", "answer_relevancy", "answer_correctness",
    ]


def test_explicit_correctness_without_ground_truth_is_none():
    result = evaluate(
        EvalSample(question="q", answer="a"), metrics=["answer_correctness"]
    )
    assert len(result.scores) == 1
    assert result.scores[0].score is None
