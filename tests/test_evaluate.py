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


# ---- evaluate_many ----

import importlib
import threading

from evalprobe import EvalResult, LLMError, MetricScore, evaluate_many

_eval_mod = importlib.import_module("evalprobe.evaluate")


def _samples(n):
    return [EvalSample(question=f"q{i}", answer="a") for i in range(n)]


def test_evaluate_many_preserves_order_and_calls_back(monkeypatch):
    def fake(sample, metrics=None, model=None):
        return EvalResult(sample=sample, scores=[MetricScore(name="m", score=1.0)])

    monkeypatch.setattr(_eval_mod, "evaluate", fake)
    seen = []
    results = evaluate_many(_samples(5), workers=3, on_result=lambda i, r: seen.append(i))
    assert [r.sample.question for r in results] == [f"q{i}" for i in range(5)]
    assert seen == [0, 1, 2, 3, 4]


def test_evaluate_many_captures_llm_errors(monkeypatch):
    def fake(sample, metrics=None, model=None):
        if sample.question == "q1":
            raise LLMError("boom")
        return EvalResult(sample=sample, scores=[MetricScore(name="m", score=1.0)])

    monkeypatch.setattr(_eval_mod, "evaluate", fake)
    for workers in (1, 3):
        results = evaluate_many(_samples(3), workers=workers)
        assert [r.error for r in results] == [None, "boom", None]
        assert results[1].scores == []


def test_evaluate_many_really_runs_in_parallel(monkeypatch):
    # all 4 calls must be in flight at once for the barrier to release
    barrier = threading.Barrier(4, timeout=5)

    def fake(sample, metrics=None, model=None):
        barrier.wait()
        return EvalResult(sample=sample, scores=[])

    monkeypatch.setattr(_eval_mod, "evaluate", fake)
    results = evaluate_many(_samples(4), workers=4)
    assert len(results) == 4 and all(r.error is None for r in results)


def test_evaluate_many_rejects_bad_workers():
    with pytest.raises(ValueError, match="workers"):
        evaluate_many(_samples(1), workers=0)
