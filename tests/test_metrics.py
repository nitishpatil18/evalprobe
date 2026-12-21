"""Metric arithmetic with a mocked LLM. No network calls."""
import importlib
import pytest
from evalprobe import EvalSample


def fake_llm(responses):
    """Return a call_json stand-in that replays canned dicts in order."""
    queue = list(responses)
    calls = []

    def fake(prompt, schema, model="x", temperature=0.0):
        calls.append(prompt)
        return schema.model_validate(queue.pop(0))

    return fake, calls


def patch_llm(monkeypatch, module_name, responses):
    module = importlib.import_module(module_name)
    fake, calls = fake_llm(responses)
    monkeypatch.setattr(module, "call_json", fake)
    return calls


# ---- faithfulness ----

def test_faithfulness_fraction_supported(monkeypatch):
    from evalprobe.metrics.faithfulness import faithfulness

    calls = patch_llm(monkeypatch, "evalprobe.metrics.faithfulness", [
        {"claims": ["a", "b", "c"]},
        {"supported": True, "reason": "r1"},
        {"supported": False, "reason": "r2"},
        {"supported": True},
    ])
    s = EvalSample(question="q", answer="x", contexts=["ctx"])
    result = faithfulness(s)
    assert result.score == pytest.approx(2 / 3)
    assert result.details["claims_total"] == 3
    assert result.details["claims_supported"] == 2
    assert len(calls) == 4  # 1 extraction + 3 verifications


def test_faithfulness_no_claims_is_none(monkeypatch):
    from evalprobe.metrics.faithfulness import faithfulness

    patch_llm(monkeypatch, "evalprobe.metrics.faithfulness", [{"claims": ["  "]}])
    s = EvalSample(question="q", answer="I do not know", contexts=["ctx"])
    assert faithfulness(s).score is None


# ---- correctness ----

def test_correctness_f1(monkeypatch):
    from evalprobe.metrics.correctness import answer_correctness

    patch_llm(monkeypatch, "evalprobe.metrics.correctness", [
        {"tp": ["a", "b"], "fp": ["c"], "fn": ["d"]},
    ])
    s = EvalSample(question="q", answer="x", ground_truth="y")
    result = answer_correctness(s)
    # precision = recall = 2/3, so F1 = 2/3
    assert result.score == pytest.approx(2 / 3)
    assert result.details["precision"] == pytest.approx(0.667, abs=1e-3)


def test_correctness_perfect_and_zero(monkeypatch):
    from evalprobe.metrics.correctness import answer_correctness

    s = EvalSample(question="q", answer="x", ground_truth="y")
    patch_llm(monkeypatch, "evalprobe.metrics.correctness", [{"tp": ["a"]}])
    assert answer_correctness(s).score == 1.0
    patch_llm(monkeypatch, "evalprobe.metrics.correctness", [
        {"tp": [], "fp": ["a"], "fn": ["b"]},
    ])
    assert answer_correctness(s).score == 0.0


def test_correctness_nothing_classified_is_none(monkeypatch):
    from evalprobe.metrics.correctness import answer_correctness

    patch_llm(monkeypatch, "evalprobe.metrics.correctness", [{}])
    s = EvalSample(question="q", answer="x", ground_truth="y")
    assert answer_correctness(s).score is None


# ---- relevancy ----

def test_relevancy_single_llm_call(monkeypatch):
    from evalprobe.metrics.relevancy import answer_relevancy

    calls = patch_llm(monkeypatch, "evalprobe.metrics.relevancy", [
        {"score": 0.5, "reason": "partial"},
    ])
    result = answer_relevancy(EvalSample(question="q", answer="a"))
    assert result.score == 0.5
    assert result.details["reason"] == "partial"
    assert len(calls) == 1


@pytest.mark.parametrize("raw,expected", [(1.7, 1.0), (-0.3, 0.0), (0.25, 0.25)])
def test_relevancy_clamps(monkeypatch, raw, expected):
    from evalprobe.metrics.relevancy import answer_relevancy

    patch_llm(monkeypatch, "evalprobe.metrics.relevancy", [{"score": raw}])
    assert answer_relevancy(EvalSample(question="q", answer="a")).score == expected


def test_relevancy_n_questions_is_deprecated(monkeypatch):
    from evalprobe.metrics.relevancy import answer_relevancy

    patch_llm(monkeypatch, "evalprobe.metrics.relevancy", [{"score": 1.0}])
    with pytest.warns(DeprecationWarning):
        answer_relevancy(EvalSample(question="q", answer="a"), n_questions=5)
