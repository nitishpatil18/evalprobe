"""Benchmark runner math and case-file sanity. No network calls."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from evalprobe import EvalResult, MetricScore
from evalprobe.evaluate import METRIC_REGISTRY

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
spec = importlib.util.spec_from_file_location("run_benchmark", BENCH / "run_benchmark.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def test_auroc_perfect_inverse_and_ties():
    assert rb.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert rb.auroc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert rb.auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert rb.auroc([], [0.5]) is None


def test_summarize_threshold_and_failures():
    rows = [(1, 1.0), (1, 0.6), (0, 0.2), (0, 0.9), (1, None)]
    s = rb.summarize(rows, threshold=0.75)
    assert s["n"] == 5 and s["failed"] == 1
    assert s["accuracy"] == pytest.approx(2 / 4)   # 1.0 ok, 0.6 miss, 0.2 ok, 0.9 miss
    assert s["good_kept"] == pytest.approx(1 / 2)
    assert s["bad_caught"] == pytest.approx(1 / 2)
    assert s["auroc"] == pytest.approx(3 / 4)      # wins: 1.0>0.2, 1.0>0.9, 0.6>0.2; loss: 0.6<0.9


def test_cases_file_is_well_formed():
    cases = rb.load_cases(BENCH / "cases.jsonl")
    assert len(cases) == 52
    assert len({c["id"] for c in cases}) == len(cases)
    by_metric = Counter(c["metric"] for c in cases)
    assert set(by_metric) == set(METRIC_REGISTRY)
    for metric in by_metric:
        labels = Counter(c["label"] for c in cases if c["metric"] == metric)
        assert labels[0] == labels[1], f"{metric} labels are not balanced"
    for c in cases:
        assert c["label"] in (0, 1) and c["question"] and c["answer"]
        if c["metric"] == "faithfulness":
            assert c["contexts"]
        if c["metric"] == "answer_correctness":
            assert c["ground_truth"]


def test_runner_end_to_end_with_oracle_llm(monkeypatch, tmp_path, capsys):
    """An oracle judge that scores by the true label must give AUROC 1.0."""
    cases = rb.load_cases(BENCH / "cases.jsonl")
    by_key = {(c["question"], c["answer"]): c["label"] for c in cases}

    def fake_many(samples, metrics=None, model=None, workers=1, on_result=None):
        return [
            EvalResult(sample=s, scores=[MetricScore(name=metrics[0], score=float(by_key[(s.question, s.answer)]))])
            for s in samples
        ]

    monkeypatch.setattr(rb, "evaluate_many", fake_many)
    out = tmp_path / "res.json"
    assert rb.main(["--model", "oracle", "--output", str(out)]) == 0
    saved = json.loads(out.read_text())
    assert all(s["auroc"] == 1.0 and s["accuracy"] == 1.0 for s in saved["summary"].values())
    assert len(saved["cases"]) == 52
    assert "none" in capsys.readouterr().out.split("disagreements")[1]
