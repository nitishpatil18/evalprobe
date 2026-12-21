"""Tests for the CLI argument parsing and file loading. No LLM calls."""
import importlib
import json
import pytest
from evalprobe.cli import _load_samples, main


def test_load_samples_reads_jsonl(tmp_path):
    p = tmp_path / "samples.jsonl"
    p.write_text(
        '{"question": "q1", "answer": "a1"}\n'
        '{"question": "q2", "answer": "a2", "contexts": ["c"]}\n'
    )
    samples = _load_samples(p)
    assert len(samples) == 2
    assert samples[0].question == "q1"
    assert samples[1].contexts == ["c"]


def test_load_samples_skips_blank_lines(tmp_path):
    p = tmp_path / "samples.jsonl"
    p.write_text(
        '{"question": "q1", "answer": "a1"}\n'
        '\n'
        '{"question": "q2", "answer": "a2"}\n'
    )
    samples = _load_samples(p)
    assert len(samples) == 2


def test_load_samples_invalid_json_errors(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"not valid json\n')
    with pytest.raises(ValueError, match="Line 1"):
        _load_samples(p)


def test_cli_metrics_subcommand(capsys):
    rc = main(["metrics"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "faithfulness" in out
    assert "answer_relevancy" in out
    assert "answer_correctness" in out


def test_cli_missing_file_returns_error(capsys, tmp_path):
    missing = tmp_path / "nope.jsonl"
    rc = main(["eval", str(missing)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "not found" in err


def test_cli_skips_none_scores_in_means(tmp_path, capsys, monkeypatch):
    from evalprobe import EvalResult, EvalSample, MetricScore
    import evalprobe.cli as cli

    inp = tmp_path / "in.jsonl"
    inp.write_text(
        '{"question": "q1", "answer": "a1"}\n'
        '{"question": "q2", "answer": "a2"}\n'
    )
    out = tmp_path / "out.jsonl"

    def fake_evaluate(sample, metrics=None, model=None):
        return EvalResult(sample=sample, scores=[
            MetricScore(name="faithfulness", score=1.0),
            MetricScore(name="answer_correctness", details={"error": "no ground_truth"}),
        ])

    monkeypatch.setattr(importlib.import_module("evalprobe.evaluate"), "evaluate", fake_evaluate)
    rc = cli.main(["eval", str(inp), "-o", str(out)])
    err = capsys.readouterr().err
    assert rc == 0
    assert "faithfulness" in err and "mean = 1.000" in err
    assert "answer_correctness" in err and "not computed for 2 sample(s)" in err
    assert "answer_correctness            mean" not in err
    assert len(out.read_text().strip().splitlines()) == 2


def test_cli_writes_failed_samples_and_exits_2(tmp_path, capsys, monkeypatch):
    import json
    from evalprobe import EvalResult, LLMError, MetricScore
    import evalprobe.cli as cli

    inp = tmp_path / "in.jsonl"
    inp.write_text(
        '{"question": "good", "answer": "a"}\n'
        '{"question": "bad", "answer": "a"}\n'
    )
    out = tmp_path / "out.jsonl"

    def fake_evaluate(sample, metrics=None, model=None):
        if sample.question == "bad":
            raise LLMError("rate limited after retries")
        return EvalResult(sample=sample, scores=[MetricScore(name="faithfulness", score=1.0)])

    monkeypatch.setattr(importlib.import_module("evalprobe.evaluate"), "evaluate", fake_evaluate)
    rc = cli.main(["eval", str(inp), "-o", str(out)])
    err = capsys.readouterr().err
    rows = [json.loads(line) for line in out.read_text().splitlines()]

    assert rc == 2
    assert len(rows) == 2  # the failed sample is not silently dropped
    assert rows[0]["error"] is None and rows[0]["scores"]
    assert rows[1]["scores"] == [] and "rate limited" in rows[1]["error"]
    assert "1 sample(s) failed" in err
    assert "faithfulness" in err and "mean = 1.000" in err


def test_cli_unknown_metric_is_a_clean_error(tmp_path, capsys):
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"question": "q", "answer": "a"}\n')
    rc = main(["eval", str(inp), "--metrics", "faithfulness,nope"])
    assert rc == 1
    assert "unknown metrics" in capsys.readouterr().err


def test_cli_workers_keep_output_order(tmp_path, capsys, monkeypatch):
    from evalprobe import EvalResult, MetricScore

    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(f'{{"question": "q{i}", "answer": "a"}}\n' for i in range(6)))
    out = tmp_path / "out.jsonl"

    def fake_evaluate(sample, metrics=None, model=None):
        return EvalResult(sample=sample, scores=[MetricScore(name="faithfulness", score=1.0)])

    monkeypatch.setattr(importlib.import_module("evalprobe.evaluate"), "evaluate", fake_evaluate)
    assert main(["eval", str(inp), "-o", str(out), "--workers", "3"]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["sample"]["question"] for r in rows] == [f"q{i}" for i in range(6)]


def test_cli_rejects_zero_workers(tmp_path, capsys):
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"question": "q", "answer": "a"}\n')
    assert main(["eval", str(inp), "--workers", "0"]) == 1
    assert "--workers" in capsys.readouterr().err
