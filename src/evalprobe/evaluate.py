"""Top-level evaluate() entry point."""
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

from .types import EvalSample, EvalResult, MetricScore
from .metrics.faithfulness import faithfulness
from .metrics.relevancy import answer_relevancy
from .metrics.correctness import answer_correctness
from .llm import DEFAULT_MODEL, LLMError


METRIC_REGISTRY = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "answer_correctness": answer_correctness,
}


def evaluate(
    sample: EvalSample,
    metrics: list[str] | None = None,
    model: str = DEFAULT_MODEL,
) -> EvalResult:
    """Evaluate a single sample with one or more metrics.

    Args:
        sample: The EvalSample to score.
        metrics: List of metric names. Defaults to every metric that applies
            to the sample: 'answer_correctness' is left out when the sample
            has no ground_truth. If you request it explicitly without a
            ground_truth, its score is None.
        model: LLM model name in litellm format.

    Returns:
        EvalResult with one MetricScore per requested metric.
    """
    if metrics:
        metric_names = list(metrics)
    else:
        metric_names = [
            m for m in METRIC_REGISTRY
            if m != "answer_correctness" or sample.ground_truth
        ]

    unknown = [m for m in metric_names if m not in METRIC_REGISTRY]
    if unknown:
        raise ValueError(
            f"Unknown metrics: {unknown}. "
            f"Available: {list(METRIC_REGISTRY.keys())}"
        )

    scores: list[MetricScore] = [
        METRIC_REGISTRY[name](sample, model=model) for name in metric_names
    ]
    return EvalResult(sample=sample, scores=scores)


def _safe_evaluate(
    sample: EvalSample, metrics: list[str] | None, model: str
) -> EvalResult:
    """evaluate() that reports an LLM failure on the result instead of raising."""
    try:
        return evaluate(sample, metrics=metrics, model=model)
    except LLMError as e:
        return EvalResult(sample=sample, scores=[], error=str(e))


def evaluate_many(
    samples: Iterable[EvalSample],
    metrics: list[str] | None = None,
    model: str = DEFAULT_MODEL,
    workers: int = 1,
    on_result: Callable[[int, EvalResult], None] | None = None,
) -> list[EvalResult]:
    """Evaluate many samples, optionally in parallel threads.

    Results come back in input order. A sample whose LLM calls fail (after
    retries) gets an EvalResult with `error` set and no scores, so one bad
    sample never loses the rest of the batch.

    Args:
        samples: The EvalSamples to score.
        metrics: Metric names, as in evaluate().
        model: LLM model name in litellm format.
        workers: Number of samples evaluated at the same time. LLM calls are
            network bound, so threads help. Mind your provider's rate limits.
        on_result: Optional callback(index, result), called in input order as
            results become available.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    samples = list(samples)
    results: list[EvalResult] = []

    if workers == 1:
        for i, sample in enumerate(samples):
            result = _safe_evaluate(sample, metrics, model)
            results.append(result)
            if on_result:
                on_result(i, result)
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_safe_evaluate, s, metrics, model) for s in samples]
        for i, future in enumerate(futures):
            result = future.result()
            results.append(result)
            if on_result:
                on_result(i, result)
    return results
