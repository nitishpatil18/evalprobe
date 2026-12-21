"""Top-level evaluate() entry point."""
from .types import EvalSample, EvalResult, MetricScore
from .metrics.faithfulness import faithfulness
from .metrics.relevancy import answer_relevancy
from .metrics.correctness import answer_correctness
from .llm import DEFAULT_MODEL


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
