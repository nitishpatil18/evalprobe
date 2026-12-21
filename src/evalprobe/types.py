"""Core data types for evalprobe."""
from typing import Optional
from pydantic import BaseModel, Field


class EvalSample(BaseModel):
    """A single RAG evaluation sample."""
    question: str
    answer: str
    contexts: list[str] = Field(default_factory=list)
    ground_truth: Optional[str] = None


class MetricScore(BaseModel):
    """Score from a single metric.

    score is None when the metric could not be computed for this sample
    (for example answer_correctness without a ground_truth). details["error"]
    says why. A None score is never the same thing as a score of 0.0.
    """
    name: str
    score: Optional[float] = None
    details: dict = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Full evaluation result for one sample.

    error is set (and scores is empty) when the sample could not be
    evaluated at all, for example because the LLM call failed.
    """
    sample: EvalSample
    scores: list[MetricScore]
    error: Optional[str] = None
