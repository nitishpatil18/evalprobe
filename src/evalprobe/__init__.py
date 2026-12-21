"""evalprobe: lightweight, reliable RAG evaluation."""
from .types import EvalSample, EvalResult, MetricScore
from .evaluate import evaluate, evaluate_many
from .metrics.faithfulness import faithfulness
from .metrics.relevancy import answer_relevancy
from .metrics.correctness import answer_correctness
from .llm import LLMError, DEFAULT_MODEL, set_min_interval

__version__ = "0.2.0"

__all__ = [
    "evaluate",
    "evaluate_many",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "EvalSample",
    "EvalResult",
    "MetricScore",
    "LLMError",
    "DEFAULT_MODEL",
    "set_min_interval",
]
