"""Answer relevancy: how well the answer addresses the question."""
import warnings
from pydantic import BaseModel
from ..types import EvalSample, MetricScore
from ..llm import call_json, DEFAULT_MODEL


SCORE_ALIGNMENT_PROMPT = """Score how well the candidate answer addresses the original question.

Score 1.0 if the answer fully and directly addresses the question.
Score 0.5 if the answer partially addresses the question or is tangential.
Score 0.0 if the answer does not address the question at all.

Original question: {question}
Candidate answer: {answer}

Return ONLY valid JSON in this exact format:
{{"score": 0.0, "reason": "brief explanation"}}
"""


class _AlignmentScore(BaseModel):
    score: float
    reason: str = ""


def answer_relevancy(
    sample: EvalSample,
    model: str = DEFAULT_MODEL,
    n_questions: int | None = None,
) -> MetricScore:
    """Answer relevancy: how directly the answer addresses the question.

    Score in [0.0, 1.0]. Higher means the answer is more on-topic.
    Low scores indicate evasive, partial, or off-topic answers.

    One LLM call judges the answer against the original question.

    Args:
        sample: An EvalSample with question and answer.
        model: LLM model name in litellm format.
        n_questions: Deprecated and ignored. Earlier versions generated
            reverse questions that never fed into the score.

    Returns:
        MetricScore with the relevancy score and the judge's reason.
    """
    if n_questions is not None:
        warnings.warn(
            "n_questions is deprecated and ignored: the score comes from one "
            "direct LLM judgment.",
            DeprecationWarning,
            stacklevel=2,
        )

    if not sample.answer.strip():
        return MetricScore(
            name="answer_relevancy",
            score=0.0,
            details={"error": "empty answer"},
        )

    alignment = call_json(
        SCORE_ALIGNMENT_PROMPT.format(
            question=sample.question, answer=sample.answer
        ),
        _AlignmentScore,
        model=model,
    )

    # Clamp to [0, 1].
    score = max(0.0, min(1.0, alignment.score))

    return MetricScore(
        name="answer_relevancy",
        score=score,
        details={"reason": alignment.reason},
    )
