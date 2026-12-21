# evalprobe

[![Demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/nitishpatil18/evalprobe-demo)
[![PyPI](https://img.shields.io/pypi/v/evalprobe)](https://pypi.org/project/evalprobe/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)

**Lightweight, reliable RAG evaluation for solo AI builders.** Faithfulness, relevancy, and correctness in 5 lines. Works with any LLM via [litellm](https://github.com/BerriAI/litellm).

[**Try it in your browser →**](https://huggingface.co/spaces/nitishpatil18/evalprobe-demo)

evalprobe is a small RAG evaluation library: two runtime dependencies, any LLM provider, and clear errors when something goes wrong.

## Install

```bash
pip install evalprobe
```

## Use it

```python
from evalprobe import evaluate, EvalSample

sample = EvalSample(
    question="When did the Eiffel Tower open?",
    answer="It opened in 1889 and is 330 meters tall.",
    contexts=["The Eiffel Tower was completed in March 1889 for the World's Fair."],
    ground_truth="The Eiffel Tower opened on 31 March 1889.",
)

result = evaluate(sample, model="gpt-4o-mini")

for s in result.scores:
    print(f"{s.name}: {s.score:.2f}")
```

Output:
faithfulness: 0.50
answer_relevancy: 1.00
answer_correctness: 0.67

The height claim got flagged as unfaithful because the context didn't mention it. That's the whole point.

## Many samples

```python
from evalprobe import evaluate_many

results = evaluate_many(samples, model="gpt-4o-mini", workers=4)
for r in results:
    print(r.error or [(m.name, m.score) for m in r.scores])
```

Results come back in input order. A sample whose LLM calls fail (after retries) has `error` set and no scores, so one bad sample never loses the batch.

## CLI

Evaluate a JSONL file of samples and write results:

```bash
export OPENAI_API_KEY=sk-...

evalprobe eval samples.jsonl \
  --model gpt-4o-mini \
  --workers 4 \
  --output results.jsonl
```

`--workers N` evaluates N samples at once (default 1). Mind your provider's rate limits.

Each line of `samples.jsonl` is one sample:
```json
{"question": "...", "answer": "...", "contexts": ["..."], "ground_truth": "..."}
```

You get a per-metric mean summary on stderr and full per-sample results in `results.jsonl`. A sample whose LLM call fails (after retries) is still written, with an `error` field and no scores, and the CLI exits with code 2 so scripts and CI notice.

## The metrics

- **faithfulness** — fraction of answer claims actually supported by the retrieved contexts. Catches hallucinations.
- **answer_relevancy** — how directly the answer addresses the question. Catches evasive or off-topic answers.
- **answer_correctness** — F1 score of facts in the answer vs. ground truth. Catches factual errors. Requires `ground_truth`.

All three return scores in `[0.0, 1.0]`. Higher is better.

If a metric can't be computed for a sample (for example `answer_correctness` without `ground_truth`), its score is `None`, not `0.0`, and the CLI leaves it out of the means. `evaluate()` skips `answer_correctness` by default for samples without a `ground_truth`.

## Any LLM, any provider

evalprobe uses [litellm](https://github.com/BerriAI/litellm) under the hood, so any model name litellm understands works:

```python
evaluate(sample, model="gpt-4o-mini")
evaluate(sample, model="groq/llama-3.3-70b-versatile")
evaluate(sample, model="anthropic/claude-3-5-sonnet-latest")
evaluate(sample, model="ollama/llama3.1")
```

Set the corresponding `OPENAI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, etc.

## Why evalprobe

- two runtime dependencies: `litellm` and `pydantic`
- any provider litellm supports, with retries and clear `LLMError` messages
- typed results, and a `None` score (never a fake `0.0`) when a metric can't be computed
- a CLI that records failed samples instead of dropping them
- a small [hand-labelled benchmark](benchmarks/) so you can check the metrics against a human, or run it with your own judge model

## Status

Alpha. The API may still change.

## License

MIT
