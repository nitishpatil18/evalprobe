# benchmark

52 hand-written cases with human labels, to check that evalprobe's scores agree with a person.

- **faithfulness** (20): answer built from the given contexts. label 1 = every claim supported, label 0 = one injected wrong, invented, or unsupported claim (including claims that are true in the world but absent from the contexts, which faithfulness is defined to reject).
- **answer_correctness** (16): answer vs a reference. label 1 = agrees (paraphrases, unit conversions, extra true detail), label 0 = a key fact is wrong.
- **answer_relevancy** (16): label 1 = answers the question, label 0 = off topic, evasive, a refusal, or answers a neighbouring question.

```bash
uv run python benchmarks/run_benchmark.py --model groq/qwen/qwen3.8-27b --workers 1 --rpm 9
```

It prints AUROC (threshold-free) plus accuracy at fixed thresholds chosen in advance, and lists every case where the metric disagrees with the label. The judge model matters a lot, so always report the model with the numbers.

Limits: small, written by one person, and each bad case has one clear failure. It shows the metrics separate clearly good from clearly bad answers. It does not show how they behave on subtle real-world cases.

`--rpm` spaces requests to stay under a provider limit (free groq accounts can be limited to 10 requests a minute and 100 a day per model; the full run needs roughly 100 calls). `--only answer_relevancy` runs a single metric.
