# changelog

## 0.2.0

breaking
- `MetricScore.score` is `None` when a metric cannot be computed (for example `answer_correctness` without a `ground_truth`). it used to be a misleading `0.0`
- `evaluate()` leaves out `answer_correctness` by default for samples without a `ground_truth`
- `EvalResult` has an `error` field. the CLI exits with code 2 if any sample failed

changed
- `answer_relevancy` makes one LLM call instead of two. the reverse questions it generated never affected the score. `n_questions` is deprecated and ignored
- LLM calls retry on transient errors, wait out provider rate limits (using the "try again in Ns" hint), drop parameters a provider does not support, and parse JSON wrapped in code fences or prose
- the CLI writes failed samples to the output with their error, rejects unknown `--metrics` names cleanly, and summarises skipped and failed samples

added
- `set_min_interval(seconds)` spaces LLM calls to stay under a provider requests-per-minute limit. daily quota errors now fail fast instead of retrying
- `evaluate_many()` and `evalprobe eval --workers N` for parallel evaluation
- `benchmarks/`: 52 hand-labelled cases and a runner reporting AUROC and accuracy per metric
- tests for the metric math with a mocked LLM

## 0.1.1

- prompt fixes for `answer_correctness`, demo on Hugging Face Spaces
