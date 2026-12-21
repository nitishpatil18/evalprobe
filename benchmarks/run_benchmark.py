"""Run evalprobe against the hand-labelled cases in cases.jsonl.

For each metric it reports how well the score separates good answers
(label 1) from bad ones (label 0):
  - AUROC: threshold-free. 1.0 = every good answer outscores every bad one,
    0.5 = no better than chance.
  - accuracy / recall at a fixed threshold chosen up front (not tuned).

usage:
  python benchmarks/run_benchmark.py --model groq/openai/gpt-oss-120b --workers 4
"""
import argparse
import json
import re
from pathlib import Path

from evalprobe import EvalSample, evaluate_many, set_min_interval

HERE = Path(__file__).resolve().parent
THRESHOLDS = {
    "faithfulness": 0.99,       # good = every claim supported
    "answer_correctness": 0.75,
    "answer_relevancy": 0.75,
}


def load_cases(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """Probability a random good score beats a random bad one (ties count half)."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def summarize(rows: list[tuple[int, float | None]], threshold: float) -> dict:
    """rows: (label, score). A score of None means the metric failed or was not computed."""
    scored = [(lab, s) for lab, s in rows if s is not None]
    pos = [s for lab, s in scored if lab == 1]
    neg = [s for lab, s in scored if lab == 0]
    correct = sum((s >= threshold) == bool(lab) for lab, s in scored)
    return {
        "n": len(rows),
        "failed": len(rows) - len(scored),
        "auroc": auroc(pos, neg),
        "accuracy": correct / len(scored) if scored else None,
        "good_kept": sum(s >= threshold for s in pos) / len(pos) if pos else None,
        "bad_caught": sum(s < threshold for s in neg) / len(neg) if neg else None,
        "mean_good": sum(pos) / len(pos) if pos else None,
        "mean_bad": sum(neg) / len(neg) if neg else None,
        "threshold": threshold,
    }


def fmt(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=0, help="max LLM requests per minute (0 = no limit). use it to stay under a provider limit")
    ap.add_argument("--only", nargs="+", choices=list(THRESHOLDS), help="run just these metrics (default: all three)")
    ap.add_argument("--cases", type=Path, default=HERE / "cases.jsonl")
    ap.add_argument("--output", type=Path, default=None, help="where to write per-case results (json)")
    args = ap.parse_args(argv)

    if args.rpm > 0:
        set_min_interval(60.0 / args.rpm)
    cases = load_cases(args.cases)
    per_case = []
    summaries = {}
    for metric, threshold in THRESHOLDS.items():
        if args.only and metric not in args.only:
            continue
        subset = [c for c in cases if c["metric"] == metric]
        samples = [
            EvalSample(question=c["question"], answer=c["answer"], contexts=c["contexts"], ground_truth=c["ground_truth"])
            for c in subset
        ]
        print(f"running {metric}: {len(samples)} cases on {args.model} ...", flush=True)
        done = []

        def progress(i, res, metric=metric, total=len(samples), done=done):
            done.append(i)
            state = "ok"
            if res.error:
                i = res.error.find("message")
                state = "failed: " + res.error[i if i != -1 else 0:][:300].replace("\n", " ")
            print(f"  {metric}: {len(done)}/{total} ({state})", flush=True)

        results = evaluate_many(samples, metrics=[metric], model=args.model,
                                workers=args.workers, on_result=progress)
        rows = []
        for c, res in zip(subset, results):
            score = res.scores[0].score if (res.scores and not res.error) else None
            rows.append((c["label"], score))
            per_case.append({"id": c["id"], "metric": metric, "label": c["label"], "score": score,
                             "note": c["note"], "error": res.error})
        summaries[metric] = summarize(rows, THRESHOLDS[metric])

    print(f"\nmodel: {args.model}\n")
    print("| metric | cases | AUROC | accuracy | good kept | bad caught | mean good | mean bad | threshold | failed |")
    print("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for metric, s in summaries.items():
        print(f"| {metric} | {s['n']} | {fmt(s['auroc'])} | {fmt(s['accuracy'])} | {fmt(s['good_kept'])} | "
              f"{fmt(s['bad_caught'])} | {fmt(s['mean_good'])} | {fmt(s['mean_bad'])} | {s['threshold']} | {s['failed']} |")

    print("\ndisagreements with the human label (at the threshold):")
    wrong = [r for r in per_case if r["score"] is not None and (r["score"] >= THRESHOLDS[r["metric"]]) != bool(r["label"])]
    for r in wrong:
        print(f"  {r['id']}  label={r['label']}  score={r['score']:.2f}  ({r['note'] or 'good answer'})")
    if not wrong:
        print("  none")

    out = args.output or HERE / f"results_{re.sub(r'[^A-Za-z0-9._-]+', '_', args.model)}.json"
    out.write_text(json.dumps({"model": args.model, "summary": summaries, "cases": per_case}, indent=2))
    print(f"\nsaved per-case results -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
