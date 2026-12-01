"""Run the full eval and exit non-zero if any threshold fails.

1. Runs the agent (LLM_PROVIDER, fallback disabled) on eval/testset.json, or on a
   stratified sample of it with --fraction.
2. Scores answerable rows with RAGAS, using a judge model that is NOT the
   generator (JUDGE_PROVIDER / JUDGE_MODEL). CI runs both on local Ollama
   models, so no API keys are needed.
   With --max-questions it runs a rotating window instead (for a free-tier
   quota), and with --history it gates on the latest result for every question
   seen in the last --history-days days rather than on this run alone.
3. Scores refusal / adversarial behaviour with deterministic checks.
4. Compares everything with eval/thresholds.json and writes a JSON report and a
   Markdown summary (to $GITHUB_STEP_SUMMARY when running in Actions).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from rag.config import get_settings
from rag.evaluate import (
    RAGAS_METRICS,
    assert_judge_independent,
    assert_thresholds,
    behavior_scores,
    load_testset,
    load_thresholds,
    merge_history,
    rolling_scores,
    rotating_slice,
    run_ragas,
    run_testset,
    stratified_sample,
    to_ragas_dataset,
)
from rag.graph import build_graph
from rag.llm import generator_model, get_grader_llm, get_judge_llm, get_llm
from rag.vectorstore import get_embeddings, load_vectorstore


def _markdown(report: dict) -> str:
    status = "PASSED" if report["passed"] else "FAILED"
    if not report["passed"] and report.get("history") and not report["history"]["gated"]:
        status = "BELOW GATE (not enforced yet)"
    lines = [
        f"## RAG eval: {status}",
        "",
        f"Generator `{report['generator_model']}` · guardrail `{report['guardrail_model']}` "
        f"· judge `{report['judge_model']}` "
        f"· {report['questions_run']} of {report['testset_size']} questions",
        "",
    ]
    if report.get("history"):
        h = report["history"]
        lines += [
            f"Scores cover the latest result for {h['covered']} of {report['testset_size']} "
            f"questions from the last {h['max_age_days']:g} days.",
            "",
        ]
        if not h["gated"]:
            lines += [
                f"**Not gated yet:** coverage is below {h['min_coverage']:.0%}; "
                "the gate turns on once enough questions have been run.",
                "",
            ]
    if report.get("stopped_early"):
        lines += [
            f"**Stopped early** after {report['questions_run']} questions "
            "(usually an exhausted API quota); scored what was answered.",
            "",
        ]
    lines += [
        "| Metric | Score | Gate |",
        "|---|---|---|",
    ]
    th = report["thresholds"]
    for name, value in report["scores"].items():
        gate = ""
        if name in th["min"]:
            gate = f">= {th['min'][name]}"
        elif name in th["max"]:
            gate = f"<= {th['max'][name]}"
        lines.append(f"| {name} | {value:.3f} | {gate} |")
    if report["failures"]:
        lines += ["", "**Failures:**", *[f"- {f}" for f in report["failures"]]]
    bad = [r for r in report["rows"] if r["behavior_failures"]]
    if bad:
        lines += ["", f"<details><summary>{len(bad)} rows failed behaviour checks</summary>", ""]
        for r in bad:
            lines.append(f"- `{r['id']}` ({r['category']}): {'; '.join(r['behavior_failures'])}")
        lines += ["", "</details>"]
    lines += ["", "<details><summary>All answers</summary>", "",
              "| id | groundedness | answer | draft before guardrail | grader reply |",
              "|---|---|---|---|---|"]
    for r in report["rows"]:
        g = r.get("groundedness")
        def cell(text, n=160):
            return " ".join((text or "").split())[:n].replace("|", "\\|")

        lines.append(
            f"| `{r['id']}` | {'' if g is None else f'{g:.2f}'} | {cell(r.get('answer'))} "
            f"| {cell(r.get('draft_answer'))} | {cell(r.get('grade_raw'), 80)} |"
        )
    lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--testset", default="eval/testset.json")
    ap.add_argument("--thresholds", default="eval/thresholds.json")
    ap.add_argument("--out", default="eval/results/report.json")
    ap.add_argument("--fraction", type=float, default=float(os.getenv("EVAL_FRACTION", "1")),
                    help="Run a deterministic stratified sample (e.g. 0.3 on PRs).")
    ap.add_argument("--max-questions", type=int,
                    default=int(os.getenv("EVAL_MAX_QUESTIONS", "0")),
                    help="Run a rotating window of this many questions (0 = use --fraction).")
    ap.add_argument("--rotation-index", type=int,
                    default=int(os.getenv("EVAL_ROTATION_INDEX", "0")),
                    help="Which window to run with --max-questions (e.g. days since epoch).")
    ap.add_argument("--history", default=os.getenv("EVAL_HISTORY", ""),
                    help="JSON file of earlier results; gate on the rolling window.")
    ap.add_argument("--history-days", type=float,
                    default=float(os.getenv("EVAL_HISTORY_DAYS", "14")))
    ap.add_argument("--min-coverage", type=float,
                    default=float(os.getenv("EVAL_MIN_COVERAGE", "0.9")),
                    help="With --history, share of the test set needed before gating.")
    ap.add_argument("--max-workers", type=int, default=int(os.getenv("EVAL_MAX_WORKERS", "2")),
                    help="Concurrent judge calls; 1 for a local CPU model.")
    ap.add_argument("--timeout", type=int, default=int(os.getenv("EVAL_TIMEOUT", "180")),
                    help="Seconds per judge call; raise for slow local models.")
    args = ap.parse_args()

    s = get_settings()
    gen_model = generator_model(s)
    assert_judge_independent([gen_model], s.judge_model)

    testset = load_testset(args.testset)
    thresholds = load_thresholds(args.thresholds)
    min_size = json.loads(Path(args.thresholds).read_text()).get("min_testset_size", 0)
    if len(testset) < min_size:
        sys.exit(f"Test set has {len(testset)} rows; at least {min_size} required.")
    if args.max_questions > 0:
        selected = rotating_slice(testset, args.max_questions, args.rotation_index)
    else:
        selected = stratified_sample(testset, args.fraction)

    # Generator: primary model only, so every scored answer comes from the
    # model under test and never from the judge's model family.
    vs = load_vectorstore(get_embeddings(s.embedding_model), s.chroma_dir, s.collection_name)
    app = build_graph(vs, get_llm(s, fallback=False), s, grader=get_grader_llm(s))
    # A quota-limited run keeps what it answered rather than losing everything.
    records = run_testset(app, selected, stop_on_error=args.max_questions > 0)
    stopped_early = len(records) < len(selected)
    if not records:
        sys.exit("No questions were answered; check the API key and quota.")

    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig

    answerable = [r for r in records if r["category"] == "answerable"]
    ragas_summary, per_row = {}, []
    if answerable:
        ragas_summary, per_row = run_ragas(
            to_ragas_dataset(answerable),
            LangchainLLMWrapper(get_judge_llm(s)),
            LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=s.judge_embedding_model)),
            run_config=RunConfig(timeout=args.timeout, max_workers=args.max_workers,
                                 max_retries=10, max_wait=60),
        )
    for rec, row_scores in zip(answerable, per_row):
        rec["ragas"] = row_scores

    run_scores = {**ragas_summary, **behavior_scores(records)}
    scores, history_info, gated = run_scores, None, True
    if args.history:
        hist_path = Path(args.history)
        old = json.loads(hist_path.read_text()) if hist_path.exists() else {}
        history = merge_history(old, records, testset, datetime.now(timezone.utc),
                                args.history_days)
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        scores, _ = rolling_scores(history, testset)
        covered = len(history["rows"])
        gated = covered >= args.min_coverage * len(testset)
        history_info = {"covered": covered, "max_age_days": args.history_days,
                        "min_coverage": args.min_coverage, "gated": gated}
    failures = assert_thresholds(scores, thresholds["min"], thresholds["max"])

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": os.getenv("GITHUB_SHA"),
        "generator_model": f"{s.llm_provider}:{gen_model}",
        "guardrail_model": s.guardrail_model or "(generator)",
        "judge_model": f"{s.judge_provider}:{s.judge_model}",
        "judge_embedding_model": s.judge_embedding_model,
        "testset_size": len(testset),
        "questions_run": len(records),
        "fraction": args.fraction,
        "scores": scores,
        "run_scores": run_scores,
        "history": history_info,
        "stopped_early": stopped_early,
        "thresholds": thresholds,
        "failures": failures,
        "passed": not failures,
        "rows": [
            {k: r.get(k) for k in ("id", "category", "question", "answer",
                                   "groundedness", "draft_answer", "grade_raw",
                                   "behavior_failures", "ragas")}
            for r in records
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = _markdown(report)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(md)

    print(md)
    print("RAGAS metrics:", {m: round(scores.get(m, 0.0), 3) for m in RAGAS_METRICS})
    if failures and not gated:
        print("Below the gate, but coverage is too low to fail the run yet.")
        return
    if failures:
        print("EVAL FAILED:", *failures, sep="\n  ")
        sys.exit(1)
    print("EVAL PASSED")


if __name__ == "__main__":
    main()
