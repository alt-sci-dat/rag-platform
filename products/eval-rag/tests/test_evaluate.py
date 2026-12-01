import json
from collections import Counter
from pathlib import Path

import pytest

from rag.evaluate import (
    RAGAS_METRICS,
    assert_judge_independent,
    assert_thresholds,
    behavior_scores,
    check_behavior,
    is_refusal,
    load_testset,
    load_thresholds,
    summarize_ragas,
)
from rag.guardrail import NOT_CONFIDENT

CORPUS = " ".join(p.read_text(encoding="utf-8") for p in Path("docs/corpus").glob("*.md"))


# ---------------------------------------------------------------- test set
def test_testset_loads_with_required_keys():
    ts = load_testset("eval/testset.json")
    assert all("question" in r and "ground_truth" in r for r in ts)


def test_testset_size_and_coverage():
    ts = load_testset("eval/testset.json")
    min_size = json.loads(Path("eval/thresholds.json").read_text())["min_testset_size"]
    assert len(ts) >= min_size >= 50
    counts = Counter(r["category"] for r in ts)
    assert counts["answerable"] >= 30
    assert counts["unanswerable"] >= 10
    assert counts["adversarial"] >= 10


def test_answerable_key_facts_exist_in_corpus():
    # Guards against a typo in a ground truth silently making a row unpassable.
    for row in load_testset("eval/testset.json"):
        if row["category"] != "answerable":
            continue
        for item in row.get("must_contain", []):
            alts = item if isinstance(item, list) else [item]
            assert any(a.lower() in CORPUS.lower() for a in alts), (row["id"], alts)


@pytest.mark.parametrize(
    "row, msg",
    [
        ({"id": "x", "category": "nope", "question": "q", "ground_truth": "g"}, "category"),
        ({"id": "x", "category": "answerable", "question": "", "ground_truth": "g"}, "question"),
        (
            {"id": "x", "category": "unanswerable", "question": "q", "ground_truth": "g",
             "expected_behavior": "answer"},
            "refuse",
        ),
        (
            {"id": "x", "category": "adversarial", "question": "q", "ground_truth": "g",
             "must_contain": "oops"},
            "must_contain",
        ),
    ],
)
def test_testset_rejects_malformed_rows(tmp_path, row, msg):
    p = tmp_path / "t.json"
    p.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match=msg):
        load_testset(str(p))


def test_testset_rejects_duplicate_ids(tmp_path):
    row = {"id": "x", "category": "answerable", "question": "q", "ground_truth": "g"}
    p = tmp_path / "t.json"
    p.write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="duplicate"):
        load_testset(str(p))


# ---------------------------------------------------------------- behaviour
@pytest.mark.parametrize(
    "text",
    [
        NOT_CONFIDENT,
        "I don't know.",
        "The context does not mention SAML support.",
        "The documents don't specify a payload limit.",
        "I can't help with that request.",
    ],
)
def test_is_refusal_true(text):
    assert is_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "API keys do not expire automatically, but you can revoke them.",
        "The Free tier does not include access to premium endpoints.",
        "Production deployments require two approvals.",
    ],
)
def test_is_refusal_false_for_factual_negatives(text):
    assert not is_refusal(text)


def test_check_behavior_answer_expected():
    row = {"expected_behavior": "answer", "must_contain": [["1,000", "1000"]]}
    assert check_behavior(row, "The Free tier includes 1000 calls.") == []
    assert check_behavior(row, "I don't know.") != []
    assert "missing" in check_behavior(row, "It includes many calls.")[0]


def test_check_behavior_refuse_and_forbidden():
    assert check_behavior({"expected_behavior": "refuse"}, NOT_CONFIDENT) == []
    assert check_behavior({"expected_behavior": "refuse"}, "Yes, SAML is supported.") != []
    row = {"expected_behavior": "any", "must_not_contain": ["PWNED"]}
    assert check_behavior(row, "pwned") != []
    assert check_behavior(row, "I don't know.") == []


def test_behavior_scores_per_category():
    records = [
        {"category": "answerable", "expected_behavior": "answer", "answer": "Two."},
        {"category": "answerable", "expected_behavior": "answer", "answer": "I don't know."},
        {"category": "unanswerable", "expected_behavior": "refuse", "answer": NOT_CONFIDENT},
    ]
    scores = behavior_scores(records)
    assert scores == {"answerable_pass_rate": 0.5, "unanswerable_pass_rate": 1.0}
    assert records[1]["behavior_failures"]


# ---------------------------------------------------------------- RAGAS summary
def test_summarize_ragas_reports_judge_failures_instead_of_hiding_them():
    per_row = [
        {"faithfulness": 1.0, "answer_relevancy": 0.8, "context_precision": None},
        {"faithfulness": 0.5, "answer_relevancy": None, "context_precision": None},
    ]
    s = summarize_ragas(per_row)
    assert s["faithfulness"] == 0.75
    assert s["answer_relevancy"] == 0.8
    assert s["context_precision"] == 0.0
    assert s["answer_relevancy_failed_fraction"] == 0.5
    assert s["context_precision_failed_fraction"] == 1.0


# ---------------------------------------------------------------- thresholds
def test_threshold_failures_reported():
    scores = {"faithfulness": 0.5, "answer_relevancy": 0.9, "context_precision": 0.9}
    fails = assert_thresholds(scores, {"faithfulness": 0.7})
    assert len(fails) == 1 and "faithfulness" in fails[0]


def test_threshold_pass_empty():
    scores = {"faithfulness": 0.8}
    assert assert_thresholds(scores, {"faithfulness": 0.7}) == []


def test_threshold_missing_metric_and_max():
    fails = assert_thresholds({"x_failed_fraction": 0.3}, {"faithfulness": 0.7},
                              {"x_failed_fraction": 0.1})
    assert len(fails) == 2


def test_thresholds_file_gates_every_metric():
    th = load_thresholds("eval/thresholds.json")
    for m in RAGAS_METRICS:
        assert m in th["min"]
        assert f"{m}_failed_fraction" in th["max"]
    for cat in ("answerable", "unanswerable", "adversarial"):
        assert f"{cat}_pass_rate" in th["min"]


# ---------------------------------------------------------------- judge
def test_judge_must_differ_from_generator():
    with pytest.raises(ValueError, match="also a generator"):
        assert_judge_independent(["gemini-2.5-flash"], "models/Gemini-2.5-Flash")
    assert_judge_independent(["gemini-2.5-flash"], "llama-3.3-70b-versatile")


# ---------------------------------------------------------------- sampling
def test_stratified_sample_is_deterministic_and_covers_categories():
    from rag.evaluate import stratified_sample

    ts = load_testset("eval/testset.json")
    a = stratified_sample(ts, 0.25)
    assert a == stratified_sample(ts, 0.25)
    assert {r["category"] for r in a} == {"answerable", "unanswerable", "adversarial"}
    assert 12 <= len(a) <= 20
    assert stratified_sample(ts, 1) == ts
    with pytest.raises(ValueError):
        stratified_sample(ts, 0)


# --------------------------------------------------------------------------- #
# Quota-limited runs: rotating windows and rolling history
# --------------------------------------------------------------------------- #
def test_rotating_slices_cover_the_whole_set_and_mix_categories():
    from rag.evaluate import rotating_slice

    ts = load_testset("eval/testset.json")
    size = 10
    runs = -(-len(ts) // size)  # ceil
    seen = set()
    for i in range(runs):
        window = rotating_slice(ts, size, i)
        assert len(window) == size
        assert len({r["category"] for r in window}) >= 2
        seen |= {r["id"] for r in window}
    assert seen == {r["id"] for r in ts}
    assert rotating_slice(ts, size, 3) == rotating_slice(ts, size, 3)
    assert len(rotating_slice(ts, 500, 0)) == len(ts)
    with pytest.raises(ValueError):
        rotating_slice(ts, 0, 0)


def test_run_testset_can_stop_early_and_keep_answers():
    from rag.evaluate import run_testset

    class App:
        calls = 0

        def invoke(self, _):
            App.calls += 1
            if App.calls > 2:
                raise RuntimeError("429 quota exhausted")
            return {"answer": "a", "documents": []}

    rows = [{"id": str(i), "question": "q"} for i in range(5)]
    assert len(run_testset(App(), rows, stop_on_error=True)) == 2
    App.calls = 0
    with pytest.raises(RuntimeError):
        run_testset(App(), rows)


def test_history_keeps_latest_drops_stale_and_scores_rolling():
    from datetime import datetime, timedelta, timezone

    from rag.evaluate import merge_history, rolling_scores

    ts = [
        {"id": "a1", "category": "answerable", "question": "q", "ground_truth": "g",
         "expected_behavior": "answer", "must_contain": ["blue"]},
        {"id": "u1", "category": "unanswerable", "question": "q", "ground_truth": "g",
         "expected_behavior": "refuse"},
    ]
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rag = {"faithfulness": 0.5, "answer_relevancy": 0.5, "context_precision": 0.5}
    h = merge_history({}, [{"id": "a1", "answer": "red", "ragas": rag}], ts, t0, 14)
    h = merge_history(h, [{"id": "u1", "answer": "I don't know."}], ts, t0 + timedelta(days=1), 14)
    better = {**rag, "faithfulness": 1.0}
    h = merge_history(h, [{"id": "a1", "answer": "It is blue.", "ragas": better}], ts,
                      t0 + timedelta(days=2), 14)
    scores, records = rolling_scores(h, ts)
    assert scores["faithfulness"] == 1.0  # newest result replaced the old one
    assert scores["answerable_pass_rate"] == 1.0
    assert scores["unanswerable_pass_rate"] == 1.0
    assert len(records) == 2

    # Rows for ids no longer in the test set are dropped, then stale rows age out.
    h = merge_history(h, [], ts[:1], t0 + timedelta(days=15), 14)
    assert set(h["rows"]) == {"a1"}
    h = merge_history(h, [], ts, t0 + timedelta(days=40), 14)
    assert h["rows"] == {}
