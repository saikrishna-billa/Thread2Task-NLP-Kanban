"""Experiment E5: Independent functional tests and 5-way controlled E2E evaluation.

Compares:
  A) Original V1
  B) E2 classifier + original rules
  C) E4 classifier + semantic matcher
  D) E5 classifier + discourse refinements only
  E) E5 classifier + discourse refinements + corrected semantic matcher
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from action_pipeline import ActionPipeline
from discourse_refinement_v2 import run_refined_pipeline
from evaluation.evaluate_end_to_end import GOLD_PATH, align_tasks, compute_prf, same_assignee
from run_pipeline import run_thread2task
from semantic_matcher import DEFAULT_MODEL_NAME, SemanticMatcher
from training.run_e4_semantic_experiment import ExperimentalActionPipeline, run_thread2task_semantic

V2_MODEL_DIR = ROOT / "models" / "action_classifier_v2_full"
OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "discourse_refinement"

# Independent developer-authored functional test conversations (no overlap with 20-conv benchmark)
INDEPENDENT_FUNCTIONAL_CASES = [
    {
        "case_id": "FUNC_01_suggestion_vs_request",
        "transcript": (
            "[2026-11-01 09:00] Maya: Maybe we could switch to Redis someday.\n"
            "[2026-11-01 09:02] Maya: Liam, please benchmark the cache latency by Friday.\n"
        ),
        "expected_task_count": 1,
        "expected_review_count": 1,
        "expected_statuses": ["TODO"],
    },
    {
        "case_id": "FUNC_02_conditional_assignment",
        "transcript": (
            "[2026-11-01 09:05] Nina: If integration tests pass, Omar will deploy the billing service.\n"
        ),
        "expected_task_count": 1,
        "expected_review_count": 0,
        "expected_statuses": ["TODO"],
    },
    {
        "case_id": "FUNC_03_negated_and_quoted",
        "transcript": (
            "[2026-11-01 09:10] Omar: Don't restart the production cluster during peak hours.\n"
            "[2026-11-01 09:12] Maya: The auditor wrote, \"Please export all invoice logs\" in the ticket.\n"
        ),
        "expected_task_count": 0,
        "expected_review_count": 0,
        "expected_statuses": [],
    },
    {
        "case_id": "FUNC_04_acceptance_and_opinion",
        "transcript": (
            "[2026-11-01 09:15] Nina: Liam, prepare the onboarding slides.\n"
            "[2026-11-01 09:16] Liam: I'll handle it.\n"
            "[2026-11-01 09:17] Omar: I agree.\n"
        ),
        "expected_task_count": 1,
        "expected_review_count": 0,
        "expected_statuses": ["TODO"],
    },
    {
        "case_id": "FUNC_05_duplicate_reminder",
        "transcript": (
            "[2026-11-01 09:20] Maya: Omar, prepare the quarterly budget spreadsheet.\n"
            "[2026-11-01 09:25] Maya: Omar, reminder to prepare the quarterly budget spreadsheet.\n"
        ),
        "expected_task_count": 1,
        "expected_review_count": 0,
        "expected_statuses": ["TODO"],
    },
    {
        "case_id": "FUNC_06_distinct_actions_same_object",
        "transcript": (
            "[2026-11-01 09:30] Maya: Omar, write the migration guide.\n"
            "[2026-11-01 09:32] Maya: Nina, review the migration guide.\n"
        ),
        "expected_task_count": 2,
        "expected_review_count": 0,
        "expected_statuses": ["TODO", "TODO"],
    },
    {
        "case_id": "FUNC_07_similar_actions_different_objects",
        "transcript": (
            "[2026-11-01 09:35] Liam: Prepare the security audit report.\n"
            "[2026-11-01 09:36] Liam: Prepare the marketing launch brief.\n"
        ),
        "expected_task_count": 2,
        "expected_review_count": 0,
        "expected_statuses": ["TODO", "TODO"],
    },
    {
        "case_id": "FUNC_08_ambiguous_pronouns_multi_task",
        "transcript": (
            "[2026-11-01 09:40] Maya: Liam, update the schema.\n"
            "[2026-11-01 09:41] Maya: Nina, test the webhook.\n"
            "[2026-11-01 09:42] Omar: Why?\n"
        ),
        "expected_task_count": 2,
        "expected_review_count": 0,
        "expected_statuses": ["TODO", "TODO"],
    },
    {
        "case_id": "FUNC_09_completion_and_cancellation",
        "transcript": (
            "[2026-11-01 09:45] Maya: Liam, fix the search index.\n"
            "[2026-11-01 09:46] Maya: Nina, prepare the demo script.\n"
            "[2026-11-01 09:50] Liam: The search index is complete.\n"
            "[2026-11-01 09:55] Maya: Cancel the demo script.\n"
        ),
        "expected_task_count": 2,
        "expected_review_count": 0,
        "expected_statuses": ["DONE", "CANCELLED"],
    },
    {
        "case_id": "FUNC_10_deadline_modification",
        "transcript": (
            "[2026-11-01 10:00] Maya: Omar, finish the billing report by Friday.\n"
            "[2026-11-01 10:05] Omar: Move the billing report deadline to next Tuesday.\n"
        ),
        "expected_task_count": 1,
        "expected_review_count": 0,
        "expected_statuses": ["TODO"],
    },
]


def run_independent_functional_tests(e2_pipe, matcher) -> Dict[str, object]:
    results = []
    passed = 0
    for case in INDEPENDENT_FUNCTIONAL_CASES:
        res = run_refined_pipeline(case["transcript"], e2_pipe, matcher=matcher, conversation_id=case["case_id"])
        statuses = [t["status"] for t in res["tasks"]]
        ok = (
            len(res["tasks"]) == case["expected_task_count"]
            and len(res["review_candidates"]) == case["expected_review_count"]
            and statuses == case["expected_statuses"]
        )
        if ok:
            passed += 1
        results.append({
            "case_id": case["case_id"],
            "passed": ok,
            "expected_tasks": case["expected_task_count"],
            "actual_tasks": len(res["tasks"]),
            "expected_reviews": case["expected_review_count"],
            "actual_reviews": len(res["review_candidates"]),
            "expected_statuses": case["expected_statuses"],
            "actual_statuses": statuses,
            "duplicates_removed": res["duplicates_removed"],
        })
    return {
        "note": "Developer-authored functional tests (not independent human-annotated research data; zero overlap with 20-conv benchmark).",
        "total_cases": len(INDEPENDENT_FUNCTIONAL_CASES),
        "passed": passed,
        "failed": len(INDEPENDENT_FUNCTIONAL_CASES) - passed,
        "cases": results,
    }


def evaluate_variant(cases, runner_fn) -> Dict[str, object]:
    t0 = time.perf_counter()
    per_conv = []
    dups = 0
    ctx_res = 0
    inc_merges = 0
    reviews = 0

    for case in cases:
        res = runner_fn(case)
        dups += int(res.get("duplicates_removed", res.get("duplicates_eliminated", 0)))
        ctx_res += int(res.get("contextual_references_resolved", res.get("contextual_refs_resolved", 0)))
        inc_merges += int(res.get("incorrect_merges", 0))
        reviews += len(res.get("review_candidates", []))

        gold = case["gold_tasks"]
        pred = res["tasks"]
        align = align_tasks(gold, pred)
        pairs = align["pairs"]
        comps = [
            {
                "assignee_correct": same_assignee(gold[i].get("assignee"), pred[j].get("assignee")),
                "deadline_correct": gold[i].get("due_date") == pred[j].get("due_date"),
                "status_correct": gold[i].get("status") == pred[j].get("status"),
            }
            for i, j in pairs
        ]
        per_conv.append({
            "conversation_id": case["conversation_id"],
            "tp": len(pairs),
            "fp": len(align["unmatched_pred"]),
            "fn": len(align["unmatched_gold"]),
            "predicted_count": len(pred),
            "comparisons": comps,
            "extra_predicted_tasks": [pred[j].get("description") for j in align["unmatched_pred"]],
            "missed_gold_tasks": [gold[i]["description"] for i in align["unmatched_gold"]],
        })

    latency = round(time.perf_counter() - t0, 3)
    tp = sum(r["tp"] for r in per_conv)
    fp = sum(r["fp"] for r in per_conv)
    fn = sum(r["fn"] for r in per_conv)
    all_comps = [c for r in per_conv for c in r["comparisons"]]
    attrs = {
        k.replace("_correct", "_accuracy"): (
            round(sum(bool(c[k]) for c in all_comps) / len(all_comps), 4) if all_comps else None
        )
        for k in ["assignee_correct", "deadline_correct", "status_correct"]
    }

    return {
        "total_conversations": len(cases),
        "total_gold_tasks": sum(len(c["gold_tasks"]) for c in cases),
        "total_predicted_tasks": sum(r["predicted_count"] for r in per_conv),
        "task_detection": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "matched_task_attributes": {"matched_tasks": len(all_comps), **attrs},
        "duplicates_removed": dups,
        "contextual_references_resolved": ctx_res,
        "incorrect_merges": inc_merges,
        "review_candidates_held": reviews,
        "latency_seconds": latency,
        "per_conversation": per_conv,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e2_pipe = ExperimentalActionPipeline(V2_MODEL_DIR, threshold=0.50, max_length=128)
    v1_pipe = ActionPipeline(threshold=0.50)
    matcher = SemanticMatcher(model_name=DEFAULT_MODEL_NAME, duplicate_threshold=0.78, context_threshold=0.65, local_files_only=True)

    func_rep = run_independent_functional_tests(e2_pipe, matcher)
    (OUT_DIR / "independent_functional_test_report.json").write_text(
        json.dumps(func_rep, indent=2), encoding="utf-8"
    )

    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))

    res_a = evaluate_variant(cases, lambda c: run_thread2task(c["transcript"], action_pipeline=v1_pipe))
    res_b = evaluate_variant(cases, lambda c: run_thread2task(c["transcript"], action_pipeline=e2_pipe))
    e4_log: List[Dict[str, object]] = []
    res_c = evaluate_variant(cases, lambda c: run_thread2task_semantic(c["transcript"], e2_pipe, matcher, c["conversation_id"], e4_log))
    res_d = evaluate_variant(cases, lambda c: run_refined_pipeline(c["transcript"], e2_pipe, matcher=None, conversation_id=c["conversation_id"]))
    e5_log: List[Dict[str, object]] = []
    res_e = evaluate_variant(cases, lambda c: run_refined_pipeline(c["transcript"], e2_pipe, matcher=matcher, conversation_id=c["conversation_id"], decision_log=e5_log))

    # Save discourse_decisions.csv
    cols = ["conversation_id", "message_id", "speaker", "text", "action_probability", "baseline_intent", "refined_intent", "refined_decision", "refined_reason"]
    with (OUT_DIR / "discourse_decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(e5_log)

    comp = {
        "A_original_v1": {k: v for k, v in res_a.items() if k != "per_conversation"},
        "B_e2_original_rules": {k: v for k, v in res_b.items() if k != "per_conversation"},
        "C_e4_semantic": {k: v for k, v in res_c.items() if k != "per_conversation"},
        "D_e5_discourse_only": {k: v for k, v in res_d.items() if k != "per_conversation"},
        "E_e5_discourse_plus_semantic": res_e,
    }
    (OUT_DIR / "end_to_end_comparison.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEXPERIMENT E5 — FUNCTIONAL & 5-WAY E2E SUMMARY")
    print("=" * 70)
    print(f"Independent functional tests: {func_rep['passed']} / {func_rep['total_cases']} passed")
    for label, r in [
        ("A_V1", res_a),
        ("B_E2_Orig", res_b),
        ("C_E4_Sem", res_c),
        ("D_E5_Disc", res_d),
        ("E_E5_Disc+Sem", res_e),
    ]:
        print(
            f"  {label:<15}: {r['task_detection']} | pred={r['total_predicted_tasks']} "
            f"| dups={r['duplicates_removed']} | ctx={r['contextual_references_resolved']} "
            f"| rev={r['review_candidates_held']} | {r['latency_seconds']}s"
        )

    print("\nRemaining FPs in E_E5_Disc+Sem:")
    for c in res_e["per_conversation"]:
        if c["fp"] > 0 or c["fn"] > 0:
            print(f"  {c['conversation_id']}: FP={c['extra_predicted_tasks']} FN={c['missed_gold_tasks']}")


if __name__ == "__main__":
    main()
