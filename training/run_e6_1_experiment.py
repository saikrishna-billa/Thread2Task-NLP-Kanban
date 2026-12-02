"""Experiment E6.1: Strengthened functional tests and 3-way E2E evaluation.

Compares:
  A) Original V1 pipeline
  B) E5 combined pipeline (preserved reference)
  C) E6.1 corrected pipeline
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
from discourse_refinement_e6 import run_e6_pipeline
from discourse_refinement_v2 import run_refined_pipeline
from evaluation.evaluate_end_to_end import GOLD_PATH, align_tasks, compute_prf, same_assignee
from run_pipeline import run_thread2task
from semantic_matcher import DEFAULT_MODEL_NAME, SemanticMatcher
from training.run_e4_semantic_experiment import ExperimentalActionPipeline

V2_MODEL_DIR = ROOT / "models" / "action_classifier_v2_full"
OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "final_correctness"

STRENGTHENED_FUNCTIONAL_CASES = [
    {
        "case_id": "E6_FUNC_01_multi_action_same_object",
        "transcript": (
            "[2026-11-01 09:00] Maya: Omar, write the migration guide.\n"
            "[2026-11-01 09:02] Maya: Nina, review the migration guide.\n"
            "[2026-11-01 09:04] Maya: Liam, send the migration guide to the client.\n"
        ),
        "expected_tasks": [
            {"assignee": "Omar", "status": "TODO", "due_date": None, "must_contain": "migration guide"},
            {"assignee": "Nina", "status": "TODO", "due_date": None, "must_contain": "review"},
            {"assignee": "Liam", "status": "TODO", "due_date": None, "must_contain": "send"},
        ],
        "expected_links": {},
        "expected_reviews": 0,
    },
    {
        "case_id": "E6_FUNC_02_compound_assignment_shared_deadline",
        "transcript": (
            "[2026-11-01 09:10] Maya: Liam, update the documentation and publish the release notes by Friday.\n"
        ),
        "expected_tasks": [
            {"assignee": "Liam", "status": "TODO", "due_date": "2026-11-06", "must_contain": "documentation"},
            {"assignee": "Liam", "status": "TODO", "due_date": "2026-11-06", "must_contain": "release notes"},
        ],
        "expected_links": {},
        "expected_reviews": 0,
    },
    {
        "case_id": "E6_FUNC_03_deadline_modification",
        "transcript": (
            "[2026-11-01 09:20] Maya: Omar, finish the billing report by Friday.\n"
            "[2026-11-01 09:25] Omar: Move the billing report deadline to next Tuesday.\n"
        ),
        "expected_tasks": [
            {"assignee": "Omar", "status": "TODO", "due_date": "2026-11-03", "must_contain": "billing report"},
        ],
        "expected_links": {"m0002": "t0001"},
        "expected_reviews": 0,
    },
    {
        "case_id": "E6_FUNC_04_progress_vs_future_intention",
        "transcript": (
            "[2026-11-01 09:30] Maya: Liam, fix the search index.\n"
            "[2026-11-01 09:32] Maya: Nina, build the analytics widget.\n"
            "[2026-11-01 09:35] Liam: I'm still working on the search index.\n"
            "[2026-11-01 09:36] Nina: I'll start working on the analytics widget tomorrow.\n"
        ),
        "expected_tasks": [
            {"assignee": "Liam", "status": "IN_PROGRESS", "due_date": None, "must_contain": "search index"},
            {"assignee": "Nina", "status": "TODO", "due_date": None, "must_contain": "analytics widget"},
        ],
        "expected_links": {"m0003": "t0001", "m0004": "t0002"},
        "expected_reviews": 0,
    },
    {
        "case_id": "E6_FUNC_05_ambiguous_pronoun_and_conflicting_assignee",
        "transcript": (
            "[2026-11-01 09:40] Maya: Liam, update the schema.\n"
            "[2026-11-01 09:41] Maya: Nina, test the webhook.\n"
            "[2026-11-01 09:42] Omar: I'll handle it.\n"
        ),
        "expected_tasks": [
            {"assignee": "Liam", "status": "TODO", "due_date": None, "must_contain": "schema"},
            {"assignee": "Nina", "status": "TODO", "due_date": None, "must_contain": "webhook"},
        ],
        "expected_links": {},
        "expected_reviews": 1,
    },
    {
        "case_id": "E6_FUNC_06_completed_and_cancelled_chronological",
        "transcript": (
            "[2026-11-01 09:50] Maya: Liam, fix the search index.\n"
            "[2026-11-01 09:52] Liam: The search index is complete.\n"
            "[2026-11-01 09:55] Omar: I'll handle it.\n"
            "[2026-11-01 09:57] Maya: Nina, prepare the demo script.\n"
            "[2026-11-01 09:59] Maya: Cancel the demo script.\n"
        ),
        "expected_tasks": [
            {"assignee": "Liam", "status": "DONE", "due_date": None, "must_contain": "search index"},
            {"assignee": "Nina", "status": "CANCELLED", "due_date": None, "must_contain": "demo script"},
        ],
        "expected_links": {"m0002": "t0001", "m0005": "t0002"},
        "expected_reviews": 1,
    },
    {
        "case_id": "E6_FUNC_07_suggestion_then_approval_and_quoted",
        "transcript": (
            "[2026-11-01 10:00] Maya: Maybe we could add dark mode someday.\n"
            "[2026-11-01 10:02] Maya: The customer wrote, \"Please reset my password\" in the ticket.\n"
            "[2026-11-01 10:05] Maya: Nina, please implement dark mode by 2026-11-20.\n"
        ),
        "expected_tasks": [
            {"assignee": "Nina", "status": "TODO", "due_date": "2026-11-20", "must_contain": "dark mode"},
        ],
        "expected_links": {},
        "expected_reviews": 1,
    },
    {
        "case_id": "E6_FUNC_08_duplicate_reminder_same_owner",
        "transcript": (
            "[2026-11-01 10:10] Maya: Omar, prepare the quarterly budget spreadsheet by 2026-11-10.\n"
            "[2026-11-01 10:15] Maya: Omar, reminder to prepare the quarterly budget spreadsheet by 2026-11-10.\n"
        ),
        "expected_tasks": [
            {"assignee": "Omar", "status": "TODO", "due_date": "2026-11-10", "must_contain": "budget spreadsheet"},
        ],
        "expected_links": {"m0002": "t0001"},
        "expected_reviews": 0,
    },
]


def run_strengthened_functional_tests(e2_pipe, matcher) -> Dict[str, object]:
    results = []
    passed = 0
    total_incorrect_merges = 0

    for case in STRENGTHENED_FUNCTIONAL_CASES:
        res = run_e6_pipeline(
            case["transcript"],
            e2_pipe,
            matcher=matcher,
            conversation_id=case["case_id"],
            expected_links=case["expected_links"],
        )
        tasks = res["tasks"]
        exp = case["expected_tasks"]
        tasks_ok = len(tasks) == len(exp)
        attr_checks = []
        if tasks_ok:
            for t, e in zip(tasks, exp):
                desc_ok = e["must_contain"].lower() in (t.get("description") or "").lower()
                ass_ok = same_assignee(e["assignee"], t.get("assignee"))
                due_ok = e["due_date"] == t.get("due_date")
                st_ok = e["status"] == t.get("status")
                attr_checks.append(desc_ok and ass_ok and due_ok and st_ok)

        rev_ok = len(res["review_candidates"]) == case["expected_reviews"]
        merge_ok = (res["incorrect_merges"] == 0)
        total_incorrect_merges += int(res["incorrect_merges"] or 0)

        ok = bool(tasks_ok and all(attr_checks) and rev_ok and merge_ok)
        if ok:
            passed += 1

        results.append({
            "case_id": case["case_id"],
            "passed": ok,
            "tasks_count_ok": tasks_ok,
            "attribute_checks_ok": all(attr_checks) if tasks_ok else False,
            "review_count_ok": rev_ok,
            "incorrect_merges": res["incorrect_merges"],
            "actual_tasks": [
                {"id": t["task_id"], "desc": t.get("description"), "assignee": t.get("assignee"), "due": t.get("due_date"), "status": t.get("status")}
                for t in tasks
            ],
            "review_candidates": res["review_candidates"],
        })

    return {
        "note": "Developer-authored functional tests (independent of 20-conversation benchmark wording).",
        "total_cases": len(STRENGTHENED_FUNCTIONAL_CASES),
        "passed": passed,
        "failed": len(STRENGTHENED_FUNCTIONAL_CASES) - passed,
        "total_incorrect_merges": total_incorrect_merges,
        "cases": results,
    }


def eval_on_benchmark(cases, runner_fn) -> Dict[str, object]:
    t0 = time.perf_counter()
    per_conv = []
    dups = ctx = applied_upd = unres_upd = unres_ref = rev_held = splits = 0
    confirmed_total = needs_rev_total = 0
    all_link_decs = []
    all_upd_decs = []

    for case in cases:
        res = runner_fn(case)
        dups += int(res.get("duplicates_removed", 0))
        ctx += int(res.get("contextual_references_resolved", 0))
        applied_upd += len(res.get("successfully_applied_updates", []))
        unres_upd += len(res.get("unresolved_updates", []))
        unres_ref += len(res.get("unresolved_references", []))
        rev_held += len(res.get("review_candidates", []))
        splits += len(res.get("splitting_decisions", []))
        all_link_decs.extend(res.get("linking_decisions", []))
        all_upd_decs.extend(res.get("update_decisions", []))

        pred = res["tasks"]
        confirmed_total += sum(1 for t in pred if not t.get("needs_review"))
        needs_rev_total += sum(1 for t in pred if t.get("needs_review"))

        gold = case["gold_tasks"]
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
        "confirmed_tasks_count": confirmed_total,
        "needs_review_tasks_count": needs_rev_total,
        "held_review_candidates_count": rev_held,
        "task_detection": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "matched_task_attributes": {"matched_tasks": len(all_comps), **attrs},
        "duplicates_removed": dups,
        "contextual_references_resolved": ctx,
        "successfully_applied_updates": applied_upd,
        "unresolved_updates": unres_upd,
        "unresolved_references": unres_ref,
        "compound_splits": splits,
        "incorrect_merges": None,
        "incorrect_merges_status": "UNAVAILABLE_WITHOUT_LINK_ANNOTATIONS",
        "latency_seconds": latency,
        "per_conversation": per_conv,
        "linking_decisions": all_link_decs,
        "update_decisions": all_upd_decs,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v1_pipe = ActionPipeline(threshold=0.50)
    e2_pipe = ExperimentalActionPipeline(V2_MODEL_DIR, threshold=0.50, max_length=128)
    matcher = SemanticMatcher(model_name=DEFAULT_MODEL_NAME, duplicate_threshold=0.78, context_threshold=0.65, local_files_only=True)

    func_rep = run_strengthened_functional_tests(e2_pipe, matcher)
    (OUT_DIR / "strengthened_functional_test_report.json").write_text(
        json.dumps(func_rep, indent=2), encoding="utf-8"
    )

    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    res_a = eval_on_benchmark(cases, lambda c: run_thread2task(c["transcript"], action_pipeline=v1_pipe))
    res_b = eval_on_benchmark(cases, lambda c: run_refined_pipeline(c["transcript"], e2_pipe, matcher=matcher, conversation_id=c["conversation_id"]))
    res_c = eval_on_benchmark(cases, lambda c: run_e6_pipeline(c["transcript"], e2_pipe, matcher=matcher, conversation_id=c["conversation_id"]))

    # Write task_linking_decisions.csv
    link_cols = ["conversation_id", "message_id", "source_task", "target_task", "match_type", "evidence", "compatibility_checks", "similarity_score", "final_decision"]
    with (OUT_DIR / "task_linking_decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=link_cols)
        w.writeheader()
        w.writerows(res_c["linking_decisions"])

    # Write state_update_decisions.csv
    upd_cols = ["conversation_id", "message_id", "event_type", "topic", "target_task_id", "match_type", "similarity_score", "final_decision"]
    with (OUT_DIR / "state_update_decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=upd_cols)
        w.writeheader()
        w.writerows(res_c["update_decisions"])

    review_rep = {
        "confirmed_tasks_count": res_c["confirmed_tasks_count"],
        "needs_review_tasks_count": res_c["needs_review_tasks_count"],
        "held_review_candidates_count": res_c["held_review_candidates_count"],
        "unresolved_references_count": res_c["unresolved_references"],
        "unresolved_updates_count": res_c["unresolved_updates"],
        "successfully_applied_updates_count": res_c["successfully_applied_updates"],
    }
    (OUT_DIR / "review_candidate_report.json").write_text(
        json.dumps(review_rep, indent=2), encoding="utf-8"
    )

    def strip_logs(r):
        return {k: v for k, v in r.items() if k not in {"linking_decisions", "update_decisions", "per_conversation"}}

    comp = {
        "A_original_v1": strip_logs(res_a),
        "B_e5_combined": strip_logs(res_b),
        "C_e6_1_corrected": {k: v for k, v in res_c.items() if k not in {"linking_decisions", "update_decisions"}},
    }
    (OUT_DIR / "end_to_end_comparison.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEXPERIMENT E6.1 — STRENGTHENED FUNCTIONAL & 3-WAY E2E SUMMARY")
    print("=" * 72)
    print(f"Strengthened functional tests: {func_rep['passed']} / {func_rep['total_cases']} passed (incorrect_merges={func_rep['total_incorrect_merges']})")
    for label, r in [("A_V1", res_a), ("B_E5", res_b), ("C_E6.1", res_c)]:
        print(
            f"  {label:<10}: {r['task_detection']} | attrs={r['matched_task_attributes']} "
            f"| upd={r['successfully_applied_updates']} | dups={r['duplicates_removed']} "
            f"| ctx={r['contextual_references_resolved']} | splits={r['compound_splits']} "
            f"| rev={r['held_review_candidates_count']} | {r['latency_seconds']}s"
        )
    print("\nRemaining errors in C_E6.1:")
    for c in res_c["per_conversation"]:
        if c["fp"] > 0 or c["fn"] > 0:
            print(f"  {c['conversation_id']}: FP={c['extra_predicted_tasks']} FN={c['missed_gold_tasks']}")


if __name__ == "__main__":
    main()
