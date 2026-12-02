"""Experiment E6.2: Finalize benchmark and evaluate V1 vs. E6.1 on 40 fresh conversations."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from action_pipeline import ActionPipeline
from discourse_refinement_e6 import run_e6_pipeline
from evaluation.evaluate_end_to_end import align_tasks, compute_prf, same_assignee
from run_pipeline import run_thread2task
from semantic_matcher import DEFAULT_MODEL_NAME, SemanticMatcher
from training.run_e4_semantic_experiment import ExperimentalActionPipeline

FRESH_DIR = ROOT / "data" / "evaluation" / "v2" / "fresh_benchmark"
DRAFT_PATH = FRESH_DIR / "fresh_benchmark_gold_draft.json"
FINAL_GOLD_PATH = FRESH_DIR / "fresh_benchmark_gold_final.json"
FROZEN_CFG_PATH = FRESH_DIR / "frozen_configuration.json"
V2_MODEL_DIR = ROOT / "models" / "action_classifier_v2_full"


def finalize_gold_benchmark() -> List[Dict[str, object]]:
    """Apply user-reviewed corrections to draft and save fresh_benchmark_gold_final.json."""
    draft = json.loads(DRAFT_PATH.read_text(encoding="utf-8"))
    final_cases: List[Dict[str, object]] = []
    total_tasks = 0

    for case in draft:
        c = dict(case)
        c["reviewed"] = True
        c["annotation_status"] = "MANUALLY_REVIEWED_AUTHOR"
        c["annotation_source"] = "AI_ASSISTED_HUMAN_REVIEWED"

        updated_tasks = []
        for t in c["gold_tasks"]:
            tk = dict(t)
            tid = tk["gold_task_id"]
            if tid == "FB06_T1":
                tk["due_date"] = "2026-12-08"
            elif tid == "FB10_T2":
                tk["due_date"] = None
                tk["status"] = "TODO"
            elif tid == "FB04_T1":
                tk["due_date"] = None
            elif tid == "FB35_T1":
                tk["status_ambiguous"] = True
                tk["exclude_from_status_accuracy"] = True
            updated_tasks.append(tk)
            total_tasks += 1

        c["gold_tasks"] = updated_tasks
        final_cases.append(c)

    assert len(final_cases) == 40, f"Expected 40 conversations, got {len(final_cases)}"
    assert total_tasks == 45, f"Expected 45 gold tasks, got {total_tasks}"
    FINAL_GOLD_PATH.write_text(
        json.dumps(final_cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return final_cases


def verify_frozen_hashes() -> Dict[str, object]:
    """Verify all SHA-256 hashes in frozen_configuration.json match disk."""
    frozen = json.loads(FROZEN_CFG_PATH.read_text(encoding="utf-8"))
    mismatches = []
    for rel_path, expected_hash in frozen["sha256_hashes"].items():
        actual_hash = hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            mismatches.append({"file": rel_path, "expected": expected_hash, "actual": actual_hash})
    if mismatches:
        raise RuntimeError(f"Frozen configuration hash mismatch: {mismatches}")
    return {"verified_files": len(frozen["sha256_hashes"]), "mismatches": []}


def evaluate_pipeline_on_fresh(
    cases: List[Dict[str, object]],
    runner_fn,
    model_name: str,
    checkpoint_path: str,
) -> Dict[str, object]:
    """Evaluate a pipeline on the 40 finalized fresh benchmark conversations."""
    per_conv = []
    total_confirmed_pred = 0
    total_needs_review_tasks = 0
    total_held_reviews = 0
    total_unres_refs = 0
    total_unres_updates = 0
    total_applied_updates = 0
    total_dups_removed = 0
    total_ctx_resolved = 0
    total_splits = 0

    # Separate alignment counters for confirmed-only tasks
    conf_tp = conf_fp = conf_fn = 0

    for case in cases:
        res = runner_fn(case)
        gold = case["gold_tasks"]
        pred = res["tasks"]

        needs_rev_list = [t for t in pred if t.get("needs_review")]
        confirmed_list = [t for t in pred if not t.get("needs_review")]
        total_confirmed_pred += len(confirmed_list)
        total_needs_review_tasks += len(needs_rev_list)
        total_held_reviews += len(res.get("review_candidates", []))
        total_unres_refs += len(res.get("unresolved_references", []))
        total_unres_updates += len(res.get("unresolved_updates", []))
        total_applied_updates += len(res.get("successfully_applied_updates", []))
        total_dups_removed += int(res.get("duplicates_removed", 0))
        total_ctx_resolved += int(res.get("contextual_references_resolved", 0))
        total_splits += len(res.get("splitting_decisions", []))

        # All-task alignment
        align = align_tasks(gold, pred)
        pairs = align["pairs"]
        comps = []
        for i, j in pairs:
            g, p = gold[i], pred[j]
            excl_status = bool(g.get("exclude_from_status_accuracy", False))
            comps.append({
                "gold_task_id": g["gold_task_id"],
                "gold_description": g["description"],
                "predicted_description": p.get("description") or p.get("description_raw"),
                "similarity": round(align["scores"][i][j], 4),
                "assignee_correct": same_assignee(g.get("assignee"), p.get("assignee")),
                "deadline_correct": g.get("due_date") == p.get("due_date"),
                "status_correct": None if excl_status else (g.get("status") == p.get("status")),
                "exclude_from_status_accuracy": excl_status,
                "gold_assignee": g.get("assignee"),
                "pred_assignee": p.get("assignee"),
                "gold_due_date": g.get("due_date"),
                "pred_due_date": p.get("due_date"),
                "gold_status": g.get("status"),
                "pred_status": p.get("status"),
            })

        # Confirmed-task-only alignment
        conf_align = align_tasks(gold, confirmed_list)
        conf_tp += len(conf_align["pairs"])
        conf_fp += len(conf_align["unmatched_pred"])
        conf_fn += len(conf_align["unmatched_gold"])

        per_conv.append({
            "conversation_id": case["conversation_id"],
            "category": case["category"],
            "domain": case["domain"],
            "gold_count": len(gold),
            "predicted_count": len(pred),
            "tp": len(pairs),
            "fp": len(align["unmatched_pred"]),
            "fn": len(align["unmatched_gold"]),
            "comparisons": comps,
            "missed_gold_tasks": [
                {"gold_task_id": gold[i]["gold_task_id"], "description": gold[i]["description"]}
                for i in align["unmatched_gold"]
            ],
            "extra_predicted_tasks": [
                {"task_id": pred[j].get("task_id"), "description": pred[j].get("description") or pred[j].get("description_raw")}
                for j in align["unmatched_pred"]
            ],
        })

    tp = sum(r["tp"] for r in per_conv)
    fp = sum(r["fp"] for r in per_conv)
    fn = sum(r["fn"] for r in per_conv)

    all_comps = [c for r in per_conv for c in r["comparisons"]]
    n_matched = len(all_comps)
    assignee_correct = sum(1 for c in all_comps if c["assignee_correct"])
    deadline_correct = sum(1 for c in all_comps if c["deadline_correct"])
    status_comps = [c for c in all_comps if not c["exclude_from_status_accuracy"]]
    status_correct = sum(1 for c in status_comps if c["status_correct"])

    return {
        "model_name": model_name,
        "checkpoint_path": checkpoint_path,
        "benchmark": "fresh_benchmark_gold_final.json",
        "benchmark_provenance": "Developer-authored and author-reviewed (40 conversations, 45 gold tasks)",
        "total_conversations": len(cases),
        "total_gold_tasks": sum(len(c["gold_tasks"]) for c in cases),
        "total_predicted_tasks": sum(r["predicted_count"] for r in per_conv),
        "task_detection": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "confirmed_only_task_detection": {
            "total_confirmed_predicted": total_confirmed_pred,
            "tp": conf_tp,
            "fp": conf_fp,
            "fn": conf_fn,
            **compute_prf(conf_tp, conf_fp, conf_fn),
        },
        "matched_task_attributes": {
            "matched_tasks": n_matched,
            "assignee_correct": assignee_correct,
            "assignee_denominator": n_matched,
            "assignee_accuracy": round(assignee_correct / n_matched, 4) if n_matched else None,
            "deadline_correct": deadline_correct,
            "deadline_denominator": n_matched,
            "deadline_accuracy": round(deadline_correct / n_matched, 4) if n_matched else None,
            "status_correct": status_correct,
            "status_denominator": len(status_comps),
            "status_accuracy": round(status_correct / len(status_comps), 4) if status_comps else None,
            "status_excluded_tasks": ["FB35_T1"],
        },
        "pipeline_behaviour": {
            "needs_review_tasks": total_needs_review_tasks,
            "held_review_candidates": total_held_reviews,
            "unresolved_references": total_unres_refs if model_name == "E6.1_Final_V2" else "unavailable",
            "unresolved_updates": total_unres_updates if model_name == "E6.1_Final_V2" else "unavailable",
            "successfully_applied_updates": total_applied_updates if model_name == "E6.1_Final_V2" else "unavailable",
            "duplicates_removed": total_dups_removed if model_name == "E6.1_Final_V2" else "unavailable",
            "contextual_references_resolved": total_ctx_resolved if model_name == "E6.1_Final_V2" else "unavailable",
            "compound_splits": total_splits if model_name == "E6.1_Final_V2" else "unavailable",
        },
        "per_conversation": per_conv,
    }


def main() -> None:
    hash_check_before = verify_frozen_hashes()
    cases = finalize_gold_benchmark()
    final_gold_hash_before = hashlib.sha256(FINAL_GOLD_PATH.read_bytes()).hexdigest()

    v1_pipe = ActionPipeline(threshold=0.50)
    v2_pipe = ExperimentalActionPipeline(V2_MODEL_DIR, threshold=0.50, max_length=128)
    matcher = SemanticMatcher(
        model_name=DEFAULT_MODEL_NAME, duplicate_threshold=0.78, context_threshold=0.65, local_files_only=True
    )

    v1_rep = evaluate_pipeline_on_fresh(
        cases,
        lambda c: run_thread2task(c["transcript"], action_pipeline=v1_pipe),
        model_name="Original_V1",
        checkpoint_path="models/action_classifier/",
    )
    v2_rep = evaluate_pipeline_on_fresh(
        cases,
        lambda c: run_e6_pipeline(c["transcript"], v2_pipe, matcher=matcher, conversation_id=c["conversation_id"]),
        model_name="E6.1_Final_V2",
        checkpoint_path="models/action_classifier_v2_full/",
    )

    (FRESH_DIR / "v1_fresh_evaluation_report.json").write_text(
        json.dumps(v1_rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (FRESH_DIR / "v2_fresh_evaluation_report.json").write_text(
        json.dumps(v2_rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    def summarize(r):
        return {k: v for k, v in r.items() if k != "per_conversation"}

    comparison = {
        "Original_V1": summarize(v1_rep),
        "E6.1_Final_V2": summarize(v2_rep),
    }
    (FRESH_DIR / "fresh_benchmark_comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Re-verify hashes after evaluation
    hash_check_after = verify_frozen_hashes()
    final_gold_hash_after = hashlib.sha256(FINAL_GOLD_PATH.read_bytes()).hexdigest()
    assert final_gold_hash_before == final_gold_hash_after

    v2_errors = {
        "false_positives": [
            {"conversation_id": c["conversation_id"], "extra": c["extra_predicted_tasks"]}
            for c in v2_rep["per_conversation"] if c["fp"] > 0
        ],
        "false_negatives": [
            {"conversation_id": c["conversation_id"], "missed": c["missed_gold_tasks"]}
            for c in v2_rep["per_conversation"] if c["fn"] > 0
        ],
        "attribute_errors": [
            {
                "conversation_id": c["conversation_id"],
                "gold_task_id": comp["gold_task_id"],
                "assignee_ok": comp["assignee_correct"],
                "deadline_ok": comp["deadline_correct"],
                "status_ok": comp["status_correct"],
                "gold": {"a": comp["gold_assignee"], "d": comp["gold_due_date"], "s": comp["gold_status"]},
                "pred": {"a": comp["pred_assignee"], "d": comp["pred_due_date"], "s": comp["pred_status"]},
            }
            for c in v2_rep["per_conversation"]
            for comp in c["comparisons"]
            if not comp["assignee_correct"] or not comp["deadline_correct"] or (comp["status_correct"] is False)
        ],
    }

    e6_2_final = {
        "experiment": "E6.2_fresh_benchmark_final_evaluation",
        "frozen_hashes_verified_before": hash_check_before,
        "frozen_hashes_verified_after": hash_check_after,
        "final_gold_sha256": final_gold_hash_after,
        "comparison": comparison,
        "v2_remaining_errors": v2_errors,
        "limitations": [
            "Fresh benchmark (40 conversations, 45 gold tasks) is developer-authored and author-reviewed, not naturally collected real-world conversation data.",
            "FB35_T1 status is excluded from status accuracy due to post-completion ambiguity.",
        ],
    }
    (FRESH_DIR / "e6_2_final_report.json").write_text(
        json.dumps(e6_2_final, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nE6.2 FRESH BENCHMARK EVALUATION (40 CONVERSATIONS, 45 GOLD TASKS)")
    print("=" * 72)
    print(f"V1: pred={v1_rep['total_predicted_tasks']} | {v1_rep['task_detection']} | attrs={v1_rep['matched_task_attributes']}")
    print(f"V2: pred={v2_rep['total_predicted_tasks']} | {v2_rep['task_detection']} | attrs={v2_rep['matched_task_attributes']}")
    print(f"V2 confirmed-only: {v2_rep['confirmed_only_task_detection']}")
    print(f"V2 behaviour     : {v2_rep['pipeline_behaviour']}")
    print(f"V2 errors        : FPs={len(v2_errors['false_positives'])}, FNs={len(v2_errors['false_negatives'])}, attr_errs={len(v2_errors['attribute_errors'])}")


if __name__ == "__main__":
    main()
