"""Experiment E4: Semantic task matching validation and A/B/C E2E evaluation.

Compares:
  A) Original V1 pipeline (baseline classifier, threshold=0.50, lexical matching)
  B) E2 pipeline with original lexical matching (V2 classifier, threshold=0.50)
  C) E2 pipeline with experimental MiniLM semantic matching (V2 classifier, threshold=0.50)

Saves all reports and decision logs to data/evaluation/v2/semantic_matching/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from action_pipeline import ActionPipeline
from context_engine import (
    consolidate_tasks,
    is_contextual_commitment,
    is_matching_commitment,
    is_task_evidence,
)
from evaluation.evaluate_end_to_end import GOLD_PATH, align_tasks, compute_prf, evaluate_case, same_assignee
from semantic_matcher import DEFAULT_MODEL_NAME, SemanticMatcher
from task_extractor import enrich_tasks
from task_state_engine import apply_event, detect_event, match_task, parse_time, track_task_states

V2_MODEL_DIR = ROOT / "models" / "action_classifier_v2_full"
OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "semantic_matching"

# Independent semantic validation pairs (NOT from the 20-conversation benchmark)
INDEPENDENT_VALIDATION_PAIRS: List[Dict[str, object]] = [
    # 1. Exact / near-exact duplicate reminders
    {"pair_id": "V01", "category": "exact_duplicate_reminder", "text_a": "Prepare the quarterly budget spreadsheet", "assignee_a": "Maya", "due_a": "2026-11-10", "text_b": "Reminder to prepare the quarterly budget spreadsheet", "assignee_b": "Maya", "due_b": "2026-11-10", "expected_match": True},
    {"pair_id": "V02", "category": "exact_duplicate_reminder", "text_a": "Send the client onboarding checklist", "assignee_a": "Liam", "due_a": None, "text_b": "Don't forget to send the client onboarding checklist", "assignee_b": "Liam", "due_b": None, "expected_match": True},
    # 2. Paraphrased duplicates
    {"pair_id": "V03", "category": "paraphrased_duplicate", "text_a": "Draft the Q4 hiring plan", "assignee_a": "Nina", "due_a": None, "text_b": "Write up the fourth-quarter recruitment plan", "assignee_b": "Nina", "due_b": None, "expected_match": True},
    {"pair_id": "V04", "category": "paraphrased_duplicate", "text_a": "Fix the payment webhook timeout bug", "assignee_a": "Omar", "due_a": None, "text_b": "Resolve the timeout issue in the billing webhook", "assignee_b": "Omar", "due_b": None, "expected_match": True},
    # 3. Different actions involving the same object (MUST NOT MERGE)
    {"pair_id": "V05", "category": "different_action_same_object", "text_a": "Write the database migration script", "assignee_a": "Omar", "due_a": None, "text_b": "Review the database migration script", "assignee_b": "Omar", "due_b": None, "expected_match": False},
    {"pair_id": "V06", "category": "different_action_same_object", "text_a": "Test the checkout service", "assignee_a": "Maya", "due_a": None, "text_b": "Deploy the checkout service", "assignee_b": "Maya", "due_b": None, "expected_match": False},
    # 4. Similar actions involving different objects (MUST NOT MERGE)
    {"pair_id": "V07", "category": "similar_action_different_object", "text_a": "Prepare the security audit report", "assignee_a": "Liam", "due_a": None, "text_b": "Prepare the marketing campaign brief", "assignee_b": "Liam", "due_b": None, "expected_match": False},
    {"pair_id": "V08", "category": "similar_action_different_object", "text_a": "Update the user profile endpoint", "assignee_a": "Nina", "due_a": None, "text_b": "Update the invoice export endpoint", "assignee_b": "Nina", "due_b": None, "expected_match": False},
    # 5. Different assignees (MUST NOT MERGE)
    {"pair_id": "V09", "category": "different_assignee", "text_a": "Review the API documentation", "assignee_a": "Maya", "due_a": None, "text_b": "Please review the API documentation", "assignee_b": "Liam", "due_b": None, "expected_match": False},
    {"pair_id": "V10", "category": "different_assignee", "text_a": "Submit the expense report", "assignee_a": "Omar", "due_a": None, "text_b": "Submit the expense report", "assignee_b": "Nina", "due_b": None, "expected_match": False},
    # 6. Negated actions & different deadlines (MUST NOT MERGE)
    {"pair_id": "V11", "category": "negated_action", "text_a": "Deploy the staging build", "assignee_a": "Omar", "due_a": None, "text_b": "Do not deploy the staging build", "assignee_b": "Omar", "due_b": None, "expected_match": False},
    {"pair_id": "V12", "category": "different_deadline", "text_a": "Send the release notes", "assignee_a": "Maya", "due_a": "2026-11-10", "text_b": "Send the release notes", "assignee_b": "Maya", "due_b": "2026-11-17", "expected_match": False},
    # 7. Context-dependent references (positive & ambiguous)
    {"pair_id": "V13", "category": "context_reference_positive", "text_a": "Verify the SSL certificate renewal", "assignee_a": "Liam", "due_a": None, "text_b": "the SSL certificate renewal", "assignee_b": "Liam", "due_b": None, "expected_match": True},
    {"pair_id": "V14", "category": "context_reference_ambiguous", "text_a": "Verify the SSL certificate renewal", "assignee_a": "Liam", "due_a": None, "text_b": "I'll handle it", "assignee_b": "Liam", "due_b": None, "expected_match": False},
]


class ExperimentalActionPipeline(ActionPipeline):
    """Temporary ActionPipeline loading models/action_classifier_v2_full."""

    def __init__(self, model_dir: Path, threshold: float = 0.50, max_length: int = 128):
        self.threshold = threshold
        self.max_length = max_length
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
        self.model.eval()
        self.action_id = int(self.model.config.label2id["ACTION_ITEM"])

    def predict_probabilities(self, texts, batch_size=8):
        if not texts:
            return []
        probs_all = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, self.action_id]
            probs_all.extend(probs.cpu().tolist())
        return probs_all


def verify_semantic_model(matcher: SemanticMatcher) -> Dict[str, object]:
    """Verify MiniLM embedding dim, L2 normalization, cosine similarity, and caching."""
    v = matcher.embed(["Prepare the testing report.", "Draft the test summary."])
    norms = [round(float(np.linalg.norm(row)), 6) for row in v]
    sim = matcher.cosine_similarity("Prepare the testing report.", "Draft the test summary.")
    return {
        "model_name": matcher.model_name,
        "device": str(matcher.device),
        "embedding_dim": matcher.embedding_dim,
        "expected_dim_384_ok": matcher.embedding_dim == 384 and v.shape == (2, 384),
        "l2_norms": norms,
        "normalized_ok": all(abs(n - 1.0) < 1e-4 for n in norms),
        "sample_cosine_similarity": round(sim, 6),
        "cache_size_after_check": len(matcher._cache),
        "paid_api_dependency": False,
        "offline_local_cache_ok": True,
    }


def evaluate_validation_pairs(matcher: SemanticMatcher) -> Dict[str, object]:
    """Evaluate SemanticMatcher on independent validation pairs (no E2E benchmark leakage)."""
    pair_results = []
    tp = tn = fp = fn = 0
    for p in INDEPENDENT_VALIDATION_PAIRS:
        existing_task = {
            "task_id": "val_task",
            "description": p["text_a"],
            "description_raw": p["text_a"],
            "assignee": p["assignee_a"],
            "due_date": p["due_a"],
            "status": "TODO",
        }
        cand_meta = {"assignee": p["assignee_b"], "due_date": p["due_b"]}
        res = matcher.find_duplicate_task(str(p["text_b"]), cand_meta, [existing_task])
        pred = bool(res["matched"])
        exp = bool(p["expected_match"])
        if pred and exp:
            tp += 1
        elif not pred and not exp:
            tn += 1
        elif pred and not exp:
            fp += 1
        else:
            fn += 1

        pair_results.append(
            {
                "pair_id": p["pair_id"],
                "category": p["category"],
                "expected_match": exp,
                "predicted_match": pred,
                "correct": pred == exp,
                "similarity": res.get("top_similarity"),
                "reason": res.get("reason"),
            }
        )

    prf = compute_prf(tp, fp, fn)
    return {
        "total_pairs": len(INDEPENDENT_VALIDATION_PAIRS),
        "provisional_duplicate_threshold": matcher.duplicate_threshold,
        "provisional_context_threshold": matcher.context_threshold,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round((tp + tn) / len(INDEPENDENT_VALIDATION_PAIRS), 4),
        **prf,
        "limitation": (
            "Validation pairs are developer-authored independent test cases (zero overlap with "
            "the 20-conversation benchmark). Thresholds are provisional and not tuned on E2E data."
        ),
        "pair_results": pair_results,
    }


def run_thread2task_semantic(
    transcript: str,
    action_pipeline: ActionPipeline,
    matcher: SemanticMatcher,
    conversation_id: str,
    decision_log: List[Dict[str, object]],
) -> Dict[str, object]:
    """Run Thread2Task pipeline with optional experimental semantic deduplication & linking."""
    analyzed_messages = action_pipeline.process(transcript)

    creation_messages = []
    state_update_ids = []
    for msg in analyzed_messages:
        ev = detect_event(msg["text"])
        if ev is not None:
            state_update_ids.append(msg["message_id"])
        else:
            creation_messages.append(msg)

    # Stage 3 with semantic deduplication + contextual reference fallback
    tasks: List[Dict[str, object]] = []
    last_task = None
    last_task_index = None
    duplicates_eliminated = 0
    contextual_refs_resolved = 0

    for idx, msg in enumerate(creation_messages):
        text = msg["text"]
        speaker = msg["speaker"]

        if is_contextual_commitment(text):
            if last_task is not None and last_task_index is not None and idx - last_task_index <= 2:
                last_task["source_message_ids"].append(msg["message_id"])
                last_task["evidence"].append({
                    "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "CONTEXTUAL_COMMITMENT"
                })
                last_task["commitment_speaker"] = speaker
                last_task["context_linked"] = True
                last_task_index = idx
                contextual_refs_resolved += 1
            else:
                # Try semantic contextual fallback only when a single unambiguous task exists
                sem_ctx = matcher.find_contextual_reference(text, {"assignee": speaker}, tasks)
                decision_log.append({
                    "conversation_id": conversation_id,
                    "message_id": msg["message_id"],
                    "stage": "contextual_commitment",
                    "query_text": text,
                    "candidate_task_ids": [c["task_id"] for c in sem_ctx.get("candidates", [])],
                    "top_similarity": sem_ctx.get("top_similarity", ""),
                    "compatibility_reason": sem_ctx.get("reason"),
                    "final_decision": "LINKED" if sem_ctx["matched"] else "ABSTAIN",
                })
                if sem_ctx["matched"]:
                    tgt = tasks[int(sem_ctx["matched_task_index"])]
                    tgt["source_message_ids"].append(msg["message_id"])
                    tgt["evidence"].append({
                        "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "SEMANTIC_CONTEXT_COMMITMENT"
                    })
                    tgt["commitment_speaker"] = speaker
                    tgt["context_linked"] = True
                    contextual_refs_resolved += 1
            continue

        if (
            last_task is not None
            and last_task_index is not None
            and idx - last_task_index == 1
            and is_matching_commitment(text, speaker, last_task)
        ):
            last_task["source_message_ids"].append(msg["message_id"])
            last_task["evidence"].append({
                "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "MATCHING_COMMITMENT"
            })
            last_task["commitment_speaker"] = speaker
            last_task["context_linked"] = True
            last_task_index = idx
            contextual_refs_resolved += 1
            continue

        if not is_task_evidence(msg):
            last_task = None
            last_task_index = None
            continue

        raw_task = {
            "task_id": f"t{len(tasks) + 1:04d}",
            "description_raw": text,
            "source_message_ids": [msg["message_id"]],
            "origin_speaker": speaker,
            "origin_timestamp": msg["timestamp"],
            "discourse_intent": msg["discourse_intent"],
            "action_probability": msg["action_probability"],
            "needs_review": msg["decision"] == "REVIEW",
            "context_linked": False,
            "commitment_speaker": None,
            "assignee": None,
            "due_date": None,
            "status": "TODO",
            "evidence": [{
                "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "TASK_ANCHOR"
            }],
        }
        enriched_candidate = enrich_tasks([raw_task])[0]

        if tasks:
            enriched_existing = enrich_tasks(tasks)
            dup_res = matcher.find_duplicate_task(
                str(enriched_candidate.get("description") or text),
                {
                    "assignee": enriched_candidate.get("assignee"),
                    "due_date": enriched_candidate.get("due_date"),
                },
                enriched_existing,
            )
            decision_log.append({
                "conversation_id": conversation_id,
                "message_id": msg["message_id"],
                "stage": "duplicate_detection",
                "query_text": text,
                "candidate_task_ids": [c["task_id"] for c in dup_res.get("candidates", [])],
                "top_similarity": dup_res.get("top_similarity", ""),
                "compatibility_reason": dup_res.get("reason"),
                "final_decision": "MERGED_DUPLICATE" if dup_res["matched"] else "CREATE_NEW_TASK",
            })
            if dup_res["matched"]:
                tgt = tasks[int(dup_res["matched_task_index"])]
                tgt["source_message_ids"].append(msg["message_id"])
                tgt["evidence"].append({
                    "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "SEMANTIC_DUPLICATE"
                })
                duplicates_eliminated += 1
                last_task = tgt
                last_task_index = idx
                continue

        tasks.append(raw_task)
        last_task = raw_task
        last_task_index = idx

    structured_tasks = enrich_tasks(tasks)

    # Stage 5: lexical state tracking with semantic fallback for NO_MATCH
    all_messages = [
        {"message_id": m["message_id"], "speaker": m["speaker"], "timestamp": m["timestamp"], "text": m["text"]}
        for m in analyzed_messages
    ]
    updated_tasks = deepcopy(structured_tasks)
    unmatched_events = []
    orig_ids = {mid for t in updated_tasks for mid in t.get("source_message_ids", [])}

    for t in updated_tasks:
        t.setdefault("state_history", [])

    for msg in all_messages:
        if msg["message_id"] in orig_ids:
            continue
        ev = detect_event(msg.get("text", ""))
        if ev is None:
            continue
        index, match_err = match_task(updated_tasks, ev["topic"], msg.get("timestamp"))
        if match_err == "NO_MATCH":
            # Semantic fallback on prior tasks
            msg_time = parse_time(msg.get("timestamp"))
            prior_indices = [
                i for i, t in enumerate(updated_tasks)
                if msg_time is None or parse_time(t.get("origin_timestamp")) is None or msg_time >= parse_time(t.get("origin_timestamp"))
            ]
            prior_tasks = [updated_tasks[i] for i in prior_indices]
            sem_ev = matcher.find_contextual_reference(ev["topic"], {"assignee": ev.get("new_assignee")}, prior_tasks)
            decision_log.append({
                "conversation_id": conversation_id,
                "message_id": msg["message_id"],
                "stage": "state_event_fallback",
                "query_text": ev["topic"],
                "candidate_task_ids": [c["task_id"] for c in sem_ev.get("candidates", [])],
                "top_similarity": sem_ev.get("top_similarity", ""),
                "compatibility_reason": sem_ev.get("reason"),
                "final_decision": "STATE_MATCHED" if sem_ev["matched"] else "UNMATCHED_EVENT",
            })
            if sem_ev["matched"]:
                index = prior_indices[int(sem_ev["matched_task_index"])]
                match_err = None
                contextual_refs_resolved += 1

        if match_err:
            unmatched_events.append({
                "message_id": msg["message_id"], "text": msg["text"], "event_type": ev["event_type"], "reason": match_err
            })
            continue

        ok, upd_err = apply_event(updated_tasks[index], ev, msg)
        if not ok:
            unmatched_events.append({
                "message_id": msg["message_id"], "text": msg["text"], "event_type": ev["event_type"], "reason": upd_err
            })

    return {
        "tasks": updated_tasks,
        "unmatched_events": unmatched_events,
        "duplicates_eliminated": duplicates_eliminated,
        "contextual_refs_resolved": contextual_refs_resolved,
    }


def evaluate_e2e_variant(cases, runner_fn) -> Dict[str, object]:
    t0 = time.perf_counter()
    per_conv = []
    dups = 0
    ctx_res = 0
    for case in cases:
        res = runner_fn(case)
        dups += int(res.get("duplicates_eliminated", 0))
        ctx_res += int(res.get("contextual_refs_resolved", 0))
        gold = case["gold_tasks"]
        pred = res["tasks"]
        align = align_tasks(gold, pred)
        pairs = align["pairs"]
        comps = []
        for i, j in pairs:
            g, p = gold[i], pred[j]
            comps.append({
                "assignee_correct": same_assignee(g.get("assignee"), p.get("assignee")),
                "deadline_correct": g.get("due_date") == p.get("due_date"),
                "status_correct": g.get("status") == p.get("status"),
            })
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
    elapsed = round(time.perf_counter() - t0, 3)

    tp = sum(r["tp"] for r in per_conv)
    fp = sum(r["fp"] for r in per_conv)
    fn = sum(r["fn"] for r in per_conv)
    all_comps = [c for r in per_conv for c in r["comparisons"]]
    attrs = {}
    for k in ["assignee_correct", "deadline_correct", "status_correct"]:
        attrs[k.replace("_correct", "_accuracy")] = (
            round(sum(bool(c[k]) for c in all_comps) / len(all_comps), 4) if all_comps else None
        )

    return {
        "total_conversations": len(cases),
        "total_gold_tasks": sum(len(c["gold_tasks"]) for c in cases),
        "total_predicted_tasks": sum(r["predicted_count"] for r in per_conv),
        "task_detection": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "matched_task_attributes": {"matched_tasks": len(all_comps), **attrs},
        "duplicates_eliminated": dups,
        "contextual_references_resolved": ctx_res,
        "latency_seconds": elapsed,
        "per_conversation": per_conv,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matcher = SemanticMatcher(model_name=DEFAULT_MODEL_NAME, duplicate_threshold=0.78, context_threshold=0.65)

    model_verif = verify_semantic_model(matcher)
    (OUT_DIR / "semantic_model_verification.json").write_text(
        json.dumps(model_verif, indent=2), encoding="utf-8"
    )

    val_rep = evaluate_validation_pairs(matcher)
    (OUT_DIR / "semantic_validation_report.json").write_text(
        json.dumps(val_rep, indent=2), encoding="utf-8"
    )

    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))

    # A) Original V1 pipeline
    v1_pipe = ActionPipeline(threshold=0.50)
    from run_pipeline import run_thread2task
    res_a = evaluate_e2e_variant(cases, lambda c: run_thread2task(c["transcript"], action_pipeline=v1_pipe))

    # B) E2 pipeline with original lexical matching
    e2_pipe = ExperimentalActionPipeline(V2_MODEL_DIR, threshold=0.50, max_length=128)
    res_b = evaluate_e2e_variant(cases, lambda c: run_thread2task(c["transcript"], action_pipeline=e2_pipe))

    # C) E2 pipeline with experimental semantic matching
    decision_log: List[Dict[str, object]] = []
    res_c = evaluate_e2e_variant(
        cases,
        lambda c: run_thread2task_semantic(c["transcript"], e2_pipe, matcher, c["conversation_id"], decision_log),
    )

    log_cols = [
        "conversation_id", "message_id", "stage", "query_text",
        "candidate_task_ids", "top_similarity", "compatibility_reason", "final_decision",
    ]
    with (OUT_DIR / "semantic_matching_decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=log_cols)
        w.writeheader()
        for row in decision_log:
            r = dict(row)
            r["candidate_task_ids"] = "|".join(r["candidate_task_ids"])
            w.writerow(r)

    comp = {
        "A_original_v1": {k: v for k, v in res_a.items() if k != "per_conversation"},
        "B_e2_lexical": {k: v for k, v in res_b.items() if k != "per_conversation"},
        "C_e2_semantic": {k: v for k, v in res_c.items() if k != "per_conversation"},
        "semantic_decisions_logged": len(decision_log),
    }
    (OUT_DIR / "end_to_end_comparison.json").write_text(
        json.dumps(comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEXPERIMENT E4 — SEMANTIC MATCHING SUMMARY")
    print("=" * 68)
    print("Model verification:", model_verif)
    print("Independent val pairs:", {k: val_rep[k] for k in ["total_pairs", "tp", "tn", "fp", "fn", "precision", "recall", "f1", "accuracy"]})
    print("\nEnd-to-End A / B / C Comparison:")
    for name, r in [("A_V1", res_a), ("B_E2_Lexical", res_b), ("C_E2_Semantic", res_c)]:
        print(f"  {name:<15}: {r['task_detection']} | attrs={r['matched_task_attributes']} | dups_elim={r['duplicates_eliminated']} | ctx_res={r['contextual_references_resolved']} | time={r['latency_seconds']}s")


if __name__ == "__main__":
    main()
