"""Experiment E5: Generalized discourse and contextual decision refinement.

Provides an experimental pipeline runner that refines discourse intent
classification, contextual task linking, state-update routing, and optional
semantic matching without modifying production modules.
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

from action_pipeline import is_meeting_management
from context_engine import is_contextual_commitment, is_matching_commitment
from semantic_matcher import SemanticMatcher, extract_object_tokens
from task_extractor import enrich_tasks
from task_state_engine import apply_event, detect_event, match_task, parse_time

# Generalizable linguistic patterns (no benchmark-specific strings or names)
RE_QUOTED_REPORT = re.compile(
    r"(?:wrote|said|asked|mentioned|reported|noted|replied|commented|feedback)\s*[,:]?\s*[\"“].+?[\"”]",
    re.IGNORECASE,
)
RE_REMINDER = re.compile(
    r"\b(?:reminder\s+to|don['’]t\s+forget\s+to|do\s+not\s+forget\s+to|remember\s+to)\b",
    re.IGNORECASE,
)
RE_NEGATIVE_CONSTRAINT = re.compile(
    r"^\s*(?:please\s+)?(?:don['’]t|do\s+not|never|avoid|stop|we\s+shouldn['’]t|let['’]s\s+not)\b",
    re.IGNORECASE,
)
RE_EXPLICIT_REQUEST = re.compile(
    r"\b(?:please\s+\w+|could\s+you\s+\w+|can\s+you\s+\w+|would\s+you\s+\w+)\b",
    re.IGNORECASE,
)
RE_NAMED_ASSIGNMENT = re.compile(
    r"(?:\b(?:has|have|had|was|were|is|are)\s+been\s+assigned\s+to\b"
    r"|\b(?:was|were|is|are)\s+assigned\s+to\b"
    r"|^[A-Z][a-z]+\s*,\s*(?:please\s+)?[a-z]+\b"
    r"|^[A-Z][a-z]+\s+(?:will|shall)\s+[a-z]+\b)",
)
RE_SUGGESTION = re.compile(
    r"\b(?:should\s+consider|should\s+discuss|can\s+discuss|maybe|perhaps|"
    r"someday|eventually|would\s+be\s+(?:nice|good|useful|helpful)|"
    r"what\s+if\s+we|how\s+about|let['’]s\s+think\s+about|"
    r"(?:we|they|someone|somebody)\s+(?:could|might)\s+\w+|"
    r"someone\s+should\s+\w+|somebody\s+should\s+\w+)\b",
    re.IGNORECASE,
)
RE_HYPOTHETICAL_DISCUSS = re.compile(
    r"\b(?:discuss\s+(?:it|that|this)\s+(?:later|after|next)|think\s+about\s+(?:it|that|this))\b",
    re.IGNORECASE,
)
RE_CONDITIONAL_ASSIGNMENT = re.compile(
    r"^\s*(?:if|once|when)\s+[^,]+,\s*(?:[A-Z][a-z]+\s+(?:will|should)|please\s+\w+|[a-z]+\s+the\s+\w+)",
    re.IGNORECASE,
)
RE_COMMITMENT = re.compile(
    r"\b(?:i\s+will|i['’]ll|i\s+promise\s+to|i['’]m\s+going\s+to|i\s+am\s+going\s+to|i\s+can\s+(?:set|handle|review|send|finish|do|start|take))\b",
    re.IGNORECASE,
)
RE_DEADLINE_MOD = re.compile(
    r"\b(?:move|push|extend|change|reschedule)\b.+\b(?:deadline|due\s+date)\b"
    r"|\b(?:finish|complete|do)\s+(?:it|that|this)\s+(?:next\s+\w+|tomorrow|later)\s+instead\b",
    re.IGNORECASE,
)
RE_PROGRESS_CONTINUATION = re.compile(
    r"^\s*(?:please\s+)?(?:keep\s+working\s+on\s+(?:it|that|this)|"
    r"i['’]ll\s+start\s+(?:tomorrow|today|later|soon)|"
    r"i\s+will\s+start\s+(?:tomorrow|today|later|soon))\s*[.!]?\s*$",
    re.IGNORECASE,
)
RE_OPINION_AGREEMENT = re.compile(
    r"^\s*(?:i\s+agree|agreed|that['’]s\s+true|good\s+point|makes\s+sense|fair\s+enough)\s*[.!]?\s*$",
    re.IGNORECASE,
)
RE_CONTEXT_FOLLOWUP = re.compile(
    r"^\s*(?:i['’]ll|i\s+will|i\s+can)\s+(?:do\s+both|set\s+that\s+up|send\s+(?:it|them)\s+.*|"
    r"review\s+(?:it|them)\s+.*|handle\s+(?:it|that)|take\s+care\s+of\s+(?:it|that))\s*[.!]?\s*$",
    re.IGNORECASE,
)


def classify_refined_discourse(text: str, prob: float, threshold: float = 0.50) -> Dict[str, str]:
    """Classify utterance into refined discourse intent and routing decision."""
    t = (text or "").strip()
    if not t or is_meeting_management(t):
        return {"intent": "NON_ACTION", "decision": "IGNORE", "reason": "MEETING_MGMT_OR_EMPTY"}

    # 1. Quoted/reported speech
    if RE_QUOTED_REPORT.search(t):
        return {"intent": "QUOTED_REPORT", "decision": "IGNORE", "reason": "REPORTED_SPEECH"}

    # 2. Explicit state events (existing engine) + deadline mods / informal continuations
    if detect_event(t) is not None or RE_DEADLINE_MOD.search(t) or RE_PROGRESS_CONTINUATION.search(t):
        return {"intent": "UPDATE", "decision": "UPDATE_EXISTING_TASK", "reason": "STATE_OR_DEADLINE_UPDATE"}

    # 3. Reminders (checked BEFORE negative constraint so "don't forget to" is not treated as negation)
    if RE_REMINDER.search(t):
        return {"intent": "REMINDER", "decision": "CREATE_NEW_TASK", "reason": "TASK_REMINDER"}

    # 4. Negative constraints ("don't deploy...")
    if RE_NEGATIVE_CONSTRAINT.search(t):
        return {"intent": "NEGATIVE_CONSTRAINT", "decision": "IGNORE", "reason": "NEGATED_INSTRUCTION"}

    # 5. Opinion agreement
    if RE_OPINION_AGREEMENT.search(t):
        return {"intent": "NON_ACTION", "decision": "IGNORE", "reason": "OPINION_AGREEMENT"}

    # 6. Clarification questions (short questions without request construction)
    if t.endswith("?") and not RE_EXPLICIT_REQUEST.search(t):
        return {"intent": "CLARIFICATION_QUESTION", "decision": "IGNORE", "reason": "NON_REQUEST_QUESTION"}

    # 7. Contextual follow-ups / existing-task acceptance
    if is_contextual_commitment(t) or RE_CONTEXT_FOLLOWUP.search(t):
        return {"intent": "ACCEPTANCE", "decision": "LINK_EXISTING_TASK", "reason": "CONTEXTUAL_FOLLOWUP"}

    # 8. Unconfirmed suggestions & hypothetical plans (checked after explicit requests)
    if RE_HYPOTHETICAL_DISCUSS.search(t) or (RE_SUGGESTION.search(t) and not RE_EXPLICIT_REQUEST.search(t)):
        return {"intent": "SUGGESTION", "decision": "REVIEW", "reason": "UNCONFIRMED_SUGGESTION"}

    # 9. Firm conditional assignments
    if RE_CONDITIONAL_ASSIGNMENT.search(t):
        return {"intent": "CONDITIONAL_ASSIGNMENT", "decision": "CREATE_NEW_TASK", "reason": "CONDITIONAL_ACTION"}

    # 10. Explicit requests, named assignments, personal commitments
    if RE_NAMED_ASSIGNMENT.search(t):
        dec = "CREATE_NEW_TASK" if prob >= threshold else "REVIEW"
        return {"intent": "ASSIGNMENT", "decision": dec, "reason": "NAMED_ASSIGNMENT"}

    if RE_EXPLICIT_REQUEST.search(t):
        dec = "CREATE_NEW_TASK" if prob >= threshold else "REVIEW"
        return {"intent": "REQUEST", "decision": dec, "reason": "EXPLICIT_REQUEST"}

    if RE_COMMITMENT.search(t):
        dec = "CREATE_NEW_TASK" if prob >= threshold else "REVIEW"
        return {"intent": "COMMITMENT", "decision": dec, "reason": "PERSONAL_COMMITMENT"}

    # 11. Fallback to binary classifier probability
    if prob >= threshold:
        return {"intent": "ACTION_FALLBACK", "decision": "CREATE_NEW_TASK", "reason": "CLASSIFIER_ABOVE_THRESHOLD"}

    return {"intent": "NON_ACTION", "decision": "IGNORE", "reason": "CLASSIFIER_BELOW_THRESHOLD"}


def run_refined_pipeline(
    transcript: str,
    action_pipeline,
    matcher: Optional[SemanticMatcher] = None,
    conversation_id: str = "",
    decision_log: Optional[List[Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Run E5 refined discourse + contextual pipeline (optional semantic matcher)."""
    base_analyzed = action_pipeline.process(transcript)
    threshold = float(getattr(action_pipeline, "threshold", 0.50))

    analyzed_messages: List[Dict[str, object]] = []
    for msg in base_analyzed:
        ref = classify_refined_discourse(msg["text"], float(msg["action_probability"]), threshold)
        enriched = dict(msg)
        enriched["refined_intent"] = ref["intent"]
        enriched["refined_decision"] = ref["decision"]
        enriched["refined_reason"] = ref["reason"]
        analyzed_messages.append(enriched)
        if decision_log is not None:
            decision_log.append({
                "conversation_id": conversation_id,
                "message_id": msg["message_id"],
                "speaker": msg["speaker"],
                "text": msg["text"],
                "action_probability": msg["action_probability"],
                "baseline_intent": msg["discourse_intent"],
                "refined_intent": ref["intent"],
                "refined_decision": ref["decision"],
                "refined_reason": ref["reason"],
            })

    # Stage 3: Contextual consolidation & task creation
    tasks: List[Dict[str, object]] = []
    last_task = None
    last_task_index = None
    duplicates_removed = 0
    contextual_refs_resolved = 0
    incorrect_merges = 0
    review_candidates: List[Dict[str, object]] = []
    counted_message_ids: set[str] = set()

    for idx, msg in enumerate(analyzed_messages):
        dec = msg["refined_decision"]
        intent = msg["refined_intent"]
        text = msg["text"]
        speaker = msg["speaker"]

        if dec == "IGNORE":
            last_task = None
            last_task_index = None
            continue

        if dec == "REVIEW":
            # Retain review candidates separately; ASSIGNMENT with REVIEW still anchors a review task
            if intent == "ASSIGNMENT":
                pass  # falls through to task creation with needs_review=True
            else:
                review_candidates.append({
                    "message_id": msg["message_id"],
                    "speaker": speaker,
                    "text": text,
                    "intent": intent,
                    "reason": msg["refined_reason"],
                })
                last_task = None
                last_task_index = None
                continue

        if dec == "UPDATE_EXISTING_TASK":
            # Handled in Stage 5 state tracking
            continue

        if dec == "LINK_EXISTING_TASK":
            if last_task is not None and last_task_index is not None and idx - last_task_index <= 2:
                last_task["source_message_ids"].append(msg["message_id"])
                last_task["evidence"].append({
                    "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "CONTEXTUAL_LINK"
                })
                last_task["commitment_speaker"] = speaker
                last_task["context_linked"] = True
                last_task_index = idx
                if msg["message_id"] not in counted_message_ids:
                    contextual_refs_resolved += 1
                    counted_message_ids.add(msg["message_id"])
            elif matcher is not None and tasks:
                sem_ctx = matcher.find_contextual_reference(text, {"assignee": speaker}, enrich_tasks(tasks))
                if sem_ctx["matched"]:
                    tgt = tasks[int(sem_ctx["matched_task_index"])]
                    tgt["source_message_ids"].append(msg["message_id"])
                    tgt["evidence"].append({
                        "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "SEMANTIC_CONTEXT_LINK"
                    })
                    tgt["commitment_speaker"] = speaker
                    tgt["context_linked"] = True
                    if msg["message_id"] not in counted_message_ids:
                        contextual_refs_resolved += 1
                        counted_message_ids.add(msg["message_id"])
            continue

        # Check matching commitment when speaker confirms adjacent assignment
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
            if msg["message_id"] not in counted_message_ids:
                contextual_refs_resolved += 1
                counted_message_ids.add(msg["message_id"])
            continue

        # Candidate new task
        raw_task = {
            "task_id": f"t{len(tasks) + 1:04d}",
            "description_raw": text,
            "source_message_ids": [msg["message_id"]],
            "origin_speaker": speaker,
            "origin_timestamp": msg["timestamp"],
            "discourse_intent": intent,
            "action_probability": msg["action_probability"],
            "needs_review": dec == "REVIEW",
            "context_linked": False,
            "commitment_speaker": None,
            "assignee": None,
            "due_date": None,
            "status": "TODO",
            "evidence": [{
                "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "TASK_ANCHOR"
            }],
        }
        enriched_cand = enrich_tasks([raw_task])[0]

        if matcher is not None and tasks:
            enriched_existing = enrich_tasks(tasks)
            dup_res = matcher.find_duplicate_task(
                str(enriched_cand.get("description") or text),
                {"assignee": enriched_cand.get("assignee"), "due_date": enriched_cand.get("due_date")},
                enriched_existing,
            )
            if dup_res["matched"]:
                tgt = tasks[int(dup_res["matched_task_index"])]
                tgt["source_message_ids"].append(msg["message_id"])
                tgt["evidence"].append({
                    "message_id": msg["message_id"], "speaker": speaker, "text": text, "relation": "SEMANTIC_DUPLICATE"
                })
                if msg["message_id"] not in counted_message_ids:
                    duplicates_removed += 1
                    counted_message_ids.add(msg["message_id"])
                last_task = tgt
                last_task_index = idx
                continue

        tasks.append(raw_task)
        last_task = raw_task
        last_task_index = idx

    structured_tasks = enrich_tasks(tasks)

    # Stage 5: State tracking (with semantic fallback when matcher is provided)
    updated_tasks = deepcopy(structured_tasks)
    unmatched_events = []
    orig_ids = {mid for t in updated_tasks for mid in t.get("source_message_ids", [])}
    for t in updated_tasks:
        t.setdefault("state_history", [])

    for msg in analyzed_messages:
        if msg["message_id"] in orig_ids:
            continue
        ev = detect_event(msg["text"])
        if ev is None:
            continue
        index, match_err = match_task(updated_tasks, ev["topic"], msg.get("timestamp"))
        if match_err == "NO_MATCH" and matcher is not None:
            msg_time = parse_time(msg.get("timestamp"))
            prior_indices = [
                i for i, t in enumerate(updated_tasks)
                if msg_time is None or parse_time(t.get("origin_timestamp")) is None or msg_time >= parse_time(t.get("origin_timestamp"))
            ]
            sem_ev = matcher.find_contextual_reference(
                ev["topic"], {"assignee": ev.get("new_assignee")}, [updated_tasks[i] for i in prior_indices]
            )
            if sem_ev["matched"]:
                index = prior_indices[int(sem_ev["matched_task_index"])]
                match_err = None
                if msg["message_id"] not in counted_message_ids:
                    contextual_refs_resolved += 1
                    counted_message_ids.add(msg["message_id"])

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
        "review_candidates": review_candidates,
        "unmatched_events": unmatched_events,
        "duplicates_removed": duplicates_removed,
        "contextual_references_resolved": contextual_refs_resolved,
        "incorrect_merges": incorrect_merges,
    }
