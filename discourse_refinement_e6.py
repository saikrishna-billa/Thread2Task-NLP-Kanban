"""Experiment E6.1: Final correctness fixes and evaluation integrity.

Preserves E5 (discourse_refinement_v2.py) untouched while fixing:
  1. Chronological single-pass execution of task creation and state updates.
  2. Structured state updates (deadline mods, postponement, progress, completion,
     cancellation, reassignment) without treating future start intentions as IN_PROGRESS.
  3. Safe compound-task splitting with shared assignee/deadline preservation.
  4. Distinct-action vs. acceptance pronoun resolution with ambiguity retention.
  5. Honest evaluation integrity (no hardcoded incorrect_merges=0; separate
     confirmed, needs_review, held review, unresolved ref/update reporting).
"""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Dict, List, Optional, Set, Tuple

from action_pipeline import is_meeting_management
from context_engine import is_contextual_commitment, is_matching_commitment
from discourse_refinement_v2 import (
    RE_COMMITMENT,
    RE_CONDITIONAL_ASSIGNMENT,
    RE_CONTEXT_FOLLOWUP,
    RE_EXPLICIT_REQUEST,
    RE_HYPOTHETICAL_DISCUSS,
    RE_NAMED_ASSIGNMENT,
    RE_NEGATIVE_CONSTRAINT,
    RE_OPINION_AGREEMENT,
    RE_QUOTED_REPORT,
    RE_REMINDER,
    RE_SUGGESTION,
)
from semantic_matcher import (
    ACTION_VERB_GROUPS,
    PRONOUN_ONLY_RE,
    SemanticMatcher,
    extract_action_groups,
    extract_object_tokens,
)
from task_extractor import enrich_tasks, extract_deadline
from task_state_engine import detect_event, match_task, parse_time

# Structured update patterns beyond base detect_event()
RE_DEADLINE_MOD_TOPIC = re.compile(
    r"^(?:(?:okay|ok|alright|sure|well)\s*,?\s+)?(?:please\s+)?"
    r"(?:move|push|extend|change|reschedule)\s+(?:the\s+)?(?P<topic>.+?)\s+"
    r"(?:deadline|due\s+date)\s+(?:to|until)\s+(?P<new_date>.+?)[.!]?$",
    re.IGNORECASE,
)
RE_POSTPONE_IT = re.compile(
    r"^(?:i\s+can|i['’]ll|we\s+can|let['’]s)\s+(?:finish|do|complete|handle)\s+(?P<topic>.+?)\s+"
    r"(?P<new_date>next\s+\w+|tomorrow|later)\s+instead[.!]?$",
    re.IGNORECASE,
)
RE_PROGRESS_CONT = re.compile(
    r"^(?:please\s+)?(?:keep|still)\s+working\s+on\s+(?P<topic>.+?)[.!]?$",
    re.IGNORECASE,
)
RE_FUTURE_START = re.compile(
    r"^(?:i['’]ll|i\s+will|i['’]m\s+going\s+to)\s+start\s+(?:working\s+on\s+(?P<topic>.+?)\s+)?"
    r"(?P<when>tomorrow|next\s+\w+|later|soon)[.!]?$",
    re.IGNORECASE,
)

# Pronouns indicating reference to an object in prior turn
RE_OBJECT_PRONOUN = re.compile(r"\b(?:it|them|that|this)\b", re.IGNORECASE)
RE_DISTINCT_ACTION_FOLLOWUP = re.compile(
    r"^\s*(?:i['’]ll|i\s+will|i\s+can|we\s+can|please)\s+"
    r"(?P<verb>review|send|share|deploy|test|publish|verify|submit|check)\s+"
    r"(?P<obj>it|them|that|this)\b(?P<rest>.*)$",
    re.IGNORECASE,
)

COUPLED_ACTION_PAIRS: Set[Tuple[str, str]] = {
    ("save", "close"),
    ("copy", "paste"),
    ("find", "replace"),
    ("read", "understand"),
    ("check", "verify"),
}

CLAUSE_ACTION_VERBS = set(ACTION_VERB_GROUPS.keys()) | {
    "assign", "deploy", "publish", "email", "schedule", "run", "investigate",
}


def detect_structured_update(text: str, timestamp: Optional[str] = None) -> Optional[Dict[str, object]]:
    """Detect both base state events and extended structured updates."""
    t = (text or "").strip()
    base_ev = detect_event(t)
    if base_ev is not None:
        return base_ev

    m_dl = RE_DEADLINE_MOD_TOPIC.match(t)
    if m_dl:
        dl_info = extract_deadline(f"by {m_dl.group('new_date').strip()}", timestamp)
        norm_due = dl_info.get("due_date") if isinstance(dl_info, dict) else dl_info
        return {
            "event_type": "DEADLINE_MODIFIED",
            "topic": m_dl.group("topic").strip(),
            "new_due_date": norm_due,
            "raw_due_phrase": m_dl.group("new_date").strip(),
        }

    m_post = RE_POSTPONE_IT.match(t)
    if m_post:
        dl_info = extract_deadline(f"by {m_post.group('new_date').strip()}", timestamp)
        norm_due = dl_info.get("due_date") if isinstance(dl_info, dict) else dl_info
        return {
            "event_type": "POSTPONED",
            "topic": m_post.group("topic").strip(),
            "new_due_date": norm_due,
            "raw_due_phrase": m_post.group("new_date").strip(),
        }

    m_prog = RE_PROGRESS_CONT.match(t)
    if m_prog:
        return {
            "event_type": "STARTED",
            "topic": m_prog.group("topic").strip(),
            "new_assignee": None,
        }

    m_fut = RE_FUTURE_START.match(t)
    if m_fut:
        return {
            "event_type": "FUTURE_START_INTENTION",
            "topic": (m_fut.group("topic") or "it").strip(),
            "when": m_fut.group("when").strip(),
        }

    return None


def resolve_clause_pronoun(clause_text: str, prev_clause: str) -> str:
    """Substitute bare object pronoun (it/them) in a split clause from prev_clause."""
    if not re.search(r"\b(?:it|them)\b", clause_text, re.IGNORECASE):
        return clause_text
    # Extract noun phrase after the leading verb in prev_clause (up to trailing deadline/punctuation)
    m = re.match(
        r"^(?:[A-Z][a-z]+\s*,\s*(?:please\s+)?|[A-Z][a-z]+\s+(?:will|shall)\s+|please\s+)?[a-z]+\s+(?P<np>.+?)(?:\s+(?:by|on|before|due)\s+.+?)?[.!?]?$",
        prev_clause.strip(),
        flags=re.IGNORECASE,
    )
    if not m:
        return clause_text
    np_phrase = m.group("np").strip()
    if not np_phrase or len(np_phrase.split()) > 8:
        return clause_text
    return re.sub(r"\b(?:it|them)\b", np_phrase, clause_text, count=1, flags=re.IGNORECASE)


def split_compound_clauses(text: str) -> Tuple[List[str], str]:
    """Conservatively split multi-obligation sentences into separate clauses.

    Preserves shared leading assignee/request prefixes and trailing deadlines.
    Does not split compound noun phrases or coupled verb pairs.
    """
    t = (text or "").strip()
    if not t or RE_QUOTED_REPORT.search(t) or RE_NEGATIVE_CONSTRAINT.search(t) or RE_SUGGESTION.search(t):
        return [t], "NO_SPLIT_NON_ACTION_OR_SIMPLE"

    # Extract optional leading prefix: "<Name>, please ", "<Name>, ", "<Name> will ", "Please "
    prefix = ""
    body = t
    m_pref = re.match(
        r"^(?P<pref>(?:[A-Z][a-z]+\s*,\s*(?:please\s+)?|[A-Z][a-z]+\s+(?:will|shall)\s+|please\s+))(?P<body>.+)$",
        t,
        flags=re.IGNORECASE,
    )
    if m_pref:
        prefix = m_pref.group("pref")
        body = m_pref.group("body")

    # Split on ", and " or " and "
    parts = re.split(r"\s*,?\s+\band\b\s+", body, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return [t], "NO_CONJUNCTION"

    left, right = parts[0].strip(), parts[1].strip().rstrip(".!?")
    left_words = re.findall(r"[a-z0-9']+", left.lower())
    right_words = re.findall(r"[a-z0-9']+", right.lower())
    if not left_words or not right_words:
        return [t], "EMPTY_CLAUSE"

    # Both clauses must start with (or contain an early) action verb
    left_verb = left_words[0]
    right_verb = right_words[0]
    if left_verb not in CLAUSE_ACTION_VERBS or right_verb not in CLAUSE_ACTION_VERBS:
        return [t], "NO_INDEPENDENT_ACTION_VERBS"

    if (left_verb, right_verb) in COUPLED_ACTION_PAIRS:
        return [t], "COUPLED_VERB_PAIR"

    left_objs = extract_object_tokens(left)
    right_objs = extract_object_tokens(right)
    # Require distinct objects OR a pronoun object in right clause referencing left's object
    if not right_objs and RE_OBJECT_PRONOUN.search(right) and left_objs:
        pass
    elif not left_objs or not right_objs:
        return [t], "MISSING_CLAUSE_OBJECT"

    # Preserve shared trailing deadline (e.g. "by Friday") on left if right has it and left doesn't
    m_due = re.search(r"(\s+(?:by|on|before|due)\s+(?:next\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|\d{4}-\d{2}-\d{2}))$", right, re.IGNORECASE)
    shared_due = m_due.group(1) if m_due and not re.search(r"\b(?:by|on|before|due)\b", left, re.IGNORECASE) else ""

    c1 = f"{prefix}{left}{shared_due}.".strip()
    c2_raw = f"{prefix}{right}.".strip()
    c2 = resolve_clause_pronoun(c2_raw, c1)
    return [c1, c2], "SPLIT_COMPOUND_OBLIGATIONS"


def classify_e6_discourse(text: str, prob: float, threshold: float = 0.50, timestamp: Optional[str] = None) -> Dict[str, str]:
    """Classify utterance into refined E6.1 intent and routing decision."""
    t = (text or "").strip()
    if not t or is_meeting_management(t):
        return {"intent": "NON_ACTION", "decision": "IGNORE", "reason": "MEETING_MGMT_OR_EMPTY"}

    if RE_QUOTED_REPORT.search(t):
        return {"intent": "QUOTED_REPORT", "decision": "IGNORE", "reason": "REPORTED_SPEECH"}

    if detect_structured_update(t, timestamp) is not None:
        return {"intent": "UPDATE", "decision": "UPDATE_EXISTING_TASK", "reason": "STRUCTURED_STATE_UPDATE"}

    if RE_REMINDER.search(t):
        return {"intent": "REMINDER", "decision": "CREATE_NEW_TASK", "reason": "TASK_REMINDER"}

    if RE_NEGATIVE_CONSTRAINT.search(t):
        return {"intent": "NEGATIVE_CONSTRAINT", "decision": "IGNORE", "reason": "NEGATED_INSTRUCTION"}

    if RE_OPINION_AGREEMENT.search(t):
        return {"intent": "NON_ACTION", "decision": "IGNORE", "reason": "OPINION_AGREEMENT"}

    if t.endswith("?") and not RE_EXPLICIT_REQUEST.search(t):
        return {"intent": "CLARIFICATION_QUESTION", "decision": "IGNORE", "reason": "NON_REQUEST_QUESTION"}

    # Distinct action on pronoun ("I can review them once they're ready") vs acceptance ("I'll handle it")
    if RE_DISTINCT_ACTION_FOLLOWUP.match(t):
        return {"intent": "DISTINCT_PRONOUN_ACTION", "decision": "CREATE_OR_REVIEW_PRONOUN", "reason": "DISTINCT_ACTION_WITH_PRONOUN"}

    if is_contextual_commitment(t) or RE_CONTEXT_FOLLOWUP.search(t):
        return {"intent": "ACCEPTANCE", "decision": "LINK_EXISTING_TASK", "reason": "CONTEXTUAL_ACCEPTANCE"}

    if RE_HYPOTHETICAL_DISCUSS.search(t) or (RE_SUGGESTION.search(t) and not RE_EXPLICIT_REQUEST.search(t)):
        return {"intent": "SUGGESTION", "decision": "REVIEW", "reason": "UNCONFIRMED_SUGGESTION"}

    if RE_CONDITIONAL_ASSIGNMENT.search(t):
        return {"intent": "CONDITIONAL_ASSIGNMENT", "decision": "CREATE_NEW_TASK", "reason": "CONDITIONAL_ACTION"}

    if RE_NAMED_ASSIGNMENT.search(t):
        dec = "CREATE_NEW_TASK" if prob >= threshold else "REVIEW"
        return {"intent": "ASSIGNMENT", "decision": dec, "reason": "NAMED_ASSIGNMENT"}

    if RE_EXPLICIT_REQUEST.search(t):
        dec = "CREATE_NEW_TASK" if prob >= threshold else "REVIEW"
        return {"intent": "REQUEST", "decision": dec, "reason": "EXPLICIT_REQUEST"}

    if RE_COMMITMENT.search(t):
        dec = "CREATE_NEW_TASK" if prob >= threshold else "REVIEW"
        return {"intent": "COMMITMENT", "decision": dec, "reason": "PERSONAL_COMMITMENT"}

    if prob >= threshold:
        return {"intent": "ACTION_FALLBACK", "decision": "CREATE_NEW_TASK", "reason": "CLASSIFIER_ABOVE_THRESHOLD"}

    return {"intent": "NON_ACTION", "decision": "IGNORE", "reason": "CLASSIFIER_BELOW_THRESHOLD"}


def apply_structured_update(task: Dict[str, object], event: Dict[str, object], message: Dict[str, object]) -> Tuple[bool, Optional[str]]:
    """Apply state, deadline, postponement, or future-start note to a matched task."""
    ev_type = str(event["event_type"])
    prev_status = str(task.get("status", "TODO"))
    prev_assignee = task.get("assignee")
    prev_due = task.get("due_date")

    if prev_status in {"DONE", "CANCELLED"}:
        return False, "TERMINAL_TASK"

    if ev_type == "STARTED":
        task["status"] = "IN_PROGRESS"
    elif ev_type == "COMPLETED":
        task["status"] = "DONE"
    elif ev_type == "CANCELLED":
        task["status"] = "CANCELLED"
    elif ev_type == "REASSIGNED":
        new_a = event.get("new_assignee")
        if not new_a:
            return False, "MISSING_ASSIGNEE"
        task["assignee"] = new_a
        task["assignee_source"] = "CONVERSATION_UPDATE"
    elif ev_type == "DEADLINE_MODIFIED":
        if event.get("new_due_date"):
            task["due_date"] = event["new_due_date"]
        else:
            return False, "UNPARSEABLE_DEADLINE"
    elif ev_type == "POSTPONED":
        if event.get("new_due_date"):
            task["due_date"] = event["new_due_date"]
        # Postponement does not mark DONE or IN_PROGRESS
    elif ev_type == "FUTURE_START_INTENTION":
        # Do NOT transition TODO -> IN_PROGRESS on a future start intention
        pass
    else:
        return False, "UNKNOWN_EVENT"

    task.setdefault("state_history", []).append({
        "event_type": ev_type,
        "message_id": message["message_id"],
        "timestamp": message.get("timestamp"),
        "speaker": message.get("speaker"),
        "text": message["text"],
        "previous_status": prev_status,
        "new_status": task.get("status"),
        "previous_assignee": prev_assignee,
        "new_assignee": task.get("assignee"),
        "previous_due_date": prev_due,
        "new_due_date": task.get("due_date"),
    })
    task.setdefault("source_message_ids", [])
    if message["message_id"] not in task["source_message_ids"]:
        task["source_message_ids"].append(message["message_id"])
    return True, None


def run_e6_pipeline(
    transcript: str,
    action_pipeline,
    matcher: Optional[SemanticMatcher] = None,
    conversation_id: str = "",
    expected_links: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Run E6.1 single-pass chronological pipeline with full decision logging."""
    analyzed_messages = action_pipeline.process(transcript)
    threshold = float(getattr(action_pipeline, "threshold", 0.50))

    tasks: List[Dict[str, object]] = []
    last_task: Optional[Dict[str, object]] = None
    last_task_index: Optional[int] = None

    review_candidates: List[Dict[str, object]] = []
    unresolved_references: List[Dict[str, object]] = []
    unresolved_updates: List[Dict[str, object]] = []
    applied_updates: List[Dict[str, object]] = []
    linking_decisions: List[Dict[str, object]] = []
    update_decisions: List[Dict[str, object]] = []
    splitting_decisions: List[Dict[str, object]] = []

    duplicates_removed = 0
    contextual_refs_resolved = 0
    counted_msg_ids: Set[str] = set()
    observed_links: Dict[str, str] = {}

    for idx, msg in enumerate(analyzed_messages):
        text = msg["text"]
        speaker = msg["speaker"]
        mid = msg["message_id"]
        prob = float(msg["action_probability"])
        ts = msg.get("timestamp")

        ref = classify_e6_discourse(text, prob, threshold, timestamp=ts)
        dec = ref["decision"]
        intent = ref["intent"]

        if dec == "IGNORE":
            last_task = None
            last_task_index = None
            continue

        if dec == "REVIEW" and intent != "ASSIGNMENT":
            review_candidates.append({
                "message_id": mid, "speaker": speaker, "text": text,
                "intent": intent, "reason": ref["reason"],
            })
            last_task = None
            last_task_index = None
            continue

        # 1. Chronological State Update Handling (Task 1 & Task 4)
        if dec == "UPDATE_EXISTING_TASK":
            ev = detect_structured_update(text, ts)
            assert ev is not None
            topic = str(ev["topic"])
            # Enrich current tasks at creation time, so tasks already carry assignee/due_date
            match_idx, match_err = match_task(tasks, topic, ts)
            match_type = "LEXICAL_EVENT_MATCH"
            sim_score: Optional[float] = None

            if match_err == "NO_MATCH" and matcher is not None and tasks:
                msg_time = parse_time(ts)
                prior_indices = [
                    i for i, t in enumerate(tasks)
                    if msg_time is None or parse_time(t.get("origin_timestamp")) is None or msg_time >= parse_time(t.get("origin_timestamp"))
                ]
                prior_tasks = [tasks[i] for i in prior_indices]
                sem_res = matcher.find_contextual_reference(
                    topic, {"assignee": ev.get("new_assignee") or speaker}, prior_tasks
                )
                sim_score = sem_res.get("top_similarity")
                match_type = str(sem_res.get("reason"))
                if sem_res["matched"]:
                    match_idx = prior_indices[int(sem_res["matched_task_index"])]
                    match_err = None

            if match_err or match_idx is None:
                unresolved_updates.append({
                    "message_id": mid, "text": text, "event_type": ev["event_type"],
                    "reason": match_err or "NO_MATCH",
                })
                update_decisions.append({
                    "conversation_id": conversation_id, "message_id": mid, "event_type": ev["event_type"],
                    "topic": topic, "target_task_id": "", "match_type": match_type,
                    "similarity_score": sim_score if sim_score is not None else "",
                    "final_decision": f"UNRESOLVED_UPDATE:{match_err or 'NO_MATCH'}",
                })
                continue

            ok, upd_err = apply_structured_update(tasks[match_idx], ev, msg)
            target_tid = str(tasks[match_idx]["task_id"])
            if not ok:
                unresolved_updates.append({
                    "message_id": mid, "text": text, "event_type": ev["event_type"],
                    "target_task_id": target_tid, "reason": upd_err,
                })
                update_decisions.append({
                    "conversation_id": conversation_id, "message_id": mid, "event_type": ev["event_type"],
                    "topic": topic, "target_task_id": target_tid, "match_type": match_type,
                    "similarity_score": sim_score if sim_score is not None else "",
                    "final_decision": f"REJECTED_UPDATE:{upd_err}",
                })
            else:
                applied_updates.append({
                    "message_id": mid, "event_type": ev["event_type"], "target_task_id": target_tid,
                })
                update_decisions.append({
                    "conversation_id": conversation_id, "message_id": mid, "event_type": ev["event_type"],
                    "topic": topic, "target_task_id": target_tid, "match_type": match_type,
                    "similarity_score": sim_score if sim_score is not None else "",
                    "final_decision": "APPLIED_UPDATE",
                })
                if mid not in counted_msg_ids:
                    contextual_refs_resolved += 1
                    counted_msg_ids.add(mid)
                observed_links[mid] = target_tid
            continue

        # 2. Contextual Acceptance ("I'll handle it")
        if dec == "LINK_EXISTING_TASK":
            linked_idx: Optional[int] = None
            match_type = "HEURISTIC_ADJACENT_ACCEPTANCE"
            compat_check = "COMPATIBLE"
            sim_score = None

            active_tasks_count = sum(1 for t in tasks if t.get("status") not in {"DONE", "CANCELLED"})
            if PRONOUN_ONLY_RE.match(text) and active_tasks_count > 1:
                compat_check = "AMBIGUOUS_PRONOUN_MULTIPLE_TASKS"
            elif last_task is not None and last_task_index is not None and idx - last_task_index <= 2:
                # Check status & assignee compatibility even for adjacent heuristic!
                if last_task.get("status") in {"DONE", "CANCELLED"}:
                    compat_check = "TERMINAL_TASK"
                elif last_task.get("assignee") and str(last_task["assignee"]).casefold() != speaker.casefold():
                    compat_check = "CONFLICTING_ASSIGNEES"
                else:
                    linked_idx = tasks.index(last_task)
            elif matcher is not None and tasks:
                sem_ctx = matcher.find_contextual_reference(text, {"assignee": speaker}, tasks)
                match_type = str(sem_ctx.get("reason"))
                sim_score = sem_ctx.get("top_similarity")
                if sem_ctx["matched"]:
                    linked_idx = int(sem_ctx["matched_task_index"])
                else:
                    compat_check = str(sem_ctx.get("reason"))

            if linked_idx is not None:
                tgt = tasks[linked_idx]
                tgt["source_message_ids"].append(mid)
                tgt["evidence"].append({
                    "message_id": mid, "speaker": speaker, "text": text, "relation": match_type
                })
                if not tgt.get("assignee"):
                    tgt["commitment_speaker"] = speaker
                tgt["context_linked"] = True
                last_task = tgt
                last_task_index = idx
                if mid not in counted_msg_ids:
                    contextual_refs_resolved += 1
                    counted_msg_ids.add(mid)
                observed_links[mid] = str(tgt["task_id"])
                linking_decisions.append({
                    "conversation_id": conversation_id, "message_id": mid, "source_task": text,
                    "target_task": tgt["task_id"], "match_type": match_type,
                    "evidence": text, "compatibility_checks": compat_check,
                    "similarity_score": sim_score if sim_score is not None else "",
                    "final_decision": "LINKED_EXISTING_TASK",
                })
            else:
                unresolved_references.append({
                    "message_id": mid, "speaker": speaker, "text": text, "reason": compat_check,
                })
                review_candidates.append({
                    "message_id": mid, "speaker": speaker, "text": text,
                    "intent": intent, "reason": f"UNRESOLVED_REFERENCE:{compat_check}",
                })
                linking_decisions.append({
                    "conversation_id": conversation_id, "message_id": mid, "source_task": text,
                    "target_task": "", "match_type": match_type,
                    "evidence": text, "compatibility_checks": compat_check,
                    "similarity_score": sim_score if sim_score is not None else "",
                    "final_decision": "RETAINED_FOR_REVIEW",
                })
            continue

        # 3. Distinct action with pronoun ("I can review them once they're ready")
        if dec == "CREATE_OR_REVIEW_PRONOUN":
            # Never silently merge a distinct action into an existing task!
            # Only create a task if we can unambiguously resolve the referent object from single active task
            if last_task is not None and last_task_index is not None and idx - last_task_index <= 2:
                # Distinct obligation on same object -> create distinct task OR if ambiguous multiple tasks -> review
                active_count = sum(1 for t in tasks if t.get("status") not in {"DONE", "CANCELLED"})
                if active_count == 1:
                    # Resolve pronoun to prior task's object tokens? Keep conservative: retain for review if pronoun-only
                    pass
            unresolved_references.append({
                "message_id": mid, "speaker": speaker, "text": text, "reason": "DISTINCT_ACTION_AMBIGUOUS_PRONOUN",
            })
            review_candidates.append({
                "message_id": mid, "speaker": speaker, "text": text,
                "intent": intent, "reason": "DISTINCT_ACTION_AMBIGUOUS_PRONOUN",
            })
            linking_decisions.append({
                "conversation_id": conversation_id, "message_id": mid, "source_task": text,
                "target_task": "", "match_type": "DISTINCT_PRONOUN_ACTION",
                "evidence": text, "compatibility_checks": "PRONOUN_OBJECT_AMBIGUOUS",
                "similarity_score": "", "final_decision": "RETAINED_FOR_REVIEW",
            })
            continue

        # 4. Adjacent matching commitment ("I'll finish the login API" after "Alex, finish the login API")
        if (
            last_task is not None
            and last_task_index is not None
            and idx - last_task_index == 1
            and is_matching_commitment(text, speaker, last_task)
            and last_task.get("status") not in {"DONE", "CANCELLED"}
        ):
            last_task["source_message_ids"].append(mid)
            last_task["evidence"].append({
                "message_id": mid, "speaker": speaker, "text": text, "relation": "MATCHING_COMMITMENT"
            })
            last_task["commitment_speaker"] = speaker
            last_task["context_linked"] = True
            last_task_index = idx
            if mid not in counted_msg_ids:
                contextual_refs_resolved += 1
                counted_msg_ids.add(mid)
            observed_links[mid] = str(last_task["task_id"])
            linking_decisions.append({
                "conversation_id": conversation_id, "message_id": mid, "source_task": text,
                "target_task": last_task["task_id"], "match_type": "LEXICAL_MATCHING_COMMITMENT",
                "evidence": text, "compatibility_checks": "COMPATIBLE",
                "similarity_score": "", "final_decision": "LINKED_EXISTING_TASK",
            })
            continue

        # 5. Safe compound-task splitting (Task 3)
        clauses, split_reason = split_compound_clauses(text)
        if len(clauses) > 1:
            splitting_decisions.append({
                "conversation_id": conversation_id, "message_id": mid,
                "original_text": text, "clauses": clauses, "reason": split_reason,
            })

        for c_idx, clause_text in enumerate(clauses):
            # Resolve object pronoun in clause 2 from clause 1 if applicable
            if c_idx > 0 and RE_OBJECT_PRONOUN.search(clause_text) and not extract_object_tokens(clause_text):
                prev_objs = extract_object_tokens(clauses[0])
                if not prev_objs:
                    review_candidates.append({
                        "message_id": mid, "speaker": speaker, "text": clause_text,
                        "intent": intent, "reason": "COMPOUND_CLAUSE_PRONOUN_UNRESOLVED",
                    })
                    continue

            raw_task = {
                "task_id": f"t{len(tasks) + 1:04d}",
                "description_raw": clause_text,
                "source_message_ids": [mid],
                "origin_speaker": speaker,
                "origin_timestamp": ts,
                "discourse_intent": intent,
                "action_probability": prob,
                "needs_review": dec == "REVIEW",
                "context_linked": False,
                "commitment_speaker": None,
                "assignee": None,
                "due_date": None,
                "status": "TODO",
                "evidence": [{
                    "message_id": mid, "speaker": speaker, "text": clause_text, "relation": "TASK_ANCHOR"
                }],
            }
            enriched_cand = enrich_tasks([raw_task])[0]

            if matcher is not None and tasks:
                dup_res = matcher.find_duplicate_task(
                    str(enriched_cand.get("description") or clause_text),
                    {"assignee": enriched_cand.get("assignee"), "due_date": enriched_cand.get("due_date")},
                    tasks,
                )
                linking_decisions.append({
                    "conversation_id": conversation_id, "message_id": mid, "source_task": clause_text,
                    "target_task": dup_res.get("matched_task_id") or "",
                    "match_type": "SEMANTIC_DUPLICATE_CHECK",
                    "evidence": clause_text,
                    "compatibility_checks": dup_res.get("reason"),
                    "similarity_score": dup_res.get("top_similarity", ""),
                    "final_decision": "MERGED_DUPLICATE" if dup_res["matched"] else "CREATE_NEW_TASK",
                })
                if dup_res["matched"]:
                    tgt = tasks[int(dup_res["matched_task_index"])]
                    tgt["source_message_ids"].append(mid)
                    tgt["evidence"].append({
                        "message_id": mid, "speaker": speaker, "text": clause_text, "relation": "SEMANTIC_DUPLICATE"
                    })
                    if mid not in counted_msg_ids:
                        duplicates_removed += 1
                        counted_msg_ids.add(mid)
                    observed_links[mid] = str(tgt["task_id"])
                    last_task = tgt
                    last_task_index = idx
                    continue

            tasks.append(enriched_cand)
            last_task = enriched_cand
            last_task_index = idx

    structured_tasks = tasks
    confirmed_tasks = [t for t in structured_tasks if not t.get("needs_review")]
    needs_review_tasks = [t for t in structured_tasks if t.get("needs_review")]

    incorrect_merges: Optional[int] = None
    if expected_links is not None:
        incorrect_merges = sum(
            1 for m_id, tgt_id in observed_links.items()
            if expected_links.get(m_id) != tgt_id
        )

    return {
        "tasks": structured_tasks,
        "confirmed_tasks": confirmed_tasks,
        "needs_review_tasks": needs_review_tasks,
        "review_candidates": review_candidates,
        "unresolved_references": unresolved_references,
        "unresolved_updates": unresolved_updates,
        "successfully_applied_updates": applied_updates,
        "duplicates_removed": duplicates_removed,
        "contextual_references_resolved": contextual_refs_resolved,
        "incorrect_merges": incorrect_merges,
        "incorrect_merges_status": "MEASURED" if incorrect_merges is not None else "UNAVAILABLE_WITHOUT_LINK_ANNOTATIONS",
        "linking_decisions": linking_decisions,
        "update_decisions": update_decisions,
        "splitting_decisions": splitting_decisions,
    }
