"""Focused unit tests for Experiment E6.1 discourse_refinement_e6.py."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discourse_refinement_e6 import (
    apply_structured_update,
    detect_structured_update,
    split_compound_clauses,
)


def test_compound_splitting_valid_and_invalid_cases():
    # Valid split preserving shared prefix & trailing deadline
    clauses, reason = split_compound_clauses(
        "Liam, update the documentation and publish the release notes by Friday."
    )
    assert reason == "SPLIT_COMPOUND_OBLIGATIONS"
    assert len(clauses) == 2
    assert "documentation" in clauses[0].lower() and "by friday" in clauses[0].lower()
    assert "release notes" in clauses[1].lower()

    # Valid split with pronoun object carried over
    clauses_p, reason_p = split_compound_clauses(
        "Please review the migration guide and send it to Alex."
    )
    assert reason_p == "SPLIT_COMPOUND_OBLIGATIONS"
    assert len(clauses_p) == 2
    assert "migration guide" in clauses_p[1].lower()

    # Must NOT split compound noun phrase
    clauses_np, reason_np = split_compound_clauses(
        "Update the login API and dashboard."
    )
    assert len(clauses_np) == 1
    assert reason_np == "NO_INDEPENDENT_ACTION_VERBS"

    # Must NOT split coupled verb pair
    clauses_cp, reason_cp = split_compound_clauses(
        "Please check and verify the deployment logs."
    )
    assert len(clauses_cp) == 1
    assert reason_cp == "COUPLED_VERB_PAIR"


def test_future_start_intention_does_not_mark_in_progress():
    ev = detect_structured_update("I'll start working on the analytics widget tomorrow.")
    assert ev is not None
    assert ev["event_type"] == "FUTURE_START_INTENTION"

    task = {"task_id": "t0001", "status": "TODO", "assignee": "Nina", "due_date": None}
    ok, err = apply_structured_update(
        task, ev, {"message_id": "m0002", "speaker": "Nina", "text": "I'll start working on the analytics widget tomorrow."}
    )
    assert ok is True and err is None
    assert task["status"] == "TODO"


def test_deadline_modification_unwraps_iso_date_and_respects_terminal():
    ev = detect_structured_update(
        "Okay, move the billing report deadline to next Tuesday.", timestamp="2026-11-01 10:00"
    )
    assert ev is not None
    assert ev["event_type"] == "DEADLINE_MODIFIED"
    assert ev["new_due_date"] == "2026-11-03"

    task = {"task_id": "t0001", "status": "TODO", "assignee": "Omar", "due_date": "2026-11-06"}
    ok, err = apply_structured_update(
        task, ev, {"message_id": "m0002", "speaker": "Omar", "text": "Move deadline"}
    )
    assert ok is True and err is None
    assert task["due_date"] == "2026-11-03"

    # Terminal task rejects subsequent update
    task["status"] = "DONE"
    ok2, err2 = apply_structured_update(
        task, ev, {"message_id": "m0003", "speaker": "Omar", "text": "Move deadline again"}
    )
    assert ok2 is False and err2 == "TERMINAL_TASK"
