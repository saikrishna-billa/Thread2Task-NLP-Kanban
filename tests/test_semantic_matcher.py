"""Focused regression tests for experimental semantic_matcher.py."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from context_engine import consolidate_tasks
from semantic_matcher import SemanticMatcher


@pytest.fixture(scope="module")
def matcher():
    return SemanticMatcher(local_files_only=True)


def test_duplicate_reminder_merged(matcher):
    existing = [{
        "task_id": "t0001",
        "description": "Prepare the weekly status report",
        "assignee": "David",
        "due_date": "2026-11-05",
        "status": "TODO",
    }]
    res = matcher.find_duplicate_task(
        "Reminder to prepare the weekly status report",
        {"assignee": "David", "due_date": "2026-11-05"},
        existing,
    )
    assert res["matched"] is True
    assert res["reason"] == "DUPLICATE_MERGED"
    assert res["matched_task_id"] == "t0001"


def test_similar_but_distinct_tasks_abstain(matcher):
    existing = [{
        "task_id": "t0001",
        "description": "Write the database migration script",
        "assignee": "Omar",
        "due_date": None,
        "status": "TODO",
    }]
    res_diff_action = matcher.find_duplicate_task(
        "Review the database migration script",
        {"assignee": "Omar", "due_date": None},
        existing,
    )
    assert res_diff_action["matched"] is False

    res_diff_object = matcher.find_duplicate_task(
        "Write the security audit report",
        {"assignee": "Omar", "due_date": None},
        existing,
    )
    assert res_diff_object["matched"] is False


def test_different_assignees_abstain(matcher):
    existing = [{
        "task_id": "t0001",
        "description": "Review the API documentation",
        "assignee": "Maya",
        "due_date": None,
        "status": "TODO",
    }]
    res = matcher.find_duplicate_task(
        "Please review the API documentation",
        {"assignee": "Liam", "due_date": None},
        existing,
    )
    assert res["matched"] is False
    assert res["reason"] == "CONFLICTING_ASSIGNEES"


def test_ambiguous_pronoun_reference_abstains(matcher):
    existing = [
        {"task_id": "t0001", "description": "Finish the login API", "assignee": "Alex", "status": "TODO"},
        {"task_id": "t0002", "description": "Prepare the testing report", "assignee": "David", "status": "TODO"},
    ]
    res = matcher.find_contextual_reference("I'll handle it", {"assignee": "Alex"}, existing)
    assert res["matched"] is False
    assert res["reason"] == "AMBIGUOUS_PRONOUN_MULTIPLE_TASKS"


def test_negated_action_abstains(matcher):
    existing = [{
        "task_id": "t0001",
        "description": "Deploy the staging build",
        "assignee": "Omar",
        "due_date": None,
        "status": "TODO",
    }]
    res = matcher.find_duplicate_task(
        "Do not deploy the staging build",
        {"assignee": "Omar", "due_date": None},
        existing,
    )
    assert res["matched"] is False
    assert res["reason"] == "NEGATION_MISMATCH"


def test_semantic_matching_disabled_preserves_lexical_baseline():
    messages = [
        {
            "message_id": "m0001",
            "speaker": "David",
            "timestamp": "2026-10-30 09:00",
            "text": "David, prepare the weekly status report.",
            "decision": "CREATE_CANDIDATE",
            "discourse_intent": "REQUEST",
            "action_probability": 0.95,
        },
        {
            "message_id": "m0002",
            "speaker": "David",
            "timestamp": "2026-10-30 09:05",
            "text": "Reminder to prepare the weekly status report.",
            "decision": "CREATE_CANDIDATE",
            "discourse_intent": "REQUEST",
            "action_probability": 0.95,
        },
    ]
    tasks = consolidate_tasks(messages)
    assert len(tasks) == 2


def test_offline_inference_after_caching():
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        offline_matcher = SemanticMatcher(local_files_only=True)
        emb = offline_matcher.embed(["Prepare the testing report."])
        assert emb.shape == (1, 384)
        assert abs(float(np.linalg.norm(emb[0])) - 1.0) < 1e-4
    finally:
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev


def test_single_task_pronoun_respects_compatibility_and_no_fake_1_0(matcher):
    # Terminal task must not be linked even if it is the only task
    done_task = [{"task_id": "t0001", "description": "Fix login bug", "assignee": "Alex", "status": "DONE"}]
    res_done = matcher.find_contextual_reference("I'll handle it", {"assignee": "Alex"}, done_task)
    assert res_done["matched"] is False
    assert res_done["reason"] == "TERMINAL_TASK"

    # Conflicting assignee must not be linked
    active_task = [{"task_id": "t0001", "description": "Fix login bug", "assignee": "Maya", "status": "TODO"}]
    res_diff = matcher.find_contextual_reference("I'll handle it", {"assignee": "Liam"}, active_task)
    assert res_diff["matched"] is False
    assert res_diff["reason"] == "CONFLICTING_ASSIGNEES"

    # Valid single-task link must NOT report top_similarity == 1.0
    res_ok = matcher.find_contextual_reference("I'll handle it", {"assignee": "Maya"}, active_task)
    assert res_ok["matched"] is True
    assert res_ok["top_similarity"] is None
    assert res_ok["similarity_computed"] is False


def test_reminder_not_treated_as_negation_and_generic_nouns_ignored(matcher):
    from semantic_matcher import extract_object_tokens, has_negation

    assert has_negation("Don't forget to send the report") is False
    assert has_negation("Don't deploy the build") is True

    # Generic nouns ("task", "work", "item") must be excluded from object tokens
    assert extract_object_tokens("Complete the work item") == set()
    assert extract_object_tokens("Finish the billing report") == {"billing", "report"}


def test_empty_query_and_strict_local_files_only(matcher):
    res_empty = matcher.find_contextual_reference("   ", {}, [{"task_id": "t0001", "description": "Test", "status": "TODO"}])
    assert res_empty["matched"] is False
    assert res_empty["reason"] == "EMPTY_QUERY"

    with pytest.raises(OSError):
        SemanticMatcher(model_name="nonexistent-org/nonexistent-mini-model-xyz", local_files_only=True)


def test_refined_discourse_distinctions():
    from discourse_refinement_v2 import classify_refined_discourse

    assert classify_refined_discourse("Maybe we could redesign the dashboard", 0.90)["decision"] == "REVIEW"
    assert classify_refined_discourse('The user wrote, "Please reset my password" in feedback', 0.95)["decision"] == "IGNORE"
    assert classify_refined_discourse("Don't deploy anything before approval", 0.90)["decision"] == "IGNORE"
    assert classify_refined_discourse("Don't forget to send the weekly report", 0.90)["intent"] == "REMINDER"
    assert classify_refined_discourse("If testing passes, deploy the application", 0.90)["decision"] == "CREATE_NEW_TASK"
    assert classify_refined_discourse("I agree.", 0.80)["decision"] == "IGNORE"
    assert classify_refined_discourse("Could you send the report?", 0.90)["intent"] == "REQUEST"
