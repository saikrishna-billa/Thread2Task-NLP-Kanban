"""Application integration tests for v2_pipeline_wrapper.py and kanban_app.py."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from discourse_refinement_e6 import run_e6_pipeline
from v2_pipeline_wrapper import load_v2_models, run_thread2task_v2


@pytest.fixture(scope="module")
def v2_models():
    return load_v2_models()


def test_v2_wrapper_matches_evaluated_e6_pipeline_and_no_dup_unresolved(v2_models):
    pipe, matcher = v2_models
    transcript = (
        "[2026-12-01 09:00] Maya: Liam, prepare the release notes by Friday.\n"
        "[2026-12-01 09:02] Nina: Maybe we could redesign the footer someday.\n"
        "[2026-12-01 09:05] Maya: Liam, reminder to prepare the release notes by Friday.\n"
        "[2026-12-01 09:10] Omar: I'll handle it.\n"
    )
    wrapper_res = run_thread2task_v2(transcript, action_pipeline=pipe, matcher=matcher, pipeline_mode="V2")
    direct_res = run_e6_pipeline(transcript, pipe, matcher=matcher)

    assert len(wrapper_res["tasks"]) == len(direct_res["tasks"])
    assert [t["description"] for t in wrapper_res["tasks"]] == [t["description"] for t in direct_res["tasks"]]

    # Unresolved references must not duplicate messages already in review_candidates
    rev_mids = {r["message_id"] for r in wrapper_res["review_candidates"]}
    unres_mids = {u["message_id"] for u in wrapper_res["unresolved_references"]}
    assert rev_mids.isdisjoint(unres_mids)


def test_v2_wrapper_demo_scenarios_and_determinism(v2_models):
    pipe, matcher = v2_models
    transcript = (
        "[2026-12-01 09:00] Priya: Rohan, upload the ethics form by Wednesday.\n"
        "[2026-12-01 09:05] Elena: I'll proofread the appendix.\n"
        "[2026-12-01 09:10] Priya: Move the ethics form deadline to Friday.\n"
        "[2026-12-01 09:15] Elena: The appendix is complete.\n"
        "[2026-12-01 09:20] Priya: Marcus, print the flyers.\n"
        "[2026-12-01 09:25] Priya: Cancel the flyers.\n"
    )
    res1 = run_thread2task_v2(transcript, action_pipeline=pipe, matcher=matcher, pipeline_mode="V2")
    res2 = run_thread2task_v2(transcript, action_pipeline=pipe, matcher=matcher, pipeline_mode="V2")
    assert [t["status"] for t in res1["tasks"]] == ["TODO", "DONE", "CANCELLED"]
    assert res1["tasks"][0]["due_date"] == "2026-12-04"
    assert res1["tasks"] == res2["tasks"]


def test_v2_wrapper_empty_input_and_v1_mode(v2_models):
    pipe, matcher = v2_models
    with pytest.raises(ValueError):
        run_thread2task_v2("   \n  ", action_pipeline=pipe, matcher=matcher)

    v1_res = run_thread2task_v2(
        "[2026-12-01 09:00] Maya: Liam, prepare the report.",
        pipeline_mode="V1",
    )
    assert v1_res["metadata"]["pipeline_version"] == "V1_Baseline"
    assert len(v1_res["tasks"]) == 1
