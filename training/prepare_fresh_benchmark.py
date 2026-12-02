"""Experiment E6.2: Prepare and validate the 40-conversation fresh benchmark.

Generates:
  - data/evaluation/v2/fresh_benchmark/fresh_benchmark_gold_draft.json
  - data/evaluation/v2/fresh_benchmark/fresh_benchmark_annotation_review.csv
  - data/evaluation/v2/fresh_benchmark/benchmark_preparation_report.json

Does NOT run any model or pipeline on the benchmark.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from parser_v2 import parse_transcript

OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "fresh_benchmark"
OLD_BENCH_PATH = ROOT / "data" / "evaluation" / "heldout" / "thread2task_gold_ai_draft.json"

VALID_STATUSES = {"TODO", "IN_PROGRESS", "DONE", "CANCELLED"}
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def make_task(
    tid: str,
    desc: str,
    assignee,
    due_date,
    status: str,
    sources: List[str],
    expected_links: Dict[str, str],
    rationale: str,
    ambiguity_note: str = "",
) -> Dict[str, object]:
    return {
        "gold_task_id": tid,
        "description": desc,
        "assignee": assignee,
        "due_date": due_date,
        "status": status,
        "source_messages": sources,
        "expected_links": expected_links,
        "annotation_rationale": rationale,
        "ambiguity_note": ambiguity_note,
    }


# 2026-12-07 is Monday; 2026-12-11 is Friday; 2026-12-14 is Monday.
CONVERSATIONS: List[Dict[str, object]] = [
    # --- 1. Explicit assignments and requests (FB01-FB05) ---
    {
        "conversation_id": "FB01",
        "category": "Explicit assignments and requests",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-07 09:00] Priya: Good morning everyone, let's check our capstone milestones.\n"
            "[2026-12-07 09:02] Priya: Rohan, please upload the dataset ethics form by Wednesday.\n"
            "[2026-12-07 09:04] Rohan: The campus portal was slow last night."
        ),
        "gold_tasks": [
            make_task("FB01_T1", "Upload the dataset ethics form", "Rohan", "2026-12-09", "TODO", ["m0002"], {}, "Explicit polite request directed to Rohan with Wednesday deadline; greeting and portal remark are non-actionable."),
        ],
    },
    {
        "conversation_id": "FB02",
        "category": "Explicit assignments and requests",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-07 10:00] Elena: Could you confirm the catering headcount with the vendor, Marcus?\n"
            "[2026-12-07 10:03] Marcus: What is our maximum budget per person?\n"
            "[2026-12-07 10:05] Elena: Twenty-five dollars per guest."
        ),
        "gold_tasks": [
            make_task("FB02_T1", "Confirm the catering headcount with the vendor", "Marcus", None, "TODO", ["m0001"], {}, "Direct request to Marcus; follow-up budget question and answer are informational."),
        ],
    },
    {
        "conversation_id": "FB03",
        "category": "Explicit assignments and requests",
        "domain": "Software development",
        "transcript": (
            "[2026-12-07 11:00] Sana: Tariq has been assigned to audit the OAuth token refresh flow.\n"
            "[2026-12-07 11:02] Claire: Can you also share the staging logs by 2026-12-10, Devon?\n"
            "[2026-12-07 11:04] Tariq: Makes sense."
        ),
        "gold_tasks": [
            make_task("FB03_T1", "Audit the OAuth token refresh flow", "Tariq", None, "TODO", ["m0001"], {}, "Explicit passive assignment to Tariq."),
            make_task("FB03_T2", "Share the staging logs", "Devon", "2026-12-10", "TODO", ["m0002"], {}, "Explicit request to Devon with ISO date."),
        ],
    },
    {
        "conversation_id": "FB04",
        "category": "Explicit assignments and requests",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-07 14:00] Hana: Please book the main conference room for Thursday morning.\n"
            "[2026-12-07 14:02] Lucas: The projector in Room B was flickering yesterday."
        ),
        "gold_tasks": [
            make_task("FB04_T1", "Book the main conference room for Thursday morning", None, "2026-12-10", "TODO", ["m0001"], {}, "Explicit request without a named assignee; Thursday resolves to 2026-12-10.", "Unassigned group request; assignee left null."),
        ],
    },
    {
        "conversation_id": "FB05",
        "category": "Explicit assignments and requests",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-07 15:00] Meera: Noah, draft the poster abstract by Friday.\n"
            "[2026-12-07 15:02] Noah: When is the departmental print shop open?\n"
            "[2026-12-07 15:05] Meera: Until 4 PM on weekdays."
        ),
        "gold_tasks": [
            make_task("FB05_T1", "Draft the poster abstract", "Noah", "2026-12-11", "TODO", ["m0001"], {}, "Direct imperative assignment to Noah with Friday deadline."),
        ],
    },

    # --- 2. Personal commitments (FB06-FB10) ---
    {
        "conversation_id": "FB06",
        "category": "Personal commitments",
        "domain": "Software development",
        "transcript": (
            "[2026-12-08 09:10] Zara: I'll benchmark the PostgreSQL query latency tonight.\n"
            "[2026-12-08 09:12] Ben: Our production traffic spiked at midnight."
        ),
        "gold_tasks": [
            make_task("FB06_T1", "Benchmark the PostgreSQL query latency", "Zara", None, "TODO", ["m0001"], {}, "First-person commitment by Zara introducing a new task."),
        ],
    },
    {
        "conversation_id": "FB07",
        "category": "Personal commitments",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-08 10:15] Kavya: I'm going to order the name badges by Thursday.\n"
            "[2026-12-08 10:18] Owen: Last year's lanyards are still in storage."
        ),
        "gold_tasks": [
            make_task("FB07_T1", "Order the name badges", "Kavya", "2026-12-10", "TODO", ["m0001"], {}, "First-person commitment by Kavya with Thursday deadline."),
        ],
    },
    {
        "conversation_id": "FB08",
        "category": "Personal commitments",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-08 11:20] Priya: I will circulate the Q1 travel policy summary tomorrow.\n"
            "[2026-12-08 11:22] Rohan: Thanks, that's helpful."
        ),
        "gold_tasks": [
            make_task("FB08_T1", "Circulate the Q1 travel policy summary", "Priya", "2026-12-09", "TODO", ["m0001"], {}, "Explicit personal commitment with tomorrow deadline."),
        ],
    },
    {
        "conversation_id": "FB09",
        "category": "Personal commitments",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-08 13:00] Elena: I promise to proofread the literature review section by 2026-12-12.\n"
            "[2026-12-08 13:03] Marcus: Good point, the citations look dense."
        ),
        "gold_tasks": [
            make_task("FB09_T1", "Proofread the literature review section", "Elena", "2026-12-12", "TODO", ["m0001"], {}, "Explicit promise/commitment by Elena."),
        ],
    },
    {
        "conversation_id": "FB10",
        "category": "Personal commitments",
        "domain": "Software development",
        "transcript": (
            "[2026-12-08 16:00] Sana: I'll rotate the staging API keys before Friday.\n"
            "[2026-12-08 16:02] Tariq: I'll start working on the CI cache cleanup tomorrow."
        ),
        "gold_tasks": [
            make_task("FB10_T1", "Rotate the staging API keys", "Sana", "2026-12-11", "TODO", ["m0001"], {}, "Commitment by Sana."),
            make_task("FB10_T2", "Work on the CI cache cleanup", "Tariq", "2026-12-09", "TODO", ["m0002"], {}, "Future start intention by Tariq remains TODO.", "Future start intention with 'tomorrow' deadline; status remains TODO."),
        ],
    },

    # --- 3. Suggestions and non-actionable discussions (FB11-FB15) ---
    {
        "conversation_id": "FB11",
        "category": "Suggestions and non-actionable discussions",
        "domain": "Software development",
        "transcript": (
            "[2026-12-09 09:00] Claire: Maybe we could migrate the docs to MkDocs someday.\n"
            "[2026-12-09 09:02] Devon: What if we also added dark mode to the admin portal?\n"
            "[2026-12-09 09:04] Sana: I agree, that would look cleaner."
        ),
        "gold_tasks": [],
    },
    {
        "conversation_id": "FB12",
        "category": "Suggestions and non-actionable discussions",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-09 10:00] Hana: Hello everyone, let's review our event agenda.\n"
            "[2026-12-09 10:03] Lucas: Perhaps we could invite an alumni panel.\n"
            "[2026-12-09 10:05] Meera: We can discuss that after lunch."
        ),
        "gold_tasks": [],
    },
    {
        "conversation_id": "FB13",
        "category": "Suggestions and non-actionable discussions",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-09 11:00] Noah: Don't send the client invoice before finance signs off.\n"
            "[2026-12-09 11:02] Zara: The vendor replied yesterday about the holiday schedule."
        ),
        "gold_tasks": [],
    },
    {
        "conversation_id": "FB14",
        "category": "Suggestions and non-actionable discussions",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-09 14:00] Ben: Someone should probably check the lab printer toner eventually.\n"
            "[2026-12-09 14:02] Kavya: Let's think about the demo layout next week."
        ),
        "gold_tasks": [],
    },
    {
        "conversation_id": "FB15",
        "category": "Suggestions and non-actionable discussions",
        "domain": "Software development",
        "transcript": (
            "[2026-12-09 15:30] Owen: We might want to upgrade Node.js later this quarter.\n"
            "[2026-12-09 15:32] Priya: How many microservices are still on Node 18?\n"
            "[2026-12-09 15:35] Owen: Three internal services."
        ),
        "gold_tasks": [],
    },

    # --- 4. Compound and multiple tasks (FB16-FB20) ---
    {
        "conversation_id": "FB16",
        "category": "Compound and multiple tasks",
        "domain": "Software development",
        "transcript": (
            "[2026-12-10 09:00] Rohan: Please update the API changelog and tag the v2.1 release by Friday.\n"
            "[2026-12-10 09:02] Elena: Nice, users have been waiting for that."
        ),
        "gold_tasks": [
            make_task("FB16_T1", "Update the API changelog", None, "2026-12-11", "TODO", ["m0001"], {}, "First independent obligation in compound request."),
            make_task("FB16_T2", "Tag the v2.1 release", None, "2026-12-11", "TODO", ["m0001"], {}, "Second independent obligation sharing Friday deadline."),
        ],
    },
    {
        "conversation_id": "FB17",
        "category": "Compound and multiple tasks",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-10 10:00] Marcus: Sana, print the workshop handouts and reserve the AV cart.\n"
            "[2026-12-10 10:03] Tariq: I'll test the auditorium microphones."
        ),
        "gold_tasks": [
            make_task("FB17_T1", "Print the workshop handouts", "Sana", None, "TODO", ["m0001"], {}, "First clause assigned to Sana."),
            make_task("FB17_T2", "Reserve the AV cart", "Sana", None, "TODO", ["m0001"], {}, "Second clause sharing assignee Sana."),
            make_task("FB17_T3", "Test the auditorium microphones", "Tariq", None, "TODO", ["m0002"], {}, "Separate commitment by Tariq."),
        ],
    },
    {
        "conversation_id": "FB18",
        "category": "Compound and multiple tasks",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-10 11:30] Claire: Devon, write the ablation script.\n"
            "[2026-12-10 11:32] Claire: Hana, review the ablation script.\n"
            "[2026-12-10 11:34] Claire: Lucas, plot the error bars."
        ),
        "gold_tasks": [
            make_task("FB18_T1", "Write the ablation script", "Devon", None, "TODO", ["m0001"], {}, "First task (write) assigned to Devon."),
            make_task("FB18_T2", "Review the ablation script", "Hana", None, "TODO", ["m0002"], {}, "Distinct action (review) on same object assigned to Hana."),
            make_task("FB18_T3", "Plot the error bars", "Lucas", None, "TODO", ["m0003"], {}, "Third independent task assigned to Lucas."),
        ],
    },
    {
        "conversation_id": "FB19",
        "category": "Compound and multiple tasks",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-10 14:00] Meera: Noah, please check and verify the payroll export.\n"
            "[2026-12-10 14:02] Meera: Zara, archive the signed vendor contracts by 2026-12-15."
        ),
        "gold_tasks": [
            make_task("FB19_T1", "Check and verify the payroll export", "Noah", None, "TODO", ["m0001"], {}, "Coupled verb phrase ('check and verify') on a single deliverable remains one task."),
            make_task("FB19_T2", "Archive the signed vendor contracts", "Zara", "2026-12-15", "TODO", ["m0002"], {}, "Second task assigned to Zara."),
        ],
    },
    {
        "conversation_id": "FB20",
        "category": "Compound and multiple tasks",
        "domain": "Software development",
        "transcript": (
            "[2026-12-10 16:00] Ben: Kavya, draft the incident postmortem and share it with engineering.\n"
            "[2026-12-10 16:02] Owen: The outage lasted twelve minutes."
        ),
        "gold_tasks": [
            make_task("FB20_T1", "Draft the incident postmortem", "Kavya", None, "TODO", ["m0001"], {}, "First obligation assigned to Kavya."),
            make_task("FB20_T2", "Share the incident postmortem with engineering", "Kavya", None, "TODO", ["m0001"], {}, "Second obligation resolving pronoun 'it' to incident postmortem."),
        ],
    },

    # --- 5. Contextual acceptance and references (FB21-FB25) ---
    {
        "conversation_id": "FB21",
        "category": "Contextual acceptance and references",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-11 09:00] Priya: Rohan, please renew the SSL certificate.\n"
            "[2026-12-11 09:02] Rohan: Got it, I'm on it."
        ),
        "gold_tasks": [
            make_task("FB21_T1", "Renew the SSL certificate", "Rohan", None, "TODO", ["m0001", "m0002"], {"m0002": "FB21_T1"}, "Rohan accepts the assigned task in m0002."),
        ],
    },
    {
        "conversation_id": "FB22",
        "category": "Contextual acceptance and references",
        "domain": "Software development",
        "transcript": (
            "[2026-12-11 10:00] Elena: Can someone update the Docker base image?\n"
            "[2026-12-11 10:02] Marcus: I'll take care of that."
        ),
        "gold_tasks": [
            make_task("FB22_T1", "Update the Docker base image", "Marcus", None, "TODO", ["m0001", "m0002"], {"m0002": "FB22_T1"}, "Marcus accepts the open request in m0002, establishing assignee Marcus.", "Assignee inferred from Marcus's contextual acceptance."),
        ],
    },
    {
        "conversation_id": "FB23",
        "category": "Contextual acceptance and references",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-11 11:00] Sana: Tariq, prepare the speaker bios.\n"
            "[2026-12-11 11:01] Sana: Claire, order the stage banner.\n"
            "[2026-12-11 11:03] Devon: I'll handle it."
        ),
        "gold_tasks": [
            make_task("FB23_T1", "Prepare the speaker bios", "Tariq", None, "TODO", ["m0001"], {}, "Task assigned to Tariq."),
            make_task("FB23_T2", "Order the stage banner", "Claire", None, "TODO", ["m0002"], {}, "Task assigned to Claire."),
        ],
        "conversation_ambiguity_note": "m0003 ('I'll handle it' by Devon) is ambiguous and conflicts with named assignees Tariq and Claire; should be flagged for review rather than merged.",
    },
    {
        "conversation_id": "FB24",
        "category": "Contextual acceptance and references",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-11 13:00] Hana: Lucas, compile the survey responses by Monday.\n"
            "[2026-12-11 13:02] Lucas: Yes, I'll compile the survey responses."
        ),
        "gold_tasks": [
            make_task("FB24_T1", "Compile the survey responses", "Lucas", "2026-12-14", "TODO", ["m0001", "m0002"], {"m0002": "FB24_T1"}, "Lucas confirms the immediately preceding assignment."),
        ],
    },
    {
        "conversation_id": "FB25",
        "category": "Contextual acceptance and references",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-11 15:00] Meera: The new office chairs are comfortable.\n"
            "[2026-12-11 15:01] Noah: I agree.\n"
            "[2026-12-11 15:03] Meera: Noah, please submit the facility invoice by 2026-12-16."
        ),
        "gold_tasks": [
            make_task("FB25_T1", "Submit the facility invoice", "Noah", "2026-12-16", "TODO", ["m0003"], {}, "m0002 is opinion agreement on non-task m0001; only m0003 is a task."),
        ],
    },

    # --- 6. Deadline modifications and reassignment (FB26-FB30) ---
    {
        "conversation_id": "FB26",
        "category": "Deadline modifications and reassignment",
        "domain": "Software development",
        "transcript": (
            "[2026-12-14 09:00] Zara: Ben, finish the webhook retry logic by Wednesday.\n"
            "[2026-12-14 09:30] Ben: Move the webhook retry logic deadline to Friday."
        ),
        "gold_tasks": [
            make_task("FB26_T1", "Finish the webhook retry logic", "Ben", "2026-12-18", "TODO", ["m0001", "m0002"], {"m0002": "FB26_T1"}, "Deadline modified from Wednesday (2026-12-16) to Friday (2026-12-18)."),
        ],
    },
    {
        "conversation_id": "FB27",
        "category": "Deadline modifications and reassignment",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-14 10:00] Kavya: Owen, prepare the bibliography.\n"
            "[2026-12-14 10:20] Kavya: Correction: Priya will handle the bibliography, not Owen."
        ),
        "gold_tasks": [
            make_task("FB27_T1", "Prepare the bibliography", "Priya", None, "TODO", ["m0001", "m0002"], {"m0002": "FB27_T1"}, "Reassigned from Owen to Priya in m0002."),
        ],
    },
    {
        "conversation_id": "FB28",
        "category": "Deadline modifications and reassignment",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-14 11:00] Rohan: Elena, book the keynote flight by 2026-12-16.\n"
            "[2026-12-14 11:15] Elena: Marcus will take over the keynote flight instead."
        ),
        "gold_tasks": [
            make_task("FB28_T1", "Book the keynote flight", "Marcus", "2026-12-16", "TODO", ["m0001", "m0002"], {"m0002": "FB28_T1"}, "Reassigned from Elena to Marcus while preserving deadline."),
        ],
    },
    {
        "conversation_id": "FB29",
        "category": "Deadline modifications and reassignment",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-14 14:00] Sana: Tariq, submit the quarterly compliance form by Tuesday.\n"
            "[2026-12-14 14:30] Tariq: Push the quarterly compliance form deadline to 2026-12-21."
        ),
        "gold_tasks": [
            make_task("FB29_T1", "Submit the quarterly compliance form", "Tariq", "2026-12-21", "TODO", ["m0001", "m0002"], {"m0002": "FB29_T1"}, "Deadline updated to explicit ISO date 2026-12-21."),
        ],
    },
    {
        "conversation_id": "FB30",
        "category": "Deadline modifications and reassignment",
        "domain": "Software development",
        "transcript": (
            "[2026-12-14 16:00] Claire: Devon, migrate the redis cache by tomorrow.\n"
            "[2026-12-14 16:10] Devon: I can finish the redis cache next Monday instead."
        ),
        "gold_tasks": [
            make_task("FB30_T1", "Migrate the redis cache", "Devon", "2026-12-21", "TODO", ["m0001", "m0002"], {"m0002": "FB30_T1"}, "Postponed to next Monday (2026-12-21).", "Relative 'next Monday' from 2026-12-14 could be interpreted as 2026-12-21."),
        ],
    },

    # --- 7. Completion and cancellation (FB31-FB35) ---
    {
        "conversation_id": "FB31",
        "category": "Completion and cancellation",
        "domain": "Software development",
        "transcript": (
            "[2026-12-15 09:00] Hana: Lucas, patch the CSRF middleware.\n"
            "[2026-12-15 10:00] Lucas: I've started working on the CSRF middleware.\n"
            "[2026-12-15 11:30] Lucas: The CSRF middleware is complete."
        ),
        "gold_tasks": [
            make_task("FB31_T1", "Patch the CSRF middleware", "Lucas", None, "DONE", ["m0001", "m0002", "m0003"], {"m0002": "FB31_T1", "m0003": "FB31_T1"}, "Started in m0002, completed in m0003."),
        ],
    },
    {
        "conversation_id": "FB32",
        "category": "Completion and cancellation",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-15 10:00] Meera: Noah, print the parking passes.\n"
            "[2026-12-15 10:45] Meera: Cancel the parking passes."
        ),
        "gold_tasks": [
            make_task("FB32_T1", "Print the parking passes", "Noah", None, "CANCELLED", ["m0001", "m0002"], {"m0002": "FB32_T1"}, "Explicitly cancelled in m0002."),
        ],
    },
    {
        "conversation_id": "FB33",
        "category": "Completion and cancellation",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-15 11:00] Zara: Ben, clean the sensor dataset.\n"
            "[2026-12-15 11:20] Ben: I'm still working on the sensor dataset."
        ),
        "gold_tasks": [
            make_task("FB33_T1", "Clean the sensor dataset", "Ben", None, "IN_PROGRESS", ["m0001", "m0002"], {"m0002": "FB33_T1"}, "Ongoing progress update transitions status to IN_PROGRESS."),
        ],
    },
    {
        "conversation_id": "FB34",
        "category": "Completion and cancellation",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-15 13:00] Kavya: Owen, draft the vendor RFP.\n"
            "[2026-12-15 14:00] Kavya: We no longer need the vendor RFP."
        ),
        "gold_tasks": [
            make_task("FB34_T1", "Draft the vendor RFP", "Owen", None, "CANCELLED", ["m0001", "m0002"], {"m0002": "FB34_T1"}, "Cancelled via 'no longer need' construction."),
        ],
    },
    {
        "conversation_id": "FB35",
        "category": "Completion and cancellation",
        "domain": "Software development",
        "transcript": (
            "[2026-12-15 15:00] Priya: Rohan, deploy the metrics exporter.\n"
            "[2026-12-15 16:00] Rohan: I've finished the metrics exporter.\n"
            "[2026-12-15 16:05] Elena: I'll handle it."
        ),
        "gold_tasks": [
            make_task("FB35_T1", "Deploy the metrics exporter", "Rohan", None, "DONE", ["m0001", "m0002"], {"m0002": "FB35_T1"}, "Completed in m0002; m0003 after DONE must not reopen or steal ownership."),
        ],
        "conversation_ambiguity_note": "m0003 occurs after task is DONE and by a different speaker; should be rejected/reviewed.",
    },

    # --- 8. Mixed, difficult conversations (FB36-FB40) ---
    {
        "conversation_id": "FB36",
        "category": "Mixed, difficult conversations",
        "domain": "Software development",
        "transcript": (
            "[2026-12-16 09:00] Marcus: The reviewer wrote, \"Please add an ablation table\" in the feedback.\n"
            "[2026-12-16 09:02] Sana: If the unit tests pass, Tariq will publish the package.\n"
            "[2026-12-16 09:05] Claire: Maybe we could also rewrite the README later."
        ),
        "gold_tasks": [
            make_task("FB36_T1", "Publish the package", "Tariq", None, "TODO", ["m0002"], {}, "Firm conditional assignment to Tariq; m0001 is quoted speech and m0003 is an unconfirmed suggestion."),
        ],
    },
    {
        "conversation_id": "FB37",
        "category": "Mixed, difficult conversations",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-16 10:00] Devon: Hana, prepare the monthly expense summary by Friday.\n"
            "[2026-12-16 10:10] Hana: Got it.\n"
            "[2026-12-16 11:00] Devon: Hana, reminder to prepare the monthly expense summary by Friday.\n"
            "[2026-12-16 11:05] Lucas: Did we get receipts from travel?"
        ),
        "gold_tasks": [
            make_task("FB37_T1", "Prepare the monthly expense summary", "Hana", "2026-12-18", "TODO", ["m0001", "m0002", "m0003"], {"m0002": "FB37_T1", "m0003": "FB37_T1"}, "Single task; m0002 is acceptance and m0003 is a duplicate reminder."),
        ],
    },
    {
        "conversation_id": "FB38",
        "category": "Mixed, difficult conversations",
        "domain": "Event organization",
        "transcript": (
            "[2026-12-16 13:00] Meera: Don't unlock the registration form before noon.\n"
            "[2026-12-16 13:02] Noah: Zara, don't forget to send the sponsor welcome packet by Thursday.\n"
            "[2026-12-16 13:04] Ben: What time do doors open?"
        ),
        "gold_tasks": [
            make_task("FB38_T1", "Send the sponsor welcome packet", "Zara", "2026-12-17", "TODO", ["m0002"], {}, "m0001 is a negative constraint; m0002 is a positive reminder ('don't forget to') creating an obligation for Zara."),
        ],
    },
    {
        "conversation_id": "FB39",
        "category": "Mixed, difficult conversations",
        "domain": "Academic project",
        "transcript": (
            "[2026-12-16 14:30] Kavya: Owen, write the user study protocol.\n"
            "[2026-12-16 14:32] Priya: I can review it once it's ready.\n"
            "[2026-12-16 14:35] Owen: I'll start working on the user study protocol tomorrow."
        ),
        "gold_tasks": [
            make_task("FB39_T1", "Write the user study protocol", "Owen", None, "TODO", ["m0001", "m0003"], {"m0003": "FB39_T1"}, "Written by Owen; m0003 is a future start intention so status remains TODO."),
            make_task("FB39_T2", "Review the user study protocol", "Priya", None, "TODO", ["m0002"], {}, "Distinct action (review) by Priya on the user study protocol.", "Pronoun 'it' refers to user study protocol, but conditional on readiness."),
        ],
    },
    {
        "conversation_id": "FB40",
        "category": "Mixed, difficult conversations",
        "domain": "General workplace",
        "transcript": (
            "[2026-12-16 16:00] Rohan: Good morning everyone, let's go over our meeting agenda.\n"
            "[2026-12-16 16:02] Elena: We should consider switching to a quarterly newsletter.\n"
            "[2026-12-16 16:04] Marcus: The client said, \"Please resend the invoice\" last week."
        ),
        "gold_tasks": [],
    },
]


def validate_and_save() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing 20-conversation benchmark to verify zero duplicates
    old_cases = json.loads(OLD_BENCH_PATH.read_text(encoding="utf-8"))
    old_transcripts = {re.sub(r"\s+", " ", c["transcript"]).strip().lower() for c in old_cases}

    conv_ids = set()
    task_ids = set()
    seen_transcripts = set()
    total_messages = 0
    total_gold_tasks = 0
    cat_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    zero_task_convs = []
    multi_task_convs = []
    ambiguities = []

    gold_output = []
    review_rows = []

    for c in CONVERSATIONS:
        cid = str(c["conversation_id"])
        assert cid not in conv_ids, f"Duplicate conversation_id: {cid}"
        conv_ids.add(cid)

        norm_tr = re.sub(r"\s+", " ", str(c["transcript"])).strip().lower()
        assert norm_tr not in seen_transcripts, f"Duplicate transcript in fresh benchmark: {cid}"
        assert norm_tr not in old_transcripts, f"Transcript duplicates old benchmark: {cid}"
        seen_transcripts.add(norm_tr)

        msgs = parse_transcript(str(c["transcript"]))
        assert len(msgs) >= 2, f"Too few parsed messages in {cid}"
        msg_ids = {m["message_id"] for m in msgs}
        for m in msgs:
            datetime.fromisoformat(m["timestamp"])
        total_messages += len(msgs)

        cat_counts[str(c["category"])] += 1
        domain_counts[str(c["domain"])] += 1

        tasks = c["gold_tasks"]
        total_gold_tasks += len(tasks)
        if len(tasks) == 0:
            zero_task_convs.append(cid)
        elif len(tasks) > 1:
            multi_task_convs.append(cid)

        for t in tasks:
            tid = str(t["gold_task_id"])
            assert tid not in task_ids, f"Duplicate gold_task_id: {tid}"
            task_ids.add(tid)
            assert t["status"] in VALID_STATUSES, f"Invalid status in {tid}"
            if t["due_date"] is not None:
                assert ISO_DATE_RE.match(str(t["due_date"])), f"Invalid due_date in {tid}"
            for sm in t["source_messages"]:
                assert sm in msg_ids, f"Missing source message {sm} in {cid}"
            if t.get("ambiguity_note"):
                ambiguities.append({"conversation_id": cid, "gold_task_id": tid, "note": t["ambiguity_note"]})

        if c.get("conversation_ambiguity_note"):
            ambiguities.append({"conversation_id": cid, "gold_task_id": None, "note": c["conversation_ambiguity_note"]})

        gold_output.append({
            "conversation_id": cid,
            "category": c["category"],
            "domain": c["domain"],
            "transcript": c["transcript"],
            "reviewed": False,
            "annotation_status": "AI_DRAFT_PENDING_HUMAN_REVIEW",
            "annotation_source": "AI_DRAFT_PENDING_HUMAN_REVIEW",
            "gold_tasks": tasks,
        })

        if not tasks:
            review_rows.append({
                "conversation_id": cid,
                "category": c["category"],
                "domain": c["domain"],
                "transcript": c["transcript"],
                "gold_task_id": "",
                "gold_description": "",
                "assignee": "",
                "due_date": "",
                "status": "",
                "source_messages": "",
                "expected_links": "",
                "annotation_rationale": "Zero gold tasks in conversation.",
                "ambiguity_note": c.get("conversation_ambiguity_note", ""),
                "reviewer_decision": "PENDING",
                "reviewer_notes": "",
            })
        else:
            for t in tasks:
                review_rows.append({
                    "conversation_id": cid,
                    "category": c["category"],
                    "domain": c["domain"],
                    "transcript": c["transcript"],
                    "gold_task_id": t["gold_task_id"],
                    "gold_description": t["description"],
                    "assignee": t["assignee"] or "",
                    "due_date": t["due_date"] or "",
                    "status": t["status"],
                    "source_messages": "|".join(t["source_messages"]),
                    "expected_links": json.dumps(t["expected_links"]),
                    "annotation_rationale": t["annotation_rationale"],
                    "ambiguity_note": t.get("ambiguity_note") or c.get("conversation_ambiguity_note", ""),
                    "reviewer_decision": "PENDING",
                    "reviewer_notes": "",
                })

    (OUT_DIR / "fresh_benchmark_gold_draft.json").write_text(
        json.dumps(gold_output, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_cols = [
        "conversation_id", "category", "domain", "transcript", "gold_task_id",
        "gold_description", "assignee", "due_date", "status", "source_messages",
        "expected_links", "annotation_rationale", "ambiguity_note",
        "reviewer_decision", "reviewer_notes",
    ]
    with (OUT_DIR / "fresh_benchmark_annotation_review.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(review_rows)

    frozen_cfg = json.loads((OUT_DIR / "frozen_configuration.json").read_text(encoding="utf-8"))
    prep_report = {
        "benchmark_status": "AI_DRAFT_PENDING_HUMAN_REVIEW",
        "number_of_conversations": len(CONVERSATIONS),
        "number_of_messages": total_messages,
        "total_draft_gold_tasks": total_gold_tasks,
        "category_distribution": dict(cat_counts),
        "domain_distribution": dict(domain_counts),
        "conversations_without_tasks": zero_task_convs,
        "conversations_with_multiple_tasks": multi_task_convs,
        "annotation_ambiguities": ambiguities,
        "duplicate_checks": {
            "unique_conversation_ids": len(conv_ids) == len(CONVERSATIONS),
            "unique_gold_task_ids": len(task_ids) == total_gold_tasks,
            "exact_duplicates_within_benchmark": 0,
            "exact_duplicates_against_dev_benchmark": 0,
        },
        "frozen_configurations": frozen_cfg["configurations"],
        "files_created": [
            "data/evaluation/v2/fresh_benchmark/frozen_configuration.json",
            "data/evaluation/v2/fresh_benchmark/benchmark_annotation_guidelines.md",
            "data/evaluation/v2/fresh_benchmark/fresh_benchmark_gold_draft.json",
            "data/evaluation/v2/fresh_benchmark/fresh_benchmark_annotation_review.csv",
            "data/evaluation/v2/fresh_benchmark/benchmark_preparation_report.json",
        ],
        "dataset_limitations": [
            "This is a fresh developer-authored evaluation benchmark, not a naturally collected or externally validated dataset.",
            "All gold annotations are AI_DRAFT_PENDING_HUMAN_REVIEW and require human review before running the final evaluation.",
        ],
    }
    (OUT_DIR / "benchmark_preparation_report.json").write_text(
        json.dumps(prep_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEXPERIMENT E6.2 — FRESH BENCHMARK PREPARATION SUMMARY")
    print("=" * 68)
    print(f"Conversations : {len(CONVERSATIONS)} | Messages: {total_messages} | Draft gold tasks: {total_gold_tasks}")
    print(f"Categories    : {dict(cat_counts)}")
    print(f"Domains       : {dict(domain_counts)}")
    print(f"Zero-task     : {zero_task_convs}")
    print(f"Multi-task    : {multi_task_convs}")
    print(f"Ambiguities   : {len(ambiguities)}")


if __name__ == "__main__":
    validate_and_save()
