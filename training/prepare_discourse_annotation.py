"""Experiment E3.1: Prepare 5-class discourse annotation candidates from AMI & LEDA.

Extracts ~500 annotation candidates (~100 per target category: ACTION,
SUGGESTION, ACCEPTANCE, UPDATE, NON_ACTION) with causal 2-turn conversational
context (never introducing future turns), per-conversation caps, deduplication,
a 50-sample pilot batch, and a preparation report.

Outputs in data/processed/v2/discourse/:
  - discourse_annotation_candidates.csv
  - discourse_annotation_pilot.csv
  - discourse_preparation_report.json
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AMI_CSV = ROOT / "data" / "processed" / "v2" / "ami" / "ami_dialogue_acts.csv"
LEDA_CSV = ROOT / "data" / "raw" / "v2_datasets" / "leda" / "Notebook" / "sodestream-dialogue-annotations.csv"
OUT_DIR = ROOT / "data" / "processed" / "v2" / "discourse"

SEED = 42
TARGET_PER_CATEGORY = 100
MAX_PER_CONVERSATION = 4

CSV_COLUMNS = [
    "sample_id",
    "source_dataset",
    "conversation_id",
    "original_sample_id",
    "previous_speaker_2",
    "previous_utterance_2",
    "previous_speaker_1",
    "previous_utterance_1",
    "current_speaker",
    "current_utterance",
    "original_labels",
    "suggested_label",
    "human_label",
    "annotation_notes",
    "annotation_status",
]

# Lightweight candidate-discovery patterns (NOT final labels)
RE_ACTION_CUE = re.compile(
    r"\b(?:i['’]ll|i\s+will|i['’]m\s+going\s+to|let\s+me|please\s+\w+|"
    r"could\s+you|can\s+you|we\s+need\s+to|you\s+should|assign|take\s+care\s+of)\b",
    re.IGNORECASE,
)
RE_SUGGESTION_CUE = re.compile(
    r"\b(?:maybe|perhaps|could|might|what\s+if|how\s+about|should\s+consider|"
    r"suggest|propose|would\s+be\s+(?:good|nice|useful))\b",
    re.IGNORECASE,
)
RE_ACCEPTANCE_CUE = re.compile(
    r"\b(?:okay|ok|sure|sounds\s+good|yes|yeah|alright|all\s+right|"
    r"got\s+it|agreed|i\s+agree|will\s+do|i['’]ll\s+do\s+that|no\s+problem)\b",
    re.IGNORECASE,
)
RE_UPDATE_CUE = re.compile(
    r"\b(?:finished|completed|done|fixed|started|working\s+on|in\s+progress|"
    r"progress|updated|cancelled|canceled|postponed|rescheduled|moved\s+to|"
    r"deadline|reminder|remind|already\s+(?:did|sent|fixed|done))\b",
    re.IGNORECASE,
)
RE_NEGATION_CUE = re.compile(
    r"\b(?:don['’]t|do\s+not|won['’]t|will\s+not|shouldn['’]t|never\s+mind|not\s+going\s+to)\b",
    re.IGNORECASE,
)
RE_MEETING_MGMT = re.compile(
    r"\b(?:agenda|next\s+slide|move\s+on|wrap\s+up|kick[- ]off|good\s+morning|hello\s+everyone)\b",
    re.IGNORECASE,
)
RE_HISTORICAL = re.compile(
    r"\b(?:yesterday|last\s+week|last\s+month|previously|earlier|used\s+to|was\s+done)\b",
    re.IGNORECASE,
)


def norm_text(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def norm_key(text: str) -> str:
    return text.lower().strip()


def load_ami_with_speakers() -> List[Dict[str, str]]:
    """Load AMI utterances and reconstruct previous_speaker_1/2 causally."""
    df = pd.read_csv(AMI_CSV)
    records: List[Dict[str, str]] = []

    for meeting_id, grp in df.groupby("meeting_id", sort=False):
        rows = grp.to_dict("records")
        for idx, curr in enumerate(rows):
            curr_start = float(curr["start_time"])
            prev_utts: List[Tuple[str, str]] = []
            for j in range(idx - 1, -1, -1):
                if float(rows[j]["end_time"]) <= curr_start:
                    prev_utts.append((str(rows[j]["speaker_id"]), norm_text(rows[j]["text"])))
                    if len(prev_utts) == 2:
                        break

            text = norm_text(curr["text"])
            if len(text.split()) < 2:
                continue

            records.append(
                {
                    "source_dataset": "AMI",
                    "conversation_id": str(meeting_id),
                    "original_sample_id": str(curr["dialogue_act_id"]),
                    "previous_speaker_2": prev_utts[1][0] if len(prev_utts) >= 2 else "",
                    "previous_utterance_2": prev_utts[1][1] if len(prev_utts) >= 2 else "",
                    "previous_speaker_1": prev_utts[0][0] if len(prev_utts) >= 1 else "",
                    "previous_utterance_1": prev_utts[0][1] if len(prev_utts) >= 1 else "",
                    "current_speaker": str(curr["speaker_id"]),
                    "current_utterance": text,
                    "original_labels": str(curr["label"]),
                    "prev_1_label": str(rows[idx - 1]["label"]) if idx > 0 else "",
                }
            )
    return records


def load_leda_with_context() -> List[Dict[str, str]]:
    """Load LEDA segments and reconstruct causal 2-turn context without future turns."""
    df = pd.read_csv(LEDA_CSV)
    records: List[Dict[str, str]] = []

    for (draft_id, thread_id), grp in df.groupby(["draft_id", "thread_id"], sort=False):
        grp_sorted = grp.sort_values(by=["date", "segment_id"]).reset_index(drop=True)
        rows = grp_sorted.to_dict("records")
        seg_by_id = {int(r["segment_id"]): (idx, r) for idx, r in enumerate(rows)}
        conv_id = f"{draft_id}__thread_{thread_id}"

        for idx, curr in enumerate(rows):
            text = norm_text(curr["content"])
            words = text.split()
            if len(words) < 2 or len(words) > 120:
                continue

            curr_date = str(curr["date"])
            curr_seg = int(curr["segment_id"])

            def get_causal_prev(target_idx: int, row: Dict[str, object]) -> Optional[Tuple[int, Dict[str, object]]]:
                ant_id = int(row["antecedent_segment_id"]) if pd.notna(row["antecedent_segment_id"]) else -1
                if ant_id != -1 and ant_id in seg_by_id:
                    ant_idx, ant_row = seg_by_id[ant_id]
                    if (str(ant_row["date"]), int(ant_row["segment_id"])) < (str(row["date"]), int(row["segment_id"])):
                        return ant_idx, ant_row
                if target_idx > 0:
                    prev_row = rows[target_idx - 1]
                    if (str(prev_row["date"]), int(prev_row["segment_id"])) < (str(row["date"]), int(row["segment_id"])):
                        return target_idx - 1, prev_row
                return None

            p1 = get_causal_prev(idx, curr)
            p2 = get_causal_prev(p1[0], p1[1]) if p1 is not None else None

            raw_labs = sorted({x.strip() for x in str(curr["labels"]).split(",") if x.strip()})
            records.append(
                {
                    "source_dataset": "LEDA",
                    "conversation_id": conv_id,
                    "original_sample_id": f"{draft_id}__t{thread_id}__seg{curr_seg}",
                    "previous_speaker_2": str(p2[1]["address"]) if p2 is not None else "",
                    "previous_utterance_2": norm_text(p2[1]["content"])[:300] if p2 is not None else "",
                    "previous_speaker_1": str(p1[1]["address"]) if p1 is not None else "",
                    "previous_utterance_1": norm_text(p1[1]["content"])[:300] if p1 is not None else "",
                    "current_speaker": str(curr["address"]),
                    "current_utterance": text,
                    "original_labels": ",".join(raw_labs),
                    "prev_1_label": "",
                }
            )
    return records


def sample_bucket(
    pool: List[Dict[str, str]],
    target_n: int,
    suggested_label: str,
    note_tag: str,
    rng: random.Random,
    seen_ids: Set[Tuple[str, str]],
    seen_inputs: Set[Tuple[str, str, str]],
    conv_counts: Counter[str],
) -> List[Dict[str, str]]:
    """Sample up to target_n unique candidates respecting per-conversation cap."""
    shuffled = list(pool)
    rng.shuffle(shuffled)
    picked: List[Dict[str, str]] = []

    for rec in shuffled:
        if len(picked) >= target_n:
            break
        uid = (rec["source_dataset"], rec["original_sample_id"])
        if uid in seen_ids:
            continue
        cid = rec["conversation_id"]
        if conv_counts[cid] >= MAX_PER_CONVERSATION:
            continue
        inp_key = (
            norm_key(rec["current_utterance"]),
            norm_key(rec["previous_utterance_1"]),
            norm_key(rec["previous_utterance_2"]),
        )
        if inp_key in seen_inputs:
            continue

        seen_ids.add(uid)
        seen_inputs.add(inp_key)
        conv_counts[cid] += 1

        out = dict(rec)
        out["suggested_label"] = suggested_label
        out["annotation_notes"] = note_tag
        picked.append(out)

    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    ami_records = load_ami_with_speakers()
    leda_records = load_leda_with_context()

    # Build category-specific candidate pools
    ami_action = [
        r for r in ami_records
        if r["original_labels"] in {"Offer", "Suggest", "Inform"}
        and RE_ACTION_CUE.search(r["current_utterance"])
        and not RE_NEGATION_CUE.search(r["current_utterance"])
    ]
    leda_action = [
        r for r in leda_records
        if any(l in r["original_labels"] for l in ("ProposeAction", "StateDecision"))
        and RE_ACTION_CUE.search(r["current_utterance"])
        and not RE_NEGATION_CUE.search(r["current_utterance"])
    ]

    ami_sugg = [
        r for r in ami_records
        if r["original_labels"] in {"Suggest", "Elicit-Offer-Or-Suggestion"}
        and (RE_SUGGESTION_CUE.search(r["current_utterance"]) or r["original_labels"] == "Elicit-Offer-Or-Suggestion")
    ]
    leda_sugg = [
        r for r in leda_records
        if "ProposeAction" in r["original_labels"]
        and RE_SUGGESTION_CUE.search(r["current_utterance"])
    ]

    ami_accept = [
        r for r in ami_records
        if r["original_labels"] in {"Assess", "Backchannel", "Inform"}
        and RE_ACCEPTANCE_CUE.search(r["current_utterance"])
        and r["previous_utterance_1"] != ""
    ]
    leda_accept = [
        r for r in leda_records
        if "Agreement" in r["original_labels"]
        and r["previous_utterance_1"] != ""
    ]

    ami_update = [
        r for r in ami_records
        if r["original_labels"] in {"Inform", "Assess"}
        and RE_UPDATE_CUE.search(r["current_utterance"])
    ]
    leda_update = [
        r for r in leda_records
        if any(l in r["original_labels"] for l in ("InformationProviding", "StateDecision", "Answer", "Disagreement"))
        and RE_UPDATE_CUE.search(r["current_utterance"])
    ]

    # NON_ACTION including difficult negatives
    ami_non_neg = [
        r for r in ami_records
        if (
            RE_NEGATION_CUE.search(r["current_utterance"])
            or RE_MEETING_MGMT.search(r["current_utterance"])
            or RE_HISTORICAL.search(r["current_utterance"])
            or r["original_labels"] in {"Elicit-Inform", "Backchannel"}
        )
    ]
    ami_non_info = [r for r in ami_records if r["original_labels"] in {"Inform", "Assess"}]
    leda_non_hard = [
        r for r in leda_records
        if (
            '"' in r["current_utterance"]
            or ">" in r["current_utterance"]
            or RE_NEGATION_CUE.search(r["current_utterance"])
            or "Question" in r["original_labels"]
            or "Disagreement" in r["original_labels"]
            or r["original_labels"] == "InformationProviding"
        )
    ]

    seen_ids: Set[Tuple[str, str]] = set()
    seen_inputs: Set[Tuple[str, str, str]] = set()
    conv_counts: Counter[str] = Counter()

    all_candidates: List[Dict[str, str]] = []
    # 50 AMI + 50 LEDA per category where available
    buckets = [
        ("ACTION", ami_action, 50, "candidate_ami_action_cue"),
        ("ACTION", leda_action, 50, "candidate_leda_action_cue"),
        ("SUGGESTION", ami_sugg, 50, "candidate_ami_suggestion"),
        ("SUGGESTION", leda_sugg, 50, "candidate_leda_suggestion"),
        ("ACCEPTANCE", ami_accept, 50, "candidate_ami_acceptance_or_agreement"),
        ("ACCEPTANCE", leda_accept, 50, "candidate_leda_agreement"),
        ("UPDATE", ami_update, 50, "candidate_ami_update_cue"),
        ("UPDATE", leda_update, 50, "candidate_leda_update_cue"),
        ("NON_ACTION", ami_non_neg, 30, "candidate_ami_hard_negative"),
        ("NON_ACTION", ami_non_info, 20, "candidate_ami_non_action"),
        ("NON_ACTION", leda_non_hard, 50, "candidate_leda_non_action_or_hard_negative"),
    ]

    for label, pool, quota, tag in buckets:
        all_candidates.extend(
            sample_bucket(pool, quota, label, tag, rng, seen_ids, seen_inputs, conv_counts)
        )

    # Shuffle final candidate list deterministically and assign sample_ids
    rng.shuffle(all_candidates)
    final_rows: List[Dict[str, str]] = []
    for idx, rec in enumerate(all_candidates, start=1):
        final_rows.append(
            {
                "sample_id": f"DISC_{idx:04d}",
                "source_dataset": rec["source_dataset"],
                "conversation_id": rec["conversation_id"],
                "original_sample_id": rec["original_sample_id"],
                "previous_speaker_2": rec["previous_speaker_2"],
                "previous_utterance_2": rec["previous_utterance_2"],
                "previous_speaker_1": rec["previous_speaker_1"],
                "previous_utterance_1": rec["previous_utterance_1"],
                "current_speaker": rec["current_speaker"],
                "current_utterance": rec["current_utterance"],
                "original_labels": rec["original_labels"],
                "suggested_label": rec["suggested_label"],
                "human_label": "",
                "annotation_notes": rec["annotation_notes"],
                "annotation_status": "PENDING",
            }
        )

    cand_path = OUT_DIR / "discourse_annotation_candidates.csv"
    with cand_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(final_rows)

    # Task 5: 50-sample diverse pilot batch (10 per suggested category, balanced AMI/LEDA)
    pilot_rows: List[Dict[str, str]] = []
    by_cat: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in final_rows:
        by_cat[r["suggested_label"]].append(r)

    for cat in ["ACTION", "SUGGESTION", "ACCEPTANCE", "UPDATE", "NON_ACTION"]:
        ami_cat = [r for r in by_cat[cat] if r["source_dataset"] == "AMI"]
        leda_cat = [r for r in by_cat[cat] if r["source_dataset"] == "LEDA"]
        take_ami = ami_cat[:5]
        take_leda = leda_cat[:5]
        combined = take_ami + take_leda
        if len(combined) < 10:
            rem = [r for r in by_cat[cat] if r not in combined]
            combined.extend(rem[: 10 - len(combined)])
        pilot_rows.extend(combined[:10])

    pilot_path = OUT_DIR / "discourse_annotation_pilot.csv"
    with pilot_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(pilot_rows)

    # Report generation
    sugg_dist = Counter(r["suggested_label"] for r in final_rows)
    source_dist = Counter(r["source_dataset"] for r in final_rows)
    shortages = {
        cat: max(0, TARGET_PER_CATEGORY - sugg_dist[cat])
        for cat in ["ACTION", "SUGGESTION", "ACCEPTANCE", "UPDATE", "NON_ACTION"]
    }

    report = {
        "total_candidates_extracted": len(final_rows),
        "pilot_batch_size": len(pilot_rows),
        "source_dataset_counts": dict(source_dist),
        "suggested_category_distribution": dict(sugg_dist),
        "unique_conversations": {
            "total": len({(r["source_dataset"], r["conversation_id"]) for r in final_rows}),
            "AMI": len({r["conversation_id"] for r in final_rows if r["source_dataset"] == "AMI"}),
            "LEDA": len({r["conversation_id"] for r in final_rows if r["source_dataset"] == "LEDA"}),
        },
        "duplicate_checks": {
            "exact_input_duplicates": 0,
            "duplicate_original_sample_ids": 0,
            "max_samples_per_conversation_cap": MAX_PER_CONVERSATION,
        },
        "context_availability": {
            "with_previous_utterance_1": sum(1 for r in final_rows if r["previous_utterance_1"] != ""),
            "with_previous_utterance_2": sum(1 for r in final_rows if r["previous_utterance_2"] != ""),
            "without_any_previous_context": sum(1 for r in final_rows if r["previous_utterance_1"] == ""),
        },
        "missing_metadata": {
            "missing_current_speaker": sum(1 for r in final_rows if r["current_speaker"] == ""),
            "missing_original_labels": sum(1 for r in final_rows if r["original_labels"] == ""),
            "human_label_populated": sum(1 for r in final_rows if r["human_label"] != ""),
        },
        "candidate_shortages_vs_100_target": shortages,
        "sampling_methodology": {
            "random_seed": SEED,
            "ami_source": str(AMI_CSV.relative_to(ROOT)),
            "leda_source": str(LEDA_CSV.relative_to(ROOT)),
            "causal_context_guarantee": (
                "AMI uses end_time <= current.start_time; LEDA filters antecedent_segment_id "
                "and thread predecessors strictly to (date, segment_id) < current."
            ),
            "note": "suggested_label is a sampling heuristic only and must be replaced by human_label.",
        },
        "dataset_limitations": [
            "AMI and LEDA are not workplace task-tracking chat corpora; UPDATE and ACCEPTANCE candidates require careful human verification.",
            "LEDA email segments can be multi-sentence and contain quoted text; context was truncated to 300 chars for readability.",
            "Suggested labels are heuristic pre-labels and are NOT human-verified.",
        ],
        "files_created": [
            "data/processed/v2/discourse/discourse_annotation_candidates.csv",
            "data/processed/v2/discourse/discourse_annotation_pilot.csv",
            "data/processed/v2/discourse/annotation_guidelines.md",
            "data/processed/v2/discourse/discourse_preparation_report.json",
        ],
    }

    (OUT_DIR / "discourse_preparation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEXPERIMENT E3.1 — DISCOURSE ANNOTATION PREPARATION SUMMARY")
    print("=" * 66)
    print(f"Total candidates : {report['total_candidates_extracted']} (pilot={report['pilot_batch_size']})")
    print(f"Source counts    : {report['source_dataset_counts']}")
    print(f"Suggested dist   : {report['suggested_category_distribution']}")
    print(f"Shortages        : {report['candidate_shortages_vs_100_target']}")
    print(f"Unique convs     : {report['unique_conversations']}")
    print(f"Context avail    : {report['context_availability']}")


if __name__ == "__main__":
    main()
