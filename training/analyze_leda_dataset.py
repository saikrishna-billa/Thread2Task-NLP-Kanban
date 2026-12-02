"""Analyze the LEDA (ACL 2023) email dialogue act dataset for Thread2Task V2.

Inspects the primary human-annotated dataset
(Notebook/sodestream-dialogue-annotations.csv), the path-unrolled tagger dataset
(PredictionModel/data/dialog_dataset_for_tagger.csv), and the official JSON
splits (PredictionModel/model/leda_{train,dev,test}.json).

Outputs:
  - data/processed/v2/leda/leda_analysis_report.json
  - data/processed/v2/leda/leda_label_examples.csv
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

LEDA_DIR = Path("data/raw/v2_datasets/leda")
PRIMARY_CSV = LEDA_DIR / "Notebook" / "sodestream-dialogue-annotations.csv"
TAGGER_CSV = LEDA_DIR / "PredictionModel" / "data" / "dialog_dataset_for_tagger.csv"
SPLITS_DIR = LEDA_DIR / "PredictionModel" / "model"

OUTPUT_DIR = Path("data/processed/v2/leda")
OUTPUT_REPORT = OUTPUT_DIR / "leda_analysis_report.json"
OUTPUT_EXAMPLES = OUTPUT_DIR / "leda_label_examples.csv"

# Official two-level hierarchy from PredictionModel/model/train.py & make_prompts.py
LEDA_TAXONOMY: Dict[str, List[str]] = {
    "InformationSeeking": ["Question", "ClarificationElicitation"],
    "InformationProviding": [
        "Answer",
        "Agreement",
        "Disagreement",
        "NeutralResponse",
        "UnderstandingNegative",
        "ContextSetting",
        "ExtensionOfPrevious",
        "FollowOnComment",
        "ProposeAction",
        "StateDecision",
    ],
    "Social": ["Thanking", "Apologising"],
}

LABEL_DEFINITIONS: Dict[str, str] = {
    "InformationProviding": "Top-level: Any type of providing information.",
    "Agreement": "Sub-type of InformationProviding: Agreeing with opinion or accepting a task.",
    "Answer": "Sub-type of InformationProviding: Answering a question.",
    "ContextSetting": "Sub-type of InformationProviding: Providing context before other dialog acts.",
    "Disagreement": "Sub-type of InformationProviding: Disagreeing with opinion or rejecting a task.",
    "ExtensionOfPrevious": "Sub-type of InformationProviding: Natural continuation of the previous segment.",
    "FollowOnComment": "Sub-type of InformationProviding (in data_transformation.py / notebook): Follow-on comment.",
    "NeutralResponse": "Sub-type of InformationProviding: Response without clear agreement or disagreement.",
    "ProposeAction": "Sub-type of InformationProviding: Propose an actionable activity.",
    "StateDecision": "Sub-type of InformationProviding: Explicitly express a decision.",
    "UnderstandingNegative": "Sub-type of InformationProviding: Expressing lack of understanding.",
    "InformationSeeking": "Top-level: Any type of seeking information.",
    "ClarificationElicitation": "Sub-type of InformationSeeking: Expresses need for further elaboration.",
    "Question": "Sub-type of InformationSeeking: Any type of question.",
    "Social": "Top-level: Social acts (thanking, apologizing, etc.).",
    "Thanking": "Sub-type of Social: Conveying thanks.",
    "Apologising": "Sub-type of Social: Expressing apology.",
}


def parse_label_list(raw_labels: object) -> List[str]:
    """Parse a comma-separated label string into deduplicated sorted labels."""
    if pd.isna(raw_labels):
        return []
    parts = [p.strip() for p in str(raw_labels).split(",") if p.strip()]
    return sorted(set(parts))


def parse_raw_label_tokens(raw_labels: object) -> List[str]:
    """Parse a comma-separated label string preserving duplicates."""
    if pd.isna(raw_labels):
        return []
    return [p.strip() for p in str(raw_labels).split(",") if p.strip()]


def normalize_text(text: object) -> str:
    """Normalize text for duplicate and conflict detection."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def compute_text_stats(series: pd.Series) -> Dict[str, float]:
    """Compute character and word length summary statistics for a text series."""
    texts = series.fillna("").astype(str)
    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()
    return {
        "char_min": int(char_lens.min()),
        "char_max": int(char_lens.max()),
        "char_mean": round(float(char_lens.mean()), 2),
        "char_median": float(char_lens.median()),
        "char_p95": float(char_lens.quantile(0.95)),
        "word_min": int(word_lens.min()),
        "word_max": int(word_lens.max()),
        "word_mean": round(float(word_lens.mean()), 2),
        "word_median": float(word_lens.median()),
        "word_p95": float(word_lens.quantile(0.95)),
    }


def analyze_splits_and_leakage(tagger_df: pd.DataFrame) -> Dict[str, object]:
    """Analyze official train/dev/test JSON splits and check for leakage."""
    sid_to_thread = dict(zip(tagger_df["unique_segment_id"], tagger_df["thread_id"]))
    sid_to_draft_thread = dict(
        zip(
            tagger_df["unique_segment_id"],
            zip(tagger_df["draft_id"], tagger_df["thread_id"]),
        )
    )

    split_info: Dict[str, Dict[str, object]] = {}
    split_sids: Dict[str, Set[int]] = {}
    split_threads: Dict[str, Set[int]] = {}
    split_draft_threads: Dict[str, Set[Tuple[str, int]]] = {}
    split_norm_texts: Dict[str, Set[str]] = {}

    for split_name in ["train", "dev", "test"]:
        path = SPLITS_DIR / f"leda_{split_name}.json"
        records = json.load(path.open("r", encoding="utf-8"))
        sids = {int(r["current_segment"]["sid"]) for r in records}
        threads = {sid_to_thread[s] for s in sids if s in sid_to_thread}
        draft_threads = {sid_to_draft_thread[s] for s in sids if s in sid_to_draft_thread}
        norm_texts = {
            normalize_text(r["current_segment"]["content"])
            for r in records
            if normalize_text(r["current_segment"]["content"])
        }
        with_context = sum(1 for r in records if r.get("context_segments"))

        split_sids[split_name] = sids
        split_threads[split_name] = threads
        split_draft_threads[split_name] = draft_threads
        split_norm_texts[split_name] = norm_texts
        split_info[split_name] = {
            "num_examples": len(records),
            "unique_sids": len(sids),
            "unique_thread_ids": len(threads),
            "unique_draft_thread_pairs": len(draft_threads),
            "examples_with_context": with_context,
        }

    pairs = [("train", "dev"), ("train", "test"), ("dev", "test")]
    leakage = {
        "sid_overlap": {f"{a}__{b}": len(split_sids[a] & split_sids[b]) for a, b in pairs},
        "thread_id_overlap": {
            f"{a}__{b}": len(split_threads[a] & split_threads[b]) for a, b in pairs
        },
        "draft_thread_overlap": {
            f"{a}__{b}": len(split_draft_threads[a] & split_draft_threads[b])
            for a, b in pairs
        },
        "normalized_text_overlap": {
            f"{a}__{b}": len(split_norm_texts[a] & split_norm_texts[b]) for a, b in pairs
        },
    }

    return {"splits": split_info, "leakage_checks": leakage}


def extract_representative_examples(
    df: pd.DataFrame, all_labels: List[str], max_per_label: int = 10
) -> List[Dict[str, object]]:
    """Extract up to max_per_label representative examples per original label."""
    # Build lookup for antecedent context within each (draft_id, thread_id)
    seg_lookup: Dict[Tuple[str, int, int], Dict[str, object]] = {}
    for _, row in df.iterrows():
        key = (str(row["draft_id"]), int(row["thread_id"]), int(row["segment_id"]))
        seg_lookup[key] = {
            "content": "" if pd.isna(row["content"]) else str(row["content"]),
            "address": "" if pd.isna(row["address"]) else str(row["address"]),
        }

    examples: List[Dict[str, object]] = []
    for label in all_labels:
        matching = df[df["parsed_labels"].apply(lambda labs: label in labs)]
        # Prefer non-empty, informative examples (at least 20 chars if available)
        substantial = matching[matching["content"].fillna("").str.strip().str.len() >= 20]
        pool = substantial if len(substantial) >= max_per_label else matching
        selected = pool.head(max_per_label)

        for _, row in selected.iterrows():
            ant_id = int(row["antecedent_segment_id"]) if pd.notna(row["antecedent_segment_id"]) else -1
            ant_key = (str(row["draft_id"]), int(row["thread_id"]), ant_id)
            ant_info = seg_lookup.get(ant_key, {"content": "", "address": ""})

            examples.append(
                {
                    "target_label": label,
                    "all_labels": ",".join(row["parsed_labels"]),
                    "draft_id": row["draft_id"],
                    "thread_id": int(row["thread_id"]),
                    "segment_id": int(row["segment_id"]),
                    "message_id": "" if pd.isna(row["message_id"]) else str(row["message_id"]),
                    "speaker_address": "" if pd.isna(row["address"]) else str(row["address"]),
                    "is_author": "" if pd.isna(row["is_author"]) else row["is_author"],
                    "date": "" if pd.isna(row["date"]) else str(row["date"]),
                    "antecedent_segment_id": ant_id,
                    "antecedent_speaker": ant_info["address"],
                    "antecedent_text": ant_info["content"],
                    "text": "" if pd.isna(row["content"]) else str(row["content"]),
                }
            )
    return examples


def analyze_leda() -> Dict[str, object]:
    """Run full LEDA dataset analysis and write JSON report and CSV examples."""
    df = pd.read_csv(PRIMARY_CSV)
    tagger_df = pd.read_csv(TAGGER_CSV)

    df["parsed_labels"] = df["labels"].apply(parse_label_list)
    df["raw_label_tokens"] = df["labels"].apply(parse_raw_label_tokens)
    df["norm_text"] = df["content"].apply(normalize_text)
    df["label_signature"] = df["parsed_labels"].apply(lambda x: "|".join(x))

    # Counts & basic structure
    total_samples = len(df)
    unique_draft_threads = int(df[["draft_id", "thread_id"]].drop_duplicates().shape[0])
    unique_thread_ids = int(df["thread_id"].nunique())
    unique_messages = int(df["message_id"].nunique())
    unique_drafts = int(df["draft_id"].nunique())

    # Label distribution (deduplicated per sample)
    label_counts: Counter[str] = Counter()
    labels_per_sample: Counter[int] = Counter()
    cooccurrence_counts: Counter[str] = Counter()
    samples_with_duplicate_raw_labels = 0

    for raw_toks, labs in zip(df["raw_label_tokens"], df["parsed_labels"]):
        if len(raw_toks) != len(labs):
            samples_with_duplicate_raw_labels += 1
        labels_per_sample[len(labs)] += 1
        for lab in labs:
            label_counts[lab] += 1
        for a, b in combinations(labs, 2):
            cooccurrence_counts[f"{a} + {b}"] += 1

    # Missing values & empty text
    missing_values = {col: int(df[col].isna().sum()) for col in df.columns if col not in {"parsed_labels", "raw_label_tokens", "norm_text", "label_signature"}}
    empty_text_count = int((df["norm_text"] == "").sum())

    # Duplicates and conflicting labels on identical normalized text
    non_empty = df[df["norm_text"] != ""]
    dup_text_rows = int(non_empty.duplicated(subset=["norm_text"], keep=False).sum())
    dup_text_unique_strings = int(
        non_empty.groupby("norm_text").filter(lambda g: len(g) > 1)["norm_text"].nunique()
    )
    conflicting_texts = (
        non_empty.groupby("norm_text")["label_signature"]
        .nunique()
        .loc[lambda s: s > 1]
    )
    conflicting_label_unique_texts = int(len(conflicting_texts))
    conflicting_label_rows = int(
        non_empty[non_empty["norm_text"].isin(conflicting_texts.index)].shape[0]
    )

    # Text length stats
    text_stats = compute_text_stats(df["content"])

    # Splits & leakage
    split_analysis = analyze_splits_and_leakage(tagger_df)

    # Thread2Task suitability mapping assessment (without modifying/mapping data)
    thread2task_assessment = {
        "Explicit requests": {
            "support": "partial_indirect",
            "details": "No dedicated explicit-request label. Requests may appear under ProposeAction, Question, or ClarificationElicitation.",
        },
        "Task assignments": {
            "support": "not_supported",
            "details": "No assignee/ownership or task-assignment label exists; ProposeAction covers general proposals in IETF standards discussions.",
        },
        "Personal commitments": {
            "support": "partial_indirect",
            "details": "No commitment/promise label. Self-commitments are occasionally expressed inside Agreement or ProposeAction.",
        },
        "Suggestions": {
            "support": "direct",
            "details": f"Directly supported by ProposeAction ({label_counts['ProposeAction']} samples), defined as 'Propose an actionable activity'.",
        },
        "Acceptance": {
            "support": "direct",
            "details": f"Directly supported by Agreement ({label_counts['Agreement']} samples), defined as 'Agreeing with opinion or accepting a task'.",
        },
        "Rejection": {
            "support": "direct",
            "details": f"Directly supported by Disagreement ({label_counts['Disagreement']} samples), defined as 'Disagreeing with opinion or rejecting a task'.",
        },
        "Decisions": {
            "support": "direct",
            "details": f"Directly supported by StateDecision ({label_counts['StateDecision']} samples), defined as 'Explicitly express a decision'.",
        },
        "Task progress": {
            "support": "not_supported",
            "details": "No label for reporting ongoing task progress; such updates fall into generic InformationProviding.",
        },
        "Task completion": {
            "support": "not_supported",
            "details": "No label for task completion; completed work is undifferentiated inside InformationProviding or Answer.",
        },
        "Cancellation": {
            "support": "not_supported",
            "details": "No label for task cancellation.",
        },
        "Non-actionable information": {
            "support": "direct",
            "details": "Directly supported by InformationProviding, ContextSetting, Answer, NeutralResponse, Social, Thanking, Apologising, etc.",
        },
    }

    report = {
        "dataset_files": {
            "primary_annotated_csv": str(PRIMARY_CSV),
            "tagger_path_unrolled_csv": str(TAGGER_CSV),
            "tagger_csv_rows": int(len(tagger_df)),
            "tagger_csv_unique_segments": int(tagger_df["unique_segment_id"].nunique()),
            "official_splits_dir": str(SPLITS_DIR),
        },
        "dataset_summary": {
            "total_annotated_samples": total_samples,
            "unique_draft_thread_pairs": unique_draft_threads,
            "unique_thread_ids_raw": unique_thread_ids,
            "unique_drafts": unique_drafts,
            "unique_email_messages": unique_messages,
            "is_human_annotated": True,
            "is_multilabel": True,
            "has_speaker_metadata": True,
            "speaker_metadata_columns": ["address", "is_author", "is_wg_chair"],
            "has_conversational_context": True,
            "context_columns": ["thread_id", "antecedent_segment_id", "relation", "date"],
            "number_of_unique_labels": len(label_counts),
        },
        "taxonomy": LEDA_TAXONOMY,
        "label_definitions": LABEL_DEFINITIONS,
        "label_distribution": dict(
            sorted(label_counts.items(), key=lambda x: (-x[1], x[0]))
        ),
        "labels_per_sample_distribution": {
            str(k): v for k, v in sorted(labels_per_sample.items())
        },
        "samples_with_duplicate_raw_label_tokens": samples_with_duplicate_raw_labels,
        "top_label_cooccurrences": dict(cooccurrence_counts.most_common(30)),
        "data_quality": {
            "missing_values_per_column": missing_values,
            "empty_text_samples": empty_text_count,
            "duplicate_normalized_text_rows": dup_text_rows,
            "duplicate_normalized_text_unique_strings": dup_text_unique_strings,
            "conflicting_label_unique_texts": conflicting_label_unique_texts,
            "conflicting_label_rows": conflicting_label_rows,
        },
        "text_length_statistics": text_stats,
        "official_splits_and_leakage": split_analysis,
        "thread2task_suitability_assessment": thread2task_assessment,
    }

    all_labels = sorted(label_counts.keys())
    examples = extract_representative_examples(df, all_labels, max_per_label=10)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_REPORT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    example_cols = [
        "target_label",
        "all_labels",
        "draft_id",
        "thread_id",
        "segment_id",
        "message_id",
        "speaker_address",
        "is_author",
        "date",
        "antecedent_segment_id",
        "antecedent_speaker",
        "antecedent_text",
        "text",
    ]
    with OUTPUT_EXAMPLES.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=example_cols)
        writer.writeheader()
        writer.writerows(examples)

    return report


def print_summary(report: Dict[str, object]) -> None:
    """Print a concise terminal summary of the LEDA analysis."""
    ds = report["dataset_summary"]  # type: ignore[assignment]
    dq = report["data_quality"]  # type: ignore[assignment]
    ts = report["text_length_statistics"]  # type: ignore[assignment]
    sp = report["official_splits_and_leakage"]  # type: ignore[assignment]

    print("\nLEDA DATASET ANALYSIS SUMMARY")
    print("=" * 64)
    print(f"Total annotated samples  : {ds['total_annotated_samples']}")
    print(f"Unique threads (draft+id): {ds['unique_draft_thread_pairs']} (raw thread_id: {ds['unique_thread_ids_raw']})")
    print(f"Unique email messages    : {ds['unique_email_messages']}")
    print(f"Unique labels            : {ds['number_of_unique_labels']} (multilabel={ds['is_multilabel']})")
    print(f"Duplicate raw label rows : {report['samples_with_duplicate_raw_label_tokens']}")
    print(f"Empty text samples       : {dq['empty_text_samples']}")
    print(f"Duplicate text rows      : {dq['duplicate_normalized_text_rows']} ({dq['duplicate_normalized_text_unique_strings']} unique)")
    print(f"Conflicting text labels  : {dq['conflicting_label_unique_texts']} unique texts ({dq['conflicting_label_rows']} rows)")
    print(f"Text length (words)      : min={ts['word_min']}, median={ts['word_median']}, mean={ts['word_mean']}, p95={ts['word_p95']}, max={ts['word_max']}")
    print(f"Split thread leakage     : {sp['leakage_checks']['draft_thread_overlap']}")
    print(f"Split norm-text overlap  : {sp['leakage_checks']['normalized_text_overlap']}")

    print("\nOriginal label distribution (deduplicated per sample):")
    total = int(ds["total_annotated_samples"])
    for label, count in report["label_distribution"].items():  # type: ignore[union-attr]
        pct = 100.0 * int(count) / total
        print(f"  {label:<28} {count:>6} ({pct:5.2f}%)")


if __name__ == "__main__":
    analysis_report = analyze_leda()
    print_summary(analysis_report)
