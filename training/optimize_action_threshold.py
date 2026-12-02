"""Experiment E1: Optimize and evaluate the binary DistilBERT action-item threshold.

Loads the preserved baseline checkpoint (models/action_classifier), caches
batched GPU probabilities on data/processed/val.csv and data/processed/test.csv,
sweeps thresholds 0.10..0.95 (step 0.05) on validation data, freezes selected
thresholds, evaluates them on test.csv without further tuning, and runs the
existing end-to-end conversation evaluation for 0.50 and the frozen thresholds.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from action_pipeline import ActionPipeline
from evaluation.evaluate_end_to_end import GOLD_PATH, compute_prf, evaluate_case

MODEL_DIR = ROOT / "models" / "action_classifier"
VAL_PATH = ROOT / "data" / "processed" / "val.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "threshold_optimization"

LABEL_TO_ID = {"NONE": 0, "ACTION_ITEM": 1}
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(18)]


def load_split(path: Path) -> pd.DataFrame:
    """Load and validate a processed binary action-item split."""
    df = pd.read_csv(path)
    required = {"sentence", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns in {path}")
    df = df.dropna(subset=["sentence", "label"]).copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["sentence"] != "") & df["label"].isin(LABEL_TO_ID)].copy()
    df["label_id"] = df["label"].map(LABEL_TO_ID)
    return df.reset_index(drop=True)


def predict_action_probabilities(
    sentences: List[str],
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    device: torch.device,
    action_id: int,
    batch_size: int = 32,
    max_length: int = 96,
) -> np.ndarray:
    """Run batched inference once and return P(ACTION_ITEM) for each sentence."""
    probs_all: List[float] = []
    model.eval()
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)[:, action_id]
        probs_all.extend(probs.cpu().tolist())
    return np.asarray(probs_all, dtype=np.float64)


def compute_threshold_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, object]:
    """Compute binary classification metrics for a given probability threshold."""
    y_pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    return {
        "threshold": threshold,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_sweep(y_true: np.ndarray, probs: np.ndarray) -> List[Dict[str, object]]:
    """Evaluate all configured thresholds on cached probabilities."""
    return [compute_threshold_metrics(y_true, probs, t) for t in THRESHOLDS]


def select_validation_thresholds(
    val_results: List[Dict[str, object]],
) -> Dict[str, Optional[Dict[str, object]]]:
    """Select best-F1 and recall-constrained best-precision thresholds on val."""
    baseline = next(r for r in val_results if r["threshold"] == 0.50)
    baseline_recall = float(baseline["recall"])

    best_f1 = max(
        val_results,
        key=lambda r: (
            float(r["f1"]),
            float(r["precision"]),
            -abs(float(r["threshold"]) - 0.50),
        ),
    )

    feasible = [r for r in val_results if float(r["recall"]) >= baseline_recall]
    best_prec_rc = (
        max(
            feasible,
            key=lambda r: (
                float(r["precision"]),
                float(r["f1"]),
                float(r["threshold"]),
            ),
        )
        if feasible
        else None
    )

    return {
        "baseline_0.50": baseline,
        "best_f1": best_f1,
        "best_precision_recall_ge_baseline": best_prec_rc,
    }


def write_sweep_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    """Write threshold sweep metrics to CSV."""
    cols = ["threshold", "precision", "recall", "f1", "accuracy", "tp", "tn", "fp", "fn"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def run_end_to_end_for_threshold(
    threshold: float, cases: List[Dict[str, object]], out_path: Path
) -> Dict[str, object]:
    """Run existing end-to-end evaluation with a given ActionPipeline threshold."""
    pipeline = ActionPipeline(threshold=threshold)
    per_conv = [evaluate_case(case, pipeline) for case in cases]

    tp = sum(int(r["tp"]) for r in per_conv)
    fp = sum(int(r["fp"]) for r in per_conv)
    fn = sum(int(r["fn"]) for r in per_conv)
    comparisons = [c for r in per_conv for c in r["comparisons"]]

    attr_metrics: Dict[str, Optional[float]] = {}
    for name in ["assignee_correct", "deadline_correct", "status_correct"]:
        correct = sum(bool(c[name]) for c in comparisons)
        attr_metrics[name.replace("_correct", "_accuracy")] = (
            round(correct / len(comparisons), 4) if comparisons else None
        )

    report = {
        "experiment": "E1_threshold_optimization",
        "action_threshold": threshold,
        "evaluation_type": "starter_conversation_benchmark_dev_only",
        "gold_annotation_status": "REQUIRES_HUMAN_REVIEW",
        "matching_method": "normalized token F1 >= 0.50",
        "total_conversations": len(cases),
        "total_gold_tasks": sum(len(c["gold_tasks"]) for c in cases),
        "total_predicted_tasks": sum(int(r["predicted_count"]) for r in per_conv),
        "task_detection": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "matched_task_attributes": {
            "matched_tasks": len(comparisons),
            **attr_metrics,
        },
        "per_conversation": per_conv,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info: Dict[str, object] = {"cuda_available": torch.cuda.is_available(), "device": str(device)}
    if torch.cuda.is_available():
        gpu_info["gpu_name"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats(0)

    train_df = load_split(TRAIN_PATH)
    val_df = load_split(VAL_PATH)
    test_df = load_split(TEST_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    action_id = int(model.config.label2id["ACTION_ITEM"])

    # Cached single-pass batched inference on val and test
    val_probs = predict_action_probabilities(
        val_df["sentence"].tolist(), model, tokenizer, device, action_id
    )
    test_probs = predict_action_probabilities(
        test_df["sentence"].tolist(), model, tokenizer, device, action_id
    )

    if torch.cuda.is_available():
        gpu_info["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2)

    y_val = val_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()

    val_sweep = evaluate_sweep(y_val, val_probs)
    test_sweep = evaluate_sweep(y_test, test_probs)

    write_sweep_csv(OUT_DIR / "validation_threshold_results.csv", val_sweep)
    write_sweep_csv(OUT_DIR / "test_threshold_results.csv", test_sweep)

    selected = select_validation_thresholds(val_sweep)
    frozen_thresholds: List[float] = []
    for key in ["baseline_0.50", "best_f1", "best_precision_recall_ge_baseline"]:
        entry = selected[key]
        if entry is not None:
            t_val = float(entry["threshold"])
            if t_val not in frozen_thresholds:
                frozen_thresholds.append(t_val)

    test_by_t = {float(r["threshold"]): r for r in test_sweep}
    test_selected = {
        key: (test_by_t[float(val_entry["threshold"])] if val_entry is not None else None)
        for key, val_entry in selected.items()
    }

    # Release standalone model before ActionPipeline E2E runs
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    e2e_summary: Dict[str, Dict[str, object]] = {}
    for t_val in frozen_thresholds:
        e2e_file = OUT_DIR / f"end_to_end_threshold_{t_val:.2f}.json"
        e2e_rep = run_end_to_end_for_threshold(t_val, cases, e2e_file)
        e2e_summary[f"{t_val:.2f}"] = {
            "report_file": str(e2e_file.relative_to(ROOT)),
            "total_predicted_tasks": e2e_rep["total_predicted_tasks"],
            "task_detection": e2e_rep["task_detection"],
            "matched_task_attributes": e2e_rep["matched_task_attributes"],
        }

    report = {
        "experiment": "E1_action_threshold_optimization",
        "checkpoint_path": str(MODEL_DIR.relative_to(ROOT)),
        "dataset_sizes": {
            "train": {
                "total": int(len(train_df)),
                "class_distribution": train_df["label"].value_counts().to_dict(),
            },
            "val": {
                "total": int(len(val_df)),
                "class_distribution": val_df["label"].value_counts().to_dict(),
            },
            "test": {
                "total": int(len(test_df)),
                "class_distribution": test_df["label"].value_counts().to_dict(),
            },
        },
        "selection_criteria": {
            "sweep_range": "0.10 to 0.95 step 0.05",
            "best_f1": "Maximize validation F1 (tie-break: precision, closest to 0.50)",
            "best_precision_recall_ge_baseline": (
                "Maximize validation precision subject to validation recall >= recall at 0.50"
            ),
        },
        "selected_thresholds_validation": selected,
        "frozen_thresholds_evaluated": frozen_thresholds,
        "test_results_for_selected_thresholds": test_selected,
        "end_to_end_benchmark_results": e2e_summary,
        "gpu_info": gpu_info,
        "warnings": [
            "Baseline DistilBERT checkpoint was trained on weak/noisy labels (1,200 train / 300 val subset).",
            "End-to-end conversations (10 starter conversations) serve as a development benchmark, not an independent unbiased test set.",
            "action_pipeline.py was NOT modified; threshold changes are experimental only.",
        ],
    }

    report_path = OUT_DIR / "threshold_optimization_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nEXPERIMENT E1 — THRESHOLD OPTIMIZATION SUMMARY")
    print("=" * 66)
    print(f"Device: {gpu_info}")
    print("\nValidation selected thresholds:")
    for k, v in selected.items():
        print(f"  {k}: {v}")
    print("\nTest results at frozen thresholds:")
    for k, v in test_selected.items():
        print(f"  {k}: {v}")
    print("\nEnd-to-end benchmark comparison:")
    for t_str, e2e in e2e_summary.items():
        print(f"  threshold={t_str}: {e2e['task_detection']} | attrs={e2e['matched_task_attributes']}")


if __name__ == "__main__":
    main()
