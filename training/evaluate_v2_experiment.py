"""Experiment E2 Evaluation: Val threshold optimization, test evaluation, calibration, and E2E comparison.

Evaluates models/action_classifier_v2_full/ against models/action_classifier/
without modifying action_pipeline.py or any existing baseline files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from action_pipeline import ActionPipeline
from evaluation.evaluate_end_to_end import GOLD_PATH, compute_prf, evaluate_case

V2_MODEL_DIR = ROOT / "models" / "action_classifier_v2_full"
BASE_MODEL_DIR = ROOT / "models" / "action_classifier"
VAL_PATH = ROOT / "data" / "processed" / "val.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "full_dataset_training"

LABEL_TO_ID = {"NONE": 0, "ACTION_ITEM": 1}
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(18)]


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["sentence", "label"]).copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["sentence"] != "") & df["label"].isin(LABEL_TO_ID)].copy()
    df["label_id"] = df["label"].map(LABEL_TO_ID)
    return df.reset_index(drop=True)


def predict_probs(
    model_dir: Path,
    sentences: List[str],
    device: torch.device,
    max_length: int,
    batch_size: int = 32,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    action_id = int(model.config.label2id["ACTION_ITEM"])

    probs_all: List[float] = []
    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, action_id]
        probs_all.extend(probs.cpu().tolist())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.asarray(probs_all, dtype=np.float64)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Dict[str, object]:
    """Compute Expected Calibration Error using n_bins equal-width bins over [0, 1]."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_detail: List[Dict[str, object]] = []
    n = len(y_true)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_detail.append({"bin": f"[{lo:.1f}, {hi:.1f}]", "count": 0, "avg_conf": None, "frac_pos": None})
            continue
        avg_conf = float(np.mean(probs[mask]))
        frac_pos = float(np.mean(y_true[mask]))
        ece += (cnt / n) * abs(frac_pos - avg_conf)
        bins_detail.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": cnt,
                "avg_conf": round(avg_conf, 4),
                "frac_pos": round(frac_pos, 4),
            }
        )

    return {"ece": round(float(ece), 6), "n_bins": n_bins, "bins": bins_detail}


def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, object]:
    y_pred = (probs >= threshold).astype(int)
    p, r, pos_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    return {
        "threshold": threshold,
        "precision": round(float(p), 6),
        "recall": round(float(r), 6),
        "positive_f1": round(float(pos_f1), 6),
        "macro_f1": round(float(macro_f1), 6),
        "accuracy": round(float(acc), 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "confusion_matrix": cm.tolist(),
    }


def prob_distribution_summary(probs: np.ndarray) -> Dict[str, object]:
    return {
        "min": round(float(np.min(probs)), 6),
        "p10": round(float(np.quantile(probs, 0.10)), 6),
        "p25": round(float(np.quantile(probs, 0.25)), 6),
        "median": round(float(np.median(probs)), 6),
        "p75": round(float(np.quantile(probs, 0.75)), 6),
        "p90": round(float(np.quantile(probs, 0.90)), 6),
        "max": round(float(np.max(probs)), 6),
        "lt_0.10": int(np.sum(probs < 0.10)),
        "in_[0.10, 0.45)": int(np.sum((probs >= 0.10) & (probs < 0.45))),
        "in_[0.45, 0.60)": int(np.sum((probs >= 0.45) & (probs < 0.60))),
        "in_[0.60, 0.90]": int(np.sum((probs >= 0.60) & (probs <= 0.90))),
        "gt_0.90": int(np.sum(probs > 0.90)),
    }


class ExperimentalActionPipeline(ActionPipeline):
    """Temporary ActionPipeline subclass loading models/action_classifier_v2_full."""

    def __init__(self, model_dir: Path, threshold: float = 0.5, max_length: int = 128):
        self.threshold = threshold
        self.max_length = max_length
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(
            self.device
        )
        self.model.eval()
        self.action_id = int(self.model.config.label2id["ACTION_ITEM"])

    def predict_probabilities(self, texts, batch_size=8):
        if not texts:
            return []
        probabilities = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)[:, self.action_id]
            probabilities.extend(probs.cpu().tolist())
        return probabilities


def run_e2e_eval(pipeline: ActionPipeline, cases: List[Dict[str, object]], out_path: Path, tag: str) -> Dict[str, object]:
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

    rep = {
        "experiment": "E2_full_dataset_distilbert",
        "model_tag": tag,
        "action_threshold": pipeline.threshold,
        "evaluation_type": "starter_conversation_benchmark_dev_only",
        "gold_annotation_status": "REQUIRES_HUMAN_REVIEW",
        "matching_method": "normalized token F1 >= 0.50",
        "total_conversations": len(cases),
        "total_gold_tasks": sum(len(c["gold_tasks"]) for c in cases),
        "total_predicted_tasks": sum(int(r["predicted_count"]) for r in per_conv),
        "task_detection": {"tp": tp, "fp": fp, "fn": fn, **compute_prf(tp, fp, fn)},
        "matched_task_attributes": {"matched_tasks": len(comparisons), **attr_metrics},
        "per_conversation": per_conv,
    }
    out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def compare_e2e_errors(base_rep: Dict[str, object], v2_rep: Dict[str, object]) -> Dict[str, object]:
    """Compare baseline vs V2 per-conversation matched, missed, and extra tasks."""
    base_by_cid = {c["conversation_id"]: c for c in base_rep["per_conversation"]}
    v2_by_cid = {c["conversation_id"]: c for c in v2_rep["per_conversation"]}

    resolved_fps: List[Dict[str, str]] = []
    remaining_fps: List[Dict[str, str]] = []
    new_fps: List[Dict[str, str]] = []
    resolved_fns: List[Dict[str, str]] = []
    lost_tps: List[Dict[str, str]] = []

    for cid in sorted(base_by_cid.keys()):
        b = base_by_cid[cid]
        v = v2_by_cid[cid]

        b_fp_descs = {t["description"] for t in b["extra_predicted_tasks"]}
        v_fp_descs = {t["description"] for t in v["extra_predicted_tasks"]}
        for d in sorted(b_fp_descs - v_fp_descs):
            resolved_fps.append({"conversation_id": cid, "description": d})
        for d in sorted(b_fp_descs & v_fp_descs):
            remaining_fps.append({"conversation_id": cid, "description": d})
        for d in sorted(v_fp_descs - b_fp_descs):
            new_fps.append({"conversation_id": cid, "description": d})

        b_fn_descs = {t["description"] for t in b["missed_gold_tasks"]}
        v_fn_descs = {t["description"] for t in v["missed_gold_tasks"]}
        for d in sorted(b_fn_descs - v_fn_descs):
            resolved_fns.append({"conversation_id": cid, "description": d})
        for d in sorted(v_fn_descs - b_fn_descs):
            lost_tps.append({"conversation_id": cid, "description": d})

    return {
        "previously_incorrect_tasks_no_longer_generated": resolved_fps,
        "previously_missed_tasks_now_detected": resolved_fns,
        "previously_correct_tasks_lost": lost_tps,
        "remaining_false_positives": remaining_fps,
        "newly_introduced_false_positives": new_fps,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_df = load_split(VAL_PATH)
    test_df = load_split(TEST_PATH)
    y_val = val_df["label_id"].to_numpy()
    y_test = test_df["label_id"].to_numpy()

    # Task 5: Validation threshold optimization on V2 (max_length=128)
    val_probs_v2 = predict_probs(V2_MODEL_DIR, val_df["sentence"].tolist(), device, max_length=128)
    val_sweep = [metrics_at_threshold(y_val, val_probs_v2, t) for t in THRESHOLDS]

    csv_cols = ["threshold", "precision", "recall", "positive_f1", "macro_f1", "accuracy", "tp", "tn", "fp", "fn"]
    with (OUT_DIR / "validation_threshold_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for row in val_sweep:
            w.writerow({k: row[k] for k in csv_cols})

    val_050 = next(r for r in val_sweep if r["threshold"] == 0.50)
    val_best_f1 = max(
        val_sweep,
        key=lambda r: (r["positive_f1"], r["precision"], -abs(r["threshold"] - 0.50)),
    )
    feasible_rc = [r for r in val_sweep if r["recall"] >= val_050["recall"]]
    val_best_prec_rc = max(
        feasible_rc,
        key=lambda r: (r["precision"], r["positive_f1"], r["threshold"]),
    )

    frozen_thresholds: List[float] = []
    for r in [val_050, val_best_f1, val_best_prec_rc]:
        if r["threshold"] not in frozen_thresholds:
            frozen_thresholds.append(float(r["threshold"]))

    # Task 6: Independent test evaluation
    test_sents = test_df["sentence"].tolist()
    test_probs_v2_128 = predict_probs(V2_MODEL_DIR, test_sents, device, max_length=128)
    test_probs_v2_96 = predict_probs(V2_MODEL_DIR, test_sents, device, max_length=96)
    test_probs_base_96 = predict_probs(BASE_MODEL_DIR, test_sents, device, max_length=96)
    test_probs_base_128 = predict_probs(BASE_MODEL_DIR, test_sents, device, max_length=128)

    v2_test_by_t = {
        f"{t:.2f}": metrics_at_threshold(y_test, test_probs_v2_128, t)
        for t in frozen_thresholds
    }
    base_test_050 = metrics_at_threshold(y_test, test_probs_base_96, 0.50)
    controlled_len96 = {
        "v2_max_len_96_at_0.50": metrics_at_threshold(y_test, test_probs_v2_96, 0.50),
        "baseline_max_len_128_at_0.50": metrics_at_threshold(y_test, test_probs_base_128, 0.50),
    }

    # Calibration & AP
    cal_report = {
        "ece_method": "10 equal-width bins over [0.0, 1.0]",
        "baseline_max_len_96": {
            "average_precision": round(float(average_precision_score(y_test, test_probs_base_96)), 6),
            "brier_score": round(float(brier_score_loss(y_test, test_probs_base_96)), 6),
            **compute_ece(y_test, test_probs_base_96, n_bins=10),
        },
        "v2_full_max_len_128": {
            "average_precision": round(float(average_precision_score(y_test, test_probs_v2_128)), 6),
            "brier_score": round(float(brier_score_loss(y_test, test_probs_v2_128)), 6),
            **compute_ece(y_test, test_probs_v2_128, n_bins=10),
        },
    }
    (OUT_DIR / "calibration_comparison.json").write_text(
        json.dumps(cal_report, indent=2), encoding="utf-8"
    )

    # Error analysis on test set at 0.50
    pred_050 = (test_probs_v2_128 >= 0.50).astype(int)
    test_df_out = test_df[["source_row", "meeting_id", "sentence", "label", "label_id"]].copy()
    test_df_out["baseline_prob_len96"] = np.round(test_probs_base_96, 6)
    test_df_out["baseline_pred_0.50"] = (test_probs_base_96 >= 0.50).astype(int)
    test_df_out["v2_prob_len128"] = np.round(test_probs_v2_128, 6)
    for t in frozen_thresholds:
        test_df_out[f"v2_pred_{t:.2f}"] = (test_probs_v2_128 >= t).astype(int)
    test_df_out.to_csv(OUT_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    high_conf_fps = test_df_out[(test_df_out["label_id"] == 0) & (test_df_out["v2_prob_len128"] > 0.90)]
    low_conf_fns = test_df_out[(test_df_out["label_id"] == 1) & (test_df_out["v2_prob_len128"] < 0.10)]
    correct_tps = test_df_out[(test_df_out["label_id"] == 1) & (pred_050 == 1)].head(5)
    correct_tns = test_df_out[(test_df_out["label_id"] == 0) & (pred_050 == 0)].head(5)
    mis_fps = test_df_out[(test_df_out["label_id"] == 0) & (pred_050 == 1)].head(5)
    mis_fns = test_df_out[(test_df_out["label_id"] == 1) & (pred_050 == 0)].head(5)

    test_eval_report = {
        "baseline_max_len_96_at_0.50": base_test_050,
        "v2_selected_thresholds_validation": {
            "reference_0.50": val_050,
            "best_f1": val_best_f1,
            "best_precision_recall_ge_0.50": val_best_prec_rc,
        },
        "v2_test_results_max_len_128": v2_test_by_t,
        "controlled_sequence_length_comparison": controlled_len96,
        "probability_distributions": {
            "baseline_len96": prob_distribution_summary(test_probs_base_96),
            "v2_len128": prob_distribution_summary(test_probs_v2_128),
        },
        "extreme_errors_v2_at_0.50": {
            "false_positives_prob_gt_0.90_count": int(len(high_conf_fps)),
            "false_positives_prob_gt_0.90_samples": high_conf_fps[["sentence", "v2_prob_len128"]].head(10).to_dict(orient="records"),
            "false_negatives_prob_lt_0.10_count": int(len(low_conf_fns)),
            "false_negatives_prob_lt_0.10_samples": low_conf_fns[["sentence", "v2_prob_len128"]].head(10).to_dict(orient="records"),
        },
        "representative_samples_v2_at_0.50": {
            "correct_tp": correct_tps[["sentence", "v2_prob_len128"]].to_dict(orient="records"),
            "correct_tn": correct_tns[["sentence", "v2_prob_len128"]].to_dict(orient="records"),
            "misclassified_fp": mis_fps[["sentence", "v2_prob_len128"]].to_dict(orient="records"),
            "misclassified_fn": mis_fns[["sentence", "v2_prob_len128"]].to_dict(orient="records"),
        },
    }
    (OUT_DIR / "test_evaluation_report.json").write_text(
        json.dumps(test_eval_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Task 7: End-to-end evaluation
    v2_hash = hashlib.sha256((V2_MODEL_DIR / "model.safetensors").read_bytes()).hexdigest()
    base_hash = hashlib.sha256((BASE_MODEL_DIR / "model.safetensors").read_bytes()).hexdigest()
    assert v2_hash != base_hash, "V2 checkpoint hash matches baseline!"

    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    base_pipe = ActionPipeline(threshold=0.50)
    base_e2e = run_e2e_eval(base_pipe, cases, OUT_DIR / "end_to_end_baseline_0.50_reference.json", "baseline")

    v2_pipe_050 = ExperimentalActionPipeline(V2_MODEL_DIR, threshold=0.50, max_length=128)
    v2_e2e_050 = run_e2e_eval(v2_pipe_050, cases, OUT_DIR / "end_to_end_threshold_0.50.json", "v2_full")

    best_f1_t = float(val_best_f1["threshold"])
    if best_f1_t == 0.50:
        v2_e2e_sel = v2_e2e_050
        (OUT_DIR / "end_to_end_selected_threshold.json").write_text(
            json.dumps(v2_e2e_050, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    else:
        v2_pipe_sel = ExperimentalActionPipeline(V2_MODEL_DIR, threshold=best_f1_t, max_length=128)
        v2_e2e_sel = run_e2e_eval(
            v2_pipe_sel, cases, OUT_DIR / "end_to_end_selected_threshold.json", "v2_full"
        )

    e2e_comp = {
        "checkpoint_verification": {
            "v2_model_dir": str(V2_MODEL_DIR.relative_to(ROOT)),
            "v2_safetensors_sha256": v2_hash,
            "baseline_safetensors_sha256": base_hash,
            "distinct_from_baseline": v2_hash != base_hash,
        },
        "baseline_0.50": {
            "total_predicted_tasks": base_e2e["total_predicted_tasks"],
            "task_detection": base_e2e["task_detection"],
            "matched_task_attributes": base_e2e["matched_task_attributes"],
        },
        "v2_0.50": {
            "total_predicted_tasks": v2_e2e_050["total_predicted_tasks"],
            "task_detection": v2_e2e_050["task_detection"],
            "matched_task_attributes": v2_e2e_050["matched_task_attributes"],
            "error_analysis_vs_baseline": compare_e2e_errors(base_e2e, v2_e2e_050),
        },
        "v2_selected_best_f1": {
            "threshold": best_f1_t,
            "total_predicted_tasks": v2_e2e_sel["total_predicted_tasks"],
            "task_detection": v2_e2e_sel["task_detection"],
            "matched_task_attributes": v2_e2e_sel["matched_task_attributes"],
            "error_analysis_vs_baseline": compare_e2e_errors(base_e2e, v2_e2e_sel),
        },
    }
    (OUT_DIR / "end_to_end_comparison.json").write_text(
        json.dumps(e2e_comp, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nEXPERIMENT E2 — EVALUATION SUMMARY")
    print("=" * 68)
    print("Validation selected thresholds:")
    print(f"  0.50       : {val_050}")
    print(f"  best_f1    : {val_best_f1}")
    print(f"  best_p_rc  : {val_best_prec_rc}")
    print("\nTest set comparison:")
    print(f"  Baseline (len=96, t=0.50) : {base_test_050}")
    for t_str, m in v2_test_by_t.items():
        print(f"  V2 (len=128, t={t_str})      : {m}")
    print(f"\nCalibration (AP / Brier / ECE):")
    print(f"  Baseline: AP={cal_report['baseline_max_len_96']['average_precision']}, Brier={cal_report['baseline_max_len_96']['brier_score']}, ECE={cal_report['baseline_max_len_96']['ece']}")
    print(f"  V2 Full : AP={cal_report['v2_full_max_len_128']['average_precision']}, Brier={cal_report['v2_full_max_len_128']['brier_score']}, ECE={cal_report['v2_full_max_len_128']['ece']}")
    print("\nEnd-to-end 20-conversation benchmark:")
    print(f"  Baseline (0.50)         : {base_e2e['task_detection']} | {base_e2e['matched_task_attributes']}")
    print(f"  V2 (0.50)               : {v2_e2e_050['task_detection']} | {v2_e2e_050['matched_task_attributes']}")
    print(f"  V2 (best_f1={best_f1_t:.2f})      : {v2_e2e_sel['task_detection']} | {v2_e2e_sel['matched_task_attributes']}")


if __name__ == "__main__":
    main()
