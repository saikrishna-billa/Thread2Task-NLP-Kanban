"""Experiment E2: Full-dataset DistilBERT fine-tuning for Thread2Task V2.

Supports:
  1. --smoke_test: 64 train / 32 val stratified GPU verification, checkpoint
     save/reload check, throughput measurement, and full-training ETA.
  2. Full training: Fresh distilbert-base-uncased on all 6,971 train samples
     with dynamic padding, FP16 AMP, grad accumulation (effective batch 16),
     grad clipping (1.0), class-weighted CrossEntropyLoss, early stopping
     (patience=1), and best-F1 checkpointing to models/action_classifier_v2_full/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
VAL_PATH = ROOT / "data" / "processed" / "val.csv"
MODEL_OUT_DIR = ROOT / "models" / "action_classifier_v2_full"
EVAL_OUT_DIR = ROOT / "data" / "evaluation" / "v2" / "full_dataset_training"

MODEL_NAME = "distilbert-base-uncased"
LABEL_TO_ID = {"NONE": 0, "ACTION_ITEM": 1}
ID_TO_LABEL = {0: "NONE", 1: "ACTION_ITEM"}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["sentence", "label"]).copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["sentence"] != "") & df["label"].isin(LABEL_TO_ID)].copy()
    df["label_id"] = df["label"].map(LABEL_TO_ID)
    return df.reset_index(drop=True)


def stratified_subset(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    if n >= len(df):
        return df.reset_index(drop=True)
    sub, _ = train_test_split(
        df, train_size=n, random_state=seed, stratify=df["label_id"]
    )
    return sub.reset_index(drop=True)


class TokenizedActionDataset(Dataset):
    """Dataset storing pre-tokenized variable-length sequences for dynamic padding."""

    def __init__(self, sentences: List[str], labels: List[int], tokenizer, max_length: int = 128):
        self.encodings = tokenizer(
            sentences,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> Dict[str, object]:
    y_pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0

    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_model(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, Dict[str, object]]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_true: List[int] = []
    all_probs: List[float] = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits, labels)

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_examples += bs
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            all_true.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    avg_loss = total_loss / max(1, total_examples)
    metrics = compute_binary_metrics(np.asarray(all_true), np.asarray(all_probs), threshold=0.50)
    return avg_loss, metrics


def run_training(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    save_dir: Path,
    max_length: int = 128,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    epochs: int = 3,
    lr: float = 2e-5,
    patience: int = 1,
    seed: int = 42,
    use_fp16: bool = True,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(use_fp16 and device.type == "cuda")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_ds = TokenizedActionDataset(
        train_df["sentence"].tolist(), train_df["label_id"].tolist(), tokenizer, max_length=max_length
    )
    val_ds = TokenizedActionDataset(
        val_df["sentence"].tolist(), val_df["label_id"].tolist(), tokenizer, max_length=max_length
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=max(16, batch_size * 2), shuffle=False, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    ).to(device)

    counts = np.bincount(train_df["label_id"].to_numpy(), minlength=2)
    raw_weights = counts.sum() / (2.0 * counts)
    class_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_optim_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.10 * total_optim_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, object]] = []
    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    nan_or_inf_seen = False
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(0)

        model.train()
        running_loss = 0.0
        seen_examples = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                raw_loss = loss_fn(logits, labels)
                loss = raw_loss / grad_accum_steps

            if not torch.isfinite(raw_loss):
                nan_or_inf_seen = True
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step_idx}: {raw_loss.item()}")

            scaler.scale(loss).backward()

            bs = labels.size(0)
            running_loss += float(raw_loss.item()) * bs
            seen_examples += bs

            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step_idx % 200 == 0 or step_idx == len(train_loader):
                print(
                    f"  Epoch {epoch}/{epochs} | step {step_idx}/{len(train_loader)} "
                    f"| train_loss={running_loss / seen_examples:.4f} "
                    f"| lr={scheduler.get_last_lr()[0]:.2e}"
                )

        train_loss = running_loss / max(1, seen_examples)
        val_loss, val_metrics = evaluate_model(model, val_loader, loss_fn, device, use_amp)
        epoch_dur = round(time.perf_counter() - epoch_start, 2)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2)
            if device.type == "cuda"
            else 0.0
        )

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_accuracy": val_metrics["accuracy"],
            "tp": val_metrics["tp"],
            "tn": val_metrics["tn"],
            "fp": val_metrics["fp"],
            "fn": val_metrics["fn"],
            "learning_rate": scheduler.get_last_lr()[0],
            "gpu_peak_memory_mb": peak_vram_mb,
            "duration_seconds": epoch_dur,
        }
        history.append(row)
        print(
            f"Epoch {epoch} summary: train_loss={row['train_loss']:.4f}, "
            f"val_loss={row['val_loss']:.4f}, val_f1={row['val_f1']:.4f}, "
            f"val_p={row['val_precision']:.4f}, val_r={row['val_recall']:.4f}, "
            f"vram={peak_vram_mb}MB, time={epoch_dur}s"
        )

        if float(val_metrics["f1"]) > best_f1:
            best_f1 = float(val_metrics["f1"])
            best_epoch = epoch
            no_improve = 0
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after epoch {epoch} (patience={patience}).")
                break

    total_duration = round(time.perf_counter() - total_start, 2)
    return {
        "model_name": MODEL_NAME,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "fp16_amp": use_amp,
        "max_length": max_length,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "max_epochs": epochs,
        "epochs_completed": len(history),
        "learning_rate": lr,
        "seed": seed,
        "patience": patience,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "class_weights": {"NONE": round(float(raw_weights[0]), 6), "ACTION_ITEM": round(float(raw_weights[1]), 6)},
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "nan_or_inf_seen": nan_or_inf_seen,
        "total_duration_seconds": total_duration,
        "history": history,
        "saved_checkpoint_dir": str(save_dir.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_fp16", action="store_true")
    args = parser.parse_args()

    EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_data(TRAIN_PATH)
    val_df = load_data(VAL_PATH)

    if args.smoke_test:
        smoke_train = stratified_subset(train_df, 64, seed=args.seed)
        smoke_val = stratified_subset(val_df, 32, seed=args.seed)
        smoke_ckpt = EVAL_OUT_DIR / "smoke_test_checkpoint"

        rep = run_training(
            smoke_train,
            smoke_val,
            save_dir=smoke_ckpt,
            max_length=args.max_length,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            epochs=1,
            lr=args.lr,
            patience=1,
            seed=args.seed,
            use_fp16=not args.no_fp16,
        )

        # Verify saved checkpoint reloads cleanly via Hugging Face interface
        reloaded_tok = AutoTokenizer.from_pretrained(smoke_ckpt)
        reloaded_model = AutoModelForSequenceClassification.from_pretrained(smoke_ckpt)
        reload_ok = (
            reloaded_model.config.label2id == LABEL_TO_ID
            and len(reloaded_tok("Test sentence")["input_ids"]) > 0
        )
        shutil.rmtree(smoke_ckpt, ignore_errors=True)

        dur_1ep = float(rep["history"][0]["duration_seconds"])
        throughput = round(len(smoke_train) / max(0.01, dur_1ep), 2)
        est_full_3ep_sec = round((len(train_df) / max(0.1, throughput)) * 3 * 1.1, 1)

        smoke_report = {
            **rep,
            "checkpoint_reload_verified": reload_ok,
            "throughput_samples_per_sec": throughput,
            "estimated_full_3_epochs_seconds": est_full_3ep_sec,
        }
        (EVAL_OUT_DIR / "smoke_test_report.json").write_text(
            json.dumps(smoke_report, indent=2), encoding="utf-8"
        )
        print("\nSMOKE TEST PASSED:", json.dumps(smoke_report, indent=2))
        return

    rep = run_training(
        train_df,
        val_df,
        save_dir=MODEL_OUT_DIR,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        use_fp16=not args.no_fp16,
    )

    history = rep["history"]
    if history:
        cols = list(history[0].keys())
        with (EVAL_OUT_DIR / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(history)

    (EVAL_OUT_DIR / "training_report.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8"
    )
    print("\nFULL TRAINING COMPLETE. Best epoch:", rep["best_epoch"], "Best val F1:", rep["best_val_f1"])


if __name__ == "__main__":
    main()
