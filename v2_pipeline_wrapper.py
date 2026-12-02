"""Application-level inference wrapper for the evaluated Thread2Task V2 (E6.1) pipeline.

Reuses the exact frozen E6.1 inference logic (discourse_refinement_e6.py and
semantic_matcher.py) and models/action_classifier_v2_full/ without importing
any training modules or modifying frozen evaluation rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from action_pipeline import ActionPipeline
from discourse_refinement_e6 import run_e6_pipeline
from run_pipeline import run_thread2task as run_v1_pipeline
from semantic_matcher import DEFAULT_MODEL_NAME, SemanticMatcher

ROOT = Path(__file__).resolve().parent
V2_MODEL_DIR = ROOT / "models" / "action_classifier_v2_full"

V2_CONFIG = {
    "checkpoint_path": "models/action_classifier_v2_full",
    "max_length": 128,
    "action_threshold": 0.50,
    "semantic_model": DEFAULT_MODEL_NAME,
    "duplicate_similarity_threshold": 0.78,
    "context_similarity_threshold": 0.65,
    "tie_margin": 0.05,
}


class V2ActionPipeline(ActionPipeline):
    """Frozen E2 DistilBERT binary action classifier for V2 application inference."""

    def __init__(
        self,
        model_dir: Path = V2_MODEL_DIR,
        threshold: float = 0.50,
        max_length: int = 128,
        local_files_only: bool = True,
    ):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"V2 action classifier checkpoint not found at {self.model_dir}"
            )
        self.threshold = threshold
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, local_files_only=local_files_only
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir, local_files_only=local_files_only
        ).to(self.device)
        self.model.eval()
        self.action_id = int(self.model.config.label2id["ACTION_ITEM"])

    def predict_probabilities(self, texts: List[str], batch_size: int = 8) -> List[float]:
        if not texts:
            return []
        probs_all: List[float] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1)[:, self.action_id]
            probs_all.extend(probs.cpu().tolist())
        return probs_all


def load_v2_models() -> Tuple[V2ActionPipeline, SemanticMatcher]:
    """Load V2 DistilBERT and MiniLM models once from local cache."""
    action_pipe = V2ActionPipeline(
        model_dir=V2_MODEL_DIR,
        threshold=V2_CONFIG["action_threshold"],
        max_length=V2_CONFIG["max_length"],
        local_files_only=True,
    )
    matcher = SemanticMatcher(
        model_name=V2_CONFIG["semantic_model"],
        duplicate_threshold=V2_CONFIG["duplicate_similarity_threshold"],
        context_threshold=V2_CONFIG["context_similarity_threshold"],
        tie_margin=V2_CONFIG["tie_margin"],
        local_files_only=True,
    )
    return action_pipe, matcher


def run_thread2task_v2(
    transcript: str,
    known_speakers: Optional[List[str]] = None,
    action_pipeline: Optional[V2ActionPipeline] = None,
    matcher: Optional[SemanticMatcher] = None,
    pipeline_mode: str = "V2",
) -> Dict[str, object]:
    """Execute Thread2Task V2 (E6.1) or V1 baseline on a conversation transcript."""
    if not transcript or not transcript.strip():
        raise ValueError("Transcript must be a non-empty string.")

    if pipeline_mode == "V1":
        res = run_v1_pipeline(transcript, known_speakers=known_speakers)
        res.setdefault("review_candidates", [])
        res.setdefault("unresolved_references", [])
        res.setdefault("unresolved_updates", [])
        res.setdefault("successfully_applied_updates", [])
        res["metadata"]["pipeline_version"] = "V1_Baseline"
        return res

    if action_pipeline is None or matcher is None:
        loaded_pipe, loaded_matcher = load_v2_models()
        action_pipeline = action_pipeline or loaded_pipe
        matcher = matcher or loaded_matcher

    e6_res = run_e6_pipeline(transcript, action_pipeline, matcher=matcher)

    review_candidates = e6_res.get("review_candidates", [])
    review_mids = {r.get("message_id") for r in review_candidates}
    dedup_unresolved_refs = [
        u for u in e6_res.get("unresolved_references", [])
        if u.get("message_id") not in review_mids
    ]

    tasks = e6_res.get("tasks", [])
    return {
        "metadata": {
            "pipeline_version": "V2_E6.1",
            "final_tasks": len(tasks),
            "confirmed_tasks": len(e6_res.get("confirmed_tasks", [])),
            "needs_review_tasks": len(e6_res.get("needs_review_tasks", [])),
            "held_review_candidates": len(review_candidates),
            "unresolved_references": len(dedup_unresolved_refs),
            "unresolved_updates": len(e6_res.get("unresolved_updates", [])),
            "successfully_applied_updates": len(e6_res.get("successfully_applied_updates", [])),
            "duplicates_removed": e6_res.get("duplicates_removed", 0),
            "contextual_references_resolved": e6_res.get("contextual_references_resolved", 0),
        },
        "tasks": tasks,
        "review_candidates": review_candidates,
        "unresolved_references": dedup_unresolved_refs,
        "unresolved_updates": e6_res.get("unresolved_updates", []),
        "successfully_applied_updates": e6_res.get("successfully_applied_updates", []),
        "unmatched_events": e6_res.get("unresolved_updates", []),
    }
