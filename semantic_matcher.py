"""Experimental semantic task matching and deduplication using MiniLM embeddings.

Uses sentence-transformers/all-MiniLM-L6-v2 via Transformers with
attention-mask-aware mean pooling and L2 normalization (384 dimensions).
Provides embedding caching, cosine similarity retrieval, duplicate-task
detection, contextual reference resolution, and strict compatibility safeguards.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

STOPWORDS = {
    "the", "a", "an", "to", "for", "of", "in", "on", "at", "by", "with",
    "and", "or", "is", "are", "was", "were", "be", "been", "it", "this",
    "that", "them", "please", "will", "would", "could", "can", "should",
    "i", "we", "you", "he", "she", "they", "my", "our", "your", "reminder",
    "remember", "don't", "do", "not", "also", "still", "just", "already",
}

# Generic nouns that must NOT establish task-object compatibility on their own
GENERIC_NOUNS = {
    "task", "tasks", "item", "items", "work", "thing", "things", "issue",
    "issues", "stuff", "part", "one", "ones", "something", "anything",
    "everything", "nothing", "action", "actions", "job", "project",
}

ACTION_VERB_GROUPS: Dict[str, str] = {
    "write": "create", "draft": "create", "create": "create", "build": "create",
    "implement": "create", "prepare": "create", "make": "create", "develop": "create",
    "finish": "finish", "complete": "finish", "finalize": "finish",
    "review": "review", "check": "review", "audit": "review", "verify": "review",
    "test": "test", "qa": "test",
    "deploy": "deploy", "release": "deploy", "ship": "deploy", "publish": "deploy",
    "fix": "fix", "debug": "fix", "resolve": "fix", "investigate": "investigate",
    "send": "send", "share": "send", "email": "send", "submit": "send",
    "update": "update", "modify": "update", "edit": "update", "revise": "update",
    "delete": "delete", "remove": "delete", "cancel": "delete",
    "schedule": "schedule", "book": "schedule", "organize": "schedule",
}

REMINDER_PREFIX_RE = re.compile(
    r"\b(?:don['’]t|do\s+not)\s+forget\s+(?:to|about)\b",
    re.IGNORECASE,
)

NEGATION_RE = re.compile(
    r"\b(?:don['’]t|do\s+not|won['’]t|will\s+not|shouldn['’]t|never|cannot|can['’]t|not)\b",
    re.IGNORECASE,
)

PRONOUN_ONLY_RE = re.compile(
    r"^\s*(?:i['’]ll|i\s+will|we['’]ll|can\s+you|please)?\s*"
    r"(?:handle|do|take\s+care\s+of|finish|check|review|send|update|start)?\s*"
    r"(?:it|that|this|them)\s*[.!?]?\s*$",
    re.IGNORECASE,
)


def extract_action_groups(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {ACTION_VERB_GROUPS[w] for w in words if w in ACTION_VERB_GROUPS}


def extract_object_tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {
        w for w in words
        if len(w) > 2
        and w not in STOPWORDS
        and w not in GENERIC_NOUNS
        and w not in ACTION_VERB_GROUPS
    }


def has_negation(text: str) -> bool:
    """Detect action negation while excluding positive reminder phrases."""
    cleaned = REMINDER_PREFIX_RE.sub("", text or "")
    return bool(NEGATION_RE.search(cleaned))


class SemanticMatcher:
    """MiniLM-based semantic matcher with embedding cache and safety guards."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        duplicate_threshold: float = 0.78,
        context_threshold: float = 0.65,
        tie_margin: float = 0.05,
        local_files_only: bool = True,
    ):
        self.model_name = model_name
        self.duplicate_threshold = duplicate_threshold
        self.context_threshold = context_threshold
        self.tie_margin = tie_margin
        self.local_files_only = local_files_only
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Strictly respect local_files_only without silent network fallback
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=self.local_files_only
        )
        self.model = AutoModel.from_pretrained(
            model_name, local_files_only=self.local_files_only
        ).to(self.device)

        self.model.eval()
        self.embedding_dim = int(self.model.config.hidden_size)
        self._cache: Dict[str, np.ndarray] = {}

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized (N, 384) embeddings with caching."""
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        missing = [t for t in texts if t not in self._cache]
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            for start in range(0, len(unique_missing), batch_size):
                batch = unique_missing[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(self.device)
                with torch.no_grad():
                    outputs = self.model(**encoded)
                    pooled = self._mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
                    normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vecs = normalized.cpu().numpy().astype(np.float32)
                for txt, vec in zip(batch, vecs):
                    self._cache[txt] = vec

        return np.vstack([self._cache[t] for t in texts])

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        embs = self.embed([text_a, text_b])
        return float(np.dot(embs[0], embs[1]))

    def retrieve_related_tasks(
        self,
        query_text: str,
        tasks: List[Dict[str, object]],
        top_k: int = 3,
    ) -> List[Dict[str, object]]:
        """Retrieve top_k existing tasks ranked by cosine similarity."""
        if not tasks or not (query_text or "").strip():
            return []

        task_texts = [
            str(t.get("description") or t.get("description_raw") or "")
            for t in tasks
        ]
        q_emb = self.embed([query_text])[0]
        t_embs = self.embed(task_texts)
        sims = t_embs @ q_emb

        order = np.argsort(-sims)[:top_k]
        return [
            {
                "task_index": int(idx),
                "task_id": str(tasks[int(idx)].get("task_id", f"idx_{idx}")),
                "description": task_texts[int(idx)],
                "similarity": round(float(sims[int(idx)]), 6),
            }
            for idx in order
        ]

    def check_task_compatibility(
        self,
        query_text: str,
        query_meta: Dict[str, object],
        existing_task: Dict[str, object],
        mode: str = "duplicate",
    ) -> Tuple[bool, str]:
        """Apply conservative safeguards before merging or linking."""
        existing_text = str(
            existing_task.get("description") or existing_task.get("description_raw") or ""
        )

        # 1. Terminal tasks should not be merged or linked as active targets
        if existing_task.get("status") in {"DONE", "CANCELLED"}:
            return False, "TERMINAL_TASK"

        # 2. Negation mismatch
        if has_negation(query_text) != has_negation(existing_text):
            return False, "NEGATION_MISMATCH"

        # 3. Conflicting explicit assignees
        q_assignee = str(query_meta.get("assignee") or "").strip()
        e_assignee = str(existing_task.get("assignee") or "").strip()
        if q_assignee and e_assignee and q_assignee.casefold() != e_assignee.casefold():
            return False, "CONFLICTING_ASSIGNEES"

        # 4. Explicitly different deadlines
        q_due = str(query_meta.get("due_date") or "").strip()
        e_due = str(existing_task.get("due_date") or "").strip()
        if q_due and e_due and q_due != e_due:
            return False, "CONFLICTING_DEADLINES"

        # 5. Ambiguous pronoun-only reference cannot be merged as a duplicate
        if mode == "duplicate" and PRONOUN_ONLY_RE.match(query_text):
            return False, "AMBIGUOUS_PRONOUN_REFERENCE"

        # 6. Different action verbs on same/similar object
        q_actions = extract_action_groups(query_text)
        e_actions = extract_action_groups(existing_text)
        if q_actions and e_actions and not (q_actions & e_actions):
            return False, "CONFLICTING_ACTION_VERBS"

        # 7. Distinct task objects / deliverables (ignoring generic nouns)
        q_objs = extract_object_tokens(query_text)
        e_objs = extract_object_tokens(existing_text)
        if mode == "duplicate" and q_objs and e_objs and not (q_objs & e_objs):
            return False, "DISTINCT_TASK_OBJECTS"

        return True, "COMPATIBLE"

    def find_duplicate_task(
        self,
        candidate_text: str,
        candidate_meta: Dict[str, object],
        existing_tasks: List[Dict[str, object]],
    ) -> Dict[str, object]:
        """Identify whether candidate_text duplicates an existing task."""
        if not (candidate_text or "").strip():
            return {"matched": False, "match_kind": "DUPLICATE", "reason": "EMPTY_QUERY", "candidates": []}
        if not existing_tasks:
            return {"matched": False, "match_kind": "DUPLICATE", "reason": "NO_EXISTING_TASKS", "candidates": []}

        ranked = self.retrieve_related_tasks(candidate_text, existing_tasks, top_k=2)
        if not ranked:
            return {"matched": False, "match_kind": "DUPLICATE", "reason": "NO_EXISTING_TASKS", "candidates": []}

        top1 = ranked[0]
        sim1 = float(top1["similarity"])
        if sim1 < self.duplicate_threshold:
            return {
                "matched": False,
                "match_kind": "DUPLICATE",
                "reason": "BELOW_THRESHOLD",
                "top_similarity": sim1,
                "similarity_computed": True,
                "candidates": ranked,
            }

        if len(ranked) > 1 and (sim1 - float(ranked[1]["similarity"])) < self.tie_margin:
            if float(ranked[1]["similarity"]) >= self.duplicate_threshold:
                return {
                    "matched": False,
                    "match_kind": "DUPLICATE",
                    "reason": "AMBIGUOUS_MULTIPLE_CANDIDATES",
                    "top_similarity": sim1,
                    "similarity_computed": True,
                    "candidates": ranked,
                }

        target_task = existing_tasks[int(top1["task_index"])]
        ok, compat_reason = self.check_task_compatibility(
            candidate_text, candidate_meta, target_task, mode="duplicate"
        )
        return {
            "matched": ok,
            "match_kind": "DUPLICATE",
            "reason": "DUPLICATE_MERGED" if ok else compat_reason,
            "matched_task_index": int(top1["task_index"]) if ok else None,
            "matched_task_id": top1["task_id"] if ok else None,
            "top_similarity": sim1,
            "similarity_computed": True,
            "candidates": ranked,
        }

    def find_contextual_reference(
        self,
        query_text: str,
        query_meta: Dict[str, object],
        existing_tasks: List[Dict[str, object]],
    ) -> Dict[str, object]:
        """Retrieve a compatible existing task for a contextual reference."""
        if not (query_text or "").strip():
            return {"matched": False, "match_kind": "CONTEXTUAL_REFERENCE", "reason": "EMPTY_QUERY", "candidates": []}
        if not existing_tasks:
            return {"matched": False, "match_kind": "CONTEXTUAL_REFERENCE", "reason": "NO_EXISTING_TASKS", "candidates": []}

        if PRONOUN_ONLY_RE.match(query_text):
            if len(existing_tasks) > 1:
                return {
                    "matched": False,
                    "match_kind": "CONTEXTUAL_REFERENCE",
                    "reason": "AMBIGUOUS_PRONOUN_MULTIPLE_TASKS",
                    "top_similarity": None,
                    "similarity_computed": False,
                    "candidates": [],
                }
            # Run full compatibility checks even for single-task pronoun linking
            target = existing_tasks[0]
            ok, compat_reason = self.check_task_compatibility(
                query_text, query_meta, target, mode="context"
            )
            return {
                "matched": ok,
                "match_kind": "CONTEXTUAL_REFERENCE",
                "reason": "SINGLE_TASK_PRONOUN_LINK" if ok else compat_reason,
                "matched_task_index": 0 if ok else None,
                "matched_task_id": str(target.get("task_id", "idx_0")) if ok else None,
                "top_similarity": None,
                "similarity_computed": False,
                "candidates": [{"task_index": 0, "task_id": str(target.get("task_id", "idx_0")), "similarity": None}],
            }

        ranked = self.retrieve_related_tasks(query_text, existing_tasks, top_k=2)
        if not ranked:
            return {"matched": False, "match_kind": "CONTEXTUAL_REFERENCE", "reason": "EMPTY_QUERY", "candidates": []}

        top1 = ranked[0]
        sim1 = float(top1["similarity"])
        if sim1 < self.context_threshold:
            return {
                "matched": False,
                "match_kind": "CONTEXTUAL_REFERENCE",
                "reason": "BELOW_THRESHOLD",
                "top_similarity": sim1,
                "similarity_computed": True,
                "candidates": ranked,
            }

        if len(ranked) > 1 and (sim1 - float(ranked[1]["similarity"])) < self.tie_margin:
            if float(ranked[1]["similarity"]) >= self.context_threshold:
                return {
                    "matched": False,
                    "match_kind": "CONTEXTUAL_REFERENCE",
                    "reason": "AMBIGUOUS_MULTIPLE_CANDIDATES",
                    "top_similarity": sim1,
                    "similarity_computed": True,
                    "candidates": ranked,
                }

        target_task = existing_tasks[int(top1["task_index"])]
        ok, compat_reason = self.check_task_compatibility(
            query_text, query_meta, target_task, mode="context"
        )
        return {
            "matched": ok,
            "match_kind": "CONTEXTUAL_REFERENCE",
            "reason": "CONTEXT_LINKED" if ok else compat_reason,
            "matched_task_index": int(top1["task_index"]) if ok else None,
            "matched_task_id": top1["task_id"] if ok else None,
            "top_similarity": sim1,
            "similarity_computed": True,
            "candidates": ranked,
        }
