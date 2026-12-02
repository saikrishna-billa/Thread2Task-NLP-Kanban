# Thread2Task — Automated Action-Item Extraction & Interactive Kanban

## Project Overview

**Thread2Task** is an individual semester academic NLP project that extracts actionable obligations from multi-turn, timestamped conversation transcripts and converts them into structured, editable Kanban tasks.

Conversational threads frequently mix genuine task commitments with casual chatter, unconfirmed brainstorming, quoted requests, and status updates. Thread2Task V2 combines a fine-tuned DistilBERT binary action-item classifier, generalized rule-based discourse and state-tracking logic, and pretrained MiniLM sentence embeddings to separate confirmed tasks from non-actionable messages and track task lifecycles inside an interactive Streamlit Kanban board.

> *Note: This is an academic NLP project, not a research publication or commercial product.*

---

## Objectives

- **Automated task detection:** Identify explicit requests, named assignments, personal commitments, and firm conditional obligations while filtering out suggestions, quoted speech, negative constraints, and conversational noise.
- **Structured attribute extraction:** Extract task descriptions, assignees, and normalized ISO deadlines (`YYYY-MM-DD`).
- **Contextual reasoning & deduplication:** Link contextual acceptances (e.g., *"I'll handle it"*) and merge duplicate reminders using semantic similarity with strict compatibility safeguards.
- **Chronological task-state tracking:** Apply progress, completion, cancellation, reassignment, and deadline-modification updates in temporal order.
- **Interactive visualization:** Present confirmed tasks, `needs_review` flags, held review candidates, and unresolved items in an editable Streamlit Kanban interface with local persistence and JSON export.

---

## Main Features

- Timestamped conversation parsing (`parser_v2.py`)
- DistilBERT-based binary action-item detection (`models/action_classifier_v2_full/`)
- Rule-based discourse intent refinement (`discourse_refinement_e6.py`)
- Pretrained MiniLM sentence embeddings for semantic matching (`semantic_matcher.py`)
- Contextual task linking and conservative compound-task splitting
- Rule-based assignee and normalized deadline extraction (`task_extractor.py`)
- Chronological task-state tracking (`TODO`, `IN_PROGRESS`, `DONE`, `CANCELLED`)
- Duplicate reminder merging with assignee, deadline, negation, and object safeguards
- Separate display of `needs_review` tasks, held review candidates, and unresolved references/updates
- Interactive Streamlit Kanban board (`kanban_app.py`) with inline task editing (status, description, assignee, due date, review flag)
- Local board persistence (`data/processed/kanban_board.json`) and JSON export
- Runtime pipeline selector supporting both **V2 (E6.1)** and **V1 (Baseline)**

---

## System Architecture

```mermaid
flowchart TD
    A["Timestamped Transcript Input"] --> B["Transcript Parser (parser_v2.py)"]
    B --> C["DistilBERT Action Classifier [Learned: V2 Checkpoint, t=0.50]"]
    C --> D["Discourse & Update Router [Rule-Based: discourse_refinement_e6.py]"]
    D -->|IGNORE| E["Filtered Non-Action / Quoted / Negated"]
    D -->|REVIEW| F["Held Review Candidates UI"]
    D -->|UPDATE_EXISTING_TASK| G["Chronological State & Deadline Updater"]
    D -->|LINK_EXISTING_TASK / CREATE_NEW_TASK| H["Compound Splitter & Semantic Matcher [Pretrained MiniLM]"]
    H -->|Duplicate Merged| I["Existing Task Evidence"]
    H -->|New Task| J["Attribute Extractor [Rule-Based: task_extractor.py]"]
    G --> K["Structured Task List (TODO / IN_PROGRESS / DONE / CANCELLED)"]
    J --> K
    K --> L["Streamlit Kanban Board (kanban_app.py)"]
    F --> L
```

- **Learned NLP components:** `distilbert-base-uncased` fine-tuned for binary action-item classification; pretrained `sentence-transformers/all-MiniLM-L6-v2` for semantic similarity.
- **Deterministic rule-based components:** Transcript parsing, discourse routing (`discourse_refinement_e6.py`), compound-task splitting, compatibility safeguards, attribute/deadline extraction (`task_extractor.py`), and state-transition validation.

---

## NLP Methodology

1. **Binary Text Classification (DistilBERT):** Tokenizes utterances (max length `128`) and computes `P(ACTION_ITEM)` using `distilbert-base-uncased` fine-tuned with class-weighted cross-entropy loss (`NONE: 0.5798`, `ACTION_ITEM: 3.6345`) to handle class imbalance (`~13.8%` positive).
2. **Discourse Intent Recognition:** Linguistic patterns distinguish explicit requests, named assignments, personal commitments, conditional assignments, unconfirmed suggestions, quoted/reported speech, negative constraints, clarification questions, and task reminders.
3. **Semantic Sentence Embeddings (MiniLM):** Uses pretrained `sentence-transformers/all-MiniLM-L6-v2` (inference-only, not fine-tuned) via `transformers` with attention-mask-aware mean pooling and L2 normalization (`384`-dimensional unit vectors) and cosine similarity (`duplicate >= 0.78`, `context >= 0.65`, `tie_margin = 0.05`).
4. **Contextual Linking & Deduplication Safeguards:** Semantic matches are gated by terminal-task checks (`DONE`/`CANCELLED`), negation checks (excluding `"don't forget to"` reminders), conflicting assignees, conflicting deadlines, distinct action-verb groups, non-generic object-token overlap, and multi-candidate tie margins.
5. **Information Extraction & Temporal Normalization:** Extracts assignees from imperatives, passive assignments, and first-person commitments, and normalizes relative/ISO deadlines (`tomorrow`, weekday names, `YYYY-MM-DD`) relative to message timestamps.
6. **Chronological State Tracking:** Processes task creations and updates (`STARTED`, `COMPLETED`, `CANCELLED`, `REASSIGNED`, `DEADLINE_MODIFIED`, `POSTPONED`, `FUTURE_START_INTENTION`) in message order so terminal tasks cannot be reopened or linked.
7. **Deferred Five-Class Discourse Model:** A 5-class learned discourse model (`E3.1`, using AMI and LEDA candidate pools) was investigated but deferred due to domain mismatch and insufficient task-specific `ACCEPTANCE` and `UPDATE` annotations.

---

## Dataset and Training

- **Binary Action-Classification Dataset:**
  - **Training:** `6,971` samples (`959` `ACTION_ITEM`, `6,012` `NONE`)
  - **Validation:** `848` samples (`109` `ACTION_ITEM`, `739` `NONE`)
  - **Test:** `929` samples (`109` `ACTION_ITEM`, `820` `NONE`)
  - Verified zero within-split or cross-split normalized text duplicates and zero detected `meeting_id` overlap among records with available meeting IDs (`15` records — `11` train, `2` validation, `2` test — have missing `meeting_id` values and were assigned unique fallback group IDs during splitting).
- **E2 Training Summary (`training/train_action_classifier_v2.py`):**
  - Fresh `distilbert-base-uncased` trained with FP16 AMP on NVIDIA GeForce RTX 2050 (4 GB VRAM), `batch_size = 8`, `grad_accum = 2` (effective `16`), `lr = 2e-5`, `max_length = 128`, early stopping patience `1`.
  - **Best checkpoint:** Saved at **Epoch 2** of 3 (`val_loss = 0.4099`, validation positive-class `F1 = 0.6611` at threshold `0.50`).
  - **Weak-label binary classifier test set (`929` samples, threshold `0.50`):** V2 improved weak-label test positive-class F1 from `55.02%` (V1) to `60.66%` (`AP: 0.5475 -> 0.6384`, `ECE: 0.1013 -> 0.0615`). *(These weak-label sentence-level classifier metrics are distinct from the manually reviewed end-to-end conversation benchmark results below.)*
- **Discourse Corpus Investigation (Not Used in Training):** Preprocessed AMI Meeting Corpus (`110,769` utterances, `139` meetings, `15` labels) and analyzed LEDA (`8,230` email segments, `17` multilabel categories) to prepare a `500`-sample annotation candidate pool (`50`-sample pilot), which was deferred from training.

---

## Experimental Development

- **E0 (Baseline):** Preserved original V1 DistilBERT checkpoint (`1,200` train / `300` val subset) and rule-based pipeline.
- **E1 & E1.1 (Threshold Optimization & Diagnostics):** Swept `0.10–0.95` on validation; proved threshold tuning alone (`0.45–0.60`) had zero E2E impact because V1 probabilities were polarized (`0/59` benchmark messages in `[0.45, 0.60)`) and `51/59` messages hit `UNKNOWN` discourse.
- **E2 (Full-Dataset Classifier):** Fine-tuned DistilBERT on all `6,971` samples (`models/action_classifier_v2_full/`).
- **E3.1 (Discourse Dataset Preparation):** Prepared `500` AMI/LEDA candidates and guidelines; deferred 5-class training after pilot review.
- **E4 (Semantic Matching):** Added pretrained `all-MiniLM-L6-v2` duplicate/context matching (`semantic_matcher.py`).
- **E5 (Discourse Refinement):** Added generalized discourse/update routing (`discourse_refinement_v2.py`), cutting dev-benchmark FPs from `18` to `0`.
- **E6.1 (Correctness & Evaluation Integrity):** Fixed chronological update execution, deadline unwrapping, compound splitting, pronoun safeguards, and honest `incorrect_merges` reporting (`discourse_refinement_e6.py`).
- **E6.2 (Fresh Benchmark Evaluation):** Evaluated frozen V1 vs. E6.1 on `40` fresh, author-reviewed conversations (`45` gold tasks).
- **E6.3 (Application Integration):** Integrated E6.1 into `kanban_app.py` via `v2_pipeline_wrapper.py` with `@st.cache_resource`.

---

## Final Performance

### Development Benchmark (`20` Conversations, `20` Gold Tasks)
| Metric | V1 | V2 (E6.1) |
|---|---:|---:|
| Precision | 45.95% | **100.00%** |
| Recall | 85.00% | **90.00%** |
| F1-score | 59.65% | **94.74%** |

### Fresh Benchmark (`40` Developer-Authored, Author-Reviewed Conversations, `45` Gold Tasks)
| Metric | V1 | V2 (E6.1) |
|---|---:|---:|
| True positives | 41 | 39 |
| False positives | 16 | **4** |
| False negatives | 4 | 6 |
| Precision | 71.93% | **90.70%** |
| Recall | **91.11%** | 86.67% |
| F1-score | 80.39% | **88.64%** |
| Assignee accuracy | 87.80% (36/41) | **92.31% (36/39)** |
| Deadline accuracy | 85.37% (35/41) | **97.44% (38/39)** |
| Status accuracy *(excl. `FB35_T1`)* | 100.00% (40/40) | 100.00% (38/38) |

- **Key takeaways:** **75% reduction in false positives** (`16 -> 4`), **+8.25 percentage-point improvement in F1** (`80.39% -> 88.64%`), and **-4.44 percentage-point reduction in recall** (`91.11% -> 86.67%`).
- **Confirmed-only V2 metrics (`41` confirmed tasks, excluding `2` `needs_review` tasks):** Precision `95.12%`, Recall `86.67%`, F1 `90.70%`.
- **Attribute denominators & exclusions:** Attribute accuracies are computed over matched tasks (`41` for V1, `39` for V2); `FB35_T1` had an ambiguous post-completion status and was excluded from status accuracy (`40` for V1, `38` for V2).
- **Verification:** Automated regression suite **`73 passed, 0 failed`** (`python -m pytest tests/ -q`); all `10` manual Streamlit application verification checks were confirmed by the project author.
- **Benchmark limitation:** The fresh benchmark is developer-authored and author-reviewed rather than naturally collected workplace data, so results do not represent universal real-world accuracy.

---

## Installation and Setup

### 1. Clone the Repository and Create Virtual Environment
```bash
git clone https://github.com/saikrishna-billa/Thread2Task-NLP-Kanban.git
cd Thread2Task-NLP-Kanban
python -m venv venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source venv/bin/activate`

### 2. Install Dependencies
- **CPU inference:**
  ```bash
  pip install -r requirements.txt
  ```
- **Optional CUDA-enabled GPU inference (CUDA 12.8):**
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  pip install -r requirements.txt
  ```
- **Training & evaluation dependencies:**
  ```bash
  pip install -r requirements-train.txt
  ```
- *Note on minimum versions:* The minimum version specifiers in `requirements.txt` and `requirements-train.txt` have not been independently tested; exact verified versions are preserved in `requirements_v1.txt`.
- *Verified project environment:* Windows 11, Python `3.13.1`, `torch 2.11.0+cu128`, `transformers 5.20.1`, `streamlit`, NVIDIA GeForce RTX 2050 (4 GB VRAM).

### 3. Model Checkpoints & Offline Caching
Large `*.safetensors` weights (`255.43 MB` each) are excluded from Git, and **download links for the trained checkpoints are pending publication**.
- **Locally fine-tuned checkpoints (pending separate publication):**
  - Place V2 checkpoint files (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`) in `models/action_classifier_v2_full/`.
  - Place V1 baseline checkpoint files in `models/action_classifier/`.
- **Publicly available MiniLM model (`sentence-transformers/all-MiniLM-L6-v2`):**
  Pre-cache once while online so the app runs offline (`local_files_only=True`):
  ```bash
  python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2'); AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')"
  ```

### 4. Launch the Application
```bash
streamlit run kanban_app.py
```

---

## Usage Example

Paste a timestamped conversation into **1. Process a conversation** in `kanban_app.py`:
```text
[2026-12-07 09:00] Priya: Rohan, please upload the dataset ethics form by Wednesday.
[2026-12-07 09:02] Rohan: Got it, I'm on it.
[2026-12-07 09:05] Elena: Maybe we could also add a demo video later.
[2026-12-07 09:10] Priya: Rohan, reminder to upload the dataset ethics form by Wednesday.
```

1. Ensure **V2 (E6.1)** is selected in the sidebar (`NLP pipeline`).
2. Check the replacement confirmation box if a board is already loaded, then click **Extract tasks using NLP**.
3. **Illustrative expected board output:**
   - **TODO (`1`):** *"Upload the dataset ethics form"* — Assignee: `Rohan`, Due: `2026-12-09`, linked evidence from `m0001`, `m0002`, and duplicate reminder `m0004`.
   - **Section 4 (`Held review candidates`):** *"Maybe we could also add a demo video later."* (`SUGGESTION`), not promoted to a confirmed Kanban card.
4. Use **Edit task** on any card to adjust status/assignee/deadline, **Save board** to persist to `data/processed/kanban_board.json`, or **Download board JSON** to export.

---

## Repository Structure

```text
Thread2Task_V2/
├── kanban_app.py                        # Active Streamlit Kanban UI entry point
├── v2_pipeline_wrapper.py               # V2 (E6.1) application inference wrapper
├── discourse_refinement_e6.py           # Final E6.1 discourse, splitting & state logic
├── semantic_matcher.py                  # MiniLM embeddings & compatibility safeguards
├── action_pipeline.py                   # V1 DistilBERT inference & triage pipeline
├── discourse_engine.py                  # V1 rule-based discourse cues
├── context_engine.py                    # V1 lexical context consolidation
├── task_extractor.py                    # Assignee & temporal deadline extraction
├── task_state_engine.py                 # Task-state event detection & transitions
├── parser_v2.py                         # Timestamped transcript parser
├── run_pipeline.py                      # V1 end-to-end pipeline entry point
├── app.py                               # Legacy V1 Streamlit prototype (superseded)
├── discourse_refinement_v2.py           # E5 reference discourse module
├── models/
│   ├── action_classifier_v2_full/       # E2 fine-tuned DistilBERT checkpoint (V2)
│   ├── action_classifier/               # V1 DistilBERT checkpoint
│   └── action_classifier_baseline/      # Preserved V1 backup checkpoint
├── evaluation/
│   ├── evaluate_end_to_end.py           # 20-conversation dev benchmark evaluator
│   └── evaluate_fresh_benchmark.py      # 40-conversation fresh benchmark evaluator
├── training/
│   ├── train_action_classifier_v2.py    # E2 full-dataset DistilBERT training script
│   ├── optimize_action_threshold.py     # E1 threshold sweep script
│   ├── diagnose_threshold_behavior.py   # E1.1 probability & override diagnostics
│   ├── prepare_ami_dataset.py           # AMI XML preprocessing
│   ├── analyze_leda_dataset.py          # LEDA dataset analysis
│   ├── prepare_discourse_annotation.py  # E3.1 500-candidate preparation
│   ├── run_e4_semantic_experiment.py    # E4 semantic matching evaluation
│   ├── run_e5_discourse_experiment.py   # E5 5-way E2E evaluation
│   ├── run_e6_1_experiment.py           # E6.1 functional & 3-way E2E evaluation
│   └── prepare_fresh_benchmark.py       # E6.2 40-conversation benchmark builder
├── data/evaluation/v2/                  # Structured evaluation reports (E1–E6.3)
├── tests/                               # Unit, integration & regression test suite
├── docs/                                # Repository prep & GitHub publication plan
├── requirements.txt                     # Application inference dependencies
├── requirements-train.txt               # Training & evaluation dependencies
└── requirements_v1.txt                  # Full frozen environment snapshot
```

---

## Testing

Run the full automated regression and integration test suite:
```bash
python -m pytest tests/ -q
```

Run benchmark evaluations:
```bash
python evaluation/evaluate_end_to_end.py
python evaluation/evaluate_fresh_benchmark.py
```

---

## Limitations and Future Scope

- **Incomplete pronoun resolution:** Multi-turn cross-message pronouns (e.g., *"I can review it once it's ready"*) are held for review when ambiguous rather than resolved automatically.
- **Limited compound-task splitting:** Only conservative two-clause `"and"` splits with explicit action verbs are supported; sequential multi-turn splits remain out of scope.
- **Indirect request recognition:** Very polite or implicit requests can fall below the `0.50` classifier threshold and be held as `REVIEW`.
- **Remaining false positives and false negatives:** Short evaluative remarks (*"That's helpful"*) occasionally trigger the binary classifier, while some conditional or split-clause tasks miss lexical alignment.
- **Limited temporal expression coverage:** Informal phrases like `"tonight"` or `"next quarter"` are not normalized by `task_extractor.py`.
- **Lexical evaluation alignment:** `align_tasks` uses normalized token F1 (`>= 0.50`), which can penalize valid tasks with conditional prefixes.
- **Small developer-authored benchmark:** `40` author-reviewed conversations provide controlled validation but do not substitute for naturally collected workplace transcripts.
- **Deferred learned discourse classifier:** Training a 5-class discourse model on task-annotated workplace conversations remains key future work.

---

## Author and Academic Affiliation

**Billa Saikrishna**
Roll No: `124AD0047`
B.Tech — Artificial Intelligence and Data Science
Indian Institute of Information Technology Design and Manufacturing Kurnool
