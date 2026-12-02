# GitHub Publication Plan — Thread2Task V2

## 1. Current Local Git State
- **Target GitHub repository:** `https://github.com/saikrishna-billa/Thread2Task-NLP-Kanban`
- **Local `D:\Thread2Task_V2` Git state:** Unborn `master` branch (`0` commits), `no remote` configured, with initial files staged (`A`) and V2 files untracked (`??`).
- **Implication:** `D:\Thread2Task_V2` does not share commit history with the GitHub `main` branch. Merging directly would require `--allow-unrelated-histories` or risk overwriting V1 history.

## 2. Recommended Safe Publication Workflow (Do Not Force-Push)

1. **Clone the existing GitHub repository into a clean staging folder** (preserving V1 history and leaving `D:\Thread2Task` untouched):
   ```bash
   git clone https://github.com/saikrishna-billa/Thread2Task-NLP-Kanban.git D:\Thread2Task_GitHub_Staging
   cd D:\Thread2Task_GitHub_Staging
   ```
2. **Create and push a V1 backup tag on `main`:**
   ```bash
   git checkout main
   git tag -a v1.0-baseline -m "Preserve V1 baseline before Thread2Task V2 integration"
   git push origin v1.0-baseline
   ```
3. **Create a separate V2 branch from `main`:**
   ```bash
   git checkout -b v2-nlp-upgrade
   ```
4. **Sync clean V2 files into the `v2-nlp-upgrade` working tree** (using `.gitignore` exclusions: no `venv/`, `data/raw/`, `data/processed/`, `models/**/*.safetensors`, `.pytest_cache/`, or `*.log`).
5. **Verify staged files before committing:**
   ```bash
   git status
   git diff --stat
   ```
   Confirm no `*.safetensors` (`255 MB`), `ami_public_manual_1.6.2.zip` (`21.8 MB`), or `.env` files are included.
6. **Commit and push the feature branch for PR inspection:**
   ```bash
   git add -A
   git commit -m "Add Thread2Task V2 (E2 DistilBERT, E6.1 discourse/state, MiniLM matcher, fresh benchmark)"
   git push -u origin v2-nlp-upgrade
   ```
7. **Review & merge via GitHub Pull Request** into `main` after inspecting the diff on GitHub.

## 3. Model Distribution Strategy
- `models/action_classifier_v2_full/model.safetensors` (`255.43 MB`) and `models/action_classifier/model.safetensors` (`255.43 MB`) exceed GitHub's `100 MB` file limit and are excluded by `.gitignore`.
- Distribute the fine-tuned `*.safetensors` weights separately (e.g., GitHub Release asset or institutional archive) with instructions to place them in `models/action_classifier_v2_full/` and `models/action_classifier/`.
- `sentence-transformers/all-MiniLM-L6-v2` is publicly hosted on Hugging Face Hub and cached locally via the setup command in `README.md`.
