# Thread2Task V2 — Fresh Benchmark Annotation Guidelines

> [!NOTE]
> These guidelines define the gold-standard task annotation rules for the 40-conversation fresh evaluation benchmark (`fresh_benchmark_gold_draft.json`). All annotations are currently labeled `AI_DRAFT_PENDING_HUMAN_REVIEW` and must be reviewed by a human annotator before final evaluation.

## 1. Task Definition
A **gold task** is a concrete, confirmed work obligation assigned to or committed to by a participant (or team) that has a clear deliverable or action.

### Inclusion Criteria
- **Explicit assignments & requests:** Directives, imperatives, or polite requests (*"Priya, please upload the lab slides by Wednesday"*).
- **Personal commitments:** First-person commitments introducing a new deliverable (*"I'll draft the budget memo tonight"*).
- **Confirmed conditional obligations:** Firm conditions tied to an explicit deliverable (*"If the build is green, Sam will tag the release"*).
- **Independent compound obligations:** Multiple distinct deliverables in one message (*"Update the syllabus and email the room booking"* → 2 gold tasks).

### Exclusion Criteria (NOT Gold Tasks)
- **Unconfirmed suggestions / brainstorming:** *"Maybe we could try a different venue"*, *"What if we use SQLite?"*
- **Quoted / reported speech:** *'The reviewer wrote, "Please add an ablation table"'* (unless a speaker separately commits to doing it).
- **Negative constraints:** *"Don't merge anything before Monday."*
- **Non-task questions & social chat:** Greetings, agenda setting, clarification questions, opinion agreement (*"I agree"*).

## 2. Attribute & State Rules
- **`assignee`:** Only populate when explicitly named in an assignment or committed to by a speaker. Use `null` if unassigned/team-wide.
- **`due_date`:** Normalized ISO date (`YYYY-MM-DD`) relative to the message timestamp. Use `null` if no deadline is established.
- **`status`:** Final status at the end of the conversation (`TODO`, `IN_PROGRESS`, `DONE`, `CANCELLED`).
  - Future start intentions (*"I'll start tomorrow"*) remain `TODO` unless work is reported as already started (`IN_PROGRESS`).
  - Paraphrased reminders for an existing task do **not** create a second gold task; they link to the existing task.
- **`source_messages` & `expected_links`:** Record the originating message ID (`m0001`, etc.) and any subsequent acceptance, reminder, or state-update message IDs linked to that task.
- **`ambiguity_note`:** Document any genuine edge-case uncertainty for human reviewers without forcing a guess.
