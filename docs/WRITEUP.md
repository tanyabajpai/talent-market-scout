# Talent Market Scout: write-up

## Architecture
An explicit LangGraph `StateGraph` with a typed `ScoutState`. Each field has one owning node; reducers exist only where state
accumulates: `postings` (merge + de-duplicate across fetch loops), `batch_results` (written concurrently by `Send` branches),
`qa_log` and `run_notes` (append-only audit trail). Flow: intake → assess → [clarify] → plan → [approve plan] → fetch ⇄ broaden →
dispatch → parallel `analyse_batch` → merge → write_brief.

Key choice: **the LLM extracts, code computes.** The model decides if a request is clear, drafts the plan, decides which tool calls to
make, flags relevance and lists skills per posting, and writes the prose. Salary percentiles, counts, employers, recency, the salary band and
the confidence tags are computed deterministically, so every number in the brief traces to postings and I can defend each one.
Both routing decisions live in the graph as conditional edges: `route_clarity` (clarify or skip) and `route_enough`
(enough postings, or broaden, max 2 retries). Confidence thresholds (High ≥30 postings, Medium ≥10, pay 20/8, capped at Medium when the search ended thin) are
in `config.py` and are set to what I consider safe to share: fewer than ~10 postings can be moved by one employer.

## Human-in-the-loop
Pause 1 (`clarify`): `assess` returns `is_clear` plus 1–3 questions. If unclear, `clarify` calls `interrupt({questions})`; the run is checkpointed
(`MemorySaver`) under a `thread_id`. The caller resumes with `Command(resume=answers)` on the same thread; answers go into `qa_log`, and control
returns to `assess`, which can ask one sharper follow-up. After 2 rounds it proceeds with stated assumptions so a vague user can't loop it forever.
Pause 2 (`approve_plan`, optional): the user approves, edits fields directly, or gives free-text feedback that re-runs `plan`.
Nodes do no side effects before `interrupt()`, because LangGraph re-executes the node from the top on resume.

## Failure modes (honest)
- **Thin data in smaller markets.** Adzuna's pay disclosure is low; salary bands can rest on a handful of postings. Confidence tags show this, but
  the band is still printed.
- **Salary period heuristics** (hourly <500, monthly ≤15,000) can misclassify unusual ranges (e.g. part-time pay).
- **Relevance** depends on title matching plus the LLM reading a 500-character snippet; it can keep adjacent roles or drop unusual titles.
- **LLM prose can drift** from FACTS despite the prompt; I don't yet programmatically verify that numbers in insight text match the computed metrics.
- **Outlook is a judgement**, not a validated time-to-hire model. Postings show demand, not supply.
- **No FX**; reposted ads inflate counts; in-memory checkpointer/store lose state on restart.
- **Tested offline** with a fake LLM and fake API (pause/resume, broadening limits, >200 batching, 429s, LLM failure). Real-model behaviour
  is checked only by the sample runs.

## What's next
1. Verifier pass that checks every number in the brief text against the metrics, retrying the writer on mismatch.
2. Real supply-side signal (e.g. candidate/graduate counts) so the outlook isn't demand-only; calibrate the outlook thresholds.
3. SQLite/Postgres checkpointer and Store for durable runs and preferences; FX conversion; multiple job sources with cross-source de-duplication.
4. Evaluation set of roles/locations with human-labelled relevance to measure extraction and broadening quality.
