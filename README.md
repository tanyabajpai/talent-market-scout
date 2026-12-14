# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed
talent market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role is to fill.
Postings come from the **Adzuna** API; the LLM extracts and writes, **code does all the counting**, so every number traces to real postings.

## Graph

```
START → intake → assess ──not clear──► clarify (interrupt ⏸) ─► assess (re-check, max 2 rounds)
                    │ clear
                    ▼
        ┌──────► plan → approve_plan (interrupt ⏸, optional)
        │ feedback          │ approved
        └───────────────────┘ ▼
                        fetch (tool calling) ──enough?──► dispatch ──Send──► analyse_batch ×N ─► merge ─► write_brief ─► END
                            ▲        │ too few (max 2 retries)
                            └─ broaden
```

| Requirement | Where |
|---|---|
| `StateGraph` + typed state | `scout/state.py`, `scout/graph.py` |
| `interrupt()` / `Command(resume=…)` | `clarify` and `approve_plan` in `scout/nodes.py` |
| Checkpointer (same thread resumes) | `MemorySaver` in `build_graph` |
| Conditional edges (2 decisions) | `route_clarity`, `route_enough` |
| `@tool` jobs API bound to the model | `scout/tools.py` (`search_jobs`), bound in `llm.tool_model()` |
| Pydantic structured output | `scout/schemas.py`, `llm.structured_call` (retry → fallback model) |
| Second pause (approve plan) | `approve_plan` (on by default in the UI, `--review-plan` in CLI) |
| Parallel batches with `Send` | `fan_out` → `analyse_batch` (50 postings per call) |
| Retries / fallback model | `llm.structured_call`, API backoff in `tools.py` |
| Long-term memory (Store) | currency preference saved/loaded via `InMemoryStore` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add ANTHROPIC_API_KEY (or OPENAI_API_KEY + LLM_MODEL=openai:gpt-4o) and Adzuna keys
```
Free Adzuna keys: https://developer.adzuna.com/

## Run

```bash
python main.py "Data Analyst" "Bangalore"                 # clear request: goes straight through
python main.py "Engineer" "Texas" --review-plan --out out # ambiguous: asks questions, then lets you approve the plan
streamlit run app.py                                      # minimal web UI handling both pauses
python scripts/run_samples.py                             # regenerate samples/ (needs real keys)
pytest                                                    # 14 offline tests: fake LLM + fake API, no keys
```

## Design notes

- **Division of labour.** The LLM does language work (is the request clear, plan, per-posting relevance and skill extraction, prose).
  Code does arithmetic: salary percentiles, skill counts, employers, recency, confidence tags, salary band.
- **Salary.** Only employer-stated pay is used (Adzuna's *predicted* salaries are ignored). Values are converted to one period
  (annual) with magnitude heuristics (hourly / monthly), swapped min/max fixed, outliers >5× from the median dropped. Every
  adjustment is reported in the run notes.
- **Skills.** Extracted per posting, merged through an alias table (Postgres/PostgreSQL…), counted once per posting.
- **Confidence (assigned in code, `config.py`).** High ≥30 postings behind the finding, Medium ≥10, else Low. Pay uses 20 / 8 because
  pay is sparser. If the search ended under target after broadening, High is capped at Medium.
- **Broadening.** Fewer than `min(15, max(3, target/3))` title-matched postings → broaden (more titles, longer window, wider location), max 2 times, then continue and say so.
- **Failures.** API 429/5xx/timeouts retry with backoff; failed pages return partial results; a failed LLM batch falls back to title matching;
  no postings at all yields an honest empty brief, never a crash.

## Known limitations

- Adzuna has no India-specific salary coverage for many roles, so pay samples can be small (the brief says so via Low confidence).
- Salary period detection is heuristic; very unusual pay formats may be mis-classified.
- No FX conversion: if you ask for a currency other than the local one, pay is shown in local currency and the run notes say so.
- Relevance relies on title matching + LLM judgement from 500-char description snippets.
- The hiring outlook is an LLM judgement from computed facts, not a validated model of time-to-hire.
- `MemorySaver` / `InMemoryStore` are in-process: a restart loses paused runs and saved preferences (swap in SQLite/Postgres savers for production).
- Adzuna's `max_days_old` and de-duplication only catch exact repeats; reposted ads under different titles can inflate counts.
