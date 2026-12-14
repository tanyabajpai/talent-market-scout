# Talent Market Scout Agent

A human-in-the-loop **LangGraph** agent that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed
talent market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role is to fill.
Postings come from the **Adzuna** API. The LLM extracts and writes; **code does all the counting**, so every number traces to real postings.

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
| Pydantic structured output | `scout/schemas.py`, `llm.structured_call` (retry, then fallback model) |
| Second pause (approve plan) | `approve_plan` (on by default in the UI, `--review-plan` in the CLI) |
| Parallel batches with `Send` | `fan_out` → `analyse_batch` |
| Retries / fallback model | `llm.structured_call`; API backoff in `tools.py` |
| Long-term memory (Store) | currency preference saved/loaded via `InMemoryStore` |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env      # Windows: copy .env.example .env
```

Edit `.env` and add:

1. **Adzuna keys** (free): https://developer.adzuna.com/ → `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`
2. **One LLM provider** (see below).

Never commit `.env`; it is git-ignored.

### LLM providers

Set `LLM_MODEL` as `<provider>:<model>`. Any provider supported by LangChain's `init_chat_model` works, plus OpenRouter.

| Provider | `.env` |
|---|---|
| Anthropic | `ANTHROPIC_API_KEY=...`, `LLM_MODEL=anthropic:claude-sonnet-5-5` |
| OpenAI | `OPENAI_API_KEY=...`, `LLM_MODEL=openai:<model>` |
| Google Gemini (free tier) | `GOOGLE_API_KEY=...`, `LLM_MODEL=google_genai:gemini-3.5-flash-lite` |
| OpenRouter | `OPENROUTER_API_KEY=...`, `LLM_MODEL=openrouter:<model-id>` |

`FALLBACK_LLM_MODEL` is used when the primary model returns malformed structured output twice.

### Free-tier setup (Google Gemini)

No paid key is needed. Create a free key at https://aistudio.google.com/apikey and use:

```
GOOGLE_API_KEY=your-key
LLM_MODEL=google_genai:gemini-3.5-flash-lite
FALLBACK_LLM_MODEL=google_genai:gemini-2.5-flash
MAX_TOOL_ROUNDS=1
BATCH_SIZE=100
```

Free tiers allow only ~20 requests per day per model. `MAX_TOOL_ROUNDS=1` and `BATCH_SIZE=100` keep a run to about 6–8 LLM calls.
Model names change over time; list the models your key can use with:

```bash
python -c "import os;from dotenv import load_dotenv;load_dotenv();from google import genai;c=genai.Client(api_key=os.environ['GOOGLE_API_KEY']);[print(m.name) for m in c.models.list() if 'generateContent' in (m.supported_actions or [])]"
```

If the LLM cannot be used at all (missing package, bad key, no quota), the agent **stops with a clear error** instead of producing a degraded brief.

## Run

```bash
python main.py "Data Analyst" "Bangalore"                  # clear request: goes straight through
python main.py "Engineer" "Texas" --review-plan --out out  # ambiguous: asks questions, then lets you approve the plan
streamlit run app.py                                       # minimal web UI handling both pauses
python scripts/run_samples.py                              # regenerate samples/ (needs real keys)
python -m pytest -q                                        # 14 offline tests (fake LLM + fake API, no keys needed)
```

CLI options: `--seniority`, `--work-mode {remote,onsite,hybrid}`, `--currency`, `--details`, `--review-plan`, `--user-id`, `--out DIR`.

## Samples

`samples/` holds two real runs (each with `brief.json`, `brief.md` and `questions.json`):

- `01_clear_data_analyst_bangalore/`: a clear request that goes straight through (no pause).
- `02_ambiguous_engineer_texas/`: "Engineer, Texas" triggers the clarifying pause; the questions and answers are in `questions.json`.

## Design notes

- **Division of labour.** The LLM does language work: is the request clear, the plan, per-posting relevance and skill extraction, the prose.
  Code does arithmetic: salary percentiles, skill counts, employers, recency, confidence tags and the salary band.
- **Salary.** Only employer-stated pay is used (Adzuna's *predicted* salaries are ignored). Values are converted to one period
  (annual) with magnitude heuristics for hourly and monthly pay, swapped min/max are fixed, and outliers more than 5× from the median are dropped.
  Every adjustment is reported in the run notes.
- **Skills.** Extracted per posting, merged through an alias table (Postgres/PostgreSQL…), and counted once per posting.
- **Confidence tags** (assigned in code, thresholds in `scout/config.py`). High: ≥30 postings behind the finding; Medium: ≥10; otherwise Low.
  Pay uses 20 / 8 because pay data is sparser. If the search ended under target after broadening, High is capped at Medium.
- **Broadening.** Fewer than `min(15, max(3, target/3))` title-matched postings triggers a broader search (more titles, longer window,
  wider location), at most 2 times. After that it continues with what it has and says so in the brief.
- **Failure handling.** API 429/5xx/timeouts retry with backoff; failed pages return partial results; a failed LLM batch falls back to
  title matching; no postings at all yields an honest empty brief. A dead LLM (bad key, no quota) stops the run loudly.
- **Write-up.** See [`docs/WRITEUP.md`](docs/WRITEUP.md).

## Known limitations

- Adzuna's pay disclosure is low in many markets (India especially), so salary bands can rest on few postings; the confidence tags say so.
- Salary period detection is heuristic; unusual pay formats may be misclassified.
- No FX conversion: if you ask for a currency other than the local one, pay is shown in the local currency and the run notes say so.
- Relevance relies on title matching plus LLM judgement from 500-character description snippets.
- The hiring outlook is an LLM judgement from computed facts, not a validated model of time-to-hire. Postings show demand, not talent supply.
- The brief's prose is not programmatically checked against the computed metrics.
- `MemorySaver` and `InMemoryStore` are in-process: a restart loses paused runs and saved preferences (swap in SQLite/Postgres savers for production).
- Reposted ads under different titles can inflate counts; de-duplication only catches exact repeats.

## Project layout

```
main.py               CLI
app.py                Streamlit UI (handles both pauses)
scout/
  graph.py            StateGraph wiring and conditional edges
  state.py            typed ScoutState and reducers
  nodes.py            nodes and routing functions
  tools.py            Adzuna @tool (retry/backoff)
  llm.py              structured output, retries, fallback model, provider setup
  analysis.py         deterministic salary / skill / demand statistics, confidence
  schemas.py          Pydantic models (LLM outputs and the final brief)
  prompts.py          prompts
  render.py           brief → Markdown
  runner.py           drives the graph, handles pauses for any front end
scripts/run_samples.py
tests/                offline tests
docs/WRITEUP.md
samples/
```