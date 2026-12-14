"""Graph nodes and routing functions. Nodes that call interrupt() do no side effects before it,
because LangGraph re-runs the node from its start when the run resumes."""
import json
from collections import Counter

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import analysis, llm, prompts
from . import config as C
from .render import to_markdown
from .schemas import (BatchExtraction, BriefDraft, ClarityAssessment, HiringOutlook, HiringRequest,
                      Insight, MarketBrief, Recommendations, SalaryBand, SearchPlan)
from .tools import search_jobs

APPROVE_WORDS = {"", "y", "yes", "ok", "okay", "approve", "approved", "looks good", "lgtm"}


# ───────────────────────── 1. intake ─────────────────────────
def intake(state: dict, store: BaseStore | None = None):
    req = HiringRequest.model_validate(state.get("request") or {})
    notes = []
    if store is not None and not req.currency:
        item = store.get(("prefs", state.get("user_id") or "default"), "profile")
        if item and item.value.get("currency"):
            req.currency = item.value["currency"]
            notes.append(f"Currency {req.currency} taken from this user's saved preference.")
    return {"request": req.model_dump(), "clarify_rounds": 0, "broaden_attempts": 0, "plan_rounds": 0,
            "run_notes": notes}


# ───────────────────────── 2. clarify (human-in-the-loop #1) ─────────────────────────
def assess_request(state: dict):
    rounds = state.get("clarify_rounds", 0)
    payload = {"request": state["request"], "answers_so_far": state.get("qa_log", []), "clarify_round": rounds}
    try:
        a = llm.structured_call(ClarityAssessment, prompts.ASSESS_SYSTEM, json.dumps(payload))
    except llm.StructuredOutputError:
        req = HiringRequest.model_validate(state["request"])
        ok = bool(req.role.strip() and req.location.strip())
        a = ClarityAssessment(
            request=req, is_clear=ok,
            questions=[] if ok else ["What job role and which location should we analyse?"],
            assumptions=["Clarity check unavailable (LLM error); used the request as given."] if ok else [],
        )
    must_proceed = rounds >= C.MAX_CLARIFY_ROUNDS
    needs = (not a.is_clear) and not must_proceed
    notes = []
    if not needs:
        if not a.is_clear:
            notes.append(f"Request still vague after {rounds} clarification round(s); proceeded anyway.")
        notes += [f"Assumption: {x}" for x in a.assumptions]
    questions = a.questions[:3] or ["Could you be more specific about the role and the location?"]
    return {"request": a.request.model_dump(), "needs_clarification": needs,
            "pending_questions": questions if needs else [], "run_notes": notes}


def route_clarity(state: dict) -> str:
    """Conditional edge #1: pause to clarify, or skip straight to planning."""
    return "clarify" if state.get("needs_clarification") else "plan"


def _as_qa(questions: list[str], reply) -> list[dict]:
    if isinstance(reply, dict):
        reply = reply.get("answers", reply.get("answer", ""))
    if isinstance(reply, str):
        return [{"question": " / ".join(questions), "answer": reply.strip() or "(no answer)"}]
    answers = list(reply or [])
    return [{"question": q, "answer": str(answers[i]).strip() if i < len(answers) and str(answers[i]).strip() else "(no answer)"}
            for i, q in enumerate(questions)]


def clarify(state: dict):
    questions = state["pending_questions"]
    reply = interrupt({"type": "clarify", "questions": questions})   # ← run pauses here
    return {"qa_log": _as_qa(questions, reply), "clarify_rounds": state.get("clarify_rounds", 0) + 1,
            "pending_questions": []}


# ───────────────────────── 3. plan (+ human-in-the-loop #2) ─────────────────────────
def _clean_plan(plan: SearchPlan, notes: list[str]) -> SearchPlan:
    plan.country_code = plan.country_code.lower()
    if plan.country_code not in C.SUPPORTED_COUNTRIES:
        notes.append(f"Unsupported country '{plan.country_code}' in plan; defaulted to 'us'.")
        plan.country_code = "us"
    plan.target_postings = max(10, min(plan.target_postings, C.MAX_POSTINGS))
    return plan


def plan_search(state: dict):
    req = state["request"]
    notes: list[str] = []
    user = json.dumps({"request": req, "answers": state.get("qa_log", []),
                       "previous_plan": state.get("plan"), "user_feedback": state.get("plan_feedback")})
    try:
        plan = llm.structured_call(SearchPlan, prompts.PLAN_SYSTEM, user)
    except llm.StructuredOutputError:
        plan = SearchPlan(title_variants=[req["role"] or "jobs"], location=req["location"], country_code="us",
                          rationale="fallback plan (LLM unavailable)")
        notes.append("Planner LLM failed; used a minimal plan (country assumed 'us').")
    plan = _clean_plan(plan, notes)
    return {"plan": plan.model_dump(), "plan_approved": False, "plan_feedback": "",
            "plan_rounds": state.get("plan_rounds", 0) + 1, "run_notes": notes}


def approve_plan(state: dict, config: RunnableConfig):
    if not config.get("configurable", {}).get("approve_plan", True):
        return {"plan_approved": True}
    reply = interrupt({"type": "approve_plan", "plan": state["plan"]})   # ← second pause
    if isinstance(reply, dict) and reply.get("edits"):
        merged = {**state["plan"], **reply["edits"]}
        try:
            plan = _clean_plan(SearchPlan.model_validate(merged), [])
            return {"plan": plan.model_dump(), "plan_approved": True, "run_notes": ["User edited the search plan."]}
        except Exception:
            return {"plan_approved": False, "plan_feedback": "Invalid edits; please fix: " + json.dumps(reply["edits"])}
    approved = reply is True or (isinstance(reply, dict) and reply.get("approve")) or \
        (isinstance(reply, str) and reply.strip().lower() in APPROVE_WORDS)
    if approved or state.get("plan_rounds", 0) > C.MAX_PLAN_EDIT_ROUNDS:
        return {"plan_approved": True}
    feedback = reply.get("feedback") if isinstance(reply, dict) else str(reply)
    return {"plan_approved": False, "plan_feedback": feedback or "",
            "run_notes": [f"User asked to change the plan: {feedback}"]}


def route_plan_approval(state: dict) -> str:
    return "fetch" if state.get("plan_approved") else "plan"


# ───────────────────────── 4. fetch (tool calling) ─────────────────────────
def _min_relevant(plan: dict) -> int:
    return min(15, max(3, plan["target_postings"] // 3))


def _title_relevant_count(state: dict) -> int:
    return sum(1 for p in state.get("postings", []) if p.get("title_match"))


def fetch_postings(state: dict):
    plan = state["plan"]
    notes: list[str] = []
    new: list[dict] = []
    attempt = state.get("broaden_attempts", 0)
    msgs = [SystemMessage(prompts.FETCH_SYSTEM),
            HumanMessage(json.dumps({"plan": plan, "attempt": attempt, "postings_already_have": len(state.get("postings", []))}))]
    calls_made = 0
    try:
        model = llm.tool_model()
        for _ in range(C.MAX_TOOL_ROUNDS):
            ai = model.invoke(msgs)
            msgs.append(ai)
            if not ai.tool_calls:
                break
            for tc in ai.tool_calls[:8]:
                if tc["name"] != "search_jobs":
                    continue
                calls_made += 1
                tm = search_jobs.invoke(tc)
                msgs.append(tm)
                new += tm.artifact or []
                if str(tm.content).startswith("ERROR"):
                    notes.append(f"Jobs API: {tm.content}")
    except llm.LLMUnavailableError:
        raise
    
    except Exception as e:  # LLM/tool-loop failure must not kill the run
        notes.append(f"Tool-calling loop failed ({type(e).__name__}); fell back to direct searches.")
    if calls_made == 0:  # deterministic fallback: the plan is explicit enough to execute without the model
        for variant in plan["title_variants"][:4]:
            tm = search_jobs.invoke({"name": "search_jobs", "type": "tool_call", "id": f"fb-{variant}", "args": {
                "what": variant, "where": plan["location"], "country": plan["country_code"],
                "max_days_old": plan["max_days_old"], "pages": 2}})
            new += tm.artifact or []
            if str(tm.content).startswith("ERROR"):
                notes.append(f"Jobs API: {tm.content}")
    for p in new:
        p["title_match"] = analysis.title_matches(p["title"], plan["title_variants"])
    notes.append(f"Fetch pass {attempt + 1}: {len(new)} postings returned (before de-duplication).")
    return {"postings": new, "run_notes": notes}


def route_enough(state: dict) -> str:
    """Conditional edge #2: enough postings -> analyse; else broaden (max twice), then continue with what we have."""
    if _title_relevant_count(state) >= _min_relevant(state["plan"]):
        return "analyse"
    if state.get("broaden_attempts", 0) >= C.MAX_BROADEN_RETRIES:
        return "analyse"
    return "broaden"


def broaden_search(state: dict):
    attempt = state.get("broaden_attempts", 0) + 1
    old = state["plan"]
    notes: list[str] = []
    user = json.dumps({"attempt": attempt, "previous_plan": old, "request": state["request"],
                       "relevant_postings_found": _title_relevant_count(state)})
    try:
        plan = llm.structured_call(SearchPlan, prompts.BROADEN_SYSTEM, user)
        plan.country_code = old["country_code"]
    except llm.StructuredOutputError:
        plan = SearchPlan(**{**old, "max_days_old": min(180, old["max_days_old"] * 2),
                             "location": old["location"] if attempt == 1 else ""})
    plan = _clean_plan(plan, notes)
    notes.append(f"Broadened search (attempt {attempt}): days {old['max_days_old']}→{plan.max_days_old}, "
                 f"location '{old['location']}'→'{plan.location}', titles {plan.title_variants}.")
    return {"plan": plan.model_dump(), "broaden_attempts": attempt, "run_notes": notes}


# ───────────────────────── 5. analyse in batches (Send fan-out) ─────────────────────────
def dispatch(state: dict):
    posts = state.get("postings", [])
    notes = []
    n_rel = _title_relevant_count(state)
    if posts and n_rel < _min_relevant(state["plan"]):
        notes.append(f"Only {n_rel} title-matched postings after {state.get('broaden_attempts', 0)} broadening "
                     f"attempt(s); continued with what was found. Treat findings as directional.")
    if not posts:
        notes.append("No postings were retrieved.")
    if len(posts) > C.MAX_POSTINGS:
        notes.append(f"{len(posts)} postings found; analysed the {C.MAX_POSTINGS} best matches (cost cap).")
    return {"run_notes": notes}


def _ordered(postings: list[dict]) -> list[dict]:
    ranked = sorted(postings, key=lambda p: (not p.get("title_match"), p.get("days_old") if p.get("days_old") is not None else 9e9))
    return ranked[: C.MAX_POSTINGS]


def fan_out(state: dict):
    posts = _ordered(state.get("postings", []))
    if not posts:
        return "merge"
    role = state["request"]["role"]
    return [Send("analyse_batch", {"batch_id": i, "role": role, "batch": posts[i:i + C.BATCH_SIZE]})
            for i in range(0, len(posts), C.BATCH_SIZE)]


def analyse_batch(payload: dict):
    batch = payload["batch"]
    lines = [{"id": p["id"], "title": p["title"], "company": p["company"],
              "description": p["description"][: C.DESCRIPTION_CHARS]} for p in batch]
    try:
        out = llm.structured_call(BatchExtraction, prompts.BATCH_SYSTEM,
                                  f"Requested role: {payload['role']}\n\nPOSTINGS:\n{json.dumps(lines)}")
        by_id = {it.id: it for it in out.items if it.id in {p["id"] for p in batch}}
        items, missing = [], 0
        for p in batch:
            it = by_id.get(p["id"])
            if it is None:
                missing += 1
                items.append({"id": p["id"], "relevant": bool(p.get("title_match")), "skills": [], "analysed": False})
            else:
                items.append({"id": p["id"], "relevant": it.relevant, "skills": it.skills, "analysed": True})
        return {"batch_results": [{"batch_id": payload["batch_id"], "items": items, "failed": False, "missing": missing}]}
    except llm.StructuredOutputError:
        items = [{"id": p["id"], "relevant": bool(p.get("title_match")), "skills": [], "analysed": False} for p in batch]
        return {"batch_results": [{"batch_id": payload["batch_id"], "items": items, "failed": True, "missing": len(batch)}]}


def merge_analysis(state: dict):
    """Fan-in: combine batch results and compute every number in code."""
    req = state["request"]
    plan = state.get("plan", {})
    country = plan.get("country_code", "us")
    currency = (req.get("currency") or C.DEFAULT_CURRENCY.get(country, "USD")).upper()
    local = C.DEFAULT_CURRENCY.get(country, currency)
    notes = []
    if currency != local:
        notes.append(f"Requested currency {currency} differs from local {local}; no FX conversion is done, so pay is shown in {local}.")
        currency = local

    results = state.get("batch_results", [])
    ex = {it["id"]: it for b in results for it in b["items"]}
    sent = _ordered(state.get("postings", []))
    relevant = [p for p in sent if ex.get(p["id"], {}).get("relevant")]
    failed = sum(b["failed"] for b in results)
    unanalysed = sum(1 for it in ex.values() if not it.get("analysed"))

    demand = analysis.demand_stats(relevant, len(state.get("postings", [])))
    pay = analysis.salary_stats(relevant, currency)
    skill_counts = analysis.count_skills([ex[p["id"]]["skills"] for p in relevant])
    n = len(relevant)
    skills = [{"skill": s, "postings": c, "pct": round(100 * c / n, 1)} for s, c in skill_counts[:12]] if n else []
    thin = n < _min_relevant(plan) if plan else True

    notes.append(f"Postings fetched (unique): {len(state.get('postings', []))}; sent to analysis: {len(sent)} in "
                 f"{len(results)} batch(es); judged relevant: {n}.")
    if failed or unanalysed:
        notes.append(f"{failed} batch(es) failed and {unanalysed} posting(s) were not analysed by the LLM; "
                     f"they fall back to title matching and contribute no skills.")
    if pay["estimated_pay_ignored"]:
        notes.append(f"Ignored {pay['estimated_pay_ignored']} posting(s) whose salary was an Adzuna estimate, not employer-stated.")
    if pay["converted_to_annual"]:
        notes.append(f"{pay['converted_to_annual']} salary value(s) looked hourly/monthly and were converted to annual.")
    if pay["outliers_dropped"]:
        notes.append(f"Dropped {pay['outliers_dropped']} salary outlier(s) (more than 5x away from the median).")
    return {"stats": {"demand": demand, "compensation": pay, "skills": skills, "thin_search": thin,
                      "currency": currency}, "run_notes": notes}


# ───────────────────────── 6. brief ─────────────────────────
def _n_for(dim: str, stats: dict) -> int:
    return stats["compensation"]["n_with_salary"] if dim == "compensation" else stats["demand"]["relevant_postings"]


def _fallback_draft(stats: dict, role: str, location: str) -> BriefDraft:
    d, c = stats["demand"], stats["compensation"]
    ins = [{"text": f"{d['relevant_postings']} relevant postings found for {role} in {location}.", "dimension": "demand"}]
    ins.append({"text": (f"{c['disclosure_pct']}% of postings disclose pay; median {c['median']:,} {c['currency']}/year."
                         if c["median"] else "Very few postings disclose pay."), "dimension": "compensation"})
    top = ", ".join(s["skill"] for s in stats["skills"][:5]) or "n/a"
    ins.append({"text": f"Most requested skills: {top}.", "dimension": "skills"})
    return BriefDraft(summary=f"Template summary (LLM unavailable): {d['relevant_postings']} relevant postings for {role} in {location}.",
                      insights=ins, suggested_title=role, outlook="Competitive",
                      outlook_reason="Default rating: the writing model was unavailable, so this was not assessed.")


def write_brief(state: dict, store: BaseStore | None = None):
    req = HiringRequest.model_validate(state["request"])
    stats = state["stats"]
    n_rel = stats["demand"]["relevant_postings"]
    notes = []
    if n_rel == 0:
        draft = BriefDraft(
            summary=f"No relevant postings were found for {req.role} in {req.location}, so no market conclusions can be drawn.",
            insights=[{"text": "No relevant postings retrieved.", "dimension": "demand"}],
            suggested_title=req.role, outlook="Competitive",
            outlook_reason="No data: rating is a neutral default, not an assessment.")
    else:
        facts = {"role": req.role, "location": req.location, "seniority": req.seniority, "work_mode": req.work_mode,
                 **{k: stats[k] for k in ("demand", "compensation", "skills", "thin_search")}}
        try:
            draft = llm.structured_call(BriefDraft, prompts.BRIEF_SYSTEM, "FACTS:\n" + json.dumps(facts))
        except llm.StructuredOutputError:
            notes.append("Brief-writing LLM failed; used a template brief with a default outlook.")
            draft = _fallback_draft(stats, req.role, req.location)

    insights = [Insight(text=i.text, dimension=i.dimension, postings_behind=_n_for(i.dimension, stats),
                        confidence=analysis.confidence(i.dimension, _n_for(i.dimension, stats), stats["thin_search"]))
                for i in draft.insights]
    pay = stats["compensation"]
    band = SalaryBand(min=pay["p25"], median=pay["median"], max=pay["p75"], currency=pay["currency"],
                      based_on_postings=pay["n_with_salary"])
    qa = [f"Asked: {x['question']} → Answer: {x['answer']}" for x in state.get("qa_log", [])]
    brief = MarketBrief(
        request=req, summary=draft.summary, insights=insights,
        recommendations=Recommendations(suggested_title=draft.suggested_title, salary_band=band,
                                        top_skills=[s["skill"] for s in stats["skills"][:8]]),
        hiring_outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        metrics={"demand": stats["demand"], "compensation": pay, "skills": stats["skills"]},
        run_notes=(qa or ["No clarifying questions were needed."]) + state.get("run_notes", []) + notes)
    if store is not None and req.currency:
        store.put(("prefs", state.get("user_id") or "default"), "profile", {"currency": req.currency})
    return {"brief": brief.model_dump(), "brief_markdown": to_markdown(brief)}
