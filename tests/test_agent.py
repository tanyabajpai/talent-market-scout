import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import analysis, config
from scout.graph import build_graph
from conftest import FakeAPI

REQ = {"request": {"role": "Data Analyst", "location": "Bangalore"}}


def cfg(tid="t1", approve=False):
    return {"configurable": {"thread_id": tid, "approve_plan": approve}}


def test_clear_request_skips_pause_and_batches(api, fake_llm):
    api(FakeAPI(total=130))              # 2 title variants x 130 = 260 unique postings (>200) -> batches
    fake_llm(variants=2)
    out = build_graph().invoke(REQ, cfg())
    assert "__interrupt__" not in out
    brief = out["brief"]
    assert brief["metrics"]["demand"]["relevant_postings"] == 260
    notes = " ".join(brief["run_notes"])
    assert "6 batch(es)" in notes                       # 260 / 50 -> 6 parallel Send batches
    # skill counted once per posting, variants merged: 'Postgres' + 'PostgreSQL' -> one entry at 100%
    skills = {s["skill"]: s for s in brief["metrics"]["skills"]}
    assert skills["PostgreSQL"]["postings"] == 260 and "Postgres" not in skills
    # hourly values converted, estimated pay ignored, confidence assigned by code
    assert brief["metrics"]["compensation"]["converted_to_annual"] > 0
    assert brief["metrics"]["compensation"]["estimated_pay_ignored"] > 0
    assert all(i["confidence"] in ("High", "Medium", "Low") for i in brief["insights"])
    assert brief["hiring_outlook"]["rating"] == "Competitive"
    assert brief["summary"]
    assert out["brief_markdown"].startswith("# Talent Market Brief")


def test_ambiguous_request_pauses_then_resumes_same_thread(api, fake_llm):
    api(FakeAPI(total=60)); fake_llm(ambiguous_first=True)
    g, c = build_graph(), cfg("amb")
    first = g.invoke({"request": {"role": "Engineer", "location": "Texas"}}, c)
    intr = first["__interrupt__"][0].value
    assert intr["type"] == "clarify" and 1 <= len(intr["questions"]) <= 3
    assert g.get_state(c).next == ("clarify",)         # paused at the clarify node
    out = g.invoke(Command(resume=["Software", "Houston"]), c)
    assert "__interrupt__" not in out
    assert out["request"]["role"] == "Software Engineer"
    assert any("Asked: Which kind of engineer? → Answer: Software" in n for n in out["brief"]["run_notes"])


def test_vague_answers_stop_after_max_rounds(api, fake_llm):
    api(FakeAPI(total=30)); fake_llm(vague_answers=True)
    g, c = build_graph(), cfg("vague")
    out = g.invoke({"request": {"role": "stuff", "location": "somewhere"}}, c)
    rounds = 0
    while "__interrupt__" in out:
        rounds += 1
        out = g.invoke(Command(resume="dunno"), c)
    assert rounds == config.MAX_CLARIFY_ROUNDS
    assert any("still vague" in n for n in out["brief"]["run_notes"])


def test_plan_approval_pause_edit_and_approve(api, fake_llm):
    api(FakeAPI(total=40)); fake_llm()
    g, c = build_graph(), cfg("plan", approve=True)
    out = g.invoke(REQ, c)
    assert out["__interrupt__"][0].value["type"] == "approve_plan"
    out = g.invoke(Command(resume={"edits": {"max_days_old": 14}}), c)
    assert "__interrupt__" not in out and out["plan"]["max_days_old"] == 14


def test_broadens_at_most_twice_then_continues(api, fake_llm):
    a = api(FakeAPI(total=2)); fake_llm()              # always too few postings
    out = build_graph().invoke(REQ, cfg("thin"))
    assert out["broaden_attempts"] == 2
    notes = " ".join(out["brief"]["run_notes"])
    assert "Broadened search (attempt 2)" in notes and "continued with what was found" in notes
    assert all(i["confidence"] != "High" for i in out["brief"]["insights"])


def test_broaden_stops_early_when_enough(api, fake_llm):
    # initial title returns 3; broadened plan adds 'Analyst' variant which returns plenty
    api(FakeAPI(total=3, per_query={"Analyst": 80, "analyst": 80})); fake_llm()
    out = build_graph().invoke(REQ, cfg("early"))
    assert out["broaden_attempts"] == 1


def test_api_failure_does_not_crash(api, fake_llm):
    api(FakeAPI(fail=True)); fake_llm()
    out = build_graph().invoke(REQ, cfg("fail"))
    b = out["brief"]
    assert b["metrics"]["demand"]["relevant_postings"] == 0
    assert any("jobs API failed" in n for n in b["run_notes"])
    assert "No relevant postings" in b["summary"]


def test_llm_failure_falls_back(api, fake_llm):
    api(FakeAPI(total=30)); fake_llm(fail_schemas={"BatchExtraction", "BriefDraft"})
    out = build_graph().invoke(REQ, cfg("llmfail"))
    notes = " ".join(out["brief"]["run_notes"])
    assert "batch(es) failed" in notes and "template brief" in notes
    assert out["brief"]["metrics"]["demand"]["relevant_postings"] == 30   # title-match fallback


def test_long_term_memory_currency(api, fake_llm):
    api(FakeAPI(total=30)); fake_llm()
    store = InMemoryStore(); g = build_graph(MemorySaver(), store)
    g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}, "user_id": "u1"}, cfg("m1"))
    out = g.invoke({**REQ, "user_id": "u1"}, cfg("m2"))
    assert out["request"]["currency"] == "INR"


# ---- pure-function unit tests ----
def test_salary_normalisation():
    assert analysis.annualise(40, 60, "USD") == (50 * 2080, "hourly")
    assert analysis.annualise(5000, 7000, "USD") == (6000 * 12, "monthly")
    assert analysis.annualise(120000, 80000, "USD") == (100000, None)    # swapped min/max
    assert analysis.annualise(None, None, "USD") == (None, None)
    assert analysis.annualise("abc", 1, "USD") == (None, None)

def test_salary_outliers_and_predicted_excluded():
    ps = [{"salary_min": 100000, "salary_max": 120000} for _ in range(8)] + [
        {"salary_min": 9_000_000, "salary_max": 9_000_000}, {"salary_min": 1, "salary_max": 2, "salary_predicted": True}]
    s = analysis.salary_stats(ps, "USD")
    assert s["outliers_dropped"] == 1 and s["estimated_pay_ignored"] == 1 and s["median"] == 110000

def test_skill_dedupe_once_per_posting():
    out = dict(analysis.count_skills([["Postgres", "PostgreSQL", "sql"], ["postgresql"], ["Power BI", "PowerBI"]]))
    assert out["PostgreSQL"] == 2 and out["Power BI"] == 1 and out["SQL"] == 1

def test_confidence_thresholds():
    assert analysis.confidence("demand", 30, False) == "High"
    assert analysis.confidence("demand", 30, True) == "Medium"
    assert analysis.confidence("compensation", 9, False) == "Medium"
    assert analysis.confidence("compensation", 3, False) == "Low"
