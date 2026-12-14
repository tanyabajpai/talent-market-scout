"""Offline test harness: fake LLM + fake Adzuna. No network, no keys."""
import json
import re

import pytest
from langchain_core.messages import AIMessage

from scout import config, llm, nodes, tools
from scout.schemas import (BatchExtraction, BriefDraft, ClarityAssessment, HiringRequest, InsightDraft,
                           PostingExtraction, SearchPlan)


class FakeAPI:
    """Fake Adzuna. `total` postings per title query; `fail` simulates 429s; `salary` fn builds pay."""
    def __init__(self, total=60, fail=False, per_query=None):
        self.total, self.fail, self.calls, self.per_query = total, fail, [], per_query or {}

    def get(self, url, params):
        self.calls.append(params)
        class R:
            status_code = 200
            def __init__(s, body, code=200): s._b, s.status_code = body, code
            def json(s): return s._b
        if self.fail:
            return R({}, 429)
        what = params["what"]
        total = self.per_query.get(what, self.total)
        page = int(re.search(r"/(\d+)$", self._url)[1])
        start = (page - 1) * 50
        rows = []
        for i in range(start, min(total, start + 50)):
            sal = {}
            if i % 3 == 0:
                sal = {"salary_min": 900000 + i * 1000, "salary_max": 1200000 + i * 1000, "salary_is_predicted": "0"}
            if i % 7 == 0:  # hourly-looking and garbage values
                sal = {"salary_min": 40, "salary_max": 60, "salary_is_predicted": "0"}
            if i % 11 == 0:
                sal = {"salary_min": 100000, "salary_max": 50000, "salary_is_predicted": "1"}
            rows.append({"id": f"{what}-{i}", "title": f"Senior {what.title()} {i}", "company": {"display_name": f"Co{i % 9}"},
                         "location": {"display_name": "Bangalore"}, "created": "2026-12-10T00:00:00Z",
                         "description": "SQL, Postgres, PostgreSQL, Power BI", "redirect_url": "http://x", **sal})
        return R({"results": rows})


@pytest.fixture
def api(monkeypatch):
    def install(fake: FakeAPI):
        def _get(url, params):
            fake._url = url
            return fake.get(url, params)
        monkeypatch.setattr(tools, "_http_get", _get)
        monkeypatch.setattr(tools.time, "sleep", lambda s: None)
        monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
        monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
        return fake
    return install


class FakeLLM:
    def __init__(self, ambiguous_first=False, vague_answers=False, fail_schemas=(), variants=1):
        self.variants = variants
        self.ambiguous_first, self.vague, self.fail_schemas = ambiguous_first, vague_answers, set(fail_schemas)
        self.schema_calls = []

    def structured_call(self, schema, system, user, retries=2):
        self.schema_calls.append(schema.__name__)
        if schema.__name__ in self.fail_schemas:
            raise llm.StructuredOutputError("boom")
        data = None
        if schema is ClarityAssessment:
            d = json.loads(user)
            req = HiringRequest.model_validate(d["request"])
            if self.ambiguous_first and not d["answers_so_far"]:
                return ClarityAssessment(request=req, is_clear=False,
                                         questions=["Which kind of engineer?", "Whole state or a city?"])
            if self.vague and d["clarify_round"] < 5:
                return ClarityAssessment(request=req, is_clear=False, questions=["Could you be more specific?"])
            if d["answers_so_far"]:
                req = HiringRequest(role="Software Engineer", location="Houston, Texas")
            return ClarityAssessment(request=req, is_clear=True, assumptions=["Assumed full-time."] if d["answers_so_far"] else [])
        if schema is SearchPlan:
            d = json.loads(user)
            if "attempt" in d:
                p = d["previous_plan"]
                return SearchPlan(title_variants=p["title_variants"] + ["Analyst"], location="" if d["attempt"] > 1 else p["location"],
                                  country_code=p["country_code"], max_days_old=60 * d["attempt"], target_postings=p["target_postings"])
            req = d["request"]
            titles = [req["role"].lower(), "business " + req["role"].lower()][: self.variants]
            return SearchPlan(title_variants=titles, location=req["location"],
                              country_code="us" if "Houston" in req["location"] else "in", target_postings=100)
        if schema is BatchExtraction:
            ids = re.findall(r'"id": "([^"]+)"', user)
            return BatchExtraction(items=[PostingExtraction(id=i, relevant=True, skills=["Postgres", "PostgreSQL", "SQL", "Power BI"]) for i in ids])
        if schema is BriefDraft:
            return BriefDraft(summary="Test summary.", insights=[
                InsightDraft(text="Demand insight", dimension="demand"),
                InsightDraft(text="Pay insight", dimension="compensation"),
                InsightDraft(text="Skills insight", dimension="skills")],
                suggested_title="Data Analyst", outlook="Competitive", outlook_reason="Many employers, similar profile.")
        raise AssertionError(schema)

    def tool_model(self):
        class M:
            def __init__(s): s.turn = 0
            def invoke(s, msgs):
                s.turn += 1
                if s.turn > 1:
                    return AIMessage(content="done")
                plan = json.loads(msgs[1].content)["plan"]
                return AIMessage(content="", tool_calls=[
                    {"name": "search_jobs", "id": f"c{i}", "args": {"what": v, "where": plan["location"],
                     "country": plan["country_code"], "max_days_old": plan["max_days_old"], "pages": 4}}
                    for i, v in enumerate(plan["title_variants"])])
        return M()


@pytest.fixture
def fake_llm(monkeypatch):
    def install(**kw):
        f = FakeLLM(**kw)
        monkeypatch.setattr(llm, "structured_call", f.structured_call)
        monkeypatch.setattr(llm, "tool_model", f.tool_model)
        return f
    return install

@pytest.fixture(autouse=True)
def pin_config(monkeypatch):
    """Tests must not depend on the developer's .env (e.g. BATCH_SIZE=100 for free-tier use)."""
    monkeypatch.setattr(config, "BATCH_SIZE", 50)
    monkeypatch.setattr(config, "MAX_TOOL_ROUNDS", 4)