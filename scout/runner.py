"""Drive the graph from any front end: run, and whenever it pauses, ask the human and resume."""
import json
import uuid
from pathlib import Path
from typing import Callable

from langgraph.types import Command

from .graph import build_graph


def run_scout(request: dict, answer_clarify: Callable[[list[str]], list[str] | str],
              review_plan: Callable[[dict], object] | None = None, user_id: str = "default",
              graph=None, thread_id: str | None = None) -> dict:
    """review_plan=None -> skip the plan-approval pause. Returns final state (incl. 'questions_log')."""
    graph = graph or build_graph()
    cfg = {"configurable": {"thread_id": thread_id or str(uuid.uuid4()), "approve_plan": review_plan is not None},
           "max_concurrency": 2}
    out = graph.invoke({"request": request, "user_id": user_id}, cfg)
    asked = []
    while "__interrupt__" in out:
        payload = out["__interrupt__"][0].value
        if payload["type"] == "clarify":
            answers = answer_clarify(payload["questions"])
            asked.append({"questions": payload["questions"], "answers": answers})
            out = graph.invoke(Command(resume=answers), cfg)
        else:
            out = graph.invoke(Command(resume=review_plan(payload["plan"])), cfg)
    out["questions_log"] = asked
    return out


def save_run(out: dict, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(out["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "brief.md").write_text(out["brief_markdown"], encoding="utf-8")
    (folder / "questions.json").write_text(
        json.dumps(out.get("questions_log", []), indent=2, ensure_ascii=False), encoding="utf-8")
