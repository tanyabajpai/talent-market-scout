"""Typed graph state. Each field has one owner node; reducers exist only where branches write concurrently
or a loop accumulates."""
import operator
from typing import Annotated, TypedDict

from .analysis import title_matches  # noqa: F401  (re-exported for convenience)


def merge_postings(old: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer: accumulate across fetch loops and drop duplicates (same id, or same title+company+location)."""
    out = list(old or [])
    ids = {p["id"] for p in out if p.get("id")}
    sigs = {(p["title"].lower(), p["company"].lower(), p["location"].lower()) for p in out}
    for p in new or []:
        sig = (p["title"].lower(), p["company"].lower(), p["location"].lower())
        if (p.get("id") and p["id"] in ids) or sig in sigs:
            continue
        out.append(p)
        if p.get("id"):
            ids.add(p["id"])
        sigs.add(sig)
    return out


class ScoutState(TypedDict, total=False):
    # intake / clarification
    request: dict                    # HiringRequest (normalised as the run proceeds)
    user_id: str                     # key for long-term memory (currency preference)
    needs_clarification: bool        # drives the clarify-or-skip conditional edge
    pending_questions: list[str]     # questions currently shown to the user
    clarify_rounds: int              # loop guard
    qa_log: Annotated[list[dict], operator.add]   # [{"question","answer"}] for run notes
    # planning
    plan: dict                       # SearchPlan
    plan_feedback: str               # user edit request on the plan
    plan_approved: bool
    plan_rounds: int
    # fetching
    postings: Annotated[list[dict], merge_postings]
    broaden_attempts: int            # loop guard for the "enough postings?" decision
    # analysis (fan-out / fan-in)
    batch_results: Annotated[list[dict], operator.add]   # written concurrently by Send branches
    stats: dict
    # output
    brief: dict
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]
