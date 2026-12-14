"""Graph wiring.

START → intake → assess ──clarify?──► clarify (interrupt) ─┐
                    │ clear                                 │ (answers added to state, re-assess)
                    ▼                                       │
        ┌────────► plan → approve_plan (interrupt, optional)
        │ feedback            │ approved
        └─────────────────────┘ ▼
                          fetch (tool calling) ──enough?──► dispatch ──Send──► analyse_batch × N ─► merge ─► write_brief ─► END
                              ▲        │ too few (≤2 retries)
                              └─ broaden
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("assess", nodes.assess_request)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch", nodes.fetch_postings)
    g.add_node("broaden", nodes.broaden_search)
    g.add_node("dispatch", nodes.dispatch)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess")
    g.add_conditional_edges("assess", nodes.route_clarity, {"clarify": "clarify", "plan": "plan"})   # decision 1
    g.add_edge("clarify", "assess")
    g.add_edge("plan", "approve_plan")
    g.add_conditional_edges("approve_plan", nodes.route_plan_approval, {"fetch": "fetch", "plan": "plan"})
    g.add_conditional_edges("fetch", nodes.route_enough, {"analyse": "dispatch", "broaden": "broaden"})  # decision 2
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("dispatch", nodes.fan_out, ["analyse_batch", "merge"])
    g.add_edge("analyse_batch", "merge")
    g.add_edge("merge", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(), store=store or InMemoryStore())
