"""Minimal Streamlit UI that handles both pauses.   streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="📊")
st.title("📊 Talent Market Scout")


@st.cache_resource
def graph():
    return build_graph()   # one MemorySaver shared across reruns so a paused thread can resume


S = st.session_state
S.setdefault("thread", str(uuid.uuid4())); S.setdefault("out", None); S.setdefault("started", False)
review = st.sidebar.checkbox("Let me approve the search plan", value=True)
cfg = lambda: {"configurable": {"thread_id": S.thread, "approve_plan": review}, "max_concurrency": 2}


def resume(value):
    with st.spinner("Working..."):
        S.out = graph().invoke(Command(resume=value), cfg())
    st.rerun()


if not S.started:
    with st.form("req"):
        role = st.text_input("Role", placeholder="Data Analyst")
        location = st.text_input("Location", placeholder="Bangalore")
        c1, c2, c3 = st.columns(3)
        seniority = c1.text_input("Seniority (optional)")
        mode = c2.selectbox("Work mode", ["", "remote", "onsite", "hybrid"])
        currency = c3.text_input("Currency (optional)", placeholder="INR")
        if st.form_submit_button("Analyse market") and role and location:
            S.started = True
            req = {"role": role, "location": location, "seniority": seniority or None,
                   "work_mode": mode or None, "currency": currency or None}
            with st.spinner("Working..."):
                S.out = graph().invoke({"request": req, "user_id": "web"}, cfg())
            st.rerun()
else:
    out = S.out
    intr = (out or {}).get("__interrupt__")
    if intr:
        p = intr[0].value
        if p["type"] == "clarify":
            st.info("I need a bit more detail before searching.")
            with st.form("clarify"):
                answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(p["questions"])]
                if st.form_submit_button("Continue"):
                    resume(answers)
        else:
            st.info("Here's my search plan. Approve it or tell me what to change.")
            st.json(p["plan"])
            fb = st.text_input("Change request (leave empty to approve)")
            if st.button("Approve" if not fb else "Revise plan"):
                resume(True if not fb else {"feedback": fb})
    elif out:
        st.markdown(out["brief_markdown"])
        c1, c2 = st.columns(2)
        c1.download_button("Download JSON", json.dumps(out["brief"], indent=2), "brief.json")
        c2.download_button("Download Markdown", out["brief_markdown"], "brief.md")
    if st.sidebar.button("Start over"):
        S.clear(); st.rerun()
