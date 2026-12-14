from .schemas import MarketBrief


def _money(v, cur):
    return f"{v:,.0f} {cur}" if v is not None else "n/a"


def to_markdown(b: MarketBrief) -> str:
    r, band = b.request, b.recommendations.salary_band
    d, pay = b.metrics["demand"], b.metrics["compensation"]
    L = [f"# Talent Market Brief: {r.role}, {r.location}", "", "## Summary", b.summary, "", "## Insights"]
    for i in b.insights:
        L.append(f"- **[{i.confidence}]** {i.text} _(based on {i.postings_behind} postings; {i.dimension})_")
    L += ["", "## Recommendations", f"- **Suggested job title:** {b.recommendations.suggested_title}"]
    if band.median is not None:
        L.append(f"- **Salary band (middle 50%):** {_money(band.min, band.currency)} – {_money(band.max, band.currency)} "
                 f"per {band.period} (median {_money(band.median, band.currency)}; {band.based_on_postings} postings with stated pay, "
                 f"{pay['disclosure_pct']}% of relevant postings)")
    else:
        L.append("- **Salary band:** not enough stated pay in the postings to recommend one")
    L.append(f"- **Lead the job description with:** {', '.join(b.recommendations.top_skills) or 'n/a'}")
    L += ["", f"## Hiring outlook: {b.hiring_outlook.rating}", b.hiring_outlook.reason, "", "## Market data",
          f"- Relevant postings: {d['relevant_postings']} (of {d['fetched_postings']} fetched)",
          f"- Median posting age: {d['median_age_days']} days; {d['pct_posted_last_7_days']}% in the last 7 days",
          "- Top employers: " + (", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"]) or "n/a")]
    L += ["", "## Run notes"] + [f"- {n}" for n in b.run_notes]
    return "\n".join(L) + "\n"
