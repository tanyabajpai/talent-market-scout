"""Deterministic number-crunching. The LLM extracts; code counts. Every number traces to postings."""
import re
import statistics
from collections import Counter

from . import config

STOP = {"senior", "junior", "sr", "jr", "lead", "principal", "the", "of", "and", "a", "an", "-", "i", "ii", "iii"}

SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js",
    "reactjs": "React", "react": "React",
    "msexcel": "Excel", "microsoftexcel": "Excel", "excel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "sklearn": "scikit-learn", "scikitlearn": "scikit-learn",
    "tf": "TensorFlow", "tensorflow": "TensorFlow",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "aws": "AWS", "amazonwebservices": "AWS",
    "mysql": "MySQL", "sql": "SQL", "mssql": "SQL Server", "sqlserver": "SQL Server",
    "py": "Python", "python3": "Python", "python": "Python",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "golang": "Go",
    "csharp": "C#", "c#": "C#",
    "tableau": "Tableau", "looker": "Looker", "dbt": "dbt",
}


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9#+]", "", s.lower())


def canonical_skill(raw: str) -> str | None:
    raw = (raw or "").strip()
    if not raw or len(raw) > 40:
        return None
    k = _key(raw)
    if not k:
        return None
    return SKILL_ALIASES.get(k, raw.strip())


def count_skills(per_posting_skills: list[list[str]]) -> list[tuple[str, int]]:
    """Count each skill ONCE per posting after merging spelling variants."""
    counter: Counter = Counter()
    display: dict[str, str] = {}
    for skills in per_posting_skills:
        seen = set()
        for s in skills:
            c = canonical_skill(s)
            if not c:
                continue
            k = _key(c)
            display.setdefault(k, c)
            seen.add(k)
        counter.update(seen)
    return [(display[k], n) for k, n in counter.most_common()]


# ---------- relevance heuristic (cheap pre-filter before the LLM) ----------
def _toks(s: str) -> set[str]:
    return {t.rstrip("s") for t in re.findall(r"[a-z0-9+#.]+", s.lower()) if t not in STOP}


def title_matches(title: str, variants: list[str]) -> bool:
    tt = _toks(title)
    for v in variants:
        vt = _toks(v)
        if vt and vt <= tt:
            return True
    return False


# ---------- salary ----------
def annualise(lo, hi, currency: str):
    """Return (annual_midpoint, converted_note) or (None, None). Handles hourly/monthly/swapped/garbage values."""
    try:
        lo = float(lo) if lo not in (None, "") else None
        hi = float(hi) if hi not in (None, "") else None
    except (TypeError, ValueError):
        return None, None
    vals = [v for v in (lo, hi) if v and v > 0]
    if not vals:
        return None, None
    lo, hi = min(vals), max(vals)
    mid = (lo + hi) / 2
    hourly_max = 2000 if currency == "INR" else 500
    if mid < hourly_max:
        return mid * 2080, "hourly"
    if currency != "INR" and mid <= 15000:
        return mid * 12, "monthly"
    return mid, None


def salary_stats(postings: list[dict], currency: str) -> dict:
    """Use only employer-stated pay (not Adzuna estimates). Convert to annual, trim outliers."""
    annual, converted, predicted_skipped = [], 0, 0
    for p in postings:
        if p.get("salary_predicted"):
            predicted_skipped += 1
            continue
        a, note = annualise(p.get("salary_min"), p.get("salary_max"), currency)
        if a is None:
            continue
        converted += 1 if note else 0
        annual.append(a)
    dropped = 0
    if len(annual) >= 5:
        med = statistics.median(annual)
        kept = [a for a in annual if med / 5 <= a <= med * 5]
        dropped = len(annual) - len(kept)
        annual = kept
    n_total = len(postings)
    out = {
        "n_with_salary": len(annual),
        "disclosure_pct": round(100 * len(annual) / n_total, 1) if n_total else 0.0,
        "currency": currency,
        "period": "year",
        "estimated_pay_ignored": predicted_skipped,
        "converted_to_annual": converted,
        "outliers_dropped": dropped,
        "min": None, "p25": None, "median": None, "p75": None, "max": None,
    }
    if annual:
        annual.sort()
        out["min"], out["max"] = round(annual[0]), round(annual[-1])
        out["median"] = round(statistics.median(annual))
        if len(annual) >= 4:
            q = statistics.quantiles(annual, n=4, method="inclusive")
            out["p25"], out["p75"] = round(q[0]), round(q[2])
        else:
            out["p25"], out["p75"] = out["min"], out["max"]
    return out


# ---------- demand ----------
def demand_stats(relevant: list[dict], fetched: int) -> dict:
    ages = [p["days_old"] for p in relevant if p.get("days_old") is not None]
    employers = Counter(p["company"] for p in relevant if p.get("company") and p["company"] != "Unknown")
    n = len(relevant)
    return {
        "relevant_postings": n,
        "fetched_postings": fetched,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "pct_posted_last_7_days": round(100 * sum(a <= 7 for a in ages) / len(ages), 1) if ages else None,
        "pct_posted_last_30_days": round(100 * sum(a <= 30 for a in ages) / len(ages), 1) if ages else None,
        "top_employers": [{"employer": e, "postings": c} for e, c in employers.most_common(5)],
        "distinct_employers": len(employers),
    }


# ---------- confidence ----------
def confidence(dimension: str, n: int, thin_search: bool) -> str:
    if dimension == "compensation":
        hi, mid = config.CONF_PAY_HIGH, config.CONF_PAY_MEDIUM
    else:
        hi, mid = config.CONF_HIGH, config.CONF_MEDIUM
    level = "High" if n >= hi else "Medium" if n >= mid else "Low"
    if thin_search and level == "High":  # search ended under target after broadening: cap at Medium
        level = "Medium"
    return level
