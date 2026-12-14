"""The jobs API as a LangChain tool. The model decides when and how to call it."""
import time
from datetime import datetime, timezone

import requests
from langchain_core.tools import tool

from . import config

BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PER_PAGE = 50
MAX_PAGES = 4
RETRYABLE = {429, 500, 502, 503, 504}


def _http_get(url: str, params: dict) -> requests.Response:
    return requests.get(url, params=params, timeout=15)


def _days_old(created: str | None) -> float | None:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400)
    except ValueError:
        return None


def _normalise(r: dict) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": (r.get("title") or "").strip(),
        "company": ((r.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": ((r.get("location") or {}).get("display_name") or "").strip(),
        "created": r.get("created"),
        "days_old": _days_old(r.get("created")),
        "description": (r.get("description") or "").strip(),
        "url": r.get("redirect_url"),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna returns "1" when it ESTIMATED the salary rather than the employer stating it
        "salary_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "contract_time": r.get("contract_time"),
    }


def _get_with_retry(url: str, params: dict, attempts: int = 3) -> requests.Response:
    """Retry rate limits / 5xx / timeouts with exponential backoff; raise on final failure."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            resp = _http_get(url, params)
            if resp.status_code in RETRYABLE:
                last = RuntimeError(f"HTTP {resp.status_code}")
            else:
                return resp
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
        if i < attempts - 1:
            time.sleep(2 ** i)
    raise RuntimeError(f"jobs API failed after {attempts} attempts: {last}")


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str, where: str, country: str, max_days_old: int = 30, pages: int = 2
) -> tuple[str, list[dict]]:
    """Search real job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. "data analyst".
        where: city or region, e.g. "Bangalore". Use "" for the whole country.
        country: two-letter country code (in, us, gb, au, ca, de, fr, ...).
        max_days_old: only postings newer than this many days.
        pages: number of result pages (50 postings each, max 4).
    """
    country = (country or "").lower()
    if country not in config.SUPPORTED_COUNTRIES:
        return f"ERROR: unsupported country '{country}'. Use one of {sorted(config.SUPPORTED_COUNTRIES)}", []
    if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
        return "ERROR: ADZUNA_APP_ID / ADZUNA_APP_KEY are not set", []

    pages = max(1, min(int(pages), MAX_PAGES))
    out: list[dict] = []
    for page in range(1, pages + 1):
        params = {
            "app_id": config.ADZUNA_APP_ID,
            "app_key": config.ADZUNA_APP_KEY,
            "results_per_page": PER_PAGE,
            "what": what,
            "max_days_old": int(max_days_old),
            "sort_by": "date",
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        try:
            resp = _get_with_retry(BASE.format(country=country, page=page), params)
        except RuntimeError as e:
            msg = f"ERROR: {e}"
            if out:  # partial success is still useful
                return f"{msg}; returning {len(out)} postings from earlier pages", out
            return msg, []
        if resp.status_code != 200:
            return f"ERROR: HTTP {resp.status_code} from jobs API", out
        try:
            results = resp.json().get("results", [])
        except ValueError:
            return "ERROR: jobs API returned invalid JSON", out
        out.extend(_normalise(r) for r in results)
        if len(results) < PER_PAGE:
            break
    return f"Fetched {len(out)} postings for '{what}' in '{where or country}' (last {max_days_old} days)", out
