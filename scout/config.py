"""Central configuration. Thresholds live here so the write-up can point at one place."""
import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "anthropic:claude-sonnet-5-5")
FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", "anthropic:claude-haiku-5-5")

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")

# Flow limits
MAX_CLARIFY_ROUNDS = 2      # after this, proceed with stated assumptions
MAX_PLAN_EDIT_ROUNDS = 3
MAX_BROADEN_RETRIES = 2     # spec: at most twice
MAX_TOOL_ROUNDS = int(os.getenv("MAX_TOOL_ROUNDS", "4"))   # model <-> tool loop inside one fetch node
MAX_POSTINGS = 400          # hard cap sent to analysis (cost guard)
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))            # postings per LLM analysis call (spec: split when >200)
DESCRIPTION_CHARS = 500     # per-posting description snippet sent to the LLM

# Confidence thresholds (number of postings behind a finding).
# High: enough postings that one outlier cannot move the result.
# Medium: usable with a caveat. Below that: directional only.
CONF_HIGH = 30
CONF_MEDIUM = 10
# Pay is sparser than other fields, so its thresholds are lower.
CONF_PAY_HIGH = 20
CONF_PAY_MEDIUM = 8

DEFAULT_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
    "pl": "PLN", "br": "BRL", "mx": "MXN", "nz": "NZD", "sg": "SGD", "za": "ZAR",
    "ch": "CHF",
}
SUPPORTED_COUNTRIES = set(DEFAULT_CURRENCY)
