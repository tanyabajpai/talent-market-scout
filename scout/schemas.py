"""Pydantic models: every LLM output and the final brief go through these (no free-text parsing)."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    role: str = ""
    location: str = ""
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "onsite", "hybrid"]] = None
    currency: Optional[str] = Field(None, description="ISO code, e.g. INR, USD")
    details: Optional[str] = None


class ClarityAssessment(BaseModel):
    request: HiringRequest = Field(description="Request normalised using the original request and any answers so far")
    is_clear: bool = Field(description="True if role AND location are specific enough to search")
    questions: list[str] = Field(default_factory=list, max_length=3, description="1-3 targeted questions if not clear")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions made if proceeding with gaps")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=6)
    location: str = Field(description="Search location string for the jobs API ('' = whole country)")
    country_code: str = Field(description="Two-letter Adzuna country code, e.g. in, us, gb")
    max_days_old: int = Field(30, ge=1, le=180)
    target_postings: int = Field(100, ge=10, le=400)
    remote_only: bool = False
    rationale: str = ""


class PostingExtraction(BaseModel):
    id: str
    relevant: bool = Field(description="True if the posting is genuinely for the requested role")
    skills: list[str] = Field(default_factory=list, max_length=12)


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


Dimension = Literal["demand", "recency", "employers", "compensation", "skills"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class InsightDraft(BaseModel):
    text: str
    dimension: Dimension


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences")
    insights: list[InsightDraft] = Field(min_length=1, max_length=6, description='3-6 insights')
    suggested_title: str
    outlook: Outlook
    outlook_reason: str = Field(description="One line")


# ---- final brief ----
class Insight(BaseModel):
    text: str
    dimension: Dimension
    confidence: Confidence
    postings_behind: int


class SalaryBand(BaseModel):
    min: Optional[float] = None
    median: Optional[float] = None
    max: Optional[float] = None
    currency: str
    period: str = "year"
    based_on_postings: int = 0


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class MarketBrief(BaseModel):
    request: HiringRequest
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: dict
    run_notes: list[str]
