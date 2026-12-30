from typing import Any, TypedDict

from analysis_schema import ReviewStatus


class ResumeState(TypedDict):
    resume_text: str
    job_description: str
    profile: dict[str, Any]
    enhanced_profile: dict[str, Any]
    jd_analysis: dict[str, Any] | None
    questions: dict[str, list[dict[str, str]]]
    final_output: dict[str, list[dict[str, str]]]
    review_status: ReviewStatus | None
    resume_evaluation: dict[str, Any] | None
