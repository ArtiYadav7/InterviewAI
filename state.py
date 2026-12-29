from typing import Any, TypedDict


class ResumeState(TypedDict):
    resume_text: str
    job_description: str
    profile: dict[str, Any]
    enhanced_profile: dict[str, Any]
    jd_analysis: dict[str, Any] | None
    questions: dict[str, list[str]]
    final_output: dict[str, list[str]]
