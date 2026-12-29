from typing import TypedDict, List, Dict, Any


class ResumeState(TypedDict):
    resume_text: str
    job_description: str
    profile: Dict[str, Any]
    enhanced_profile: Dict[str, Any]
    questions: Dict[str, Any]
    final_output: Dict[str, Any]