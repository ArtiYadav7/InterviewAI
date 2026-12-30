import re
from typing import Literal

from pydantic import BaseModel

from analysis_schema import Category, EnhancedProfile, InterviewQuestion, JDAnalysis, ReviewStatus, grounding_facts


QUESTION_LABELS = {
    "technical": "Technical",
    "behavioral": "Behavioral",
    "project_based": "Project-based",
    "jd_specific": "JD-specific",
}
REVIEW_LABELS = {
    "reviewed": "Automated review completed.",
    "partial": "Some proposed edits were accepted.",
    "fallback": "Original validated questions were retained.",
}
COVERAGE_NOTE = (
    "Coverage counts confirmed matches among identifiable required skills. "
    "It does not measure ATS performance, suitability, or hiring probability."
)
LIMITATIONS = (
    "AI-generated analysis may miss context or contain unsupported assumptions. Review the questions against "
    "your resume and the role before using them. Inferred skills are not confirmed experience."
)


class AnalysisResult(BaseModel):
    success: Literal[True]
    candidate_profile: EnhancedProfile
    jd_analysis: JDAnalysis | None = None
    interview_questions: dict[Category, list[InterviewQuestion]]
    review_status: ReviewStatus


def markdown_text(value: str) -> str:
    # Prevent candidate or model text from forming links, images, HTML, or headings.
    return re.sub(r"([\\\[\]<>*_#\x60|~$&])", r"\\\1", " ".join(value.split()))


def bullets(values: list[str], empty: str = "None listed.") -> str:
    return "\n".join(f"- {markdown_text(value)}" for value in values) if values else empty


def metrics(result: AnalysisResult) -> dict[str, str]:
    profile = result.candidate_profile
    values = {
        "Explicit skills": str(len(profile.explicit_skills)),
        "Inferred skills": str(len(profile.inferred_skills)),
        "Validated questions": str(sum(len(items) for items in result.interview_questions.values())),
    }
    jd = result.jd_analysis
    if jd is not None and jd.required_skill_coverage_percent is not None:
        values["Required-skill coverage"] = f"{jd.required_skill_coverage_percent:g}%"
    return values


def overview_markdown(profile: EnhancedProfile) -> str:
    experience = [
        " — ".join(filter(None, [entry.role, entry.company, entry.summary]))
        for entry in profile.work_experience
    ]
    projects = [" — ".join(filter(None, [entry.name, entry.summary])) for entry in profile.projects]
    return "\n\n".join([
        f"### {markdown_text(profile.name or 'Candidate')}",
        markdown_text(profile.professional_summary or "No professional summary was available."),
        "#### Education",
        bullets(profile.education),
        "#### Work experience",
        bullets(experience),
        "#### Projects",
        bullets(projects),
        "#### Certifications",
        bullets(profile.certifications),
    ])


def skills_markdown(profile: EnhancedProfile) -> str:
    evidence = "\n".join(
        f"- **{markdown_text(item.skill)}** — {markdown_text(item.evidence)} "
        f"({markdown_text(item.evidence_reference)})"
        for item in profile.inferred_skills
    )
    return "\n\n".join([
        "### Explicit technical skills", bullets(profile.explicit_skills),
        "### Inferred skills", "These skills are suggested by the resume evidence. They are not confirmed experience.",
        evidence or "No inferred skills were returned.",
    ])


def jd_markdown(jd: JDAnalysis | None) -> str:
    if jd is None:
        return "Add a job description to compare the role’s requirements with your resume."
    value = jd.required_skill_coverage_percent
    coverage = f"**{value:g}% required-skill coverage.**" if value is not None else (
        "**Coverage unavailable.** The job description had no identifiable required skills."
    )
    return "\n\n".join([
        f"### {markdown_text(jd.job_title or 'Target role')}",
        markdown_text(jd.jd_summary),
        coverage,
        COVERAGE_NOTE,
        "#### Required skills", bullets(jd.required_skills),
        "#### Preferred skills", bullets(jd.preferred_skills),
        "#### Confirmed matches", bullets(jd.matched_skills),
        "#### Skills with insufficient evidence", bullets(jd.insufficient_evidence_skills),
        "#### Potential inferred matches", bullets(jd.potential_matches),
    ])


def question_groups(result: AnalysisResult):
    for category, label in QUESTION_LABELS.items():
        if category == "jd_specific" and result.jd_analysis is None:
            continue
        yield label, result.interview_questions.get(category, [])


def questions_markdown(questions: list[InterviewQuestion], facts: dict[str, str]) -> str:
    if not questions:
        return "No validated questions were available in this category."
    rows = []
    for question in questions:
        reference = question.grounding_reference
        evidence = facts.get(reference)
        grounding = f"{reference} — {evidence}" if evidence else reference
        rows.append(
            f"**{markdown_text(question.text)}**\n\n"
            f"{question.difficulty.title()} · {markdown_text(grounding)}"
        )
    return "\n\n---\n\n".join(rows)


def preparation_report(result: AnalysisResult) -> str:
    facts = grounding_facts(result.candidate_profile, result.jd_analysis)
    sections = [
        "# InterviewAI preparation report",
        "## Candidate overview", overview_markdown(result.candidate_profile),
        "## Skill analysis", skills_markdown(result.candidate_profile),
    ]
    if result.jd_analysis is not None:
        sections.extend(["## JD match", jd_markdown(result.jd_analysis)])
    sections.append("## Interview questions")
    for label, items in question_groups(result):
        sections.extend([f"### {label} ({len(items)})", questions_markdown(items, facts)])
    sections.extend(["## Automated review", REVIEW_LABELS[result.review_status], "## Limitations", LIMITATIONS])
    return "\n\n".join(sections) + "\n"
