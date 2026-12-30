import re
from typing import Literal

from pydantic import BaseModel, ValidationError, field_validator

from analysis_schema import Category, EnhancedProfile, InterviewQuestion, JDAnalysis, ReviewStatus, grounding_facts
from resume_evaluation import Finding, Recommendation, ResumeEvaluation, UnavailableEvaluation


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
EVALUATION_UNAVAILABLE = (
    "Resume evaluation is unavailable for this analysis. Your interview preparation results are still available."
)
RESUME_SCORE_NOTE = (
    "The score combines six weighted criteria from your resume. It is an application-defined assessment "
    "of resume presentation and is separate from job match or hiring probability."
)
ATS_NOTE = (
    "This estimate assesses extracted-text readability. ATS vendor results, fonts, columns, "
    "graphics, and other visual formatting are outside its scope."
)
EVALUATION_SECTIONS = {
    "ats_readability": "ATS readability",
    "technical_skills_presentation": "Technical skills presentation",
    "work_experience_presentation": "Work experience presentation",
    "project_descriptions": "Project descriptions",
    "quantifiable_achievements": "Quantifiable achievements",
    "structure_and_completeness": "Structure and completeness",
}
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
NO_EVIDENCE = "No supporting excerpt was provided."


class AnalysisResult(BaseModel):
    success: Literal[True]
    candidate_profile: EnhancedProfile
    jd_analysis: JDAnalysis | None = None
    interview_questions: dict[Category, list[InterviewQuestion]]
    review_status: ReviewStatus
    resume_evaluation: ResumeEvaluation | UnavailableEvaluation | None = None

    @field_validator("resume_evaluation", mode="wrap")
    @classmethod
    def keep_interview_results(cls, value, handler):
        try:
            return handler(value)
        except ValidationError:
            return None


def criterion_label(criterion: str) -> str:
    return EVALUATION_SECTIONS.get(criterion, criterion.replace("_", " ").capitalize())


def ordered_recommendations(items: list[Recommendation]) -> list[Recommendation]:
    return sorted(items, key=lambda item: PRIORITY_ORDER[item.priority])


def evaluation_findings(evaluation: ResumeEvaluation) -> tuple[tuple[str, list[Finding], str], ...]:
    return (
        ("Strengths", evaluation.strengths, "No strengths were listed."),
        ("Weaknesses", evaluation.weaknesses, "No weaknesses were listed."),
        ("Missing or incomplete information", evaluation.missing_or_incomplete_sections,
         "No missing or incomplete information was listed."),
    )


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
    evaluation = result.resume_evaluation
    if isinstance(evaluation, ResumeEvaluation):
        values = {
            "Resume quality": f"{evaluation.overall_score}/100",
            "ATS readability estimate": f"{evaluation.ats_readability.score}/{evaluation.ats_readability.max_points}",
            **values,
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


def recommendation_markdown(item: Recommendation) -> str:
    return "\n\n".join([
        f"#### {markdown_text(item.title)}",
        f"**{item.priority.title()} priority** · {markdown_text(item.section)} · "
        f"{markdown_text(criterion_label(item.criterion))}",
        markdown_text(item.issue),
        f"**Action** — {markdown_text(item.action)}",
        "**Supporting evidence**\n\n" + bullets(item.evidence, NO_EVIDENCE),
    ])


def evaluation_markdown(evaluation: ResumeEvaluation | UnavailableEvaluation | None) -> str:
    if not isinstance(evaluation, ResumeEvaluation):
        return EVALUATION_UNAVAILABLE

    ats = evaluation.ats_readability
    sections = [
        f"**Resume quality: {evaluation.overall_score}/100** · {markdown_text(evaluation.score_interpretation)}",
        RESUME_SCORE_NOTE,
        "### Section scores",
    ]
    for key, label in EVALUATION_SECTIONS.items():
        section = evaluation.section_scores[key]
        checks = []
        for check in section.checks.values():
            checks.append(
                f"- {markdown_text(check.criterion)} ({check.points}/{check.max_points})\n"
                + "\n".join(f"  {line}" for line in bullets(check.evidence, f"- {NO_EVIDENCE}").splitlines())
            )
        sections.extend([f"#### {label} · {section.score}/{section.max_points}", "\n".join(checks)])

    for title, findings, empty in evaluation_findings(evaluation):
        sections.append(f"### {title}")
        sections.extend([
            "\n\n".join(
                "\n\n".join(filter(None, [
                    markdown_text(item.message),
                    f"**Suggestion** — {markdown_text(item.suggestion)}" if item.suggestion else "",
                    "**Supporting evidence**\n\n" + bullets(item.evidence) if item.evidence else "",
                ])) for item in findings
            ) if findings else empty,
        ])

    sections.extend([
        "### Prioritized improvement recommendations",
        "\n\n".join(recommendation_markdown(item) for item in ordered_recommendations(evaluation.recommendations))
        or "No improvement recommendations were listed.",
        "### ATS readability assessment",
        f"**ATS readability estimate: {ats.score}/{ats.max_points}**",
        ATS_NOTE,
        "#### Detected parsing issues",
        "\n\n".join(recommendation_markdown(item) for item in ats.detected_issues)
        or bullets(ats.potential_parsing_issues, "No parsing issues were reported."),
        "#### General ATS best practices",
        bullets(ats.best_practices, "No general guidance was listed."),
        "### Suggested resume bullet improvements",
    ])
    for item in evaluation.bullet_improvements:
        sections.extend([
            f"**Issue** — {markdown_text(item.issue)}",
            f"**Original** — {markdown_text(item.original_excerpt)}",
            f"**Suggested wording** — {markdown_text(item.improved_wording)}",
            f"**Why** — {markdown_text(item.explanation)}",
        ])
        if item.candidate_question:
            sections.append(f"**Question for you** — {markdown_text(item.candidate_question)}")
    if not evaluation.bullet_improvements:
        sections.append("No bullet improvements were listed.")
    sections.extend(["### Evaluation limitations", bullets(evaluation.limitations)])
    return "\n\n".join(sections)


def preparation_report(result: AnalysisResult) -> str:
    facts = grounding_facts(result.candidate_profile, result.jd_analysis)
    sections = [
        "# InterviewAI preparation report",
        "## Candidate overview", overview_markdown(result.candidate_profile),
        "## Resume evaluation", evaluation_markdown(result.resume_evaluation),
        "## Skill analysis", skills_markdown(result.candidate_profile),
    ]
    if result.jd_analysis is not None:
        sections.extend(["## JD match", jd_markdown(result.jd_analysis)])
    sections.append("## Interview questions")
    for label, items in question_groups(result):
        sections.extend([f"### {label} ({len(items)})", questions_markdown(items, facts)])
    sections.extend(["## Automated review", REVIEW_LABELS[result.review_status], "## Limitations", LIMITATIONS])
    return "\n\n".join(sections) + "\n"
