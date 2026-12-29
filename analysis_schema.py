import re
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError


class AnalysisOutputError(ValueError):
    """A stage did not produce usable analysis data."""


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Category = Literal["technical", "behavioral", "project_based", "jd_specific"]
Difficulty = Literal["beginner", "intermediate", "advanced"]
ReviewStatus = Literal["reviewed", "partial", "fallback"]


class OutputModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


class WorkExperience(OutputModel):
    role: Text
    company: Text | None = None
    summary: str = ""


class Project(OutputModel):
    name: Text
    summary: str = ""


class CandidateProfile(OutputModel):
    name: Text | None = None
    professional_summary: str = ""
    education: list[Text] = Field(default_factory=list)
    work_experience: list[WorkExperience] = Field(default_factory=list)
    technical_skills: list[Text] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[Text] = Field(default_factory=list)


class InferredSkill(OutputModel):
    skill: Text
    evidence_reference: Text
    evidence: Text


class SkillAnalysis(OutputModel):
    inferred_skills: list[InferredSkill]


class EnhancedProfile(CandidateProfile):
    explicit_skills: list[Text]
    inferred_skills: list[InferredSkill]


class JDRequirements(OutputModel):
    job_title: Text | None = None
    required_skills: list[Text]
    preferred_skills: list[Text]
    jd_summary: Text


class JDAnalysis(JDRequirements):
    matched_skills: list[Text]
    insufficient_evidence_skills: list[Text]
    potential_matches: list[Text]
    required_skill_coverage_percent: float | None = Field(ge=0, le=100)


class QuestionDraft(OutputModel):
    text: Text
    category: Category
    difficulty: Difficulty
    grounding_reference: Text


class InterviewQuestion(QuestionDraft):
    id: Text


class QuestionEdit(OutputModel):
    id: Text
    text: Text


Model = TypeVar("Model", bound=OutputModel)


def validate_output(model: type[Model], value: object, stage: str) -> Model:
    try:
        return model.model_validate(value)
    except ValidationError:
        raise AnalysisOutputError(f"{stage} returned an invalid structure.") from None


SKILL_ALIASES = {
    "PostgreSQL": ("postgres", "postgresql"),
    "JavaScript": ("javascript", "java script", "js"),
    "TypeScript": ("typescript", "type script", "ts"),
    "Node.js": ("node.js", "nodejs", "node js"),
    "React": ("react", "react.js", "reactjs", "react js"),
    "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"),
    "GCP": ("gcp", "google cloud platform"),
    "SQL Server": ("sql server", "mssql", "microsoft sql server"),
    "C#": ("c#", "c sharp", "csharp"),
    "C++": ("c++", "cpp"),
    ".NET": (".net", "dotnet"),
}
CANONICAL_SKILLS = {
    alias: name for name, aliases in SKILL_ALIASES.items() for alias in aliases
}


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def normalize_skills(skills: list[str]) -> dict[str, str]:
    unique = {}
    for skill in skills:
        name = CANONICAL_SKILLS.get(normalize_text(skill), skill)
        unique.setdefault(normalize_text(name), name)
    return unique


def mentions_phrase(text: str, phrase: str) -> bool:
    pattern = rf"(?<!\w){re.escape(normalize_text(phrase))}(?![\w+#])"
    return re.search(pattern, normalize_text(text)) is not None


def mentions_skill(text: str, skill: str) -> bool:
    canonical = CANONICAL_SKILLS.get(normalize_text(skill), skill)
    aliases = SKILL_ALIASES.get(canonical, (normalize_text(skill),))
    return any(mentions_phrase(text, alias) for alias in aliases)


def experience_facts(profile: CandidateProfile) -> dict[str, str]:
    return {
        **{
            f"work:{index}": " | ".join(filter(None, [job.role, job.company, job.summary]))
            for index, job in enumerate(profile.work_experience, 1)
        },
        **{
            f"project:{index}": " | ".join(filter(None, [project.name, project.summary]))
            for index, project in enumerate(profile.projects, 1)
        },
    }


def grounding_facts(profile: EnhancedProfile, jd: JDAnalysis | None) -> dict[str, str]:
    facts = experience_facts(profile)
    if profile.professional_summary:
        facts["summary"] = profile.professional_summary
    for prefix, values in (
        ("skill", profile.explicit_skills),
        ("education", profile.education),
        ("certification", profile.certifications),
    ):
        facts.update({f"{prefix}:{index}": value for index, value in enumerate(values, 1)})
    if jd:
        for prefix, skills in (("required", jd.required_skills), ("preferred", jd.preferred_skills)):
            facts.update({f"jd:{prefix}:{index}": skill for index, skill in enumerate(skills, 1)})
    return facts


def compare_skills(requirements: JDRequirements, profile: EnhancedProfile) -> JDAnalysis:
    required = normalize_skills(requirements.required_skills)
    preferred = {
        key: skill for key, skill in normalize_skills(requirements.preferred_skills).items()
        if key not in required
    }
    skills = {**required, **preferred}
    explicit = normalize_skills(profile.explicit_skills)
    inferred = normalize_skills([item.skill for item in profile.inferred_skills])
    confirmed_required = len(required.keys() & explicit.keys())
    return JDAnalysis(
        job_title=requirements.job_title,
        required_skills=list(required.values()),
        preferred_skills=list(preferred.values()),
        jd_summary=requirements.jd_summary,
        matched_skills=[skill for key, skill in skills.items() if key in explicit],
        insufficient_evidence_skills=[skill for key, skill in skills.items() if key not in explicit],
        potential_matches=[skill for key, skill in skills.items() if key in inferred and key not in explicit],
        required_skill_coverage_percent=round(100 * confirmed_required / len(required), 2) if required else None,
    )


QUESTION_TARGETS = {"technical": 8, "behavioral": 4, "project_based": 4, "jd_specific": 6}
PAST_EXPERIENCE_CUE = re.compile(
    r"\byour (?:\w+ ){0,3}(?:experience|expertise|familiarity|prior|past|previous|use|work|implementation|deployment)\b"
    r"|\byou (?:have )?(?:used|worked|deployed|implemented|built|managed)\b",
    re.IGNORECASE,
)


def validate_questions(
    value: object, profile: EnhancedProfile, jd: JDAnalysis | None, stage: str, *, drafts: bool = False
) -> dict[str, list[dict]]:
    categories = set(QUESTION_TARGETS)
    if jd is None:
        categories.remove("jd_specific")
    if not isinstance(value, dict) or set(value) != categories:
        raise AnalysisOutputError(f"{stage} returned unexpected or missing question categories.")

    facts = grounding_facts(profile, jd)
    confirmed = normalize_skills(jd.matched_skills) if jd else {}
    result = {}
    seen = set()
    for category, items in value.items():
        if not isinstance(items, list):
            raise AnalysisOutputError(f"{stage} returned an invalid question list.")
        result[category] = []
        for index, item in enumerate(items, 1):
            model = QuestionDraft if drafts else InterviewQuestion
            question = validate_output(model, item, stage).model_dump()
            question_id = f"{category}-{index}"
            if question.setdefault("id", question_id) != question_id:
                raise AnalysisOutputError(f"{stage} returned an invalid question ID.")

            reference = question["grounding_reference"]
            if question["category"] != category or reference not in facts:
                raise AnalysisOutputError(f"{stage} returned an invalid category or grounding reference.")
            if (category == "jd_specific") != reference.startswith("jd:") or (
                category == "project_based" and not reference.startswith("project:")
            ):
                raise AnalysisOutputError(f"{stage} returned grounding outside the question category.")

            text = question["text"]
            normalized = normalize_text(text).rstrip("?.! ")
            if not normalized or normalized in seen or not text.endswith("?") or len(text.splitlines()) > 1:
                raise AnalysisOutputError(f"{stage} returned an invalid or duplicate question.")
            if reference.startswith("project:"):
                project = profile.projects[int(reference.split(":")[1]) - 1]
                if not mentions_phrase(text, project.name):
                    raise AnalysisOutputError(f"{stage} returned a question that omits its named project.")
            if reference.startswith("skill:") and not mentions_skill(text, facts[reference]):
                raise AnalysisOutputError(f"{stage} returned a question that omits its named skill.")
            if category == "jd_specific":
                skill = facts[reference]
                if not mentions_skill(text, skill):
                    raise AnalysisOutputError(f"{stage} returned a question that omits its JD skill.")
                if normalize_text(skill) not in confirmed and (
                    not normalized.startswith("how would you ") or PAST_EXPERIENCE_CUE.search(text)
                ):
                    raise AnalysisOutputError(f"{stage} returned a question that assumes an unconfirmed JD skill.")

            seen.add(normalized)
            result[category].append(question)

    if not seen:
        raise AnalysisOutputError(f"{stage} returned no usable questions.")
    return result
