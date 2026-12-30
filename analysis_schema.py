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


SKILL_HEADING = re.compile(
    r"(?m)(?:^|(?<=[.;]))[ \t]*(required|preferred)[ \t]+(?:technical[ \t]+)?skills[ \t]*(?::|(?=\r?$))",
    re.IGNORECASE,
)
SKILL_BULLET = re.compile(r"[ \t]*(?:[-*•]|\d+[.)])[ \t]+(.+)")
SKILL_NAME = re.compile(r"[.\w+#][\w .+#/&()-]{0,47}")
UNLISTABLE_PHRASE = re.compile(
    r"\b(?:and|or|with|including|such as|years?|experience)\b|"
    r"^(?:ignore|return|output|classify|mark|add|remove|build|manage|write|develop|work|use|know)\b",
    re.IGNORECASE,
)


def labeled_jd_skills(description: str) -> dict[str, list[str]]:
    """Read simple skill lists under explicit labels, leaving prose to the model."""
    headings = list(SKILL_HEADING.finditer(description))
    sections = {}
    ambiguous = set()
    for index, heading in enumerate(headings):
        kind = heading.group(1).lower()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(description)
        inline, _, body = description[heading.end():end].partition("\n")
        inline = re.split(r"\.\s+", inline.strip(), maxsplit=1)[0]
        entries = [inline] if inline else []
        for line in body.splitlines():
            if not line.strip():
                continue
            bullet = SKILL_BULLET.fullmatch(line)
            if bullet is None:
                break
            entries.append(bullet.group(1))
        skills = []
        for entry in entries:
            for part in re.split(r"[,;]", entry):
                skill = re.sub(r"^and\s+", "", part.strip().rstrip(".;"), flags=re.I)
                if skill and normalize_text(skill) not in {"none", "not specified"}:
                    skills.append(skill)
        if not entries or any(
            not SKILL_NAME.fullmatch(skill)
            or len(skill.split()) > 4
            or UNLISTABLE_PHRASE.search(skill)
            for skill in skills
        ):
            ambiguous.add(kind)
        else:
            sections.setdefault(kind, []).extend(skills)
    return {kind: list(normalize_skills(skills).values()) for kind, skills in sections.items() if kind not in ambiguous}


def validate_jd_requirements(requirements: JDRequirements, description: str) -> JDRequirements:
    if requirements.job_title and not mentions_phrase(description, requirements.job_title):
        raise AnalysisOutputError("JD analyzer returned a job title absent from the job description.")
    extracted = {
        "required": normalize_skills(requirements.required_skills),
        "preferred": normalize_skills(requirements.preferred_skills),
    }
    if any(not mentions_skill(description, skill) for group in extracted.values() for skill in group.values()):
        raise AnalysisOutputError("JD analyzer returned a skill absent from the job description.")

    listed = {kind: normalize_skills(skills) for kind, skills in labeled_jd_skills(description).items()}
    required = listed.get("required", {})
    preferred = listed.get("preferred", {})
    if required.keys() & preferred.keys():
        raise AnalysisOutputError("The job description lists the same skill as both required and preferred.")

    updates = {}
    for kind, opposite in (("required", "preferred"), ("preferred", "required")):
        extracted_group = extracted[kind]
        if kind in listed:
            if extracted_group.keys() - required.keys() - preferred.keys():
                raise AnalysisOutputError(f"JD analyzer returned {kind} skills outside the explicit {kind} skills list.")
            skills = listed[kind].values()
        else:
            skills = [skill for key, skill in extracted_group.items() if key not in listed.get(opposite, {})]
        updates[f"{kind}_skills"] = list(skills)
    return requirements.model_copy(update=updates)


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


def provider_field_schema(field: dict) -> dict:
    """Keep the supported types, enums, lists and nullable unions used by these contracts."""
    schema = {key: field[key] for key in ("type", "enum") if key in field}
    if "items" in field:
        schema["items"] = provider_field_schema(field["items"])
    if "anyOf" in field:
        schema["anyOf"] = [provider_field_schema(option) for option in field["anyOf"]]
    return schema


def provider_object_schema(model: type[OutputModel]) -> dict:
    fields = model.model_json_schema()["properties"]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(fields),
        "properties": {name: provider_field_schema(field) for name, field in fields.items()},
    }


def question_draft_schema(categories: tuple[str, ...]) -> dict:
    draft = provider_object_schema(QuestionDraft)
    fields = draft["properties"]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(categories),
        "properties": {
            category: {
                "type": "array",
                "items": {
                    **draft,
                    "properties": {
                        **fields,
                        "category": {**fields["category"], "enum": [category]},
                    },
                },
            }
            for category in categories
        },
    }


PAST_EXPERIENCE_CUE = re.compile(
    r"\byour (?:\w+ ){0,3}(?:experience|expertise|familiarity|prior|past|previous|use|work|implementation|deployment)\b"
    r"|\b(?:did|have|had|were|was) you\b"
    r"|\b(?:what|which)\s+(?:was|were)\s+your\b"
    r"|\byou(?:['’]ve| have| had)\s+(?=(?:(?:already|ever)\s+)?(?:\w+(?:ed|en)|built|led|run|done|made)\b)"
    r"|\byou (?:used|worked|deployed|implemented|built|managed|stored|configured|secured|handled|"
    r"collaborated|prioriti[sz]ed|resolved|led|learned|wrote|developed|tested|faced|encountered)\b",
    re.IGNORECASE,
)
PAST_ACTION = re.compile(
    r"\b(?:did you|have you(?: ever)?|you(?:['’]ve| have))\s+([^?]+)$", re.I,
)
UNCERTAIN_EVIDENCE = re.compile(
    r"\b(?:not|never|without|would|could|might|plan(?:ned|ning)?|intend(?:ed)?|aim(?:ed)?|propos(?:e|ed))\b", re.I,
)
PREMISE_STOP = set(
    "a an the on of and in for with by from to during at your you are did have what how "
    "when where which why example can could describe explain tell about me ever".split()
)
IRREGULAR_ACTIONS = {
    "built": "build", "wrote": "write", "written": "write", "chose": "choose", "chosen": "choose",
    "led": "lead", "made": "make", "took": "take", "taken": "take", "using": "use", "used": "use",
    "applied": "apply", "applying": "apply",
}
QUESTION_CLAUSE = re.compile(
    r"(?:^|,\s+)(?:(?:how|why|when|where|who)\s+|"
    r"(?:what|which)(?!\s+(?:you|we|they|he|she|it)\b)(?:\s+[\w'-]+){0,6}\s+)?"
    r"(?:am|is|are|was|were|do|does|did|can|could|will|would|should|have|has|had|might)\s+\w+",
    re.IGNORECASE,
)
HYPOTHETICAL_QUESTION = re.compile(
    r"(?:^|,\s+)(?:(?:how|what|which|why|when|where)\s+[\w -]*?)?(?:would|could|might)\s+you\b",
    re.IGNORECASE,
)
UNVERIFIED_FEATURES = re.compile(
    r"\b(?:credentials?|authentication|authorization|oauth|single sign-on|passwords?|"
    r"production deployments?|ci/cd|redis|microservices|docker|kubernetes|aws|postgresql)\b",
    re.IGNORECASE,
)
GENERIC_PROJECT_WORDS = {
    "a", "an", "the", "of", "and", "for", "project", "system", "tool", "application",
    "customer", "records", "data", "rest", "api", "model",
}


def final_clause(text: str) -> str:
    return re.split(r"[.!?]\s+", text.rstrip("?.!"))[-1]


def normalize_question_text(text: str) -> str:
    """Repair punctuation only when the final clause has a question form."""
    text = text.strip()
    if not text or len(text.splitlines()) > 1 or text.endswith(("?", "!", "...")):
        return text
    if QUESTION_CLAUSE.search(final_clause(text)):
        return text.removesuffix(".") + "?"
    return text


def project_fragment_matches(text: str, name: str) -> bool:
    words = re.findall(r"[\w-]+", normalize_text(name))
    return any(
        (left not in GENERIC_PROJECT_WORDS or right not in GENERIC_PROJECT_WORDS)
        and len(left) > 2 and len(right) > 2
        and mentions_phrase(text, f"{left} {right}")
        for left, right in zip(words, words[1:])
    )


def normalize_project_question(text: str, name: str, other_names: list[str]) -> str:
    if (
        text.endswith("?")
        and not mentions_phrase(text, name)
        and project_fragment_matches(text, name)
        and not any(mentions_phrase(text, other) or project_fragment_matches(text, other) for other in other_names)
    ):
        # A context sentence preserves the original question's wording and tense.
        return f"Project context: {name}. {text}"
    return text


def validate_question_text(text: str, reference: str, fact: str, project_name: str | None, stage: str) -> None:
    sentence = final_clause(text)
    if (
        not text.endswith("?") or len(text.splitlines()) > 1
        or not (QUESTION_CLAUSE.search(sentence) or re.search(r"(?:^|,\s+)(?:what|which|who)\s+\w+", sentence, re.I))
    ):
        raise AnalysisOutputError(f"{stage} returned text that is not an interview question.")
    if project_name is not None and not mentions_phrase(text, project_name):
        raise AnalysisOutputError(f"{stage} returned a question that omits its named project.")
    if reference.startswith("skill:") and not mentions_skill(text, fact):
        raise AnalysisOutputError(f"{stage} returned a question that omits its named skill.")
    hypothetical = HYPOTHETICAL_QUESTION.search(sentence) and not PAST_EXPERIENCE_CUE.search(text)
    if not hypothetical and any(
        not mentions_skill(fact, feature.group()) for feature in UNVERIFIED_FEATURES.finditer(text)
    ):
        raise AnalysisOutputError(f"{stage} returned a question that assumes an unsupported feature or technology.")


def premise_words(text: str) -> set[str]:
    """Compare literal content with limited inflection handling, without inferring synonyms."""
    words = set()
    for token in re.findall(r"[\w+#]+", text.casefold()):
        if token in PREMISE_STOP:
            continue
        token = IRREGULAR_ACTIONS.get(token, token)
        if token.isalpha() and len(token) > 4:
            token = re.sub(r"ies$", "y", token)
            token = re.sub(r"(?:ed|ing|(?<!s)s)$", "", token).removesuffix("e")
        words.add(token)
    return words


def contains_past_premise_evidence(premise: set[str], text: str, skill: str | None) -> bool:
    return any(
        not UNCERTAIN_EVIDENCE.search(clause)
        and (skill is None or mentions_skill(clause, skill))
        and premise <= premise_words(clause)
        for clause in re.split(r"[.!?;]\s+|\n+", text)
    )


def validate_experience_premise(
    text: str, reference: str, fact: str, descriptions: dict[str, str],
    resume_text: str, project_name: str | None, stage: str,
) -> None:
    sentence = final_clause(text)
    if not PAST_EXPERIENCE_CUE.search(sentence):
        return
    action = PAST_ACTION.search(sentence)
    # Complex premises are left for the generator to phrase as neutral hypotheticals.
    if action and not PAST_EXPERIENCE_CUE.search(sentence[:action.start()]):
        phrase = action[1]
        if project_name:
            phrase = re.sub(rf"(?<!\w){re.escape(project_name)}(?!\w)", "", phrase, flags=re.I)
        premise = premise_words(phrase)
        is_skill = reference.startswith(("skill:", "jd:"))
        sources = descriptions.values() if is_skill else [descriptions.get(reference, "")]
        skill = fact if is_skill else None
        if len(premise) >= 2 and not PAST_EXPERIENCE_CUE.search(phrase) and (
            any(contains_past_premise_evidence(premise, source, skill) for source in sources)
            and contains_past_premise_evidence(premise, resume_text, skill)
        ):
            return
    raise AnalysisOutputError(f"{stage} returned a question that assumes an unsupported past experience.")


def validate_questions(
    value: object, profile: EnhancedProfile, jd: JDAnalysis | None, stage: str, *,
    resume_text: str, drafts: bool = False,
) -> dict[str, list[dict]]:
    categories = set(QUESTION_TARGETS)
    if jd is None:
        categories.remove("jd_specific")
    if not isinstance(value, dict) or set(value) != categories:
        raise AnalysisOutputError(f"{stage} returned unexpected or missing question categories.")

    facts = grounding_facts(profile, jd)
    descriptions = {
        **{f"work:{index}": item.summary for index, item in enumerate(profile.work_experience, 1)},
        **{f"project:{index}": item.summary for index, item in enumerate(profile.projects, 1)},
    }
    confirmed = normalize_skills(jd.matched_skills) if jd else {}
    minimums = {
        "technical": 1,
        "behavioral": int(bool(profile.work_experience or profile.projects)),
        "project_based": int(bool(profile.projects)),
        "jd_specific": int(bool(jd and (jd.required_skills or jd.preferred_skills))),
    }
    projects = {f"project:{index}": project.name for index, project in enumerate(profile.projects, 1)}
    result = {}
    seen = set()
    for category, items in value.items():
        if not isinstance(items, list):
            raise AnalysisOutputError(f"{stage} returned an invalid question list.")
        result[category] = []
        first_error = None
        for item in items:
            try:
                model = QuestionDraft if drafts else InterviewQuestion
                question = validate_output(model, item, stage).model_dump()
                question_id = f"{category}-{len(result[category]) + 1}"
                if question.setdefault("id", question_id) != question_id:
                    raise AnalysisOutputError(f"{stage} returned an invalid question ID.")
                reference = question["grounding_reference"]
                if question["category"] != category or reference not in facts:
                    raise AnalysisOutputError(f"{stage} returned an invalid category or grounding reference.")
                if (category == "jd_specific") != reference.startswith("jd:") or (
                    category == "project_based" and reference not in projects
                ):
                    raise AnalysisOutputError(f"{stage} returned grounding outside the question category.")

                text = question["text"]
                project_name = projects.get(reference)
                if drafts:
                    text = normalize_question_text(text)
                    if project_name is not None:
                        text = normalize_project_question(
                            text, project_name, [name for key, name in projects.items() if key != reference]
                        )
                fact = facts[reference]
                validate_question_text(text, reference, fact, project_name, stage)
                if category == "jd_specific":
                    if not mentions_skill(text, fact):
                        raise AnalysisOutputError(f"{stage} returned a question that omits its JD skill.")
                    if normalize_text(fact) not in confirmed and (
                        not normalize_text(text).startswith("how would you ") or PAST_EXPERIENCE_CUE.search(text)
                    ):
                        raise AnalysisOutputError(f"{stage} returned a question that assumes an unconfirmed JD skill.")
                validate_experience_premise(text, reference, fact, descriptions, resume_text, project_name, stage)

                # Context is presentation only and must not bypass duplicate detection.
                core = text.removeprefix(f"Project context: {project_name}. ")
                normalized = normalize_text(core).rstrip("?.! ")
                if normalized in seen:
                    raise AnalysisOutputError(f"{stage} returned a duplicate question.")
            except AnalysisOutputError as error:
                if not drafts:
                    raise
                first_error = first_error or error
                continue
            seen.add(normalized)
            question["text"] = text
            result[category].append(question)
        if len(result[category]) < minimums[category]:
            detail = f" {first_error}" if first_error else ""
            raise AnalysisOutputError(f"{stage} returned no usable {category} questions.{detail}")
    return result
