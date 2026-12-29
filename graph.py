import json
import re

from langgraph.graph import END, StateGraph

from llm import call_llm
from state import ResumeState


class AnalysisOutputError(ValueError):
    """A stage did not produce usable analysis data."""


def require_object(value: object, stage: str) -> dict:
    if not isinstance(value, dict) or not value or "error" in value or "raw_output" in value:
        raise AnalysisOutputError(f"{stage} did not return a usable JSON object.")
    return value


def reject_non_json_number(value: str) -> None:
    raise ValueError(f"{value} is not a valid JSON number.")


def decode_response(output: str, stage: str) -> dict:
    if not isinstance(output, str):
        raise AnalysisOutputError(f"{stage} did not return text.")

    cleaned = output.strip()
    fence = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    if fence:
        cleaned = fence.group(1)

    try:
        result = json.loads(cleaned, parse_constant=reject_non_json_number)
    except ValueError as exc:
        raise AnalysisOutputError(f"{stage} returned malformed JSON.") from exc

    return require_object(result, stage)


def question_categories(has_jd: bool) -> tuple[str, ...]:
    categories = ("technical", "behavioral", "project_based")
    if has_jd:
        return (*categories, "jd_specific")
    return categories


def require_questions(value: object, has_jd: bool, stage: str) -> dict:
    questions = require_object(value, stage)
    categories = question_categories(has_jd)
    if set(questions) != set(categories):
        raise AnalysisOutputError(f"{stage} returned unexpected or missing question categories.")

    for category in categories:
        items = questions[category]
        if not isinstance(items, list) or not items or any(
            not isinstance(item, str) or not item.strip() for item in items
        ):
            raise AnalysisOutputError(f"{stage} returned unusable questions in {category}.")
    return questions


def resume_parser(state: ResumeState) -> dict:
    prompt = f"""
Extract structured candidate information from the resume below.
Return only a JSON object with the candidate's experience, projects,
education, certifications, and explicitly listed skills where available.

Resume:
{state["resume_text"]}
"""
    return {"profile": decode_response(call_llm(prompt), "Resume parser")}


def skill_analyzer(state: ResumeState) -> dict:
    prompt = f"""
Analyze the candidate profile below. Preserve its factual information.
Separate explicitly listed skills from skills inferred from the profile.
Return only an enhanced candidate profile as a JSON object.

Candidate profile:
{json.dumps(state["profile"])}
"""
    return {"enhanced_profile": decode_response(call_llm(prompt), "Skill analyzer")}


def jd_analyzer(state: ResumeState) -> dict:
    prompt = f"""
Compare the candidate profile with the job description.
Return only a JSON object with requirements, matched_skills, missing_skills,
and jd_summary. Treat skills unsupported by the profile as gaps in evidence.

Candidate profile:
{json.dumps(state["enhanced_profile"])}

Job description:
{state["job_description"].strip()}
"""
    return {"jd_analysis": decode_response(call_llm(prompt), "JD analyzer")}


def jd_context(state: ResumeState) -> str:
    jd = state["job_description"].strip()
    if not jd:
        return "No job description was supplied."
    return f"""
Job description:
{jd}

JD analysis:
{json.dumps(state["jd_analysis"])}
"""


def interview_generator(state: ResumeState) -> dict:
    has_jd = bool(state["job_description"].strip())
    categories = ", ".join(question_categories(has_jd))
    prompt = f"""
Generate personalized interview questions grounded in the candidate's skills,
experience and projects. When a job description is supplied, use its
requirements and the JD analysis to write JD-specific questions.
Return only a JSON object with exactly these keys: {categories}.
Provide 10 interview questions per category as a list of non-empty strings.

Candidate profile:
{json.dumps(state["enhanced_profile"])}

{jd_context(state)}
"""
    questions = decode_response(call_llm(prompt), "Interview generator")
    return {"questions": require_questions(questions, has_jd, "Interview generator")}


def critic(state: ResumeState) -> dict:
    has_jd = bool(state["job_description"].strip())
    categories = ", ".join(question_categories(has_jd))
    prompt = f"""
Review the original interview questions for clarity and duplicates.
Preserve their candidate-specific details, intent, and categories.
Keep each category populated and retain relevant links to the job description.
Return only a JSON object with exactly these keys: {categories}.
Each value must be a list of non-empty question strings.

Original questions:
{json.dumps(state["questions"])}

Candidate profile:
{json.dumps(state["enhanced_profile"])}

{jd_context(state)}
"""
    questions = decode_response(call_llm(prompt), "Critic")
    return {"final_output": require_questions(questions, has_jd, "Critic")}


def next_after_skills(state: ResumeState) -> str:
    if state["job_description"].strip():
        return "jd_analyzer"
    return "interview_generator"


def build_graph():
    graph = StateGraph(ResumeState)
    graph.add_node("resume_parser", resume_parser)
    graph.add_node("skill_analyzer", skill_analyzer)
    graph.add_node("jd_analyzer", jd_analyzer)
    graph.add_node("interview_generator", interview_generator)
    graph.add_node("critic", critic)

    graph.set_entry_point("resume_parser")
    graph.add_edge("resume_parser", "skill_analyzer")
    graph.add_conditional_edges(
        "skill_analyzer",
        next_after_skills,
        ["jd_analyzer", "interview_generator"],
    )
    graph.add_edge("jd_analyzer", "interview_generator")
    graph.add_edge("interview_generator", "critic")
    graph.add_edge("critic", END)
    return graph.compile()
