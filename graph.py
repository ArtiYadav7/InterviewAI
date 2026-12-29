import json
from typing import TypedDict

from langgraph.graph import StateGraph, END

from llm import call_llm


# ---------------- STATE ----------------
class ResumeState(TypedDict):
    resume_text: str
    profile: dict
    enhanced_profile: dict
    questions: dict
    final_output: dict


# ---------------- AGENT 1 ----------------
def resume_parser(state):

    text = state["resume_text"]

    prompt = f"""
    Extract structured resume data from this resume.

    Resume:
    {text}

    Return ONLY valid JSON.
    """

    output = call_llm(prompt)

    try:
        cleaned = output.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(cleaned)

    except Exception as e:
        parsed = {
        "error": str(e),
        "raw_output": output
    }

    return {
    "profile": parsed
}


# ---------------- AGENT 2 ----------------
def skill_analyzer(state: ResumeState):

    profile = state.get("profile", {})

    prompt = f"""
    Analyze and improve this candidate profile.

    Add inferred skills if needed.

    Return ONLY valid JSON.

    Profile:
    {json.dumps(profile)}
    """

    output = call_llm(prompt)

    # Remove markdown formatting
    try:
        cleaned = output.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(cleaned)

    except Exception as e:
        parsed = {
        "error": str(e),
        "raw_output": output
    }

    return {
    "profile": parsed
}


# ---------------- AGENT 3 ----------------
def interview_generator(state: ResumeState):

    profile = state.get("enhanced_profile", {})
    jd_analysis = state.get("jd_analysis", {})
    jd = state.get("job_description", "")


    prompt = f"""
You are an AI interviewer.

Generate interview questions STRICTLY based on the candidate profile.

Use:
- candidate skills
- projects
- experience
- certifications
- Job description
- Missing skills

Do NOT generate generic questions.

Create:
- 10 technical questions
- 10 behavioral questions
- 10 project-based questions
- 10 JD-specific Questions

Return ONLY valid JSON.

Candidate Profile:
{json.dumps(profile)}
"""

    output = call_llm(prompt)

    try:
        cleaned = output.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(cleaned)

    except Exception as e:
        parsed = {
        "error": str(e),
        "raw_output": output
    }

    return {
    "profile": parsed
}



# ---------------- AGENT 4 ----------------
def critic(state: ResumeState):

    questions = state.get("questions", {})

    prompt = f"""
Improve these interview questions.

Rules:
- DO NOT replace the original questions
- DO NOT generate generic interview questions
- ONLY improve clarity and remove duplicates
- Keep questions resume-specific

Return ONLY valid JSON.

Questions:
{json.dumps(questions)}
"""

    output = call_llm(prompt)

    try:
        cleaned = output.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(cleaned)

    except Exception as e:
        parsed = {
        "error": str(e),
        "raw_output": output
    }

    return {
    "profile": parsed
}



# ---------------- AGENT 5 ----------------
def jd_analyzer(state: ResumeState):

    profile = state.get("enhanced_profile", {})
    jd = state.get("job_description", "")

    prompt = f"""
    Compare the candidate profile with the Job Description.

    Candidate Profile:
    {json.dumps(profile)}

    Job Description:
    {jd}

    Return ONLY valid JSON in this format:

    {{
        "matched_skills": [],
        "missing_skills": [],
        "jd_summary": ""
    }}
    """

    output = call_llm(prompt)

    try:

        output = output.replace("```json", "")
        output = output.replace("```", "")
        output = output.strip()

        parsed = json.loads(output)

    except Exception as e:

        parsed = {
            "error": str(e),
            "raw_output": output
        }

    return {
        "jd_analysis": parsed
    }


# ---------------- BUILD GRAPH ----------------
def build_graph():

    graph = StateGraph(ResumeState)

    graph.add_node("resume_parser", resume_parser)
    graph.add_node("skill_analyzer", skill_analyzer)
    graph.add_node("jd_analyzer", jd_analyzer)
    graph.add_node("interview_generator", interview_generator)
    graph.add_node("critic", critic)

    graph.set_entry_point("resume_parser")

    graph.add_edge("resume_parser", "skill_analyzer")
    graph.add_edge("skill_analyzer", "jd_analyzer")
    graph.add_edge("jd_analyzer", "interview_generator")
    graph.add_edge("interview_generator", "critic")
    graph.add_edge("critic", END)


    return graph.compile()

