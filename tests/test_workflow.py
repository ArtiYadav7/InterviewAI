import json
from io import BytesIO
from types import SimpleNamespace

import pytest
import requests
from docx import Document
from fastapi.testclient import TestClient

import app
import graph
from state import ResumeState


RESUME_TEXT = "Built the synthetic Beacon project with Python."
PROFILE = {"projects": ["Beacon"], "skills": ["Python"]}
ENHANCED_PROFILE = {**PROFILE, "inferred_skills": ["API design"]}
JD = "Synthetic role requires Python and PostgreSQL."
JD_ANALYSIS = {"matched_skills": ["Python"], "missing_skills": ["PostgreSQL"]}
QUESTIONS = {
    "technical": ["How did you test the Beacon Python endpoints?"],
    "behavioral": ["How did you handle feedback on Beacon?"],
    "project_based": ["How did you choose the architecture for Beacon?"],
}
JD_QUESTIONS = {
    **QUESTIONS,
    "jd_specific": ["How would you add PostgreSQL to Beacon?"],
}


@pytest.fixture(autouse=True)
def block_real_llm_calls(monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Tests must mock the LLM and must not make real HTTP requests.")

    monkeypatch.setattr(graph, "call_llm", unexpected_call)
    monkeypatch.setattr(requests.sessions.Session, "request", unexpected_call)


@pytest.fixture
def compile_with_mock(monkeypatch):
    def compile_workflow(has_jd):
        questions = JD_QUESTIONS if has_jd else QUESTIONS
        reviewed = {**questions, "technical": ["How did you verify Beacon's Python endpoints?"]}
        replies = [PROFILE, ENHANCED_PROFILE]
        if has_jd:
            replies.append(JD_ANALYSIS)
        replies.extend([questions, reviewed])
        pending = iter(replies)
        prompts = []

        def respond(prompt):
            prompts.append(prompt)
            reply = json.dumps(next(pending))
            if len(prompts) == 1:
                return f"```JSON\r\n{reply}\r\n```"
            return reply

        monkeypatch.setattr(graph, "call_llm", respond)
        return graph.build_graph(), prompts, reviewed

    return compile_workflow


def state_for(jd: str) -> ResumeState:
    return {
        "resume_text": RESUME_TEXT,
        "job_description": jd,
        "profile": {},
        "enhanced_profile": {},
        "jd_analysis": None,
        "questions": {},
        "final_output": {},
    }


@pytest.mark.parametrize("jd", [JD, "", " \t\n "])
def test_compiled_workflow_handoffs(jd, compile_with_mock):
    has_jd = bool(jd.strip())
    workflow, prompts, reviewed = compile_with_mock(has_jd)
    result = workflow.invoke(state_for(jd))

    assert result["profile"] == PROFILE
    assert result["enhanced_profile"] == ENHANCED_PROFILE
    assert result["jd_analysis"] == (JD_ANALYSIS if has_jd else None)
    assert result["questions"] == (JD_QUESTIONS if has_jd else QUESTIONS)
    assert result["final_output"] == reviewed
    assert len(prompts) == (5 if has_jd else 4)
    assert RESUME_TEXT in prompts[0]
    assert json.dumps(PROFILE) in prompts[1]

    generator_prompt, critic_prompt = prompts[-2:]
    assert json.dumps(ENHANCED_PROFILE) in generator_prompt
    assert json.dumps(ENHANCED_PROFILE) in critic_prompt
    assert json.dumps(result["questions"]) in critic_prompt
    if has_jd:
        assert JD in prompts[2]
        assert json.dumps(ENHANCED_PROFILE) in prompts[2]
        assert JD in generator_prompt and JD in critic_prompt
        assert json.dumps(JD_ANALYSIS) in generator_prompt
        assert json.dumps(JD_ANALYSIS) in critic_prompt
    else:
        assert "jd_specific" not in generator_prompt
        assert "jd_specific" not in critic_prompt


@pytest.fixture
def post_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    document = Document()
    document.add_paragraph(RESUME_TEXT)
    file = BytesIO()
    document.save(file)
    upload = (
        "synthetic.docx",
        file.getvalue(),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    def post(jd=None):
        data = {} if jd is None else {"job_description": jd}
        with TestClient(app.app) as client:
            return client.post("/analyze", files={"file": upload}, data=data)

    return post


@pytest.mark.parametrize("jd", [JD, None, " \t\n "])
def test_api_success_uses_compiled_workflow(jd, post_resume, compile_with_mock, monkeypatch):
    has_jd = bool(jd and jd.strip())
    workflow, prompts, reviewed = compile_with_mock(has_jd)
    monkeypatch.setattr(app, "workflow", workflow)

    response = post_resume(jd)

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "candidate_profile": ENHANCED_PROFILE,
        "jd_analysis": JD_ANALYSIS if has_jd else None,
        "interview_questions": reviewed,
    }
    assert RESUME_TEXT in prompts[0]
    assert len(prompts) == (5 if has_jd else 4)


@pytest.mark.parametrize(
    "invalid_reply",
    ["invalid JSON", "[]", "null", "{}", '{"error":"LLM failed"}', '{"value": NaN}'],
)
def test_api_rejects_bad_llm_output_in_compiled_workflow(invalid_reply, post_resume, monkeypatch):
    prompts = []

    def respond(prompt):
        prompts.append(prompt)
        return invalid_reply

    monkeypatch.setattr(graph, "call_llm", respond)
    monkeypatch.setattr(app, "workflow", graph.build_graph())

    response = post_resume()

    assert response.status_code == 502
    assert "success" not in response.json()
    assert len(prompts) == 1


def test_api_rejects_critic_dropping_a_category(post_resume, monkeypatch):
    incomplete = {**QUESTIONS, "behavioral": []}
    replies = iter([PROFILE, ENHANCED_PROFILE, QUESTIONS, incomplete])
    monkeypatch.setattr(graph, "call_llm", lambda prompt: json.dumps(next(replies)))
    monkeypatch.setattr(app, "workflow", graph.build_graph())

    response = post_resume()

    assert response.status_code == 502
    assert "Critic" in response.json()["detail"]


@pytest.mark.parametrize(
    "invalid_result",
    [
        {},
        {"enhanced_profile": {}, "final_output": QUESTIONS},
        {"enhanced_profile": {"error": "parse error"}, "final_output": QUESTIONS},
        {"enhanced_profile": PROFILE, "final_output": {}},
        {"enhanced_profile": PROFILE, "final_output": {"technical": ["Only one category"]}},
        {"enhanced_profile": PROFILE, "final_output": {"error": "parse error"}},
    ],
)
def test_api_rejects_empty_or_invalid_graph_result(invalid_result, post_resume, monkeypatch):
    monkeypatch.setattr(app, "workflow", SimpleNamespace(invoke=lambda state: invalid_result))

    response = post_resume()

    assert response.status_code == 502
    assert "success" not in response.json()
